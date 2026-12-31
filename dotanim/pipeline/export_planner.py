# SPDX-License-Identifier: GPL-3.0-or-later
"""Inspect an export without binding Actions, sampling the scene or publishing files."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from dataclasses import replace
from pathlib import Path

import bpy

from ..core.codec import DEFAULT_MAX_ANIM_BYTES, parse_anim_file
from ..core.codec.yaml_bindings import (
    binding_key, derived_clip_bindings, is_activation_float_track, opaque_binding_conflicts,
)
from ..core.evaluator import stepped_interval
from ..core.export_plan import (
    OPAQUE_COPY_WARNING, ExportBlocker, ExportPlan, ExportPlanInputs, GroupPlanEntry, build_export_plan,
)
from ..core.humanoid import MUSCLE_BY_NAME, TDOF_CHANNELS
from ..core.ir import AnimClipIR, ClipType, FloatTrack, Keyframe, TransformTrack
from ..platform.action_io import (
    action_frame_range,
    active_action_slot,
    companion_actions,
    find_action_slot,
    find_key_action_slot,
    hierarchy_slot_paths,
    index_slot_bindings,
    is_active_action,
    iter_action_slots,
    iter_slot_fcurves,
    object_slot_count,
    object_slot_for_export,
    rig_key_action_slots,
    supports_slotted_actions,
)
from ..platform.backup_store import capture_sync_stamp, configured_max_anim_bytes
from ..platform.blend_schema import MOTION_PROPERTIES
from ..platform.i18n_catalog import CONTEXT
from ..platform.namespace import stored_rig_options
from ..platform.rig_inspector import (
    clip_object_paths, find_blender_rename_risks, inspect_anim_target,
)
from .clip_metadata import (
    CLIP_METADATA_SCHEMA_VERSION,
    MOTION_CHANNELS,
    clip_metadata_record,
    export_clip_type,
    export_origin,
    extended_stop_time,
    get_skipped_sections,
    get_source_path,
    get_sync_stamp,
    is_component_track,
    is_copied_or_renamed_action,
    lossy_sources,
    opaque_bounds_match,
    protected_components,
    read_clip_metadata_schema_version,
    read_clip_sample_rate,
    read_decoded_root_level,
    restore_clip_metadata,
    validate_target,
)
from .activation_tracks import (
    export_activation_tracks,
    has_recorded_activation_tracks,
)
from .curve_export import direct_frame_range
from .curve_infinity import CLAMPED
from .generic_pipeline import action_rate, inspect_generic_channels, planned_bone_channels, validate_rate
from .humanoid_calibration import calibrate_rig
from .humanoid_pipeline import (
    can_reuse_group,
    can_reuse_motion,
    keyed_group_decisions,
    prepare_humanoid_export_pose,
    removed_mappings,
    snapshot_timing_matches,
    verify_connected_travel,
)
from .options import ExportBuildContext, ExportOptions
from .source_fidelity import humanoid_snapshot_metadata, inspect_source_fidelity
from .track_codec import blendshape_export_path, blendshape_paths, shape_key_binding
from .visual_binding import slot_fcurves, visual_channels


class ExportBlockedError(ValueError):
    def __init__(self, message: str, plan: ExportPlan | None = None, *, blockers: tuple[ExportBlocker, ...] = ()):
        super().__init__(message)
        self.plan = plan
        self.blockers = plan.blockers if plan is not None else blockers


def _resolve_export_slot(action, armature):
    animation = armature.animation_data
    count = object_slot_count(action)
    if animation is not None and animation.action == action:
        slot = active_action_slot(armature)
        if slot is None and count == 1:
            slot = find_action_slot(action, armature, "OBJECT")
    else:
        slot = find_action_slot(action, armature, "OBJECT")
    if slot is None:
        if count > 1:
            raise ValueError("Select an Action slot")
        # Flat Actions have a synthetic slot count and store their clip metadata on the Action.
        if count == 1 and supports_slotted_actions():
            raise ValueError("The Action has no compatible OBJECT slot for the armature")
    return slot


def resolve_export_slot(action, armature, *, scene=None):
    """Resolve the binding that owns this rig's export metadata and linked path."""
    if action is None or armature is None:
        raise ValueError("Choose an existing Action")
    slot = _resolve_export_slot(action, armature)
    if not supports_slotted_actions():
        if getattr(action, "id_root", "") == "KEY" or not any(
            binding.target_id_type == "OBJECT" for binding in iter_action_slots(action)
        ):
            meshes = inspect_anim_target(armature, scene=scene).meshes.values()
            if not rig_key_action_slots(action, meshes):
                raise ValueError("The Action has no compatible slot for this armature")
        return slot
    if slot is not None or object_slot_count(action):
        return slot
    all_keys = {slot for slot in action.slots if slot.target_id_type == "KEY"}
    if not all_keys:
        return None
    meshes = inspect_anim_target(armature, scene=scene).meshes.values()
    rig_keys = {keys for mesh in meshes if (keys := mesh.data.shape_keys) is not None}
    bindings = index_slot_bindings(bpy.data.shape_keys)
    rig_slots = all_keys & rig_key_action_slots(action, meshes, bindings=bindings)
    if not rig_slots:
        raise ValueError("The Action has no compatible slot for this armature")
    if any(bindings.owners.get((action, slot.handle), set()) - rig_keys for slot in rig_slots):
        raise ValueError("The Action's ShapeKey slot is shared with another armature")
    if rig_slots != all_keys:
        if len(rig_slots) == 1:
            return next(iter(rig_slots))
        raise ValueError("The Action has no unambiguous slot for this armature")
    return None


def resolve_export_frame_range(
    mode: str,
    scene: bpy.types.Scene,
    warn: Callable[[str], None],
) -> tuple[float, float] | None:
    if mode == "ACTION":
        return None
    if mode == "PREVIEW":
        if scene.use_preview_range:
            return float(scene.frame_preview_start), float(scene.frame_preview_end)
        warn("Preview Range is disabled. Exporting the Scene Range.")
    elif mode != "SCENE":
        raise ValueError(f"Unknown frame range mode {mode!r}")
    return float(scene.frame_start), float(scene.frame_end)


def resolve_export_type(action, armature, slot, options):
    settings = stored_rig_options(armature)
    hierarchy = getattr(armature, "type", "ARMATURE") != "ARMATURE"
    override = options.clip_type
    if override is None and hierarchy:
        override = getattr(settings, "object_clip_type", "AUTO")
    clip_type = export_clip_type(action, settings, slot=slot, override=override)
    validate_target(armature, clip_type)
    return clip_type


def _detached_shape_channels(action, armature, scene, binding_slot=None):
    slotted = supports_slotted_actions()
    has_objects = slotted and object_slot_count(action) > 0
    if slotted and not has_objects and binding_slot is not None and binding_slot.target_id_type == "KEY":
        slots = [(action, binding_slot)]
    else:
        targets = (action, *companion_actions(action)) if has_objects else (action,)
        slots = [
            (target, slot) for target in targets for slot in iter_action_slots(target) if slot.target_id_type == "KEY"
        ]
    if not slots:
        return []
    bindings = index_slot_bindings(bpy.data.shape_keys)
    meshes = inspect_anim_target(armature, scene=scene).meshes.values()
    resolved = {}
    for mesh in meshes:
        keys = mesh.data.shape_keys
        if keys is not None:
            _, slot = find_key_action_slot(action, keys, bindings=bindings)
            if slot is not None:
                resolved[slot] = {block.path_from_id("value") for block in keys.key_blocks}
    other_slots = set()
    # A face-only rig can own KEY slots without an OBJECT slot on this clip.
    for other in getattr(scene, "objects", ()):
        if other != armature and other.type == "ARMATURE":
            other_meshes = inspect_anim_target(other, scene=scene).meshes.values()
            other_slots.update(rig_key_action_slots(action, other_meshes, bindings=bindings))
    missing = []
    for target, slot in slots:
        if slot in other_slots and slot not in resolved:
            continue
        for curve in iter_slot_fcurves(target, slot):
            path = curve.data_path
            if path.startswith("key_blocks[") and path.endswith("].value") and not curve.is_empty:
                if path not in resolved.get(slot, ()):
                    missing.append(f"{slot.name_display} / {path}")
    return missing


def shape_limitation(action, armature, scene, slot):
    if missing := _detached_shape_channels(action, armature, scene, slot):
        return f"Detached or unresolved ShapeKey curves ({', '.join(missing)})."
    return None


def verified_clip_bindings(clip):
    keys = {binding_key(row) for row in derived_clip_bindings(clip)}
    return tuple(row for row in clip.bindings if binding_key(row) in keys)


def integer_curve_downgrade(clip, yaml_version):
    if (clip.yaml_version if yaml_version is None else yaml_version) != 6:
        return False
    return any(track.is_int_curve for track in clip.float_tracks) or any(binding.is_int_curve for binding in clip.bindings)


def opaque_invariance_failures(action, slot, clip, options, frames):
    """Only the original frame-to-seconds conversion can reuse untouched Unity keys."""
    opaque = clip.opaque_sections
    if not opaque or opaque.is_empty:
        return ()
    if opaque_binding_conflicts(clip):
        # Both opaque sections share one raw table and must be omitted together.
        return ("m_ClipBindingConstant", *opaque.section_names)
    source = clip_metadata_record(action, slot)
    version = clip.yaml_version if options.yaml_version is None else options.yaml_version
    if (
        frames is not None
        or export_origin(action, float("nan"), slot) != source.get("opaque_origin")
        or read_clip_sample_rate(action, slot) != source.get("opaque_rate")
        or clip.sample_rate != source.get("opaque_rate")
        or not opaque_bounds_match(action, slot, source, clip.settings)
        or not opaque.supports_version(version)
    ):
        return opaque.section_names
    return ()


def preserve_passthrough(passthrough_sections, start, end, offset):
    """Adjust detached Unity-owned keys for a crop and identify sections requiring resampling."""
    preserved = set()
    unsafe = []
    for track, field in passthrough_sections:
        if isinstance(track, FloatTrack):
            channels = (track.keyframes,)
            infinity = track.pre_infinity, track.post_infinity
            label = track.attribute
        else:
            channels = getattr(track, field)
            infinity = track.curve_meta(field)[:2]
            label = field
        # Vector components share one Unity knot grid. Only collapse a constant
        # section as a whole, and never infer constancy from endpoint values alone.
        contained = infinity == CLAMPED and all(start <= k.time <= end for keys in channels for k in keys)
        if not contained:
            constant = all(
                a.value == b.value and (stepped_interval(a, b) or a.out_slope == b.in_slope == 0)
                for keys in channels for a, b in pairwise(keys)
            )
            if not constant:
                unsafe.append(f"{track.path}/{label}")
                continue
        for keys in channels:
            if keys and not contained:
                key = keys[0]
                keys[:] = [Keyframe(
                    start - offset, key.value, key.in_slope, key.out_slope, key.tangent_mode,
                    key.weighted_mode, key.in_weight, key.out_weight,
                )]
            elif offset:
                for key in keys:
                    key.time -= offset
        preserved.add((id(track), field))
    return preserved, unsafe


def _group_entry(group, record, pose, curves, fingerprints, projected):
    if group == "motion_q" or group in {"MotionT.x", "MotionT.y", "MotionT.z"}:
        reuse = can_reuse_motion(group, record, curves)
    else:
        reuse = can_reuse_group(group, record, fingerprints, projected)
        if group == "root_t" and (pose.travel_root or pose.travel_blocker):
            reuse = False
    if reuse:
        return GroupPlanEntry(group, "REUSE_SOURCE", "Unchanged source curves")
    return GroupPlanEntry(group, "RESOLVE_CURVES", "Modified curves or calibration")


def _planned_humanoid_tracks(pose, curves, groups, entries):
    """Describe Animator channels without sampling or unpacking source keyframes."""
    attributes = set()
    for entry in entries:
        if entry.status == "REUSE_SOURCE":
            attributes.update(groups[entry.group]["attributes"])
    bone_map = pose.calibration.bone_map
    attributes.update(name for name, spec in MUSCLE_BY_NAME.items() if bone_map.get(spec.bone) in pose.names)
    if pose.use_tdof:
        attributes.update(name for name, human in TDOF_CHANNELS.items() if bone_map.get(human) in pose.locations)
    if bone_map["Hips"] in pose.locations:
        attributes.update(f"RootT.{axis}" for axis in "xyz")
    if bone_map["Hips"] in pose.names:
        attributes.update(f"RootQ.{axis}" for axis in "xyzw")
    for prefix, axes in MOTION_CHANNELS.items():
        path = f'["{MOTION_PROPERTIES[prefix]}"]'
        attributes.update(f"{prefix}.{axis}" for i, axis in enumerate(axes) if (path, i) in curves)
    return [FloatTrack("", name, 95) for name in sorted(attributes)]


def _inspect_humanoid(action, target, rig, slot, scene, options, inputs, rate, frames, channels, metadata):
    calibration, rest = calibrate_rig(rig, target, None, None, None, hydrate_profile=False)
    if read_decoded_root_level(action, slot) and target.pose.bones[calibration.bone_map["Hips"]].bone.use_connect:
        message = "Decoded Humanoid root level requires disconnected Hips"
        inputs = replace(inputs, unsupported_sections=(*inputs.unsupported_sections, message))
    object_slot = object_slot_for_export(action, target, meshes=rig.meshes.values())
    curves = slot_fcurves(action, object_slot)
    active = is_active_action(target, action, object_slot)
    pose, motion, visual, _ = prepare_humanoid_export_pose(
        action, slot, target, rig, calibration, rest, curves,
        has_translation_dof=False, translation_dof_override=options.has_translation_dof,
        evaluation_mode=options.evaluation_mode, is_active=active,
        include_blendshapes=options.include_blendshapes, include_live_shapekeys=options.include_live_shapekeys,
        include_ik_goals=options.include_ik_goals, warn=None,
    )
    inputs = replace(inputs, evaluation_mode="VISUAL" if visual else "FCURVE")
    channels.extend(planned_bone_channels(
        target, rig, curves, options, visual=visual, human_transforms=pose.human_transforms,
    ))
    snapshot = humanoid_snapshot_metadata(action, slot)
    start = export_origin(action, 1.0, slot)
    reuse_travel = verify_connected_travel(
        action, slot, target, pose, motion, curves, snapshot, rate, start, visual=visual, preflight=True, frames=frames,
    )
    if pose.travel_blocker:
        inputs = replace(inputs, unsupported_sections=(*inputs.unsupported_sections, pose.travel_blocker))
    if snapshot is None:
        metadata.float_tracks.extend(_planned_humanoid_tracks(pose, curves, {}, ()))
        return inputs
    rate_ok, start_ok = snapshot_timing_matches(snapshot, rate, start)
    groups = snapshot["groups"]
    if visual:
        entries = tuple(
            GroupPlanEntry(group, "REUSE_SOURCE", "Verified connected Hips travel")
            if group == "root_t" and reuse_travel and frames is None
            else GroupPlanEntry(group, "VISUAL_BYPASS", "Visual evaluation bypasses snapshot")
            for group in groups
        )
    else:
        bounds = direct_frame_range(action, object_slot, scene, frames)
        source_groups = groups if rate_ok and start_ok else {}
        _, fingerprints, projected, _ = keyed_group_decisions(
            target, pose, motion, curves, source_groups, rate, start, bounds,
        )
        if rate_ok and start_ok:
            entries = tuple(
                _group_entry(group, record, pose, curves, fingerprints, projected) for group, record in groups.items()
            )
        else:
            entries = tuple(
                GroupPlanEntry(group, "RESOLVE_CURVES", "Snapshot rate or start frame differs") for group in groups
            )
    metadata.float_tracks.extend(_planned_humanoid_tracks(pose, curves, groups, entries))
    return replace(
        inputs, has_source_snapshot=True, snapshot_valid=True, snapshot_rate_matches=rate_ok,
        snapshot_start_matches=start_ok, group_statuses=entries,
        removed_humanoid_mappings=tuple(removed_mappings(groups, calibration)),
    )


def _inspect_destination(action, slot, target, inputs, preserved, editable_activation_paths=()):
    source = get_source_path(action, slot)
    linked = source is not None and source.resolve() == target
    skipped = list(inputs.skipped_sections)
    for path, sections in lossy_sources(action):
        if path.resolve() == target:
            skipped.extend(sections)
    inputs = replace(inputs, overwriting_source=linked, skipped_sections=tuple(skipped))
    baseline = get_sync_stamp(action, slot) if linked else None
    max_bytes = configured_max_anim_bytes()
    if not target.exists():
        return replace(inputs, external_conflict=linked and baseline is not None)
    if not linked and inputs.integer_curve_downgrade:
        inputs = replace(inputs, unsupported_sections=(*inputs.unsupported_sections, "isIntCurve"))
    if linked:
        live = capture_sync_stamp(target, max_bytes=max_bytes)
        if live is None:
            return replace(inputs, external_conflict=True)
        changed = baseline is None or Path(baseline.source_path) != target or baseline.sha256 != live.sha256
        inputs = replace(inputs, external_conflict=changed)
    try:
        existing = parse_anim_file(target, max_bytes=max_bytes)
    except ValueError:
        # The conflict dialog still needs to review an externally replaced file.
        if inputs.external_conflict:
            return inputs
        raise
    protected = protected_components(
        existing, preserved_by=preserved, editable_activation_paths=editable_activation_paths
    )
    protected_names = set(protected)
    # Older hierarchy imports also recorded protected component names as skipped sections.
    return replace(
        inputs, protected_components=protected,
        skipped_sections=tuple(name for name in inputs.skipped_sections if name not in protected_names),
        unsupported_sections=(*inputs.unsupported_sections, *existing.overwrite_blockers),
    )


def _fcurve_size(curves):
    # A packed vector shares one YAML key across its synchronized axes.
    vectors = {}
    scalars = 0
    for (path, _), curve in curves.items():
        count = len(curve.keyframe_points) + len(curve.sampled_points)
        if path.endswith(("location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "scale")):
            vectors[path] = max(vectors.get(path, 0), count)
        else:
            scalars += count
    return 384 * sum(vectors.values()) + 224 * scalars


def _dense_size_warning(action, target, rig, slot, bindings, options, frames, scene, clip_type, *, mode):
    """Estimate one YAML key per sampled field and frame without building the sample grid."""
    if mode == "VISUAL" and frames is None:
        bounds = action_frame_range(action) if bindings else action_frame_range(action, object_slot=slot)
        frames = bounds or direct_frame_range(action, slot, scene)
    # Vector components share a single YAML row. Include tangents, weights and indentation.
    vectors = scalars = estimate = 0
    if options.include_extra_transforms or clip_type is ClipType.HUMANOID:
        for owner, binding in (bindings or {target: (action, slot)}).items():
            if isinstance(owner, bpy.types.Key):
                continue
            curves = slot_fcurves(*binding)
            if mode == "FCURVE":
                estimate += _fcurve_size(curves)
                continue
            channels = visual_channels(owner.animation_data, curves)
            fields = {
                path for path, _ in channels
                if path.endswith(("location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "scale"))
            }
            vectors += max(len(fields), 3 if any(not c.mute for c in owner.constraints) else 0)
        if mode == "VISUAL" and target.type == "ARMATURE":
            vectors += 3 * sum(any(not c.mute for c in bone.constraints) for bone in target.pose.bones)
    if clip_type is ClipType.HUMANOID:
        # Root translation/quaternion and up to three muscle axes per mapped bone.
        scalars = 7 + min(95, 3 * len(rig.bones))
    if options.include_blendshapes:
        active = options.include_live_shapekeys and is_active_action(target, action, slot)
        shape_keys = {mesh.data.shape_keys for mesh in rig.meshes.values()}
        for keys in shape_keys - {None}:
            binding = shape_key_binding(action, keys, is_active=active)
            curves = slot_fcurves(*binding)
            if mode == "FCURVE":
                estimate += _fcurve_size(curves)
            else:
                scalars += len(visual_channels(keys.animation_data if active else None, curves))
    if mode == "VISUAL":
        estimate = (frames[1] - frames[0] + 1) * (384 * vectors + 224 * scalars)
    limit = min(configured_max_anim_bytes(), DEFAULT_MAX_ANIM_BYTES)
    if estimate > limit:
        message = bpy.app.translations.pgettext_iface(
            "Dense animation may exceed {limit} MiB. Check Max .anim File Size (MiB) in Preferences.", CONTEXT,
        )
        return message.format(limit=limit // (1024 * 1024))
    return None


def _planned_shape_tracks(action, target, rig, slot, options, visual, bindings):
    if not options.include_blendshapes:
        return
    active = options.include_live_shapekeys and is_active_action(target, action, slot)
    original_paths = hierarchy_slot_paths(action, bindings) if bindings is not None else None
    represented = set()
    for mesh in sorted(rig.meshes.values(), key=lambda obj: obj.name):
        keys = mesh.data.shape_keys
        if keys is None or keys in represented:
            continue
        represented.add(keys)
        binding = shape_key_binding(action, keys, is_active=active)
        channels = slot_fcurves(*binding)
        if visual and options.include_live_shapekeys:
            channels = visual_channels(keys.animation_data, channels)
        sources = blendshape_paths(*binding)
        for block in keys.key_blocks:
            path = block.path_from_id("value")
            if (path, 0) in channels:
                unity_path = blendshape_export_path(
                    rig, mesh, sources.get(path), options.preserve_imported_paths, original_paths,
                )
                yield FloatTrack(unity_path, f"blendShape.{block.name}", 137)


def inspect_export_plan(
    action, target_obj, target_path: Path | None = None, *, options: ExportOptions | None = None, scene=None,
) -> ExportPlan:
    """Preview source decisions using only existing bindings and detached clip metadata."""
    scene = scene or bpy.context.scene
    options = options or ExportOptions()
    slot = resolve_export_slot(action, target_obj, scene=scene)
    clip_type = resolve_export_type(action, target_obj, slot, options)
    rig = inspect_anim_target(target_obj, scene=scene)
    rate = action_rate(action, None, slot=slot, scene=scene)
    validate_rate(rate)
    inputs = ExportPlanInputs(
        clip_type, skipped_sections=get_skipped_sections(action, slot),
        schema_newer=read_clip_metadata_schema_version(action, slot) > CLIP_METADATA_SCHEMA_VERSION,
        copied_or_renamed=is_copied_or_renamed_action(action, slot),
        extra_warnings=(
            "Bridged Unity Activation Tracks were omitted because 'Unity Activation Tracks' is disabled.",
        ) if has_recorded_activation_tracks(action, slot) and not options.include_activation_tracks else (),
    )
    frames = options.frame_range or resolve_export_frame_range(options.frame_range_mode, scene, lambda _: None)
    bindings = None
    metadata = AnimClipIR(action.name, clip_type, rate)
    if clip_type is ClipType.HUMANOID:
        channels = []
        inputs = _inspect_humanoid(action, target_obj, rig, slot, scene, options, inputs, rate, frames, channels, metadata)
    else:
        visual, bindings, channels = inspect_generic_channels(action, target_obj, rig, slot, options)
        inputs = replace(inputs, evaluation_mode="VISUAL" if visual else "FCURVE")
    context = ExportBuildContext()
    planned_fields = {}
    for path, bone_name, fields in channels:
        # Empty channels carry field identity through the same path remapping as real keys.
        components = {field: tuple([] for _ in range(4 if field == "rotation" else 3)) for field in fields}
        track = TransformTrack(path, **components)
        metadata.transform_tracks.append(track)
        planned_fields[path] = fields
        if bone_name:
            context.track_owners[id(track)] = bone_name
    metadata.float_tracks.extend(_planned_shape_tracks(
        action, target_obj, rig, slot, options, inputs.evaluation_mode == "VISUAL", bindings,
    ))
    if inputs.evaluation_mode in {"VISUAL", "FCURVE"}:
        warning = _dense_size_warning(
            action, target_obj, rig, slot, bindings, options, frames, scene, clip_type, mode=inputs.evaluation_mode,
        )
        if warning:
            inputs = replace(inputs, extra_warnings=(*inputs.extra_warnings, warning))
    if not inputs.snapshot_valid:
        status = inspect_source_fidelity(action, slot)
        inputs = replace(inputs, has_source_snapshot=status.state != "NONE", snapshot_valid=status.state == "ACTIVE")
    restore_clip_metadata(
        action, metadata, slot=slot, rig=rig, hierarchy_bindings=bindings, context=context,
        planned_fields=planned_fields,
        include_transforms=options.include_extra_transforms, include_blendshapes=options.include_blendshapes,
        include_ik_goals=options.include_ik_goals, preserve_imported_paths=options.preserve_imported_paths,
    )
    risks = find_blender_rename_risks(target_obj, rig, clip_object_paths(metadata), scene=scene)
    inputs = replace(inputs, extra_warnings=(*inputs.extra_warnings, *risks))
    activation, editable, blockers = export_activation_tracks(
        action, target_obj, rig, slot, rate=rate, frame_start=export_origin(action, 1.0, slot),
        include_activation_tracks=options.include_activation_tracks, scene=scene,
    )
    metadata.float_tracks.extend(activation)
    if metadata.opaque_sections and frames is None:
        # Planned channels carry identities but no keys. Account for edits that extend playback.
        key_slots = rig_key_action_slots(action, rig.meshes.values()) if options.include_blendshapes else set()
        bounds = action_frame_range(action, key_slots=key_slots) if bindings else action_frame_range(
            action, object_slot=slot, key_slots=key_slots,
        )
        if bounds:
            latest = (bounds[1] - export_origin(action, 1.0, slot)) / rate
            metadata.settings.stop_time = extended_stop_time(
                clip_metadata_record(action, slot), metadata.settings.stop_time, latest,
            )
    omitted = opaque_invariance_failures(action, slot, metadata, options, frames)
    if omitted:
        metadata.opaque_sections = None
        inputs = replace(inputs, opaque_omissions=omitted)
    context.bridged_activation_paths.update(editable)
    for blocker in blockers:
        context.add_blocker(blocker)
    unsafe = []
    if options.include_blendshapes and (message := shape_limitation(action, target_obj, scene, slot)):
        context.add_blocker(message)
    if metadata.bindings and len(verified_clip_bindings(metadata)) != len(metadata.bindings):
        context.add_blocker("m_ClipBindingConstant")
    if frames is not None:
        origin = export_origin(action, 1.0, slot)
        start, end = ((frame - origin) / rate for frame in frames)
        _, unsafe = preserve_passthrough(context.passthrough_sections, start, end, start if options.zero_origin else 0.0)
    inputs = replace(
        inputs, missing_hierarchy_paths=context.missing_hierarchy_paths,
        unsupported_sections=(*inputs.unsupported_sections, *metadata.unsupported_sections, *unsafe, *context.export_blockers),
        integer_curve_downgrade=integer_curve_downgrade(metadata, options.yaml_version),
    )
    if target_path is not None:
        # Hierarchy exports omit opaque component tracks. Armature exports restore them from metadata.
        if rig.objects:
            preserved = (
                replace(metadata, float_tracks=[
                    track for track in metadata.float_tracks
                    if not is_component_track(track) or (is_activation_float_track(track) and track.path in editable)
                ])
                if editable or metadata.opaque_sections else None
            )
        else:
            preserved = metadata
        inputs = _inspect_destination(
            action, slot, Path(target_path).resolve(), inputs, preserved, editable
        )
    return build_export_plan(
        inputs, opaque_warning_template=bpy.app.translations.pgettext_iface(OPAQUE_COPY_WARNING, CONTEXT),
    )
