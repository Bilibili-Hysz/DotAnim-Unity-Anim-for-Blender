# SPDX-License-Identifier: GPL-3.0-or-later
"""Bidirectional Legacy/Generic AnimationClip sync with Blender Actions."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import ExitStack
from dataclasses import replace
from math import floor, isfinite
from typing import TYPE_CHECKING

import bpy
from mathutils import Matrix

from ..core.bind_scale import BindCompensation
from ..core.ir import AnimClipIR, ClipType, FloatTrack, TransformTrack
from ..core.math_utils import IDENTITY_MAT4, Quat, Vec3, pose_basis_to_local_transform
from ..platform import edition_hooks
from ..platform.action_io import (
    action_has_multiple_layers,
    ensure_armature_pose,
    ensure_slot_channelbag,
    is_active_action,
    is_modifier_only,
    object_slot_for_export,
)
from ..platform.rig_inspector import (
    RigInfo, bone_export_path, inspect_anim_target, inspect_armature,
)
from .bind_scale_io import export_bind_compensation, read_rig_bind_compensation, resolve_bind_compensation
from .clip_metadata import (
    append_activation_tracks,
    BLENDSHAPE_TO_UNITY,
    export_origin,
    read_clip_sample_rate,
    restore_clip_metadata,
    store_clip_metadata,
    stored_sampled_rotations,
    validate_target,
)
from .activation_tracks import export_activation_tracks, import_activation_tracks
from .clip_switcher import import_action_bindings
from .curve_export import (
    ExportGrid,
    direct_frame_range,
    visual_grid,
    warn_fcurve,
)
from .curve_import import validate_import_timing
from .curve_infinity import CLAMPED, shared_curve_infinity
from .object_hierarchy import export_hierarchy_clip, hierarchy_export_channels, import_hierarchy_clip
from .options import ExportBuildContext
from .source_fidelity import sampled_rotation_digest
from .track_codec import (
    BONE_CHANNELS,
    ROTATION_CHANNELS,
    blendshape_paths,
    export_blendshapes,
    export_extra_transforms,
    export_object_transform,
    has_curve_modifiers,
    has_linear_transform,
    has_visual_animation,
    import_blendshapes,
    import_extra_transforms,
    object_rotation_channels,
    parent_rest,
    rotation_channel,
    shape_key_binding,
    shear_reporter,
)
from .visual_binding import (
    FCurves,
    active_driver_channels,
    slot_fcurves,
    visual_channels,
    visual_evaluation,
)
from .visual_math import (
    TRS_FIELDS,
    VisualTrack,
    VisualTransforms,
    encode_visual_bones,
    encode_visual_object,
    encode_visual_shapes,
    visual_trs,
)

if TYPE_CHECKING:
    from ..platform.action_io import ActionSlot


def _validate_settings(clip_type: ClipType, rate: float) -> None:
    if clip_type not in (ClipType.LEGACY, ClipType.GENERIC):
        raise ValueError("Only Legacy and Generic clips are supported")
    validate_rate(rate)


def validate_rate(rate: float) -> None:
    if not isfinite(rate) or rate <= 0:
        raise ValueError("The animation frame rate must be positive and finite")


def action_rate(
    action: bpy.types.Action,
    sample_rate: float | None,
    *,
    slot=None,
    scene: bpy.types.Scene | None = None,
) -> float:
    if sample_rate is not None:
        return sample_rate
    render = (scene or bpy.context.scene).render
    return read_clip_sample_rate(action, slot) or render.fps / render.fps_base


def import_generic_clip(
    clip: AnimClipIR,
    armature_obj: bpy.types.Object,
    *,
    fps: float | None = None,
    frame_start: float = 1.0,
    action_name: str | None = None,
    assign: bool = True,
    rotation_mode: str | None = "KEEP",
    dense_rate: float | None = None,
    exact_source: bool = True,
    linear_samples: bool = False,
    transaction: ExitStack | None = None,
    scene: bpy.types.Scene | None = None,
    include_activation_tracks: bool = False,
    unmatched_paths: set[str] | None = None,
) -> bpy.types.Action:
    """Import a Legacy or Generic clip as an Action with object and ShapeKey slots."""
    validate_target(armature_obj, clip.clip_type)
    rate = clip.sample_rate if fps is None else fps
    _validate_settings(clip.clip_type, rate)
    validate_import_timing(clip, rate, frame_start)
    # Keep import-specific projection losses local to the destination Action.
    clip = replace(clip)
    if armature_obj.type != "ARMATURE":
        return import_hierarchy_clip(
            clip, armature_obj, rate=rate, frame_start=frame_start, action_name=action_name, assign=assign,
            rotation_mode=rotation_mode, dense_rate=dense_rate, exact_source=exact_source,
            linear_samples=linear_samples, transaction=transaction, scene=scene,
            include_activation_tracks=include_activation_tracks,
            unmatched_paths=unmatched_paths,
        )
    ensure_armature_pose(armature_obj)
    rig = inspect_armature(armature_obj, scene=scene)
    with import_action_bindings(action_name or clip.name, armature_obj, transaction) as (
        action,
        bindings,
        rollback,
    ):
        slot, bag = ensure_slot_channelbag(action, "OBJECT", armature_obj.name)
        if assign:
            bindings[armature_obj] = slot
        consumed_floats: set[int] = set()
        unmatched_transforms: list[TransformTrack | FloatTrack] = []
        sampled_bones = {}
        bind_comp = read_rig_bind_compensation(armature_obj)
        import_extra_transforms(
            clip,
            armature_obj,
            rig,
            bag,
            rate,
            frame_start,
            import_root_object=True,
            assign=assign,
            rotation_mode=rotation_mode,
            dense_rate=dense_rate,
            exact_source=exact_source,
            linear_samples=linear_samples,
            consumed_floats=consumed_floats,
            unmatched_transforms=unmatched_transforms,
            action=action,
            slot=slot,
            sampled_bone_rotations=sampled_bones,
            bind_compensation=bind_comp,
        )
        import_blendshapes(
            clip,
            rig,
            action,
            rate,
            frame_start,
            bindings if assign else None,
            rollback,
            armature=armature_obj,
            scene=scene,
            outgoing_action=armature_obj.animation_data.action if armature_obj.animation_data else None,
            consumed_floats=consumed_floats,
            dense_rate=dense_rate,
        )
        import_activation_tracks(
            action, clip, armature_obj, rig, root_slot=slot, root_bag=bag, bindings=bindings,
            assign=assign, rate=rate, frame_start=frame_start, consumed_floats=consumed_floats,
            transaction=rollback, include_activation_tracks=include_activation_tracks, scene=scene,
        )
        sampled_rotations = {}
        if sampled_bones:
            curves = slot_fcurves(action, slot)
            for name, source in sampled_bones.items():
                digest = sampled_rotation_digest(
                    armature_obj, rig, name, curves, rate, frame_start, bind_rot_offset=bind_comp.rot_offsets.get(name),
                )
                sampled_rotations[digest] = source
        store_clip_metadata(
            action,
            clip,
            slot=slot,
            rate=rate,
            frame_start=frame_start,
            exclude_float_ids=consumed_floats,
            passthrough_transforms=unmatched_transforms,
            sampled_rotations=sampled_rotations,
        )
    return action


def use_visual_export(
    mode: str,
    armature: bpy.types.Object,
    rig: RigInfo,
    action: bpy.types.Action,
    *,
    relevant_bones: set[str] | None = None,
    include_blendshapes: bool = True,
    include_live_shapekeys: bool = True,
) -> bool:
    if mode not in {"AUTO", "FCURVE", "DEPSGRAPH"}:
        raise ValueError(f"Unknown export evaluation mode {mode!r}")
    if mode == "AUTO" and edition_hooks.active_combine_strips(armature, action):
        return True
    return mode == "DEPSGRAPH" or (
        mode == "AUTO"
        and has_visual_animation(
            armature,
            rig,
            action,
            relevant_bones=relevant_bones,
            include_blendshapes=include_blendshapes,
            include_live_shapekeys=include_live_shapekeys,
        )
    )


_ShapeSamples = dict[bpy.types.Object, dict[str, list[float]]]
_Bindings = dict[bpy.types.ID, tuple[bpy.types.Action | None, "ActionSlot | None"]]


def _visual_shape_bindings(
    action: bpy.types.Action,
    rig: RigInfo,
    include_shapes: bool,
    *,
    is_active: bool,
    include_live_shapekeys: bool,
) -> tuple[_Bindings, list[bpy.types.FCurve], _ShapeSamples, dict[bpy.types.Object, dict[str, str]]]:
    bindings: _Bindings = {}
    curves: list[bpy.types.FCurve] = []
    samples: _ShapeSamples = {}
    source_paths = {}
    for mesh in sorted(rig.meshes.values(), key=lambda obj: obj.name):
        keys = mesh.data.shape_keys
        if not keys or keys in bindings:
            continue
        binding = shape_key_binding(action, keys, is_active=is_active and include_live_shapekeys)
        bindings[keys] = binding if binding[1] is not None else (None, None)
        if not include_shapes:
            continue
        authored = slot_fcurves(*binding)
        curves.extend(authored.values())
        channels = active_driver_channels(keys.animation_data) if include_live_shapekeys else ()
        paths = {path for path, _ in channels}
        paths.update(curve.data_path for curve in authored.values() if has_curve_modifiers(curve))
        names = {block.name: [] for block in keys.key_blocks if block.path_from_id("value") in paths}
        if names:
            samples[mesh] = names
            source_paths[mesh] = blendshape_paths(*binding)
    return bindings, curves, samples, source_paths


_TRANSFORM_FIELD = {"location": "position", **dict.fromkeys(ROTATION_CHANNELS, "rotation"), "scale": "scale"}


def _transform_fields(
    owner: bpy.types.Object | bpy.types.PoseBone,
    paths: set[str],
    properties: Iterable[str],
) -> set[str]:
    return {_TRANSFORM_FIELD[prop.removeprefix("delta_")] for prop in properties if owner.path_from_id(prop) in paths}


def _constraint_fields(owner: bpy.types.Object | bpy.types.PoseBone) -> set[str]:
    fields = set()
    for constraint in owner.constraints:
        if constraint.mute or not constraint.is_valid or not constraint.influence:
            continue
        kind = constraint.type
        if kind in {"COPY_LOCATION", "LIMIT_LOCATION", "LIMIT_DISTANCE", "FLOOR", "CLAMP_TO"}:
            fields.add("position")
        elif kind in {"COPY_ROTATION", "LIMIT_ROTATION", "TRACK_TO", "DAMPED_TRACK", "LOCKED_TRACK"}:
            fields.add("rotation")
        elif kind in {"COPY_SCALE", "LIMIT_SCALE", "MAINTAIN_VOLUME"}:
            fields.add("scale")
        elif kind == "COPY_TRANSFORMS":
            fields.update(TRS_FIELDS)
        elif kind == "TRANSFORM":
            fields.add({"LOCATION": "position", "ROTATION": "rotation", "SCALE": "scale"}[constraint.map_to])
        # For solvers such as IK, detect the actual affected channels across the chain.
    return fields


def _visual_transforms(
    armature: bpy.types.Object,
    rig: RigInfo,
    curves: FCurves,
    *,
    include_transforms: bool,
    exclude: set[str],
    hybrid: bool,
    serial_helpers: dict[str, Vec3 | None],
    preserve_cycles: bool,
) -> VisualTransforms:
    def cycles(owner: bpy.types.Object | bpy.types.PoseBone, fields: set[str], properties: Iterable[str]):
        grouped: dict[str, list[bpy.types.FCurve]] = {}
        for prop in properties:
            field = _TRANSFORM_FIELD[prop]
            if field in fields:
                path = owner.path_from_id(prop)
                grouped.setdefault(field, []).extend(
                    curves[path, index] for index in range(BONE_CHANNELS[prop]) if (path, index) in curves
                )
        return {
            field: (infinity, tuple(group[0].range()))
            for field, group in grouped.items()
            if (infinity := shared_curve_infinity(group)) != CLAMPED
        }

    paths = {path for path, _ in visual_channels(armature.animation_data, curves)}
    keyed_paths = {path for path, _ in curves}
    bones = {}
    for bone in rig.bones.values():
        if not include_transforms or bone.name in exclude:
            continue
        pb = armature.pose.bones[bone.name]
        properties = ("location", rotation_channel(pb), "scale")
        if hybrid and not _transform_fields(pb, keyed_paths, properties):
            # A driven or constrained serial helper can also own non-axial motion.
            if bone.name not in serial_helpers or not (pb.constraints or _transform_fields(pb, paths, properties)):
                continue
        fields = _transform_fields(pb, paths, properties) | _constraint_fields(pb)
        rest = Matrix(pose_basis_to_local_transform(IDENTITY_MAT4, bone.rest_local, parent_rest(rig, bone)))
        cyclic = cycles(pb, fields, properties) if preserve_cycles else {}
        axis = serial_helpers.get(bone.name)
        if axis is not None:
            # Let VisualTrack open this channel only if swing survives the fold.
            fields.discard("rotation")
        bones[bone.name] = VisualTrack(visual_trs(rest, bone=True), {field: [] for field in fields}, cyclic, axis)
    base_properties = ("location", rotation_channel(armature), "scale")
    properties = ("location", "scale", "delta_location", "delta_scale", *object_rotation_channels(armature))
    fields = _transform_fields(armature, paths, properties) | _constraint_fields(armature)
    if fields and armature.parent and has_linear_transform(armature.matrix_parent_inverse):
        fields.update(TRS_FIELDS)
    cyclic = {}
    if include_transforms and preserve_cycles and not hybrid:
        if armature.parent is None:
            cyclic = cycles(armature, fields, base_properties)
        elif armature.parent_type == "OBJECT":
            cyclic = cycles(armature, fields & {"position"}, ("location",))
    return VisualTransforms(bones, VisualTrack(None, {field: [] for field in fields}, cyclic))


def _visual_object_curves(action: bpy.types.Action, armature: bpy.types.Object, slot: ActionSlot | None) -> FCurves:
    curves = slot_fcurves(action, slot)
    object_rotations = object_rotation_channels(armature)
    bone_rotations = {bone.path_from_id(rotation_channel(bone)) for bone in armature.pose.bones}
    return {
        (path, index): curve
        for (path, index), curve in curves.items()
        if not (path.removeprefix("delta_") in ROTATION_CHANNELS and path not in object_rotations)
        and not (
            path.startswith("pose.bones[")
            and path.rpartition(".")[2] in ROTATION_CHANNELS
            and path not in bone_rotations
        )
    }


def sample_visual_export(
    clip: AnimClipIR,
    action: bpy.types.Action,
    armature: bpy.types.Object,
    rig: RigInfo,
    include_armature_prefix: bool,
    include_transforms: bool,
    include_shapes: bool,
    *,
    track_owners: dict[int, str] | None = None,
    preserve_imported_paths: bool = True,
    bind_compensation: BindCompensation | None = None,
    bind_scales: dict[str, Vec3] | None = None,
    bind_rot_offsets: dict[str, Quat] | None = None,
    frame_start: float,
    fps: float,
    include_live_shapekeys: bool = True,
    exclude: set[str] | None = None,
    relevant_bones: set[str] | None = None,
    sample_human: Callable[[bpy.types.Object], None] | None = None,
    serial_helpers: dict[str, Vec3 | None] | None = None,
    set_human_reference: Callable[[bpy.types.Object], None] | None = None,
    warn: Callable[[str], None] | None = None,
    visual_frame_range: tuple[float, float] | None = None,
    scene: bpy.types.Scene | None = None,
) -> ExportGrid:
    """Sample all visual channels in a single traversal of the scene."""
    scene = scene or bpy.context.scene
    slot = object_slot_for_export(action, armature, meshes=rig.meshes.values())
    if bind_compensation is None:
        bind_compensation = resolve_bind_compensation(
            armature, bind_scales, bind_rot_offsets, action=action, slot=slot,
        ) if include_transforms else BindCompensation()
    strips = edition_hooks.active_combine_strips(armature, action)
    curves, strip_bounds = edition_hooks.visual_combine_curves(
        armature, action, slot, _visual_object_curves(action, armature, slot), strips,
        include_root=include_transforms and sample_human is None, fps=fps, scene=scene,
    )
    is_active = is_active_action(armature, action, slot)
    bindings, shape_curves, shape_samples, shape_paths = _visual_shape_bindings(
        action,
        rig,
        include_shapes,
        is_active=is_active,
        include_live_shapekeys=include_live_shapekeys,
    )
    bindings = {armature: (action, slot), **bindings}
    if slot is None or ((shape_curves or shape_samples) and not curves and sample_human is None):
        include_transforms = False
    transforms = _visual_transforms(
        armature,
        rig,
        curves,
        include_transforms=include_transforms,
        exclude=exclude or set(),
        hybrid=sample_human is not None,
        serial_helpers=serial_helpers or {},
        preserve_cycles=visual_frame_range is None
        and not strips
        and not action_has_multiple_layers(action)
        and not has_visual_animation(
            armature,
            rig,
            action,
            relevant_bones=relevant_bones,
            include_blendshapes=include_shapes,
            include_live_shapekeys=include_live_shapekeys,
        ),
    )
    cycle_bounds = set(strip_bounds)
    for track in (transforms.root, *transforms.bones.values()):
        for _, bounds in track.cycles.values():
            cycle_bounds.update(bounds)
    sampled_curves = [*curves.values(), *shape_curves]
    modifier_bounds = visual_frame_range
    if (
        modifier_bounds is None
        and any(is_modifier_only(curve) for curve in sampled_curves)
        and (
            action.use_frame_range or not any(curve.keyframe_points or curve.sampled_points for curve in sampled_curves)
        )
    ):
        modifier_bounds = direct_frame_range(action, slot, scene)
    grid = visual_grid(
        sampled_curves,
        scene,
        fps,
        clip.sample_rate,
        cycle_bounds=cycle_bounds,
        frame_range=modifier_bounds,
        start=frame_start,
    )
    on_shear = shear_reporter(clip, warn)
    with visual_evaluation(scene, armature, bindings) as depsgraph:
        if visual_frame_range and set_human_reference:
            reference = min(
                (curve.range()[0] for curve in (*curves.values(), *shape_curves)), default=scene.frame_start
            )
            scene.frame_set(floor(reference), subframe=reference - floor(reference))
            set_human_reference(armature.evaluated_get(depsgraph))
        for index, frame in enumerate(grid.probes):
            whole = floor(frame)
            scene.frame_set(whole, subframe=frame - whole)
            evaluated = armature.evaluated_get(depsgraph)
            if sample_human:
                sample_human(evaluated)
            transforms.append(
                evaluated, index, include_root=include_transforms and sample_human is None, on_shear=on_shear,
            )
            for mesh, names in shape_samples.items():
                blocks = mesh.evaluated_get(depsgraph).data.shape_keys.key_blocks
                for name, values in names.items():
                    values.append(BLENDSHAPE_TO_UNITY * blocks[name].value)

    root = encode_visual_object(transforms.root, grid, fps, frame_start)
    if root is not None:
        clip.transform_tracks.append(root)
    clip.transform_tracks.extend(
        encode_visual_bones(
            transforms.bones,
            bind_compensation,
            rig,
            include_armature_prefix,
            grid,
            fps,
            frame_start,
            track_owners,
        )
    )
    if include_shapes:
        clip.float_tracks.extend(
            export_blendshapes(
                rig,
                action,
                fps,
                frame_start,
                sampled_shapes=shape_samples,
                preserve_imported_paths=preserve_imported_paths,
                is_active=is_active,
                include_live_shapekeys=include_live_shapekeys,
                frame_range=visual_frame_range,
                sample_cycles=visual_frame_range is not None,
            )
        )
        clip.float_tracks.extend(
            encode_visual_shapes(
                rig,
                shape_samples,
                shape_paths,
                grid,
                fps,
                frame_start,
                preserve_imported_paths,
            )
        )
    return grid


def planned_bone_channels(target, rig, curves, options, *, visual, human_transforms=None):
    """Mirror extra-transform channel selection without evaluating the scene."""
    if not options.include_extra_transforms:
        return
    paths = {path for path, _ in curves}
    if visual and human_transforms is None:
        paths.update(path for path, _ in active_driver_channels(target.animation_data))
    for bone in rig.bones.values():
        if human_transforms is not None and bone.name in human_transforms:
            continue
        pose = target.pose.bones[bone.name]
        keyed = _transform_fields(pose, paths, ("location", rotation_channel(pose), "scale"))
        if visual and human_transforms is None:
            keyed.update(_constraint_fields(pose))
        if keyed:
            yield bone_export_path(rig, bone, options.include_armature_prefix), bone.name, keyed


def inspect_generic_channels(action, target, rig, slot, options):
    """Return visual mode and authored hierarchy paths for a metadata-only export."""
    if not rig.objects:
        visual = use_visual_export(
            options.evaluation_mode, target, rig, action, include_blendshapes=options.include_blendshapes,
            include_live_shapekeys=options.include_live_shapekeys,
        )
        object_slot = object_slot_for_export(action, target, meshes=rig.meshes.values())
        curves = slot_fcurves(action, object_slot)
        return visual, None, tuple(planned_bone_channels(target, rig, curves, options, visual=visual))
    _, bindings, curves, objects, shapes = hierarchy_export_channels(
        action, target, rig, slot, options.evaluation_mode, options.include_extra_transforms,
        options.include_blendshapes, options.include_live_shapekeys,
    )
    paths = []
    if options.include_extra_transforms:
        for path, obj in rig.objects.items():
            if obj in objects:
                fields = set(objects[obj][1])
            else:
                channels = ("location", rotation_channel(obj), "scale")
                fields = {_TRANSFORM_FIELD[name] for name, _ in curves.get(obj, ()) if name in channels}
            if fields:
                paths.append((path, None, fields))
    return bool(objects or shapes), bindings, paths


def export_generic_clip(
    action: bpy.types.Action,
    armature_obj: bpy.types.Object,
    *,
    clip_type: ClipType = ClipType.GENERIC,
    sample_rate: float | None = None,
    frame_start: float = 1.0,
    include_armature_prefix: bool = True,
    preserve_imported_paths: bool = False,
    include_extra_transforms: bool = True,
    include_blendshapes: bool = True,
    include_live_shapekeys: bool = True,
    evaluation_mode: str = "AUTO",
    visual_frame_range: tuple[float, float] | None = None,
    scene: bpy.types.Scene | None = None,
    warn: Callable[[str], None] | None = None,
    binding_slot: ActionSlot | None = None,
    context: ExportBuildContext | None = None,
    include_activation_tracks: bool = False,
) -> AnimClipIR:
    """Export a single Action's bone transforms and linked ShapeKeys to a Unity clip."""
    scene = scene or bpy.context.scene
    validate_target(armature_obj, clip_type)
    if armature_obj.type == "ARMATURE":
        ensure_armature_pose(armature_obj)
    rig = inspect_anim_target(armature_obj, scene=scene)
    slot = object_slot_for_export(action, armature_obj, meshes=rig.meshes.values())
    metadata_slot = slot if binding_slot is None else binding_slot
    source_fps = action_rate(action, None, slot=metadata_slot, scene=scene)
    validate_rate(source_fps)
    rate = action_rate(action, sample_rate, slot=metadata_slot, scene=scene)
    _validate_settings(clip_type, rate)
    frame_start = export_origin(action, frame_start, metadata_slot)
    if rig.objects:
        return export_hierarchy_clip(
            action, armature_obj, rig, metadata_slot, clip_type=clip_type, rate=rate,
            fps=source_fps, frame_start=frame_start,
            include_extra_transforms=include_extra_transforms, include_blendshapes=include_blendshapes,
            include_live_shapekeys=include_live_shapekeys, evaluation_mode=evaluation_mode,
            preserve_imported_paths=preserve_imported_paths,
            visual_frame_range=visual_frame_range, scene=scene,
            context=context, warn=warn,
            include_activation_tracks=include_activation_tracks,
        )
    clip = AnimClipIR(action.name, clip_type, rate)
    track_owners = context.track_owners if context is not None else {}
    bind_comp = export_bind_compensation(action, armature_obj, metadata_slot) if include_extra_transforms else BindCompensation()
    visual = use_visual_export(
        evaluation_mode,
        armature_obj,
        rig,
        action,
        include_blendshapes=include_blendshapes,
        include_live_shapekeys=include_live_shapekeys,
    )
    if visual:
        sample_visual_export(
            clip,
            action,
            armature_obj,
            rig,
            include_armature_prefix,
            include_extra_transforms,
            include_blendshapes,
            track_owners=track_owners,
            preserve_imported_paths=preserve_imported_paths,
            bind_compensation=bind_comp,
            frame_start=frame_start,
            fps=source_fps,
            warn=warn,
            include_live_shapekeys=include_live_shapekeys,
            visual_frame_range=visual_frame_range,
            scene=scene,
        )
    else:
        warn_fcurve(armature_obj, action, warn)
        bounds = direct_frame_range(action, slot, scene, visual_frame_range)
        sample_cycles = visual_frame_range is not None
        is_active = is_active_action(armature_obj, action, slot)
        if include_extra_transforms:
            fcurves = slot_fcurves(action, slot)
            root_track = export_object_transform(
                armature_obj, fcurves, source_fps, frame_start, is_active=is_active, frame_range=bounds,
                sample_cycles=sample_cycles, sample_rate=rate, on_shear=shear_reporter(clip, warn),
            )
            bone_tracks = export_extra_transforms(
                rig,
                armature_obj,
                fcurves,
                source_fps,
                frame_start,
                include_armature_prefix,
                track_owners=track_owners,
                bind_compensation=bind_comp,
                is_active=is_active,
                frame_range=bounds,
                sample_cycles=sample_cycles,
                sample_rate=rate,
            )
            if (
                rate == source_fps and not sample_cycles and not edition_hooks.rotation_processing_active()
                and (sources := stored_sampled_rotations(action, metadata_slot))
            ):
                by_path = {track.path: track for track in bone_tracks}
                for digest, source in sources.items():
                    bone = rig.bones.get(source.path)
                    if bone is None or not source.rotation:
                        continue
                    path = bone_export_path(rig, bone, include_armature_prefix)
                    track = by_path.get(path)
                    if track and track.rotation and digest == sampled_rotation_digest(
                        armature_obj, rig, bone.name, fcurves, source_fps, frame_start,
                        bind_rot_offset=bind_comp.rot_offsets.get(bone.name),
                    ):
                        track.rotation = source.rotation
                        track.section_meta["rotation"] = source.curve_meta("rotation")
            clip.transform_tracks = [root_track, *bone_tracks] if root_track is not None else bone_tracks
        if include_blendshapes:
            clip.float_tracks = export_blendshapes(
                rig,
                action,
                source_fps,
                frame_start,
                is_active=is_active,
                include_live_shapekeys=include_live_shapekeys,
                modifier_frame_range=bounds,
                sample_cycles=sample_cycles,
            )
    restore_clip_metadata(
        action,
        clip,
        slot=metadata_slot,
        context=context,
        track_owners=track_owners,
        rig=rig,
        preserve_imported_paths=preserve_imported_paths,
        include_transforms=include_extra_transforms,
        include_blendshapes=include_blendshapes,
    )
    activation, editable, blockers = export_activation_tracks(
        action, armature_obj, rig, metadata_slot, rate=source_fps, frame_start=frame_start,
        include_activation_tracks=include_activation_tracks, scene=scene,
    )
    append_activation_tracks(action, metadata_slot, clip, activation)
    if context is not None:
        context.bridged_activation_paths.update(editable)
        for blocker in blockers:
            context.add_blocker(blocker)
    if any(not track.path for track in clip.transform_tracks):
        clip.has_generic_root_transform = True
    return clip
