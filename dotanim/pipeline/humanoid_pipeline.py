# SPDX-License-Identifier: GPL-3.0-or-later
"""Export Humanoid and hybrid clips from Blender Actions."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Collection
from dataclasses import dataclass, field, replace
from functools import cache
from hashlib import sha256
from itertools import pairwise
from math import ceil, pi
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

from ..core.bind_scale import BindCompensation
from ..core.codec.yaml_bindings import is_humanoid_float_track
from ..core.evaluator import CYCLE_INFINITY, evaluate_curve_at_times
from ..core.humanoid import (
    BONE_MUSCLES,
    IK_GOALS,
    MUSCLE_BY_NAME,
    TDOF_BONES,
    TDOF_CHANNELS,
    HumanDescription,
    HumanoidCalibration,
)
from ..core.humanoid.calibration import rotate_vector
from ..core.humanoid.muscle_solver import (
    limb_chains, limb_requires_projection, muscle_fold_target,
    twist_links,
)
from ..core.humanoid.parallel_twist import resolve_effective_limb_rotations
from ..core.humanoid.visual_pose import visual_rotation_quat
from ..core.ir import AnimClipIR, ClipType, FloatTrack
from ..core.math_utils import (
    Mat4,
    Quat,
    Vec3,
    blender_bone_pos_to_unity,
    blender_pos_to_unity,
    blender_quat_to_unity,
    compose_trs,
    quat_conjugate,
    quat_dot,
    quat_mul,
    quat_normalize,
    unity_pos_to_blender,
)
from ..platform import blend_schema as schema
from ..platform.action_io import (
    POSE_CHANNEL_DEFAULTS,
    action_has_multiple_layers,
    ensure_armature_pose,
    is_active_action,
    keyframe_samples,
    object_slot_for_export,
    pose_bone_from_path,
    slot_binding_key,
)
from ..platform.clip_properties import (
    BINDING_METADATA,
    CLIP_TYPE_KEY,
    CONFLICTING_BONE_PATHS,
    IMPORTED_TRANSFORM_BONES,
    NATIVE_ORIGIN,
    EXTRA_MAPPED,
    SETTINGS,
    TRANSLATED_BONES,
    as_mapping,
    clip_metadata_record,
    get_clip_property,
    set_clip_property,
)
from ..platform.rig_inspector import RigInfo, inspect_armature, resolve_bone_name
from ..state import rig_profile
from .bind_scale_io import export_bind_compensation
from .clip_metadata import (
    append_activation_tracks,
    IK_GOAL_ATTRS,
    MOTION_CHANNELS,
    export_origin,
    get_source_path,
    read_clip_sample_rate,
    read_decoded_root_level,
    restore_clip_metadata,
    validate_target,
)
from .options import ExportBuildContext
from .curve_export import (
    ExportGrid,
    check_sample_count,
    curve_frames,
    cycle_boundaries,
    direct_frame_range,
    encode_scalar,
    encode_scalar_fcurve,
    humanoid_sample_frames,
    projected_jumps,
    sample_frames,
    warn_fcurve,
)
from .curve_infinity import CLAMPED, curve_infinity, shared_curve_infinity
from .activation_tracks import export_activation_tracks
from .generic_pipeline import (
    action_rate,
    sample_visual_export,
    use_visual_export,
    validate_rate,
)
from .humanoid_calibration import calibrate_rig
from .humanoid_import import (
    align_humanoid_rotations,
    humanoid_dense_rates,
    import_root_level,
    top_hips_parent,
)
from .humanoid_import import import_humanoid_clip  # noqa: F401 - public import entry point
from .humanoid_samples import (
    ROOT_Q,
    ROOT_T,
    HumanoidSamples,
    LocalPose,
    encode_humanoid_curves,
    human_motion,
    prepare_local_pose_sampler,
)
from .source_fidelity import (
    SOURCE_FIDELITY_KEY,
    calibration_group_digest,
    group_fingerprints,
    humanoid_dependencies,
    humanoid_snapshot_metadata,
    inspect_source_fidelity,
    load_humanoid_source_fidelity,
    location_digest,
    motion_curve_digest,
    root_t_dependency_bones,
)
from .track_codec import (
    BONE_CHANNELS,
    OBJECT_DELTA_CHANNELS,
    bone_channels,
    export_blendshapes,
    export_extra_transforms,
    mat4_from_bpy,
    rotation_channel,
)
from .visual_binding import FCurves, active_driver_channels, slot_fcurves
from .visual_math import orthogonal_quaternion, uniform_rotation
_IDENTITY = (1.0, 0.0, 0.0, 0.0)
_UNBOUND_HIPS_PARENT = schema.UNBOUND_HIPS_PARENT
_TRAVEL_BLOCKER = "Cannot verify connected Hips travel against the imported curves"
_align_humanoid_rotations = align_humanoid_rotations
_humanoid_dense_rates = humanoid_dense_rates
_import_root_level = import_root_level


def _has_armature_object_motion(arm: bpy.types.Object, curves: Collection[tuple[str, int]]) -> bool:
    paths = BONE_CHANNELS.keys() | OBJECT_DELTA_CHANNELS
    return any(not c.mute and c.is_valid for c in arm.constraints) or any(path in paths for path, _ in curves)


def _export_bones(armature: bpy.types.Object, calibration: HumanoidCalibration, curves: FCurves) -> set[str]:
    """Collect the mapped and authored bones and their complete pose ancestry."""
    targets = set(calibration.rig_to_human)
    targets.update(name for path, _ in curves if (name := pose_bone_from_path(path)) is not None)
    relevant = set()
    for name in targets:
        bone = armature.pose.bones.get(name)
        while bone is not None and bone.name not in relevant:
            relevant.add(bone.name)
            bone = bone.parent
    return relevant


def _visual_world_pose(
    arm: bpy.types.Object,
    object_delta: Matrix | None,
    calibration: HumanoidCalibration,
    helpers: dict[str, tuple[str, str]],
    fold_limb_twist: bool,
) -> tuple[dict[str, tuple[Vec3, Quat]], dict[str, Quat], Callable[[str], Quat]]:
    world: dict[str, tuple[Vec3, Quat]] = {}

    def world_pose(pb: bpy.types.PoseBone) -> tuple[Vec3, Quat]:
        if pb.name not in world:
            matrix = object_delta @ pb.matrix if object_delta is not None else pb.matrix
            uniform = uniform_rotation(matrix)
            q = orthogonal_quaternion(*uniform) if uniform is not None else visual_rotation_quat(matrix)
            world[pb.name] = blender_pos_to_unity(tuple(matrix.translation)), blender_quat_to_unity(q)
        return world[pb.name]

    bones = arm.pose.bones
    mapped = {human: world_pose(bones[bone.rig_bone]) for human, bone in calibration.bones.items()}

    def non_mapped_parent(human: str) -> Quat:
        parent = bones[calibration.bone_map[human]].parent
        return world_pose(parent)[1] if parent else _IDENTITY

    serial = {}
    if fold_limb_twist:
        serial = {parent: world_pose(bones[helper])[1] for parent, helper in helpers.values()}
    return mapped, serial, non_mapped_parent


def _visual_local_pose(
    arm: bpy.types.Object,
    object_delta: Matrix | None,
    calibration: HumanoidCalibration,
    translated: set[str],
    extra: set[str],
    fold_limb_twist: bool,
    helpers: dict[str, tuple[str, str]],
    *,
    include_ik_goals: bool = True,
    rebalance_parallel_twist: bool = True,
    scaled_pose: bool = False,
    unit_scale: float = 1.0,
) -> tuple[LocalPose, dict[str, tuple[Vec3, Quat]] | None]:
    mapped, serial, parent_rotation = _visual_world_pose(arm, object_delta, calibration, helpers, fold_limb_twist)
    rotations = {human: q for human, (_, q) in mapped.items()}
    effective = resolve_effective_limb_rotations(
        calibration,
        rotations,
        serial_helpers_unity=serial,
        non_mapped_parent_unity=parent_rotation,
        fold_limb_twist=fold_limb_twist,
        rebalance_parallel_twist=rebalance_parallel_twist,
    )
    return _visual_pose_to_local(
        arm,
        calibration,
        translated,
        extra,
        fold_limb_twist,
        helpers,
        mapped,
        effective,
        parent_rotation,
        include_ik_goals,
        scaled_pose,
        unit_scale,
    )


def _visual_twist_helpers(calibration: HumanoidCalibration, armature: bpy.types.Object) -> dict[str, tuple[str, str]]:
    return {
        child: (parent, helper.name)
        for parent, (child, _) in twist_links(calibration).items()
        if (helper := armature.pose.bones[calibration.bone_map[child]].parent) is not None
        and helper.name != calibration.bone_map[parent]
    }


def _serial_twist_bones(armature, calibration, helpers):
    # The distal helper's world rotation includes every intermediate bone.
    for parent, last in helpers.values():
        helper = armature.pose.bones[last]
        while helper is not None and helper.name != calibration.bone_map[parent]:
            yield parent, helper
            helper = helper.parent


def _serial_helper_axes(armature, calibration, helpers, mapped, fold_limb_twist) -> dict[str, Vec3 | None]:
    axes = {}
    for parent, helper in _serial_twist_bones(armature, calibration, helpers):
        limb = calibration.bones[parent]
        if not fold_limb_twist or limb.rig_bone not in mapped:
            axes[helper.name] = None
            continue
        # Muscle axes use Unity armature coordinates. Extra tracks use the FBX bone basis.
        axis = rotate_vector(limb.post_q, (1.0, 0.0, 0.0))
        rest = armature.data.bones[limb.rig_bone].matrix_local.to_3x3()
        world = rest @ Vector(unity_pos_to_blender(axis))
        local = helper.bone.matrix_local.to_3x3().transposed() @ world
        axes[helper.name] = blender_bone_pos_to_unity(tuple(local.normalized()))
    return axes


def _visual_pose_to_local(
    arm: bpy.types.Object,
    calibration: HumanoidCalibration,
    translated: set[str],
    extra: set[str],
    fold_limb_twist: bool,
    helpers: dict[str, tuple[str, str]],
    mapped: dict[str, tuple[Vec3, Quat]],
    effective: dict[str, Quat],
    parent_rotation: Callable[[str], Quat],
    include_ik_goals: bool,
    scaled_pose: bool,
    unit_scale: float,
) -> tuple[LocalPose, dict[str, tuple[Vec3, Quat]] | None]:
    local = {}
    for human, bone in calibration.bones.items():
        if bone.rig_bone in extra:
            continue
        position = None
        pb = arm.pose.bones[bone.rig_bone]
        if human == "Hips":
            parent_q = calibration.hips_parent_q
            offset = tuple(v - o for v, o in zip(mapped[human][0], calibration.hips_parent_pos, strict=True))
            position = rotate_vector(quat_conjugate(parent_q), offset)
        elif bone.parent_human_bone is not None:
            parent_q = quat_mul(effective[bone.parent_human_bone], bone.parent_rest_offset_q)
            if human in helpers and not fold_limb_twist:
                parent_q = parent_rotation(human)
            if scaled_pose:
                # Recover translation in the inverse solver's unscaled parent frame.
                # Inverting the scaled Blender matrix would remove the inherited stretch.
                parent_pos = mapped[bone.parent_human_bone][0]
                rest_offset = rotate_vector(effective[bone.parent_human_bone], bone.ancestor_offset)
                shift = tuple(v - p - r for v, p, r in zip(mapped[human][0], parent_pos, rest_offset, strict=True))
                local_shift = rotate_vector(quat_conjugate(parent_q), shift)
                position = tuple(r + d for r, d in zip(bone.rest_local_pos, local_shift, strict=True))
            elif human in translated:
                relative = pb.parent.matrix.inverted_safe() @ pb.matrix.translation
                position = blender_pos_to_unity(tuple(relative * unit_scale))
        else:
            parent_q = parent_rotation(human)
        local[bone.rig_bone] = (
            position,
            quat_normalize(quat_mul(quat_conjugate(parent_q), effective[human])),
        )
    return local, {goal: mapped[goal] for goal in IK_GOALS if goal in mapped} if include_ik_goals else None


_VisualMotion = dict[tuple[str, int], list[float]]


def can_reuse_motion(group, record, fcurves):
    return record is not None and record["fc_digest"] == motion_curve_digest(group, fcurves)


def _encode_motion_tracks(
    visual_motion: _VisualMotion,
    fcurves: FCurves,
    grid: ExportGrid | None,
    rate: float,
    start: float,
    frame_range: tuple[float, float] | None = None,
    *,
    modifier_frame_range: tuple[float, float],
    source_groups: dict,
    sample_cycles: bool = False,
) -> tuple[list[FloatTrack], set[str]]:
    tracks = []
    encoded = set()
    for prefix, axes in MOTION_CHANNELS.items():
        if prefix == "MotionQ":
            # The importer aligns quaternion signs across all four curves.
            record = source_groups.get("motion_q")
            if can_reuse_motion("motion_q", record, fcurves):
                tracks.extend(record["tracks"])
                continue
        for index, axis in enumerate(axes):
            attribute = f"{prefix}.{axis}"
            record = source_groups.get(attribute) if prefix == "MotionT" else None
            if can_reuse_motion(attribute, record, fcurves):
                tracks.extend(record["tracks"])
                continue
            infinity = CLAMPED
            if (prefix, index) in visual_motion:
                keys = encode_scalar(grid, visual_motion[prefix, index], rate, start)
            elif curve := fcurves.get((f'["{schema.MOTION_PROPERTIES[prefix]}"]', index)):
                keys = encode_scalar_fcurve(
                    curve,
                    rate,
                    start,
                    frame_range=frame_range,
                    bake_modifiers=True,
                    humanoid_motion=True,
                    modifier_frame_range=modifier_frame_range,
                )
                infinity = curve_infinity(curve, for_sampling=sample_cycles) or CLAMPED
            else:
                continue
            encoded.add(attribute)
            tracks.append(FloatTrack("", attribute, 95, keys, *infinity))
    return tracks, encoded


def _humanoid_export_translations(action, slot, calibration, has_translation_dof, translation_dof_override, warn):
    translated = set(as_mapping(get_clip_property(action, slot, TRANSLATED_BONES)))
    calibration.has_translation_dof |= has_translation_dof
    if translation_dof_override is not None:
        calibration.has_translation_dof = translation_dof_override
    use_tdof = calibration.has_translation_dof or (translation_dof_override is None and bool(translated))
    if calibration.has_translation_dof:
        translated.update(TDOF_BONES)
    if "UpperChest" in translated and "UpperChest" not in calibration.bones:
        translated.discard("UpperChest")
        (warn or logging.getLogger(__name__).warning)(
            f"{action.name}: UpperChest is unmapped; omitting UpperChestTDOF channels"
        )
    return translated, use_tdof


def _scaled_humanoid_bones(armature_obj, calibration, fcurves, *, is_active):
    animated_paths = {path for path, _ in fcurves.keys() | active_driver_channels(armature_obj.animation_data)}
    return {
        bone.name
        for bone in armature_obj.pose.bones
        if bone.name in calibration.rig_to_human
        and (
            bone.path_from_id("scale") in animated_paths or (is_active and any(abs(s - 1.0) > 1e-5 for s in bone.scale))
        )
    }


def _export_keyed_extras(
    clip,
    action,
    armature_obj,
    rig,
    pose,
    fcurves,
    rate,
    frame_start,
    bounds,
    *,
    sample_cycles,
    track_owners,
    bind_compensation: BindCompensation,
    include_extra_transforms,
    include_armature_prefix,
    include_blendshapes,
    include_live_shapekeys,
):
    if include_extra_transforms:
        clip.transform_tracks = export_extra_transforms(
            rig,
            armature_obj,
            fcurves,
            rate,
            frame_start,
            include_armature_prefix,
            track_owners=track_owners,
            bind_compensation=bind_compensation,
            exclude=pose.human_transforms,
            sample_rate=clip.sample_rate,
            is_active=pose.is_active,
            frame_range=bounds,
            sample_cycles=sample_cycles,
        )
    if include_blendshapes:
        clip.float_tracks.extend(
            export_blendshapes(
                rig,
                action,
                rate,
                frame_start,
                is_active=pose.is_active,
                include_live_shapekeys=include_live_shapekeys,
                modifier_frame_range=bounds,
                sample_cycles=sample_cycles,
            )
        )


def _upright_travel_frame(armature, rig):
    if rig.humanoid_basis is None:
        return armature.matrix_world.to_3x3().is_identity
    axes = rig.humanoid_basis.to_3x3().normalized()
    return any(
        all((axis - target).length <= 1e-5 for axis, target in zip(axes.col, frame.col, strict=True))
        for frame in (Matrix.Identity(3), Matrix.Rotation(pi / 2, 3, "X"))
    )


def _translation_only_basis(basis):
    return all(
        abs(basis[row][column] - (1.0 if row == column else 0.0)) <= 1e-7
        for row in range(3) for column in range(3)
    )


def _source_bones(rig, action, slot, imported) -> set[str] | None:
    """Validate published paths, using them for ownership only on legacy imports."""
    bindings = get_clip_property(action, slot, CONFLICTING_BONE_PATHS)
    owners = set()
    if bindings is not None:
        try:
            paths = json.loads(bindings, object_pairs_hook=tuple)
        except (ValueError, TypeError, RecursionError):
            return None
        if not isinstance(paths, tuple) or len(dict(paths)) != len(paths):
            return None
        for key, path in paths:
            target = key if key in rig.bones else resolve_bone_name(rig, key)
            if not target or not isinstance(path, str) or resolve_bone_name(rig, path) != target:
                return None
            owners.add(target)
    if imported is None:
        return owners
    try:
        names = json.loads(imported)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(names, list) or not all(isinstance(name, str) and name in rig.bones for name in names):
        return None
    return set(names)


def _has_non_path_import_evidence(action, slot):
    return (
        get_clip_property(action, slot, CLIP_TYPE_KEY) is not None
        or get_clip_property(action, slot, BINDING_METADATA) is not None
        or get_clip_property(action, slot, IMPORTED_TRANSFORM_BONES) is not None
        or get_clip_property(action, slot, _UNBOUND_HIPS_PARENT) is not None
        or (SOURCE_FIDELITY_KEY in action and inspect_source_fidelity(action, slot).state != "NONE")
    )


def _native_origin_digest(path: Path) -> str:
    return sha256(os.path.normcase(str(path.resolve())).encode("utf-8", errors="surrogatepass")).hexdigest()


def _is_native_origin(action, slot):
    if _has_non_path_import_evidence(action, slot):
        return False
    source = get_source_path(action, slot)
    if source is None:
        return False
    raw = get_clip_property(action, slot, NATIVE_ORIGIN)
    if not isinstance(raw, str):
        return False
    try:
        record = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        return False
    return (
        isinstance(record, dict)
        and record.get("origin") == "native"
        and record.get("path_sha256") == _native_origin_digest(source)
    )


def _has_import_evidence(action, slot):
    if _is_native_origin(action, slot):
        return False
    return _has_non_path_import_evidence(action, slot) or get_source_path(action, slot) is not None


def mark_native_export_origin(action, slot, target: Path):
    """Bind native authoring to the linked export target before updating the source path."""
    if _has_non_path_import_evidence(action, slot) or (
        get_source_path(action, slot) is not None and not _is_native_origin(action, slot)
    ):
        if get_clip_property(action, slot, NATIVE_ORIGIN) is not None:
            set_clip_property(action, slot, NATIVE_ORIGIN, None)
        return
    payload = json.dumps(
        {"origin": "native", "path_sha256": _native_origin_digest(target)},
        separators=(",", ":"),
    )
    set_clip_property(action, slot, NATIVE_ORIGIN, payload)


def _connected_parents(hips, calibration, rig, action, slot, visual):
    """Split the full Hips ancestry at its highest imported Transform."""
    chain = hips.parent_recursive
    parent = top_hips_parent(hips, calibration)
    if _is_native_origin(action, slot):
        return (chain if visual else ((parent,) if parent else ())), None, ()
    imported = get_clip_property(action, slot, IMPORTED_TRANSFORM_BONES)
    owners = _source_bones(rig, action, slot, imported)
    if owners is None:
        return None
    if imported is None:
        # Older imports can omit nonconflicting paths. The unbound marker proves
        # ownership for a direct top parent only, never for a longer chain.
        unbound = get_clip_property(action, slot, _UNBOUND_HIPS_PARENT)
        if unbound is not None or _has_import_evidence(action, slot):
            if parent and parent.name != unbound:
                owners.add(parent.name)
            elif len(chain) > 1:
                # Omitted ancestors must be stationary, even above a known source.
                unknown = tuple(b.name for b in chain if b.name not in owners)
                source = next((b.name for b in reversed(chain) if b.name in owners), None)
                return (), source, unknown
    for index in reversed(range(len(chain))):
        if chain[index].name in owners:
            below = tuple(b.name for b in chain[:index] if b.name not in owners)
            above = chain[index + 1:] if visual else ()
            return above, chain[index].name, below
    # Keyed export can only substitute a direct top bone for connected Hips.
    if not visual:
        chain = (parent,) if parent else ()
    return chain, None, ()


def _curve_may_vary(curve):
    if any(m.is_valid and not m.mute for m in curve.modifiers) or _translation_changes((curve,), None):
        return True
    # Equal keys can still have an excursion between Bezier handles.
    return any(
        left.interpolation == "BEZIER" and (
            abs(left.handle_right.y - left.co.y) > 1e-6 or abs(right.handle_left.y - right.co.y) > 1e-6
        )
        for left, right in pairwise(curve.keyframe_points)
    )


def _matrix_differs(matrix, rest):
    return any(abs(value) > 1e-6 for row in matrix - rest for value in row)


def _spacers_may_move(armature, names, curves, is_active):
    """Reject unprovable intermediate motion even if sampling misses it."""
    for name in names:
        bone = armature.pose.bones[name]
        if bone.is_in_ik_chain or any(c.is_valid and not c.mute and c.influence for c in bone.constraints):
            return True
        if is_active and _matrix_differs(bone.matrix_basis, Matrix.Identity(4)):
            return True
    if any(pose_bone_from_path(path) in names for path, _ in active_driver_channels(armature.animation_data)):
        return True
    for (path, index), curve in curves.items():
        if pose_bone_from_path(path) not in names:
            continue
        if _curve_may_vary(curve):
            return True
        # An inactive Action will be bound with neutral pose defaults.
        defaults = POSE_CHANNEL_DEFAULTS.get(path.rsplit(".", 1)[-1])
        if defaults and 0 <= index < len(defaults) and abs(curve.evaluate(curve.range()[0]) - defaults[index]) > 1e-6:
            return True
    return False


def _spacer_moved(bone, rest_relative):
    relative = bone.parent.matrix.inverted_safe() @ bone.matrix if bone.parent else bone.matrix
    return _matrix_differs(relative, rest_relative)


def _travel_root(root, rig, fcurves, is_active):
    """Only consume an unbound, translation-only ancestor dedicated to the Hips."""
    armature = root.id_data
    drivers = active_driver_channels(armature.animation_data)
    if (
        not root.bone.use_local_location
        or root.constraints
        or root.is_in_ik_chain
        or len(root.children) != 1
        or any(child.parent_type == "BONE" and child.parent_bone == root.name for child in armature.children)
        or (is_active and not _translation_only_basis(root.matrix_basis))
        or armature.parent
        or not _upright_travel_frame(armature, rig)
        or _has_armature_object_motion(armature, fcurves.keys() | drivers)
        or any(pose_bone_from_path(path) == root.name for path, _ in drivers)
    ):
        return None
    location = root.path_from_id("location")
    if any(path != location and pose_bone_from_path(path) == root.name for path, _ in fcurves):
        return None
    return root


def _translation_changes(curves, frames):
    for curve in curves:
        if curve is None:
            continue
        first, last = frames or curve.range()
        initial = curve.evaluate(first)
        if abs(curve.evaluate(last) - initial) > 1e-6:
            return True
        if any(first < t < last and abs(curve.evaluate(t) - initial) > 1e-6 for t in curve_frames(curve)):
            return True
    return False


def _has_direct_travel_carrier(armature, hips, curves, frames, source_parent) -> bool | None:
    """Return None when only evaluated motion can establish travel ownership."""
    if armature.parent or armature.constraints or hips.constraints:
        return None
    anchor = armature.pose.bones[source_parent] if source_parent else hips
    parents = anchor.parent_recursive
    if any(parent.constraints or parent.is_in_ik_chain for parent in parents):
        return None
    parent_names = {parent.name for parent in parents}

    def carrier_path(path):
        return path in BONE_CHANNELS or path in OBJECT_DELTA_CHANNELS or pose_bone_from_path(path) in parent_names

    if any(carrier_path(path) for path, _ in active_driver_channels(armature.animation_data)):
        return None
    paths = {path for (path, _), curve in curves.items() if carrier_path(path) and _curve_may_vary(curve)}
    if not paths:
        return False
    translations = {parent.path_from_id("location") for parent in parents} | {"location", "delta_location"}
    if len(paths) != 1 or not paths <= translations:
        return None
    if _translation_changes((curve for (path, _), curve in curves.items() if path in paths), frames):
        return True
    return None


def prepare_humanoid_export_pose(
    action,
    slot,
    armature_obj,
    rig,
    calibration,
    local_rest,
    fcurves,
    *,
    has_translation_dof,
    translation_dof_override,
    evaluation_mode,
    is_active,
    include_blendshapes,
    include_live_shapekeys,
    include_ik_goals,
    warn,
    fold_limb_twist=True,
):
    extra = set(as_mapping(get_clip_property(action, slot, EXTRA_MAPPED)))
    translated, use_tdof = _humanoid_export_translations(
        action, slot, calibration, has_translation_dof, translation_dof_override, warn,
    )
    scaled = _scaled_humanoid_bones(armature_obj, calibration, fcurves, is_active=is_active)
    relevant_bones = _export_bones(armature_obj, calibration, fcurves)
    visual = use_visual_export(
        evaluation_mode,
        armature_obj,
        rig,
        action,
        relevant_bones=relevant_bones,
        include_blendshapes=include_blendshapes,
        include_live_shapekeys=include_live_shapekeys,
    ) or (evaluation_mode == "AUTO" and (bool(scaled) or _has_armature_object_motion(armature_obj, fcurves)))
    if evaluation_mode == "AUTO" and fold_limb_twist and not visual:
        helpers = _visual_twist_helpers(calibration, armature_obj)
        keyed_paths = {path for path, _ in fcurves}
        visual = any(
            helper.path_from_id(prop) in keyed_paths
            for parent, helper in _serial_twist_bones(armature_obj, calibration, helpers)
            if calibration.bone_map[parent] not in extra
            for prop in ("location", rotation_channel(helper), "scale")
        )
    motion = human_motion(armature_obj, calibration, fcurves, extra, translated, keyed_export=not visual)
    hips = armature_obj.pose.bones[calibration.bone_map["Hips"]]
    root = None
    source_parent = None
    unbound_below_source = ()
    connected = hips.bone.use_connect and hips.name not in extra
    parents = _connected_parents(hips, calibration, rig, action, slot, visual) if connected else None
    if parents is not None:
        ancestors, source_parent, unbound_below_source = parents
    if parents is not None and evaluation_mode != "FCURVE":
        unbound = get_clip_property(action, slot, _UNBOUND_HIPS_PARENT)
        for parent in ancestors:
            if parent.name in calibration.rig_to_human:
                continue
            if evaluation_mode != "AUTO" and unbound != parent.name and not source_parent:
                continue
            channels = bone_channels(parent, "location", 3, fcurves)
            if len(ancestors) > 1 and not any(_curve_may_vary(curve) for curve in channels if curve):
                continue
            if any(channels) and (visual or not unbound or _translation_changes(channels, None)):
                root = _travel_root(parent, rig, fcurves, is_active)
                if root:
                    break
        if root and not visual:
            motion[hips.name].location = channels
            motion[hips.name].location_default = tuple(root.location)
            local_rest[hips.name] = compose_trs(
                calibration.bones["Hips"].rest_local_pos, _IDENTITY, (rig.humanoid_unit_scale,) * 3
            )
        elif evaluation_mode == "AUTO" and not source_parent and hips.name in motion:
            motion[hips.name].location = (None,) * 3
            motion[hips.name].location_default = (0.0, 0.0, 0.0)
    locations = {name for name, moved in motion.items() if any(moved.location)}
    if visual and root:
        locations.add(hips.name)
    names = {name for name, moved in motion.items() if any(moved.rotation)} | locations
    if visual:
        names.update(scaled)
    elif scaled:
        (warn or logging.getLogger(__name__).warning)("Mapped bone scale requires visual Humanoid evaluation.")
    pose = _HumanoidExportPose(
        calibration, extra, translated, names, locations, include_ik_goals, use_tdof, bool(scaled), is_active,
        travel_root=root.name if root else None,
        source_parent=source_parent,
        unbound_below_source=unbound_below_source,
        inseparable_travel=connected and parents is None,
    )
    return pose, motion, visual, relevant_bones


def _restore_solved_root_level(tracks: list[FloatTrack], level: float) -> None:
    """Translate fresh inverse results before merging exact source or passthrough curves."""
    if level:
        for track in tracks:
            if track.attribute == "RootT.y" and is_humanoid_float_track(track):
                for key in track.keyframes:
                    key.value += level


def snapshot_timing_matches(snapshot, rate, start):
    return abs(snapshot["rate"] - rate) <= 1e-9, abs(snapshot["frame_start"] - start) <= 1e-9


def _replace_visual_travel(tracks, travel, grid, fps, start, *, sample):
    """Replace the stationary visual solve with verified, detached RootT tracks."""
    if sample:
        times = [(frame - start) / fps for frame in grid.probes]
        for track in travel:
            values = evaluate_curve_at_times(
                track.keyframes, times, pre_infinity=track.pre_infinity, post_infinity=track.post_infinity,
            )
            track.keyframes = encode_scalar(grid, values, fps, start)
            track.pre_infinity, track.post_infinity = CLAMPED
    tracks[:] = [track for track in tracks if track.attribute not in ROOT_T]
    tracks.extend(travel)


def export_humanoid_clip(
    action: bpy.types.Action,
    armature_obj: bpy.types.Object,
    *,
    bone_map: dict[str, str] | None = None,
    human_description: HumanDescription | None = None,
    auto_tpose: bool | None = True,
    sample_rate: float | None = None,
    frame_start: float = 1.0,
    include_extra_transforms: bool = True,
    include_blendshapes: bool = True,
    include_live_shapekeys: bool = True,
    include_armature_prefix: bool = True,
    preserve_imported_paths: bool = False,
    include_ik_goals: bool = True,
    has_translation_dof: bool = False,
    warn: Callable[[str], None] | None = None,
    evaluation_mode: str = "AUTO",
    visual_frame_range: tuple[float, float] | None = None,
    fold_limb_twist: bool = True,
    rebalance_parallel_twist: bool = True,
    translation_dof_override: bool | None = None,
    scene: bpy.types.Scene | None = None,
    binding_slot=None,
    context: ExportBuildContext | None = None,
    include_activation_tracks: bool = False,
) -> AnimClipIR:
    """Export an Action as a Unity Humanoid clip."""
    validate_target(armature_obj, ClipType.HUMANOID)
    scene = scene or bpy.context.scene
    ensure_armature_pose(armature_obj)
    rig = inspect_armature(armature_obj, scene=scene)
    calibration, local_rest = calibrate_rig(
        rig, armature_obj, bone_map, human_description, auto_tpose, hydrate_profile=False
    )
    slot = object_slot_for_export(action, armature_obj, meshes=rig.meshes.values())
    metadata_slot = slot if binding_slot is None else binding_slot
    root_level = read_decoded_root_level(action, metadata_slot)
    if (
        binding_slot is not None and slot_binding_key(action, slot) != slot_binding_key(action, binding_slot)
        and (root_level or read_decoded_root_level(action, slot))
    ):
        raise ValueError("Decoded Humanoid root level requires the matching Action slot")
    if root_level and armature_obj.pose.bones[calibration.bone_map["Hips"]].bone.use_connect:
        raise ValueError("Decoded Humanoid root level requires disconnected Hips")
    source_fps = action_rate(action, None, slot=metadata_slot, scene=scene)
    validate_rate(source_fps)
    rate = action_rate(action, sample_rate, slot=metadata_slot, scene=scene)
    validate_rate(rate)
    frame_start = export_origin(action, frame_start, metadata_slot)
    fcurves = slot_fcurves(action, slot)
    bounds = direct_frame_range(action, slot, scene, visual_frame_range)
    clip = AnimClipIR(action.name, ClipType.HUMANOID, rate)
    pose, motion, visual, relevant_bones = prepare_humanoid_export_pose(
        action,
        metadata_slot,
        armature_obj,
        rig,
        calibration,
        local_rest,
        fcurves,
        has_translation_dof=has_translation_dof,
        translation_dof_override=translation_dof_override,
        evaluation_mode=evaluation_mode,
        is_active=is_active_action(armature_obj, action, slot),
        fold_limb_twist=fold_limb_twist,
        include_blendshapes=include_blendshapes,
        include_live_shapekeys=include_live_shapekeys,
        include_ik_goals=include_ik_goals,
        warn=warn,
    )
    use_tdof = pose.use_tdof
    pose.review_limbs = (
        human_description is None and auto_tpose is not False and not pose.scaled
        and rig_profile.peek_calibration_source(armature_obj) in (None, "AUTO_VIRTUAL")
    )
    track_owners = context.track_owners if context is not None else {}
    extra_options = dict(
        track_owners=track_owners,
        bind_compensation=(
            export_bind_compensation(action, armature_obj, metadata_slot) if include_extra_transforms else BindCompensation()
        ),
        include_armature_prefix=include_armature_prefix,
        include_extra_transforms=include_extra_transforms,
        include_blendshapes=include_blendshapes,
        include_live_shapekeys=include_live_shapekeys,
    )
    source_groups = {}
    suppressed_goals = set()
    grid = None
    visual_motion: _VisualMotion = {}
    if visual:
        grid, samples, visual_motion = _sample_visual_humanoid(
            clip,
            action,
            armature_obj,
            rig,
            pose,
            source_fps,
            frame_start,
            fold_limb_twist=fold_limb_twist,
            rebalance_parallel_twist=rebalance_parallel_twist,
            visual_frame_range=visual_frame_range,
            scene=scene,
            relevant_bones=relevant_bones,
            **extra_options,
        )
    hips = armature_obj.pose.bones[calibration.bone_map["Hips"]]
    if visual and (not hips.bone.use_connect or pose.hips_moved):
        snapshot = humanoid_snapshot_metadata(action, metadata_slot)
    else:
        snapshot = load_humanoid_source_fidelity(action, metadata_slot)
    if snapshot:
        removed = removed_mappings(snapshot["groups"], calibration)
        if removed:
            blocker = f"removed Humanoid bone mappings ({', '.join(removed)})"
            if context is None:
                clip.unsupported_sections += (blocker,)
            else:
                context.removed_humanoid_mappings = tuple(removed)
                context.add_blocker(blocker)
    restore_travel = verify_connected_travel(
        action, metadata_slot, armature_obj, pose, motion, fcurves, snapshot, source_fps, frame_start,
        visual=visual,
    )
    if pose.travel_blocker:
        if context is None:
            clip.unsupported_sections += (pose.travel_blocker,)
        else:
            context.add_blocker(pose.travel_blocker)
    if visual:
        human_tracks = encode_humanoid_curves(samples, pose.names, pose.locations, grid, source_fps, frame_start)
        if restore_travel:
            _replace_visual_travel(
                human_tracks, snapshot["groups"]["root_t"]["tracks"], grid, source_fps, frame_start,
                sample=visual_frame_range is not None or rate != source_fps,
            )
        _restore_solved_root_level(human_tracks, root_level)
    else:
        warn_fcurve(armature_obj, action, warn, relevant_bones=relevant_bones)
        if snapshot and rate == source_fps and all(snapshot_timing_matches(snapshot, source_fps, frame_start)):
            source_groups = snapshot["groups"]
        human_tracks, suppressed_goals = _sample_keyed_humanoid(
            armature_obj,
            pose,
            motion,
            local_rest,
            fcurves,
            source_groups,
            source_fps,
            frame_start,
            original_groups=snapshot["groups"] if snapshot else {},
            root_level=root_level,
            use_tdof=use_tdof,
            frame_range=bounds,
        )
        _export_keyed_extras(
            clip,
            action,
            armature_obj,
            rig,
            pose,
            fcurves,
            source_fps,
            frame_start,
            bounds,
            sample_cycles=visual_frame_range is not None,
            **extra_options,
        )
    clip.float_tracks[:0] = human_tracks
    emitted_goals = {t.attribute[:-3] for t in human_tracks if t.attribute in IK_GOAL_ATTRS}
    motion_tracks, encoded_motion = _encode_motion_tracks(
        visual_motion,
        fcurves,
        grid,
        source_fps,
        frame_start,
        frame_range=visual_frame_range if visual else None,
        modifier_frame_range=bounds,
        source_groups=source_groups,
        sample_cycles=visual_frame_range is not None,
    )
    clip.float_tracks.extend(motion_tracks)
    restore_clip_metadata(
        action,
        clip,
        include_transforms=include_extra_transforms,
        slot=metadata_slot,
        rig=rig,
        preserve_imported_paths=preserve_imported_paths,
        include_blendshapes=include_blendshapes,
        include_ik_goals=include_ik_goals,
        solved_ik_goals=emitted_goals | suppressed_goals,
        track_owners=track_owners,
        encoded_motion=encoded_motion,
        include_tdof=use_tdof,
        goal_source_rate=snapshot["rate"] if snapshot else read_clip_sample_rate(action, metadata_slot),
        source_fps=source_fps,
        context=context,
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
    if (
        not snapshot
        and get_clip_property(action, metadata_slot, SETTINGS) is None
        and get_clip_property(action, metadata_slot, CLIP_TYPE_KEY) is None
        and not clip_metadata_record(action, metadata_slot)
        and not get_source_path(action, metadata_slot)
    ):
        clip.settings = replace(
            clip.settings,
            loop_blend_orientation=True,
            loop_blend_position_y=True,
            loop_blend_position_xz=False,
            keep_original_orientation=True,
            keep_original_position_y=True,
            keep_original_position_xz=True,
        )
    if not visual:
        clip.float_tracks.sort(key=_track_order)
    return clip


@dataclass(slots=True)
class _HumanoidExportPose:
    calibration: HumanoidCalibration
    extra: set[str]
    translated: set[str]
    names: set[str]
    locations: set[str]
    include_ik_goals: bool
    use_tdof: bool
    scaled: bool
    is_active: bool
    travel_root: str | None
    source_parent: str | None = None
    unbound_below_source: tuple[str, ...] = ()
    inseparable_travel: bool = False
    review_limbs: bool = False
    travel_blocker: str | None = None
    hips_moved: bool = False

    @property
    def mapped(self) -> set[str]:
        return set(self.calibration.rig_to_human) - self.extra

    @property
    def human_transforms(self) -> set[str]:
        return self.mapped | {self.travel_root} if self.travel_root else self.mapped

    def append_visual(
        self, samples: HumanoidSamples, pose: LocalPose, goals: dict[str, tuple[Vec3, Quat]] | None
    ) -> None:
        samples.append(pose, goals)
        for name, (pos, q) in pose.items():
            bone = self.calibration.bones[self.calibration.rig_to_human[name]]
            if pos is not None and any(abs(a - b) > 1e-5 for a, b in zip(pos, bone.rest_local_pos, strict=True)):
                self.locations.add(name)
            if 1.0 - abs(quat_dot(q, bone.rest_local_q)) > 1e-11 or name in self.locations:
                self.names.add(name)


def _coupled_limbs(calibration, links, mapped):
    for chain in limb_chains(calibration, links, mapped):
        parent = calibration.bones[chain[0]].parent_human_bone
        if parent and parent.endswith("Shoulder") and calibration.bone_map[parent] in mapped:
            chain = (parent, *chain)
        yield chain, frozenset(calibration.bone_map[human] for human in chain)


def _sample_visual_humanoid(
    clip: AnimClipIR,
    action: bpy.types.Action,
    armature: bpy.types.Object,
    rig: RigInfo,
    pose: _HumanoidExportPose,
    fps: float,
    start: float,
    *,
    track_owners: dict[int, str],
    bind_compensation: BindCompensation,
    include_armature_prefix: bool,
    include_extra_transforms: bool,
    include_blendshapes: bool,
    fold_limb_twist: bool,
    include_live_shapekeys: bool,
    rebalance_parallel_twist: bool = True,
    visual_frame_range: tuple[float, float] | None,
    scene: bpy.types.Scene,
    relevant_bones: set[str],
) -> tuple[ExportGrid, HumanoidSamples, _VisualMotion]:
    calibration = pose.calibration
    visual_locations = {name for name in pose.mapped if calibration.rig_to_human[name] in pose.translated}
    samples = HumanoidSamples(
        calibration,
        pose.mapped,
        pose.locations | visual_locations,
        pose.include_ik_goals,
        visual=True,
        project_limbs=fold_limb_twist and rebalance_parallel_twist,
        review_limbs=pose.review_limbs,
        use_tdof=pose.use_tdof,
    )
    links = twist_links(calibration)
    helpers = _visual_twist_helpers(calibration, armature)
    blended = active_driver_channels(armature.animation_data)
    visual_motion: _VisualMotion = {}
    for prefix, axes in MOTION_CHANNELS.items():
        prop = schema.MOTION_PROPERTIES[prefix]
        for index in range(len(axes)):
            if (f'["{prop}"]', index) in blended and prop in armature:
                visual_motion[prefix, index] = []

    reference: Mat4 | None = None
    reference_inverse: Matrix | None = None
    hips_name = calibration.bone_map["Hips"]
    hips_reference = None
    spacer_rest = {}
    for name in pose.unbound_below_source:
        bone = armature.data.bones[name]
        spacer_rest[name] = (
            bone.parent.matrix_local.inverted_safe() @ bone.matrix_local if bone.parent else bone.matrix_local.copy()
        )

    def travel_head(hips):
        if not pose.source_parent:
            return hips.head
        # The source parent exports its own Transform. Probe the rest head
        # under the remaining ancestor and Armature motion only.
        head = hips.bone.head_local
        ancestor = hips.id_data.pose.bones[pose.source_parent].parent
        if ancestor:
            head = ancestor.matrix @ (ancestor.bone.matrix_local.inverted_safe() @ head)
        return head

    def set_reference(evaluated: bpy.types.Object) -> None:
        nonlocal reference, reference_inverse, hips_reference
        reference = mat4_from_bpy(evaluated.matrix_world)
        reference_inverse = evaluated.matrix_world.inverted_safe()
        hips = evaluated.pose.bones[hips_name]
        if hips.bone.use_connect and hips_name not in pose.extra:
            hips_reference = evaluated.matrix_world @ travel_head(hips)

    def sample(evaluated: bpy.types.Object) -> None:
        world = mat4_from_bpy(evaluated.matrix_world)
        if reference_inverse is None:
            set_reference(evaluated)
        # A keyed parent can be stationary or constrained. Only actual world
        # displacement supersedes the independent travel hidden by use_connect.
        delta = None if world == reference else reference_inverse @ evaluated.matrix_world
        if hips_reference is not None:
            hips = evaluated.pose.bones[hips_name]
            if spacer_rest and not pose.inseparable_travel:
                pose.inseparable_travel = any(
                    _spacer_moved(evaluated.pose.bones[name], rest) for name, rest in spacer_rest.items()
                )
            head = travel_head(hips)
            if not pose.hips_moved and (evaluated.matrix_world @ head - hips_reference).length > 1e-6:
                pose.hips_moved = True
                pose.locations.add(hips_name)
            if pose.source_parent:
                # Shift the whole solve, including IK goals, into the same frame.
                shift = Matrix.Translation(head - hips.head)
                delta = delta @ shift if delta is not None else shift
        if rig.humanoid_basis is not None:
            delta = rig.humanoid_basis @ delta if delta is not None else rig.humanoid_basis
        local, goals = _visual_local_pose(
            evaluated,
            delta,
            calibration,
            pose.translated,
            pose.extra,
            fold_limb_twist,
            helpers,
            include_ik_goals=pose.include_ik_goals,
            rebalance_parallel_twist=rebalance_parallel_twist,
            scaled_pose=pose.scaled,
            unit_scale=rig.humanoid_unit_scale,
        )
        pose.append_visual(samples, local, goals)
        for (prefix, index), values in visual_motion.items():
            values.append(evaluated[schema.MOTION_PROPERTIES[prefix]][index])

    grid = sample_visual_export(
        clip,
        action,
        armature,
        rig,
        include_armature_prefix,
        include_extra_transforms,
        include_blendshapes,
        track_owners=track_owners,
        bind_compensation=bind_compensation,
        frame_start=start,
        fps=fps,
        exclude=pose.human_transforms,
        sample_human=sample,
        serial_helpers=(
            _serial_helper_axes(armature, calibration, helpers, pose.mapped, fold_limb_twist)
            if include_extra_transforms else None
        ),
        set_human_reference=set_reference,
        include_live_shapekeys=include_live_shapekeys,
        visual_frame_range=visual_frame_range,
        scene=scene,
        relevant_bones=relevant_bones,
    )
    humanoid_sample_frames(grid.frames, fps, start)
    # Unity distributes twist downstream, so include the child's residual rotation.
    if fold_limb_twist and rebalance_parallel_twist:
        for chain, names in _coupled_limbs(calibration, links, pose.mapped):
            if names & pose.names:
                pose.names.update(calibration.bone_map[human] for human in chain[-3:])
    for parent, (child, share) in links.items():
        child_name = calibration.bone_map[child]
        if share < 1.0 and calibration.bone_map[parent] in pose.names and child_name not in pose.extra:
            pose.names.add(child_name)
    return grid, samples, visual_motion


def _track_order(track: FloatTrack):
    attr = track.attribute
    if is_humanoid_float_track(track):
        if attr in ROOT_T:
            return 0, ROOT_T.index(attr)
        if attr in ROOT_Q:
            return 1, ROOT_Q.index(attr)
        if attr[:-3] in IK_GOALS:
            return 2, (IK_GOALS.index(attr[:-3]), "TQ".index(attr[-3]), "xyzw".index(attr[-1]))
        if attr in MUSCLE_BY_NAME:
            return 3, MUSCLE_BY_NAME[attr].index
        if attr in TDOF_CHANNELS:
            return 4, attr
        if attr.startswith(("MotionT.", "MotionQ.")):
            return 6, (attr[:7] == "MotionQ", "xyzw".index(attr[-1]))
    return 5, (track.path, attr)


@dataclass(slots=True)
class _KeyedBatch:
    groups: set[str] = field(default_factory=set)
    curves: set[bpy.types.FCurve] = field(default_factory=set)
    rotation_bones: set[str] = field(default_factory=set)
    location_bones: set[str] = field(default_factory=set)
    cubic: bool = False


def _expand_keyed_cycles(curve, knots, steps, bounds, times, jumps):
    modes = curve_infinity(curve, for_sampling=True)
    if modes in (None, CLAMPED):
        return
    a, b = curve.range()
    if b <= a:
        return
    first, last = bounds
    cycle = (a, b, *modes, first, last)
    for time, mode in cycle_boundaries(*cycle):
        times.add(time)
        if mode in CYCLE_INFINITY and curve.evaluate(a) != curve.evaluate(b):
            # Blender holds the authored end at a positive repeat boundary.
            # Place the transition just after it so an exact frame still survives.
            if time >= b:
                if time == last:
                    continue
                time += min(0.001, (last - time) / 2, (b - a) / 4)
            jumps.add(time)
            times.add(time)
        check_sample_count(len(times))
    for knot in knots:
        for projected, reflected in projected_jumps(knot, *cycle):
            times.add(projected)
            if knot in steps:
                if reflected:
                    if projected == last:
                        continue
                    projected += min(0.001, (last - projected) / 2, (b - a) / 4)
                    times.add(projected)
                jumps.add(projected)
            check_sample_count(len(times))


def _keyed_schedule(start, frame_range):
    @cache
    def modifier_frames():
        return sample_frames(set(frame_range))

    @cache
    def curve_knots(curve):
        samples = list(keyframe_samples(curve)) if len(curve.keyframe_points) > 1 else []
        knots = {row[0] for row in samples} if samples else curve_frames(curve)
        jumps = set()
        cubic = False
        path = curve.data_path
        angular = path.endswith("].rotation_euler") or (
            path.endswith("].rotation_axis_angle") and curve.array_index == 0
        )
        quaternion = path.endswith("].rotation_quaternion")
        for (a, left, mode), (b, right, _) in pairwise(samples):
            if mode == "CONSTANT":
                if left != right:
                    jumps.add(b)
                continue
            cubic |= mode != "LINEAR"
            if not (angular or quaternion):
                continue
            span = b - a
            if span <= 0:
                continue
            delta = abs(right - left)
            if angular and mode != "LINEAR":
                values = (left, *(curve.evaluate(a + span * u) for u in (0.25, 0.5, 0.75)), right)
                delta = max(delta, sum(abs(y - x) for x, y in pairwise(values)))
            if angular and delta > pi / 3:
                # Intermediate poses preserve winding when the endpoints have the same orientation.
                segments = delta / (pi / 4)
                check_sample_count(len(knots) + segments)
                steps = ceil(segments)
                knots.update(a + span * step / steps for step in range(1, steps))
                cubic = True
            elif quaternion and delta > 0.5:
                check_sample_count(len(knots) + 1)
                knots.add(a + span / 2)
                cubic = True
        if curve_infinity(curve, for_sampling=True) is None:
            knots.update(modifier_frames())
        return knots, jumps, cubic

    @cache
    def schedule(curves):
        times, jumps = set(), set()
        cubic = False
        for curve in curves:
            knots, steps, curved = curve_knots(curve)
            cubic |= curved
            times.update(knots)
            check_sample_count(len(times))
            jumps.update(steps)
        if curves and any(curve_infinity(c, for_sampling=True) not in (None, CLAMPED) for c in curves):
            bounds = frame_range or (min(times), max(times))
            shared = shared_curve_infinity(tuple(curves), for_sampling=True)
            if shared == CLAMPED or bounds[0] < min(times) or bounds[1] > max(times):
                times.update(bounds)
                for curve in curves:
                    knots, steps, _ = curve_knots(curve)
                    _expand_keyed_cycles(curve, knots, steps, bounds, times, jumps)
        return (frozenset(times or {start}), frozenset(jumps)), cubic

    return schedule


def can_reuse_group(group, record, fingerprints, projected):
    return (
        record is not None and group not in projected
        and fingerprints.get(group) == (record["cal_digest"], record["fc_digest"])
    )


def _collect_keyed_batches(
    pose, motion, dependencies, source_groups, fingerprints, schedule, *, use_tdof, projected=(),
):
    calibration = pose.calibration
    tracks = []
    batches = {}
    suppressed_goals = set()
    for group, deps in dependencies.items():
        kind, _, human = group.partition(":")
        if kind == "tdof" and not use_tdof:
            continue
        if kind == "ik_goal" and (not pose.include_ik_goals or human not in calibration.bones):
            continue
        record = None if pose.travel_root and group == "root_t" else source_groups.get(group)
        if can_reuse_group(group, record, fingerprints, projected):
            tracks.extend(record["tracks"])
            if kind == "ik_goal" and not record["present"]:
                suppressed_goals.add(human)
            continue
        if human and calibration.bone_map.get(human) in pose.extra:
            continue
        rotations = deps & motion.keys() if kind != "tdof" else set()
        locations = deps & motion.keys() if kind != "bone" else set()
        if pose.travel_root and group != "root_t":
            locations.discard(calibration.bone_map["Hips"])
        curves = frozenset(c for name in rotations for c in motion[name].rotation if c is not None)
        curves |= frozenset(c for name in locations for c in motion[name].location if c is not None)
        changed_pose = record and (
            record["fc_digest"] != fingerprints[group][1]
            or (record["present"] and record["cal_digest"] != fingerprints[group][0])
        )
        if not curves and not changed_pose and group not in projected:
            continue
        if kind == "bone" and not any(BONE_MUSCLES.get(human, ())):
            continue
        # Independent muscle groups may share key times but wrap differently.
        knots, cubic = schedule(curves)
        infinity = shared_curve_infinity(tuple(curves), for_sampling=True)
        batch = batches.setdefault((knots, infinity), _KeyedBatch())
        batch.groups.add(group)
        batch.curves.update(curves)
        batch.rotation_bones.update(rotations)
        batch.location_bones.update(locations)
        batch.cubic |= cubic

    return tracks, batches, suppressed_goals


def _encode_keyed_batch(armature, pose, motion, local_rest, batch, knots, infinity, rate, start, original_groups):
    calibration = pose.calibration
    frames, jumps = knots
    grid = ExportGrid.from_knots(
        sorted(frames), jumps, cubic=batch.cubic, rate=rate, start=start, humanoid_curves=batch.curves,
    )
    muscles = {calibration.bone_map[g[5:]] for g in batch.groups if g.startswith("bone:")}
    locations = {calibration.bone_map[g[5:]] for g in batch.groups if g.startswith("tdof:")}
    samples = HumanoidSamples(
        calibration, muscles, locations, pose.include_ik_goals, groups=batch.groups,
        review_limbs=pose.review_limbs and not original_groups and not jumps,
    )
    local_motion = {name: motion[name] for name in batch.rotation_bones | batch.location_bones}
    extract_pose = prepare_local_pose_sampler(
        armature, local_motion, calibration, local_rest, is_active=pose.is_active,
        rotation_bones=batch.rotation_bones, location_bones=batch.location_bones,
    )
    for frame in grid.probes:
        samples.append(extract_pose(frame))
    if infinity != CLAMPED and tuple(next(iter(batch.curves)).range()) != (grid.frames[0], grid.frames[-1]):
        infinity = CLAMPED
    for track in encode_humanoid_curves(
        samples, muscles, locations, grid, rate, start, emitted_bones=pose.names, infinity=infinity,
    ):
        spec = MUSCLE_BY_NAME.get(track.attribute)
        if spec and (original_groups or calibration.bone_map[spec.bone] not in pose.names):
            original = original_groups.get("bone:" + spec.bone, {}).get("tracks", ())
            if all(t.attribute != track.attribute for t in original) and all(
                abs(v) <= 1e-7 for v in samples.muscles[track.attribute]
            ):
                continue
        yield track


def removed_mappings(groups, calibration):
    removed = set()
    for group, record in groups.items():
        kind, _, human = group.partition(":")
        if kind in {"bone", "tdof"} and record["present"] and human not in calibration.bones:
            if kind != "bone" or not muscle_fold_target(human, calibration.bones):
                removed.add(human)
    return sorted(removed)


_removed_mappings = removed_mappings


def verify_connected_travel(
    action, slot, armature, pose, motion, fcurves, snapshot, rate, start, *, visual, preflight=False, frames=None,
):
    """Validate hidden imported translation for both inspection and export."""
    name = pose.calibration.bone_map["Hips"]
    hips = armature.pose.bones[name]
    if not hips.bone.use_connect or name in pose.extra:
        return False
    if pose.inseparable_travel or (
        pose.unbound_below_source
        and _spacers_may_move(armature, set(pose.unbound_below_source), fcurves, pose.is_active)
    ):
        pose.travel_blocker = _TRAVEL_BLOCKER
        return False
    if visual and preflight:
        carrier = not action_has_multiple_layers(action) and _has_direct_travel_carrier(
            armature, hips, fcurves, frames, pose.source_parent,
        )
    else:
        carrier = pose.hips_moved if visual else bool(pose.travel_root)
    if carrier:
        return False
    record = snapshot["groups"].get("root_t") if snapshot else None
    if record is None:
        # A native Action has no imported travel to protect. An import with
        # missing evidence cannot establish that its hidden channels are safe.
        if snapshot or _has_import_evidence(action, slot):
            pose.travel_blocker = _TRAVEL_BLOCKER
        return False
    if not record["present"]:
        if "location_digest" in record:
            pose.travel_blocker = _TRAVEL_BLOCKER
        return False
    path = hips.path_from_id("location")
    if action_has_multiple_layers(action) or any(
        channel == path for channel, _ in active_driver_channels(armature.animation_data)
    ):
        pose.travel_blocker = _TRAVEL_BLOCKER
        return False
    fingerprint = None
    deps = root_t_dependency_bones(pose.calibration)
    if "location_digest" not in record:
        # Legacy snapshots only carry a full body curve digest.
        fingerprint = group_fingerprints(
            armature, pose.calibration, fcurves, {"root_t": deps}, is_active=pose.is_active,
        )["root_t"]
    if visual:
        # Only keyed export can solve verified local channels in a changed
        # calibration or timebase. Visual export restores source seconds.
        if (
            not all(snapshot_timing_matches(snapshot, rate, start))
            or pose.scaled
            or record["cal_digest"] != calibration_group_digest(deps, pose.calibration, include_root_frame=True)
        ):
            pose.travel_blocker = _TRAVEL_BLOCKER
            return False
    verified = _restore_connected_travel(armature, pose, motion, fcurves, record, fingerprint, visual=visual)
    # An uncertain carrier still needs the safety checks above, but preflight
    # cannot promise source reuse until visual sampling establishes stationarity.
    return verified and carrier is not None


def _restore_connected_travel(armature, pose, motion, fcurves, record, fingerprint, *, visual=False):
    name = pose.calibration.bone_map["Hips"]
    hips = armature.pose.bones[name]
    curves = bone_channels(hips, "location", 3, fcurves)
    if "location_digest" in record:
        verified = location_digest(hips, fcurves) == record["location_digest"]
    else:
        verified = record["fc_digest"] == fingerprint[1]
    if not all(curves) or not verified:
        pose.travel_blocker = _TRAVEL_BLOCKER
        return False
    if not visual:
        motion[name].location = curves
        pose.locations.add(name)
        pose.names.add(name)
    return True


def _needs_limb_solve(armature, pose, motion, chain, names, links, schedule, rate, start):
    limb = {name: motion[name] for name in names}
    curves = frozenset(c for moved in limb.values() for c in moved.rotation if c is not None)
    (frames, jumps), cubic = schedule(curves)
    grid = ExportGrid.from_knots(sorted(frames), jumps, cubic=cubic, rate=rate, start=start, humanoid_curves=curves)
    extract_pose = prepare_local_pose_sampler(
        armature, limb, pose.calibration, {}, is_active=pose.is_active, location_bones=set(),
    )
    for frame in grid.probes:
        local = extract_pose(frame)
        if limb_requires_projection(local, pose.calibration, links, chain):
            return True
    return False


def keyed_group_decisions(armature, pose, motion, fcurves, source_groups, rate, start, frame_range):
    """Share snapshot fingerprints and coupled limb projection with the read-only inspector."""
    calibration = pose.calibration
    dependencies = humanoid_dependencies(calibration)
    fingerprints = {}
    if source_groups:
        fingerprints = group_fingerprints(armature, calibration, fcurves, dependencies, is_active=pose.is_active)
    schedule = _keyed_schedule(start, frame_range)
    links = twist_links(calibration)
    projected = set()
    for chain, names in _coupled_limbs(calibration, links, set(motion)):
        matched = set()
        for human in chain:
            group = "bone:" + human
            record = source_groups.get(group)
            if can_reuse_group(group, record, fingerprints, ()):
                matched.add(group)
        if matched and len(matched) < len(chain) and _needs_limb_solve(
            armature, pose, motion, chain, names, links, schedule, rate, start,
        ):
            projected.update("bone:" + human for human in chain[-3:])
        for human in chain:
            if human.endswith("Shoulder") and (not pose.is_active or any(motion[calibration.bone_map[human]].rotation)):
                continue
            dependencies["bone:" + human] = names
    return dependencies, fingerprints, projected, schedule


def _sample_keyed_humanoid(
    armature,
    pose,
    motion,
    local_rest,
    fcurves,
    source_groups,
    rate,
    start,
    *,
    original_groups,
    use_tdof,
    frame_range,
    root_level=0.0,
) -> tuple[list[FloatTrack], set[str]]:
    dependencies, fingerprints, projected, schedule = keyed_group_decisions(
        armature, pose, motion, fcurves, source_groups, rate, start, frame_range,
    )
    tracks, batches, suppressed_goals = _collect_keyed_batches(
        pose,
        motion,
        dependencies,
        source_groups,
        fingerprints,
        schedule,
        use_tdof=use_tdof,
        projected=projected,
    )
    for (knots, infinity), batch in batches.items():
        solved = list(
            _encode_keyed_batch(armature, pose, motion, local_rest, batch, knots, infinity, rate, start, original_groups)
        )
        _restore_solved_root_level(solved, root_level)
        tracks.extend(solved)
    return tracks, suppressed_goals
