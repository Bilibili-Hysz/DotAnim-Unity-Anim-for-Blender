# SPDX-License-Identifier: GPL-3.0-or-later
"""Bidirectional Humanoid and hybrid clip sync with Blender slotted Actions."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import cast

import bpy
from mathutils import Matrix

from ..core.humanoid import (
    IK_GOALS,
    MUSCLE_BY_NAME,
    TDOF_BONES,
    TDOF_CHANNELS,
    HumanDescription,
    HumanoidCalibration,
    is_humanoid_root,
    solve_humanoid_frame_forward,
)
from ..core.codec.yaml_bindings import is_humanoid_float_track
from ..core.diagnostics import Message
from ..core.ir import AnimClipIR, ClipType, FloatTrack, TransformTrack
from ..core.humanoid.calibration import rotate_vector
from ..core.humanoid.muscle_solver import twist_links
from ..core.humanoid.sampling import sample_human_track
from ..core.humanoid.visual_pose import resolve_effective_limb_rotations, visual_rotation_quat
from ..core.math_utils import (
    Mat4,
    Quat,
    Vec3,
    blender_pos_to_unity,
    blender_quat_to_unity,
    mat4_inv_trs,
    quat_conjugate,
    quat_dot,
    quat_mul,
    quat_normalize,
    unity_pos_to_blender,
    unity_quat_to_blender,
    unity_keyframes_to_blender_bezier,
    blender_bezier_to_unity_keyframes,
)
from ..platform.action_io import (
    ensure_armature_pose,
    staged_import_action,
    ensure_slot_channelbag,
    object_slot_for_export,
    read_fcurve_bezier,
    write_fcurve_bezier_bulk,
)
from .clip_metadata import (
    CLIP_FRAME_START_KEY,
    CLIP_SAMPLE_RATE_KEY,
    CLIP_TYPE_KEY,
    MOTION_CHANNELS,
    export_origin,
    restore_clip_metadata,
    store_clip_metadata,
)
from .curve_export import ExportGrid, encode_scalar, warn_fcurve
from .curve_import import (
    PoseChannels, rotation_from_quat, target_rotation_channel, validate_import_timing, write_pose,
)
from .track_codec import (
    BONE_CHANNELS, OBJECT_DELTA_CHANNELS,
    align_rotation_keys, export_blendshapes, export_extra_transforms, mat4_from_bpy,
    import_blendshapes, import_extra_transforms,
)
from .humanoid_calibration import calibrate_rig, transform_position
from .humanoid_samples import (
    HumanoidSamples,
    BoneMotion,
    LocalPose,
    ROOT_Q,
    ROOT_T,
    encode_humanoid_curves,
    human_motion,
    sample_local_pose,
)
from .visual_binding import FCurves, active_driver_channels, slot_fcurves
from .generic_pipeline import (
    action_rate,
    orthogonal_quaternion,
    sample_visual_export,
    uniform_rotation,
    use_visual_export,
    validate_rate,
)
from ..platform.rig_inspector import RigInfo, inspect_armature

_EXTRA_MAPPED = "unity_anim_clip_extra_mapped"
_TRANSLATED = "unity_anim_clip_translated_human_bones"
_IDENTITY = (1.0, 0.0, 0.0, 0.0)


def _align_humanoid_rotations(tracks: dict[str, FloatTrack]) -> None:
    prefixes = {name.removesuffix('Q.w') for name in tracks if name.endswith('Q.w')}
    for prefix in prefixes:
        names = tuple(f'{prefix}Q.{axis}' for axis in 'xyzw')
        if all(name in tracks for name in names):
            aligned = align_rotation_keys(tuple(tracks[name].keyframes for name in names))
            for name, keys in zip(names, aligned, strict=True):
                tracks[name] = replace(tracks[name], keyframes=keys)


def _driven_bones(tracks: dict[str, FloatTrack], calibration: HumanoidCalibration) -> set[str]:
    driven = {MUSCLE_BY_NAME[name].bone for name in tracks.keys() & MUSCLE_BY_NAME.keys()}
    if "UpperChest" in driven and not calibration.has_upper_chest:
        driven.add("Chest")
    if "Neck" in driven and not calibration.has_neck:
        driven.add("Head")
    if (
        driven.intersection(('Spine', 'Chest', 'UpperChest', 'LeftShoulder', 'RightShoulder'))
        or any(name in tracks for name in ROOT_Q)
    ):
        driven.add('Hips')
    for side in ('Left', 'Right'):
        for motion, source, child, share in (
            ('Arm', 'UpperArm', 'LowerArm', calibration.upper_arm_twist),
            ('Forearm', 'LowerArm', 'Hand', calibration.lower_arm_twist),
            ('Upper Leg', 'UpperLeg', 'LowerLeg', calibration.upper_leg_twist),
            ('Lower Leg', 'LowerLeg', 'Foot', calibration.lower_leg_twist),
        ):
            track = tracks.get(f'{side} {motion} Twist In-Out')
            bone = calibration.bones.get(side + source)
            if (
                share < 1.0
                and bone
                and side + source in driven
                and (
                    bone.center_deg[0]
                    or (track and any(abs(key.value) > 1e-6 for key in track.keyframes))
                )
            ):
                driven.add(side + child)
    return {calibration.bone_map[human] for human in driven if human in calibration.bone_map}


@dataclass(slots=True)
class _HumanoidPoseImport:
    calibration: HumanoidCalibration
    local_rest: dict[str, Mat4]
    rotations: set[str]
    translations: set[str]
    tracks: dict[str, FloatTrack]

    @property
    def outputs(self) -> set[str]:
        return self.rotations | self.translations

    @property
    def include_root(self) -> bool:
        return self.calibration.bone_map['Hips'] in self.outputs

    def solve(self, values: dict[str, float]) -> LocalPose:
        return _solve_humanoid_pose(values, self.calibration, self.outputs, include_root=self.include_root)


def _solve_humanoid_pose(
    values: dict[str, float], calibration: HumanoidCalibration, bones: set[str], *, include_root: bool,
) -> LocalPose:
    root_t = None
    if any(name in values for name in ROOT_T):
        root_t = cast(Vec3, tuple(values.get(name, 0.0) for name in ROOT_T))
    root_q = None
    if any(name in values for name in ROOT_Q):
        root_q = cast(Quat, tuple(values.get(f'RootQ.{axis}', float(axis == 'w')) for axis in 'wxyz'))
    return solve_humanoid_frame_forward(
        values, root_t, root_q, calibration, active_bones=bones, include_root=include_root,
    )


def _prepare_humanoid_pose(
    clip: AnimClipIR,
    calibration: HumanoidCalibration,
    local_rest: dict[str, Mat4],
) -> _HumanoidPoseImport:
    tracks = {
        track.attribute: track for track in clip.float_tracks
        if track.keyframes and is_humanoid_float_track(track) and (
            track.attribute in MUSCLE_BY_NAME or track.attribute in TDOF_CHANNELS
            or is_humanoid_root(track.attribute)
        )
    }
    _align_humanoid_rotations(tracks)
    driven = _driven_bones(tracks, calibration)
    translations = {
        calibration.bone_map[human] for name in tracks.keys() & TDOF_CHANNELS.keys()
        if (human := TDOF_CHANNELS[name]) in calibration.bone_map
    }
    hips = calibration.bone_map['Hips']
    if any(name in tracks for name in ROOT_T) or translations:
        translations.add(hips)
    include_root = hips in driven or hips in translations
    humans = {calibration.rig_to_human[name] for name in driven}
    humans.update(
        source for target, source in (('Chest', 'UpperChest'), ('Head', 'Neck'))
        if target in humans and source not in calibration.bones
    )
    tracks = {
        name: track for name, track in tracks.items()
        if ((spec := MUSCLE_BY_NAME.get(name)) is not None and spec.bone in humans)
        or (name in TDOF_CHANNELS and calibration.bone_map.get(TDOF_CHANNELS[name]) in translations)
        or (include_root and is_humanoid_root(name))
    }
    return _HumanoidPoseImport(calibration, local_rest, driven, translations, tracks)


def _import_humanoid_curves(
    pose_import: _HumanoidPoseImport,
    armature_obj: bpy.types.Object,
    bag: bpy.types.ActionChannelbag,
    rate: float,
    start: float,
    dense_rate: float | None,
    *,
    assign: bool,
) -> None:
    if not pose_import.outputs or not pose_import.tracks:
        return
    calibration = pose_import.calibration
    inverse_rest = {name: mat4_inv_trs(pose_import.local_rest[name]) for name in pose_import.outputs}
    bones = {name: calibration.bones[calibration.rig_to_human[name]] for name in pose_import.outputs}
    paths = {}
    euler_orders = {}
    for name in sorted(pose_import.outputs):
        bone = armature_obj.pose.bones[name]
        mode = 'QUATERNION' if assign else bone.rotation_mode
        channel, order = target_rotation_channel(mode)
        rotation_path = None
        if name in pose_import.rotations:
            if assign:
                bone.rotation_mode = mode
            rotation_path = bone.path_from_id(channel)
            if channel == 'rotation_euler':
                euler_orders[rotation_path] = order
        paths[name] = (rotation_path, bone.path_from_id('location'), channel, order)

    @lru_cache(maxsize=512)
    def sample_pose(time: float) -> PoseChannels:
        values = {
            name: sample_human_track(track, time, dense_rate)
            for name, track in pose_import.tracks.items()
        }
        solved = pose_import.solve(values)
        pose: PoseChannels = {}
        for name, (rotation_path, location_path, channel, order) in paths.items():
            rest_q = bones[name].rest_local_q
            position, quat = solved.get(name, (None, rest_q))
            if rotation_path is not None:
                delta = quat_normalize(quat_mul(quat_conjugate(rest_q), quat))
                pose[rotation_path] = rotation_from_quat(unity_quat_to_blender(delta), channel, order)
            if position is not None:
                pose[location_path] = unity_pos_to_blender(transform_position(inverse_rest[name], position))
        return pose

    write_pose(
        bag, [track.keyframes for track in pose_import.tracks.values()], rate, start, sample_pose,
        dense_rate=dense_rate, euler_orders=euler_orders,
    )


def import_humanoid_clip(
    clip: AnimClipIR,
    armature_obj: bpy.types.Object,
    *,
    bone_map: dict[str, str] | None = None,
    human_description: HumanDescription | None = None,
    auto_tpose: bool = True,
    fps: float | None = None,
    frame_start: float = 1.0,
    action_name: str | None = None,
    assign: bool = True,
    has_translation_dof: bool = False,
) -> bpy.types.Action:
    """Import driven human bones, hybrid transforms and BlendShapes into one Action."""
    if clip.clip_type is not ClipType.HUMANOID:
        raise ValueError('Expected a Humanoid clip')
    rate = clip.sample_rate if fps is None else fps
    validate_rate(rate)
    validate_import_timing(clip, rate, frame_start)
    ensure_armature_pose(armature_obj)
    rig = inspect_armature(armature_obj)
    calibration, local_rest = calibrate_rig(rig, armature_obj, bone_map, human_description, auto_tpose)
    calibration.has_translation_dof |= has_translation_dof
    pose = _prepare_humanoid_pose(clip, calibration, local_rest)
    explicit = {
        track.attribute: track for track in clip.float_tracks
        if track.keyframes and is_humanoid_float_track(track)
    }
    with staged_import_action(action_name or clip.name, armature_obj) as (action, bindings, rollback):
        action[CLIP_SAMPLE_RATE_KEY] = rate
        action[CLIP_FRAME_START_KEY] = frame_start
        action[CLIP_TYPE_KEY] = ClipType.HUMANOID.value
        translated = {TDOF_CHANNELS[name] for name in explicit.keys() & TDOF_CHANNELS.keys()}
        if calibration.has_translation_dof:
            translated.update(human for human in TDOF_BONES if calibration.bone_map.get(human) in pose.outputs)
        if translated:
            action[_TRANSLATED] = dict.fromkeys(translated, True)
        slot, bag = ensure_slot_channelbag(action, 'OBJECT', armature_obj.name)
        if assign:
            bindings[armature_obj] = slot
        consumed = _import_motion_curves(armature_obj, bag, explicit, rate, frame_start, rollback)
        dense_rate = None if clip.use_high_quality_curve else clip.sample_rate
        _import_humanoid_curves(
            pose, armature_obj, bag, rate, frame_start, dense_rate, assign=assign,
        )
        consumed_floats = {id(explicit[name]) for name in consumed | pose.tracks.keys()}
        unmatched_transforms: list[TransformTrack] = []
        extra = import_extra_transforms(
            clip, armature_obj, rig, bag, rate, frame_start, exclude=pose.outputs, assign=assign,
            consumed_floats=consumed_floats, unmatched_transforms=unmatched_transforms,
        )
        if mapped_extras := extra.intersection(calibration.rig_to_human):
            action[_EXTRA_MAPPED] = dict.fromkeys(mapped_extras, True)
        import_blendshapes(
            clip, rig, action, rate, frame_start, bindings if assign else None, rollback,
            consumed_floats=consumed_floats,
        )
        store_clip_metadata(
            action, clip, exclude_float_ids=consumed_floats, passthrough_transforms=unmatched_transforms,
        )
    return action


def _import_motion_curves(
    armature: bpy.types.Object, bag: bpy.types.ActionChannelbag, explicit: dict[str, FloatTrack],
    rate: float, start: float, rollback: ExitStack,
) -> set[str]:
    consumed = set()
    for prefix, axes in MOTION_CHANNELS.items():
        names = tuple(f'{prefix}.{axis}' for axis in axes)
        channels = tuple(explicit[name].keyframes if name in explicit else [] for name in names)
        if not any(channels):
            continue
        if prefix == 'MotionQ' and all(channels):
            channels = align_rotation_keys(channels) or channels
        prop = 'unity_anim_' + prefix
        if prop not in armature:
            armature[prop] = [float(axis == 'w') for axis in axes]
            rollback.callback(armature.__delitem__, prop)
        for index, keys in enumerate(channels):
            if keys:
                consumed.add(names[index])
                points = unity_keyframes_to_blender_bezier(keys, rate, start)
                write_fcurve_bezier_bulk(bag, f'["{prop}"]', index, points)
    return consumed


def _has_armature_object_motion(arm: bpy.types.Object, curves: FCurves) -> bool:
    paths = BONE_CHANNELS.keys() | OBJECT_DELTA_CHANNELS
    if (
        any(not c.mute and c.is_valid for c in arm.constraints)
        or any(path in paths for path, _ in curves)
        or any(not path.startswith('pose.bones[') for path, _ in active_driver_channels(arm.animation_data))
    ):
        return True
    # A parent's evaluated transform (including bone parenting) can move the rig.
    child = arm
    while (parent := child.parent) is not None:
        if parent.animation_data or parent.constraints or child.parent_type == 'BONE':
            return True
        child = parent
    return False


def _visual_world_pose(
    arm: bpy.types.Object, object_delta: Matrix | None, calibration: HumanoidCalibration,
    helpers: dict[str, tuple[str, str]], fold_limb_twist: bool,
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
    arm: bpy.types.Object, object_delta: Matrix | None, calibration: HumanoidCalibration,
    translated: set[str], extra: set[str], fold_limb_twist: bool, helpers: dict[str, tuple[str, str]], *,
    include_ik_goals: bool = True,
) -> tuple[LocalPose, dict[str, tuple[Vec3, Quat]] | None]:
    mapped, serial, parent_rotation = _visual_world_pose(arm, object_delta, calibration, helpers, fold_limb_twist)
    effective = resolve_effective_limb_rotations(
        calibration, {human: q for human, (_, q) in mapped.items()},
        serial_helpers_unity=serial, fold_limb_twist=fold_limb_twist,
    )
    return _visual_pose_to_local(
        arm, calibration, translated, extra, fold_limb_twist, helpers, mapped, effective,
        parent_rotation, include_ik_goals,
    )


def _visual_pose_to_local(
    arm: bpy.types.Object, calibration: HumanoidCalibration, translated: set[str], extra: set[str],
    fold_limb_twist: bool, helpers: dict[str, tuple[str, str]], mapped: dict[str, tuple[Vec3, Quat]],
    effective: dict[str, Quat], parent_rotation: Callable[[str], Quat], include_ik_goals: bool,
) -> tuple[LocalPose, dict[str, tuple[Vec3, Quat]] | None]:
    local = {}
    for human, bone in calibration.bones.items():
        if bone.rig_bone in extra:
            continue
        position = None
        pb = arm.pose.bones[bone.rig_bone]
        if human == 'Hips':
            parent_q = calibration.hips_parent_q
            offset = tuple(v - o for v, o in zip(mapped[human][0], calibration.hips_parent_pos))
            position = rotate_vector(quat_conjugate(parent_q), offset)
        elif bone.parent_human_bone is not None:
            parent_q = quat_mul(effective[bone.parent_human_bone], bone.parent_rest_offset_q)
            if human in helpers and not fold_limb_twist:
                parent_q = parent_rotation(human)
            if human in translated:
                position = blender_pos_to_unity(
                    tuple(pb.parent.matrix.inverted_safe() @ pb.matrix.translation)
                )
        else:
            parent_q = parent_rotation(human)
        local[bone.rig_bone] = (
            position,
            quat_normalize(quat_mul(quat_conjugate(parent_q), effective[human])),
        )
    return local, {
        goal: mapped[goal] for goal in IK_GOALS if goal in mapped
    } if include_ik_goals else None


_VisualMotion = dict[tuple[str, int], list[float]]


def _encode_motion_tracks(
    visual_motion: _VisualMotion,
    fcurves: FCurves,
    grid: ExportGrid,
    rate: float,
    start: float,
) -> list[FloatTrack]:
    tracks = []
    for prefix, axes in MOTION_CHANNELS.items():
        for index, axis in enumerate(axes):
            if (prefix, index) in visual_motion:
                keys = encode_scalar(grid, visual_motion[prefix, index], rate, start)
            elif curve := fcurves.get((f'["unity_anim_{prefix}"]', index)):
                keys = blender_bezier_to_unity_keyframes(read_fcurve_bezier(curve), rate, start)
            else:
                continue
            tracks.append(FloatTrack('', f'{prefix}.{axis}', 95, keys))
    return tracks


def export_humanoid_clip(
    action: bpy.types.Action,
    armature_obj: bpy.types.Object,
    *,
    bone_map: dict[str, str] | None = None,
    human_description: HumanDescription | None = None,
    auto_tpose: bool = True,
    sample_rate: float | None = None,
    frame_start: float = 1.0,
    include_extra_transforms: bool = True,
    include_blendshapes: bool = True,
    include_live_shapekeys: bool = True,
    include_armature_prefix: bool = True,
    include_ik_goals: bool = True,
    has_translation_dof: bool = False,
    warn: Callable[[Message], None] | None = None,
    evaluation_mode: str = 'AUTO',
    fold_limb_twist: bool = True,
    translation_dof_override: bool | None = None,
) -> AnimClipIR:
    """Export a single Action as muscle and root curves, plus optional hybrid tracks."""
    rate = action_rate(action, sample_rate)
    validate_rate(rate)
    frame_start = export_origin(action, frame_start)
    ensure_armature_pose(armature_obj)
    rig = inspect_armature(armature_obj)
    calibration, local_rest = calibrate_rig(rig, armature_obj, bone_map, human_description, auto_tpose)
    fcurves = slot_fcurves(action, object_slot_for_export(action, armature_obj, meshes=rig.meshes.values()))
    extra = set(action.get(_EXTRA_MAPPED, ()))
    translated = set(action.get(_TRANSLATED, ()))
    use_tdof = has_translation_dof or calibration.has_translation_dof
    if translation_dof_override is not None:
        use_tdof = translation_dof_override
    if use_tdof:
        translated.update(TDOF_BONES)
    if 'UpperChest' in translated and 'UpperChest' not in calibration.bones:
        translated.discard('UpperChest')
        (warn or logging.getLogger(__name__).warning)(
            Message('{name}: UpperChest is unmapped; omitting UpperChestTDOF channels', name=action.name)
        )
    motion = human_motion(armature_obj, calibration, fcurves, extra, translated)
    locations = {name for name, moved in motion.items() if any(moved.location)}
    pose = _HumanoidExportPose(calibration, extra, translated, set(motion), locations, include_ik_goals)
    clip = AnimClipIR(action.name, ClipType.HUMANOID, rate)
    visual = use_visual_export(evaluation_mode, armature_obj, rig, action) or (
        evaluation_mode == 'AUTO' and _has_armature_object_motion(armature_obj, fcurves)
    )
    visual_motion: _VisualMotion = {}
    if visual:
        rate = action_rate(action, None)
        validate_rate(rate)
        grid, samples, visual_motion = _sample_visual_humanoid(
            clip, action, armature_obj, rig, pose, fcurves, rate, frame_start,
            include_armature_prefix=include_armature_prefix,
            include_extra_transforms=include_extra_transforms, include_blendshapes=include_blendshapes,
            include_live_shapekeys=include_live_shapekeys,
            fold_limb_twist=fold_limb_twist,
        )
    else:
        warn_fcurve(armature_obj, action, warn)
        grid, samples = _sample_keyed_humanoid(armature_obj, pose, motion, local_rest)
        if include_extra_transforms:
            clip.transform_tracks = export_extra_transforms(
                rig, armature_obj, fcurves, rate, frame_start, include_armature_prefix,
                exclude=pose.mapped,
            )
        if include_blendshapes:
            is_active = bool(armature_obj.animation_data and armature_obj.animation_data.action == action)
            clip.float_tracks.extend(export_blendshapes(
                rig, action, rate, frame_start, is_active=is_active,
                include_live_shapekeys=include_live_shapekeys,
            ))
    human_tracks = encode_humanoid_curves(
        samples, pose.names, pose.locations, grid, rate, frame_start,
    )
    clip.float_tracks[:0] = human_tracks
    clip.float_tracks.extend(_encode_motion_tracks(visual_motion, fcurves, grid, rate, frame_start))
    restore_clip_metadata(
        action, clip, include_transforms=include_extra_transforms,
        include_blendshapes=include_blendshapes, include_ik_goals=include_ik_goals,
    )
    return clip


@dataclass(slots=True)
class _HumanoidExportPose:
    calibration: HumanoidCalibration
    extra: set[str]
    translated: set[str]
    names: set[str]
    locations: set[str]
    include_ik_goals: bool

    @property
    def mapped(self) -> set[str]:
        return set(self.calibration.rig_to_human) - self.extra

    def append_visual(self, samples: HumanoidSamples, pose: LocalPose, goals: dict[str, tuple[Vec3, Quat]] | None) -> None:
        samples.append(pose, goals)
        for name, (pos, q) in pose.items():
            bone = self.calibration.bones[self.calibration.rig_to_human[name]]
            if pos is not None and any(abs(a - b) > 1e-5 for a, b in zip(pos, bone.rest_local_pos)):
                self.locations.add(name)
            if 1.0 - abs(quat_dot(q, bone.rest_local_q)) > 1e-11 or name in self.locations:
                self.names.add(name)


def _sample_visual_humanoid(
    clip: AnimClipIR, action: bpy.types.Action, armature: bpy.types.Object, rig: RigInfo,
    pose: _HumanoidExportPose, fcurves: FCurves, fps: float, start: float, *,
    include_armature_prefix: bool, include_extra_transforms: bool, include_blendshapes: bool,
    fold_limb_twist: bool, include_live_shapekeys: bool,
) -> tuple[ExportGrid, HumanoidSamples, _VisualMotion]:
    calibration = pose.calibration
    visual_locations = {name for name in pose.mapped if calibration.rig_to_human[name] in pose.translated}
    samples = HumanoidSamples(
        calibration, pose.mapped, pose.locations | visual_locations, pose.include_ik_goals,
        visual=True,
    )
    links = twist_links(calibration)
    helpers = {
        child: (parent, helper.name)
        for parent, (child, _) in links.items()
        if (helper := armature.pose.bones[calibration.bone_map[child]].parent) is not None
        and helper.name != calibration.bone_map[parent]
    }
    blended = active_driver_channels(armature.animation_data)
    visual_motion: _VisualMotion = {}
    for prefix, axes in MOTION_CHANNELS.items():
        prop = 'unity_anim_' + prefix
        for index in range(len(axes)):
            if (f'["{prop}"]', index) in blended and prop in armature:
                visual_motion[prefix, index] = []

    reference: Mat4 | None = None
    reference_inverse: Matrix | None = None

    def sample(evaluated: bpy.types.Object) -> None:
        nonlocal reference, reference_inverse
        # Calibration is armature-local. Express all bones and IK goals in the first
        # sampled armature frame: W(first)^-1 @ W(t) @ pose, exactly pose for static rigs.
        world = mat4_from_bpy(evaluated.matrix_world)
        if reference_inverse is None:
            reference = world
            reference_inverse = evaluated.matrix_world.inverted_safe()
        delta = None if world == reference else reference_inverse @ evaluated.matrix_world
        local, goals = _visual_local_pose(
            evaluated, delta, calibration, pose.translated, pose.extra, fold_limb_twist, helpers,
            include_ik_goals=pose.include_ik_goals,
        )
        pose.append_visual(samples, local, goals)
        for (prefix, index), values in visual_motion.items():
            values.append(evaluated['unity_anim_' + prefix][index])

    grid = sample_visual_export(
        clip, action, armature, rig, include_armature_prefix, include_extra_transforms,
        include_blendshapes, frame_start=start, fps=fps, exclude=pose.mapped,
        sample_human=sample, include_live_shapekeys=include_live_shapekeys,
    )
    # Unity distributes twist downstream, so include the child's residual rotation.
    for parent, (child, share) in links.items():
        child_name = calibration.bone_map[child]
        if share < 1.0 and calibration.bone_map[parent] in pose.names and child_name not in pose.extra:
            pose.names.add(child_name)
    return grid, samples, visual_motion


def _sample_keyed_humanoid(
    armature: bpy.types.Object, pose: _HumanoidExportPose, motion: dict[str, BoneMotion],
    local_rest: dict[str, Mat4],
) -> tuple[ExportGrid, HumanoidSamples]:
    grid = ExportGrid.from_curves(
        curve for moved in motion.values() for curve in (*moved.rotation, *moved.location)
        if curve is not None
    )
    samples = HumanoidSamples(
        pose.calibration, pose.names, pose.locations, pose.include_ik_goals,
    )
    for frame in grid.probes:
        samples.append(sample_local_pose(armature, motion, pose.calibration, local_rest, frame))
    return grid, samples
