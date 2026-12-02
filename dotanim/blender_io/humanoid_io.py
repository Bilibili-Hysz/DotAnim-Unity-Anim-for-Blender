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

from ._humanoid_calibration import (
    _AVATAR_DESCRIPTION as _AVATAR_DESCRIPTION,
    _FOOT_LENGTHS as _FOOT_LENGTHS,
    _calibrate,
    _stored_avatar_description as _stored_avatar_description,
    _transform_position as _transform_position,
)
from ._humanoid_samples import (
    _HumanoidSamples,
    _BoneMotion,
    _LocalPose,
    _ROOT_Q,
    _ROOT_T,
    _encode_humanoid_curves,
    _human_motion as _human_motion,
    _sample_local_pose as _sample_local_pose,
)
from ..core.humanoid import (
    IK_GOALS,
    MUSCLE_BY_NAME,
    TDOF_BONES,
    TDOF_CHANNELS,
    HumanDescription,
    HumanoidCalibration,
    get_ik_goal_tq,
    is_humanoid_root,
    solve_humanoid_frame_forward,
)
from ..core._yaml_bindings import is_humanoid_float_track
from ..core.i18n_catalog import Message
from ..core.ir import AnimClipIR, ClipType, FloatTrack, TransformTrack
from ..core.humanoid.calibration import _rotate
from ..core.humanoid.muscle_solver import _twist_links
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
from .action_io import (
    ensure_armature_pose,
    staged_import_action,
    ensure_slot_channelbag,
    object_slot_for_export,
    read_fcurve_bezier,
    write_fcurve_bezier_bulk,
)
from ._clip_metadata import (
    _MOTION, _RATE, _START, _TYPE, _export_origin, _restore_clip_metadata, _store_clip_metadata,
)
from ._curve_export import _ExportGrid, _ExportOptions, _DEFAULT_EXPORT
from ._curve_import import (
    _ImportCurves, _PoseChannels, _target_rotation_channel, _validate_import_timing,
)
from ._generic_tracks import (
    _align_rotation_keys, _export_blendshapes, _export_extra_transforms,
    _import_blendshapes, _import_extra_transforms,
)
from ._visual_binding import _FCurves, _slot_fcurves
from .generic_io import (
    _action_rate,
    _orthogonal_quaternion,
    _sample_visual_export,
    _uniform_rotation,
    _use_visual_export,
    _validate_rate,
)
from .rig_inspector import RigInfo, inspect_armature

_EXTRA_MAPPED = "unity_anim_clip_extra_mapped"
_TRANSLATED = "unity_anim_clip_translated_human_bones"
_IDENTITY = (1.0, 0.0, 0.0, 0.0)


def _align_humanoid_rotations(tracks: dict[str, FloatTrack]) -> None:
    prefixes = {name.removesuffix('Q.w') for name in tracks if name.endswith('Q.w')}
    for prefix in prefixes:
        names = tuple(f'{prefix}Q.{axis}' for axis in 'xyzw')
        if all(name in tracks for name in names):
            aligned = _align_rotation_keys(tuple(tracks[name].keyframes for name in names))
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
        or any(name in tracks for name in _ROOT_Q)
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

    def solve(self, values: dict[str, float]) -> _LocalPose:
        return _solve_humanoid_pose(values, self.calibration, self.outputs, include_root=self.include_root)


def _solve_humanoid_pose(
    values: dict[str, float], calibration: HumanoidCalibration, bones: set[str], *, include_root: bool,
) -> _LocalPose:
    root_t = None
    if any(name in values for name in _ROOT_T):
        root_t = cast(Vec3, tuple(values.get(name, 0.0) for name in _ROOT_T))
    root_q = None
    if any(name in values for name in _ROOT_Q):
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
    if any(name in tracks for name in _ROOT_T) or translations:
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
    options: _ImportCurves,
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
        mode = options.target_mode(bone, assign)
        channel, order = _target_rotation_channel(mode)
        rotation_path = None
        if name in pose_import.rotations:
            if assign:
                bone.rotation_mode = mode
            rotation_path = bone.path_from_id(channel)
            if channel == 'rotation_euler':
                euler_orders[rotation_path] = order
        paths[name] = (rotation_path, bone.path_from_id('location'), channel, order)

    @lru_cache(maxsize=512)
    def sample_pose(time: float) -> _PoseChannels:
        values = {
            name: sample_human_track(track, time, dense_rate)
            for name, track in pose_import.tracks.items()
        }
        solved = pose_import.solve(values)
        pose: _PoseChannels = {}
        for name, (rotation_path, location_path, channel, order) in paths.items():
            rest_q = bones[name].rest_local_q
            position, quat = solved.get(name, (None, rest_q))
            if rotation_path is not None:
                delta = quat_normalize(quat_mul(quat_conjugate(rest_q), quat))
                pose[rotation_path] = options.rotation_values(unity_quat_to_blender(delta), channel, order)
            if position is not None:
                pose[location_path] = unity_pos_to_blender(_transform_position(inverse_rest[name], position))
        return pose

    options.write_pose(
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
    rate, rig, calibration, local_rest = _humanoid_import_setup(
        clip, armature_obj, bone_map, human_description, auto_tpose, fps, frame_start,
        has_translation_dof,
    )
    pose = _prepare_humanoid_pose(clip, calibration, local_rest)
    options = _ImportCurves()
    return _write_humanoid_action(
        clip, armature_obj, rig, pose, rate, frame_start, action_name, assign,
        options=options, driven_options=options, assign_driven=assign,
    )


def _humanoid_import_setup(
    clip: AnimClipIR, armature: bpy.types.Object, bone_map: dict[str, str] | None,
    description: HumanDescription | None, auto_tpose: bool, fps: float | None,
    start: float, has_translation_dof: bool,
) -> tuple[float, RigInfo, HumanoidCalibration, dict[str, Mat4]]:
    if clip.clip_type is not ClipType.HUMANOID:
        raise ValueError('Expected a Humanoid clip')
    rate = clip.sample_rate if fps is None else fps
    _validate_rate(rate)
    _validate_import_timing(clip, rate, start)
    ensure_armature_pose(armature)
    rig = inspect_armature(armature)
    calibration, local_rest = _calibrate(rig, armature, bone_map, description, auto_tpose)
    calibration.has_translation_dof |= has_translation_dof
    return rate, rig, calibration, local_rest


def _import_motion_curves(
    armature: bpy.types.Object, bag: bpy.types.ActionChannelbag, explicit: dict[str, FloatTrack],
    rate: float, start: float, rollback: ExitStack,
) -> set[str]:
    consumed = set()
    for prefix, axes in _MOTION.items():
        names = tuple(f'{prefix}.{axis}' for axis in axes)
        channels = tuple(explicit[name].keyframes if name in explicit else [] for name in names)
        if not any(channels):
            continue
        if prefix == 'MotionQ' and all(channels):
            channels = _align_rotation_keys(channels) or channels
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


def _write_humanoid_action(
    clip: AnimClipIR, armature: bpy.types.Object, rig: RigInfo, pose: _HumanoidPoseImport,
    rate: float, start: float, action_name: str | None, assign: bool, *,
    options: _ImportCurves, driven_options: _ImportCurves, assign_driven: bool,
) -> bpy.types.Action:
    calibration = pose.calibration
    explicit = {
        track.attribute: track for track in clip.float_tracks
        if track.keyframes and is_humanoid_float_track(track)
    }
    with staged_import_action(action_name or clip.name, armature) as (action, bindings, rollback):
        action[_RATE], action[_START], action[_TYPE] = rate, start, ClipType.HUMANOID.value
        translated = {TDOF_CHANNELS[name] for name in explicit.keys() & TDOF_CHANNELS.keys()}
        if calibration.has_translation_dof:
            translated.update(human for human in TDOF_BONES if calibration.bone_map.get(human) in pose.outputs)
        if translated:
            action[_TRANSLATED] = dict.fromkeys(translated, True)
        slot, bag = ensure_slot_channelbag(action, 'OBJECT', armature.name)
        if assign:
            bindings[armature] = slot
        consumed = _import_motion_curves(armature, bag, explicit, rate, start, rollback)
        dense_rate = None if clip.use_high_quality_curve else clip.sample_rate
        _import_humanoid_curves(
            pose, armature, bag, rate, start, dense_rate, assign=assign_driven, options=driven_options,
        )
        consumed_floats = {id(explicit[name]) for name in consumed | pose.tracks.keys()}
        unmatched_transforms: list[TransformTrack] = []
        extra = _import_extra_transforms(
            clip, armature, rig, bag, rate, start, exclude=pose.outputs, assign=assign,
            options=options, consumed_floats=consumed_floats, unmatched_transforms=unmatched_transforms,
        )
        if mapped_extras := extra.intersection(calibration.rig_to_human):
            action[_EXTRA_MAPPED] = dict.fromkeys(mapped_extras, True)
        _import_blendshapes(
            clip, rig, action, rate, start, bindings if assign else None,
            consumed_floats=consumed_floats, options=options,
        )
        _store_clip_metadata(
            action, clip, exclude_float_ids=consumed_floats, passthrough_transforms=unmatched_transforms,
        )
    return action


def _visual_world_pose(
    arm: bpy.types.Object, calibration: HumanoidCalibration,
    helpers: dict[str, tuple[str, str]], fold_limb_twist: bool,
) -> tuple[dict[str, tuple[Vec3, Quat]], dict[str, Quat], Callable[[str], Quat]]:
    world: dict[str, tuple[Vec3, Quat]] = {}

    def world_pose(pb: bpy.types.PoseBone) -> tuple[Vec3, Quat]:
        if pb.name not in world:
            matrix = arm.matrix_world @ pb.matrix
            uniform = _uniform_rotation(matrix)
            q = _orthogonal_quaternion(*uniform) if uniform is not None else visual_rotation_quat(matrix)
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
    arm: bpy.types.Object, calibration: HumanoidCalibration, translated: set[str], extra: set[str],
    fold_limb_twist: bool, helpers: dict[str, tuple[str, str]], *, include_ik_goals: bool = True,
) -> tuple[_LocalPose, dict[str, tuple[Vec3, Quat]] | None]:
    mapped, serial, parent_rotation = _visual_world_pose(arm, calibration, helpers, fold_limb_twist)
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
) -> tuple[_LocalPose, dict[str, tuple[Vec3, Quat]] | None]:
    local = {}
    for human, bone in calibration.bones.items():
        if bone.rig_bone in extra:
            continue
        position = None
        pb = arm.pose.bones[bone.rig_bone]
        if human == 'Hips':
            parent_q = calibration.hips_parent_q
            offset = tuple(v - o for v, o in zip(mapped[human][0], calibration.hips_parent_pos))
            position = _rotate(quat_conjugate(parent_q), offset)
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
    fcurves: _FCurves,
    grid: _ExportGrid,
    rate: float,
    start: float,
) -> list[FloatTrack]:
    tracks = []
    for prefix, axes in _MOTION.items():
        for index, axis in enumerate(axes):
            if (prefix, index) in visual_motion:
                keys = grid.keys(visual_motion[prefix, index], rate, start)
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
    include_armature_prefix: bool = True,
    include_ik_goals: bool = True,
    has_translation_dof: bool = False,
    warn: Callable[[str], None] | None = None,
    evaluation_mode: str = 'AUTO',
    fold_limb_twist: bool = True,
) -> AnimClipIR:
    """Export a single Action as muscle and root curves, plus optional hybrid tracks."""
    clip, _, _, _ = _export_humanoid_clip(
        action,
        armature_obj,
        bone_map=bone_map,
        human_description=human_description,
        auto_tpose=auto_tpose,
        sample_rate=sample_rate,
        frame_start=frame_start,
        include_extra_transforms=include_extra_transforms,
        include_blendshapes=include_blendshapes,
        include_armature_prefix=include_armature_prefix,
        include_ik_goals=include_ik_goals,
        has_translation_dof=has_translation_dof,
        warn=warn,
        evaluation_mode=evaluation_mode,
        fold_limb_twist=fold_limb_twist,
        options=_DEFAULT_EXPORT,
    )
    return clip


def _export_humanoid_clip(
    action: bpy.types.Action,
    armature_obj: bpy.types.Object,
    *,
    bone_map: dict[str, str] | None,
    human_description: HumanDescription | None,
    auto_tpose: bool,
    sample_rate: float | None,
    frame_start: float,
    include_extra_transforms: bool,
    include_blendshapes: bool,
    include_armature_prefix: bool,
    include_ik_goals: bool,
    has_translation_dof: bool,
    warn: Callable[[str], None] | None,
    evaluation_mode: str,
    fold_limb_twist: bool,
    options: _ExportOptions,
) -> tuple[AnimClipIR, float, float, bool]:
    export = _sample_humanoid_export(
        action, armature_obj, bone_map=bone_map, human_description=human_description,
        auto_tpose=auto_tpose, sample_rate=sample_rate, frame_start=frame_start,
        include_extra_transforms=include_extra_transforms, include_blendshapes=include_blendshapes,
        include_armature_prefix=include_armature_prefix, include_ik_goals=include_ik_goals,
        has_translation_dof=has_translation_dof, warn=warn, evaluation_mode=evaluation_mode,
        fold_limb_twist=fold_limb_twist, options=options,
    )
    return export.finish(_encode_motion_tracks(
        export.visual_motion, export.fcurves, export.grid, export.fps, export.start,
    ))


@dataclass(slots=True)
class _HumanoidExport:
    clip: AnimClipIR
    action: bpy.types.Action
    fcurves: _FCurves
    grid: _ExportGrid
    visual_motion: _VisualMotion
    fps: float
    start: float
    visual: bool
    include_transforms: bool
    include_blendshapes: bool
    include_ik_goals: bool
    cropped: bool

    def finish(self, motion: list[FloatTrack]) -> tuple[AnimClipIR, float, float, bool]:
        self.clip.float_tracks.extend(motion)
        _restore_clip_metadata(
            self.action, self.clip, include_transforms=self.include_transforms,
            include_blendshapes=self.include_blendshapes, include_ik_goals=self.include_ik_goals,
            extend_stop_time=not self.cropped,
        )
        return self.clip, self.start, self.fps, self.visual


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

    def append_visual(self, samples: _HumanoidSamples, pose: _LocalPose, goals: dict[str, tuple[Vec3, Quat]] | None) -> None:
        samples.append(pose, goals)
        for name, (pos, q) in pose.items():
            bone = self.calibration.bones[self.calibration.rig_to_human[name]]
            if pos is not None and any(abs(a - b) > 1e-5 for a, b in zip(pos, bone.rest_local_pos)):
                self.locations.add(name)
            if 1.0 - abs(quat_dot(q, bone.rest_local_q)) > 1e-11 or name in self.locations:
                self.names.add(name)


def _sample_visual_humanoid(
    clip: AnimClipIR, action: bpy.types.Action, armature: bpy.types.Object, rig: RigInfo,
    pose: _HumanoidExportPose, fcurves: _FCurves, fps: float, start: float, *,
    include_armature_prefix: bool, include_extra_transforms: bool, include_blendshapes: bool,
    fold_limb_twist: bool, options: _ExportOptions,
) -> tuple[_ExportGrid, _HumanoidSamples, _VisualMotion]:
    calibration = pose.calibration
    visual_locations = {name for name in pose.mapped if calibration.rig_to_human[name] in pose.translated}
    samples = _HumanoidSamples(
        calibration, pose.mapped, pose.locations | visual_locations, pose.include_ik_goals,
        visual=True, solve_goal=get_ik_goal_tq,
    )
    links = _twist_links(calibration)
    helpers = {
        child: (parent, helper.name)
        for parent, (child, _) in links.items()
        if (helper := armature.pose.bones[calibration.bone_map[child]].parent) is not None
        and helper.name != calibration.bone_map[parent]
    }
    blended = options.visual_channels(armature.animation_data, fcurves, include_action=False)
    visual_motion: _VisualMotion = {}
    for prefix, axes in _MOTION.items():
        prop = 'unity_anim_' + prefix
        for index in range(len(axes)):
            if (f'["{prop}"]', index) in blended and prop in armature:
                visual_motion[prefix, index] = []

    def sample(evaluated: bpy.types.Object) -> None:
        local, goals = _visual_local_pose(
            evaluated, calibration, pose.translated, pose.extra, fold_limb_twist, helpers,
            include_ik_goals=pose.include_ik_goals,
        )
        pose.append_visual(samples, local, goals)
        for (prefix, index), values in visual_motion.items():
            values.append(evaluated['unity_anim_' + prefix][index])

    grid = _sample_visual_export(
        clip, action, armature, rig, include_armature_prefix, include_extra_transforms,
        include_blendshapes, frame_start=start, fps=fps, exclude=pose.mapped,
        sample_human=sample, options=options,
    )
    # Unity distributes twist downstream, so include the child's residual rotation.
    for parent, (child, share) in links.items():
        child_name = calibration.bone_map[child]
        if share < 1.0 and calibration.bone_map[parent] in pose.names and child_name not in pose.extra:
            pose.names.add(child_name)
    return grid, samples, visual_motion


def _sample_keyed_humanoid(
    armature: bpy.types.Object, pose: _HumanoidExportPose, motion: dict[str, _BoneMotion],
    local_rest: dict[str, Mat4],
) -> tuple[_ExportGrid, _HumanoidSamples]:
    grid = _ExportGrid.from_curves(
        curve for moved in motion.values() for curve in (*moved.rotation, *moved.location)
        if curve is not None
    )
    samples = _HumanoidSamples(
        pose.calibration, pose.names, pose.locations, pose.include_ik_goals, solve_goal=get_ik_goal_tq,
    )
    for frame in grid.probes:
        samples.append(_sample_local_pose(armature, motion, pose.calibration, local_rest, frame))
    return grid, samples


def _sample_humanoid_export(
    action: bpy.types.Action,
    armature_obj: bpy.types.Object,
    *,
    bone_map: dict[str, str] | None,
    human_description: HumanDescription | None,
    auto_tpose: bool,
    sample_rate: float | None,
    frame_start: float,
    include_extra_transforms: bool,
    include_blendshapes: bool,
    include_armature_prefix: bool,
    include_ik_goals: bool,
    has_translation_dof: bool,
    warn: Callable[[str], None] | None,
    evaluation_mode: str,
    fold_limb_twist: bool,
    options: _ExportOptions,
) -> _HumanoidExport:
    rate = _action_rate(action, sample_rate)
    _validate_rate(rate)
    frame_start = _export_origin(action, frame_start)
    rig = inspect_armature(armature_obj)
    calibration, local_rest = _calibrate(rig, armature_obj, bone_map, human_description, auto_tpose)
    fcurves = _slot_fcurves(action, object_slot_for_export(action, armature_obj))
    extra = set(action.get(_EXTRA_MAPPED, ()))
    translated = set(action.get(_TRANSLATED, ()))
    if has_translation_dof or calibration.has_translation_dof:
        translated.update(TDOF_BONES)
    if 'UpperChest' in translated and 'UpperChest' not in calibration.bones:
        translated.discard('UpperChest')
        (warn or logging.getLogger(__name__).warning)(
            Message('{name}: UpperChest is unmapped; omitting UpperChestTDOF channels', name=action.name)
        )
    motion = _human_motion(armature_obj, calibration, fcurves, extra, translated)
    locations = {name for name, moved in motion.items() if any(moved.location)}
    pose = _HumanoidExportPose(calibration, extra, translated, set(motion), locations, include_ik_goals)
    clip = AnimClipIR(action.name, ClipType.HUMANOID, rate)
    visual = _use_visual_export(evaluation_mode, armature_obj, rig, action)
    visual_motion: _VisualMotion = {}
    if visual:
        rate = _action_rate(action, None)
        _validate_rate(rate)
        grid, samples, visual_motion = _sample_visual_humanoid(
            clip, action, armature_obj, rig, pose, fcurves, rate, frame_start,
            include_armature_prefix=include_armature_prefix,
            include_extra_transforms=include_extra_transforms, include_blendshapes=include_blendshapes,
            fold_limb_twist=fold_limb_twist, options=options,
        )
    else:
        options.warn_fcurve(armature_obj, action, warn)
        grid, samples = _sample_keyed_humanoid(armature_obj, pose, motion, local_rest)
        if include_extra_transforms:
            clip.transform_tracks = _export_extra_transforms(
                rig, armature_obj, fcurves, rate, frame_start, include_armature_prefix,
                exclude=pose.mapped, options=options,
            )
        if include_blendshapes:
            is_active = bool(armature_obj.animation_data and armature_obj.animation_data.action == action)
            clip.float_tracks.extend(_export_blendshapes(
                rig, action, rate, frame_start, options=options, is_active=is_active,
            ))
    human_tracks = _encode_humanoid_curves(
        samples, pose.names, pose.locations, grid, rate, frame_start, options=options,
    )
    clip.float_tracks[:0] = human_tracks
    return _HumanoidExport(
        clip, action, fcurves, grid, visual_motion, rate, frame_start, visual,
        include_extra_transforms, include_blendshapes, include_ik_goals, options.frame_range is not None,
    )
