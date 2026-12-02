# SPDX-License-Identifier: GPL-3.0-or-later
"""Bidirectional Humanoid and hybrid clip sync with Blender slotted Actions."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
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
from ..core.humanoid.visual_pose import (
    resolve_effective_limb_rotations as _resolve_effective_limb_rotations,
    visual_rotation_quat,
)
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
    find_action_slot,
    read_fcurve_bezier,
    write_fcurve_bezier_bulk,
)
from ._clip_metadata import _MOTION, _RATE, _START, _TYPE, _restore_clip_metadata, _store_clip_metadata
from ._curve_export import _ExportGrid, _ExportOptions, _STANDARD_EXPORT
from ._curve_import import (
    _ImportCurves, _PoseChannels, _target_rotation_channel, _validate_import_timing,
    _write_import_curves,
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
from .rig_inspector import inspect_armature

_EXTRA_MAPPED = "unity_anim_clip_extra_mapped"
_TRANSLATED = "unity_anim_clip_translated_human_bones"
_IDENTITY = (1.0, 0.0, 0.0, 0.0)


@dataclass(slots=True)
class _PoseImport:
    """Additional inputs, rig bones and an optional correction to the forward solve."""

    channels: set[str]
    bones: set[str]
    correct: Callable[[_LocalPose, Mapping[str, float], set[str]], None] | None = None


_PoseImportFactory = Callable[[HumanoidCalibration, list[FloatTrack]], _PoseImport]


def _humanoid_tracks(clip: AnimClipIR, goals: set[str]) -> dict[str, FloatTrack]:
    tracks = {
        track.attribute: track
        for track in clip.float_tracks
        if track.keyframes
        and is_humanoid_float_track(track)
        and (
            track.attribute in MUSCLE_BY_NAME
            or track.attribute in TDOF_CHANNELS
            or is_humanoid_root(track.attribute)
            or track.attribute in goals
        )
    }
    prefixes = {'Root', *(name.split('Q.', 1)[0] for name in goals if 'Q.' in name)}
    for prefix in prefixes:
        names = tuple(f'{prefix}Q.{axis}' for axis in 'xyzw')
        if all(name in tracks for name in names):
            aligned = _align_rotation_keys(tuple(tracks[name].keyframes for name in names))
            for name, keys in zip(names, aligned, strict=True):
                tracks[name] = replace(tracks[name], keyframes=keys)
    return tracks


def _driven_bones(tracks: dict[str, FloatTrack], calibration: HumanoidCalibration) -> set[str]:
    driven = {MUSCLE_BY_NAME[name].bone for name in tracks.keys() & MUSCLE_BY_NAME.keys()}
    if "UpperChest" in driven and not calibration.has_upper_chest:
        driven.add("Chest")
    if "Neck" in driven and not calibration.has_neck:
        driven.add("Head")
    if any(is_humanoid_root(name) for name in tracks):
        driven.add("Hips")
    translations = {
        TDOF_CHANNELS[name] for name in tracks.keys() & TDOF_CHANNELS.keys()
    } & calibration.bones.keys()
    if (
        driven.intersection(('Spine', 'Chest', 'UpperChest', 'LeftShoulder', 'RightShoulder'))
        or translations
    ):
        driven.add('Hips')
    driven.update(translations)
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


def _import_humanoid_curves(
    tracks: dict[str, FloatTrack],
    driven: set[str],
    armature_obj: bpy.types.Object,
    bag: bpy.types.ActionChannelbag,
    calibration: HumanoidCalibration,
    local_rest: dict[str, Mat4],
    rate: float,
    start: float,
    dense_rate: float | None,
    pose_import: _PoseImport,
    *,
    assign: bool,
    options: _ImportCurves,
) -> set[str]:
    outputs = driven | pose_import.bones
    if not outputs:
        return set()
    include_root = calibration.bone_map['Hips'] in driven or bool(pose_import.bones)
    # The forward solve consumes muscles for every driven bone, including twist
    # children, plus the optional muscles folded into Chest or Head.
    humans = {calibration.rig_to_human[name] for name in driven}
    humans.update(
        source
        for target, source in (('Chest', 'UpperChest'), ('Head', 'Neck'))
        if target in humans and source not in calibration.bones
    )
    tracks = {
        name: track
        for name, track in tracks.items()
        if (
            ((spec := MUSCLE_BY_NAME.get(name)) is not None and spec.bone in humans)
            or (name in TDOF_CHANNELS and calibration.bone_map.get(TDOF_CHANNELS[name]) in driven)
            or (include_root and is_humanoid_root(name))
            or name in pose_import.channels
        )
    }
    has_root_t = any(name in tracks for name in _ROOT_T)
    has_root_q = any(name in tracks for name in _ROOT_Q)
    inverse_rest = {name: mat4_inv_trs(local_rest[name]) for name in outputs}
    bones = {name: calibration.bones[calibration.rig_to_human[name]] for name in outputs}
    paths = {}
    euler_orders = {}
    for name in sorted(outputs):
        bone = armature_obj.pose.bones[name]
        mode = options.target_mode(bone, assign)
        channel, order = _target_rotation_channel(mode)
        if assign:
            bone.rotation_mode = mode
        rotation_path = bone.path_from_id(channel)
        paths[name] = (rotation_path, bone.path_from_id('location'), channel, order)
        if channel == 'rotation_euler':
            euler_orders[rotation_path] = order

    @lru_cache(maxsize=512)
    def sample_pose(time: float) -> _PoseChannels:
        values = {name: sample_human_track(track, time, dense_rate) for name, track in tracks.items()}
        root_t = cast(Vec3, tuple(values.get(name, 0.0) for name in _ROOT_T)) if has_root_t else None
        root_q = (
            cast(Quat, tuple(values.get(f'RootQ.{axis}', float(axis == 'w')) for axis in 'wxyz'))
            if has_root_q
            else None
        )
        solved = solve_humanoid_frame_forward(
            values, root_t, root_q, calibration, active_bones=driven, include_root=include_root
        )
        if pose_import.correct is not None:
            pose_import.correct(solved, values, driven)
        pose = {}
        for name, (rotation_path, location_path, channel, order) in paths.items():
            rest_q = bones[name].rest_local_q
            position, quat = solved.get(name, (None, rest_q))
            orientation = unity_quat_to_blender(quat_normalize(quat_mul(quat_conjugate(rest_q), quat)))
            pose[rotation_path] = options.rotation_values(orientation, channel, order)
            if position is not None:
                pose[location_path] = unity_pos_to_blender(
                    _transform_position(inverse_rest[name], position)
                )
        return pose

    options.write_pose(
        bag,
        [track.keyframes for track in tracks.values()],
        rate,
        start,
        sample_pose,
        dense_rate=dense_rate,
        euler_orders=euler_orders,
        bake=_write_import_curves,
    )
    return set(tracks)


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
    options = _ImportCurves()
    return _import_humanoid_clip(
        clip,
        armature_obj,
        bone_map=bone_map,
        human_description=human_description,
        auto_tpose=auto_tpose,
        fps=fps,
        frame_start=frame_start,
        action_name=action_name,
        assign=assign,
        has_translation_dof=has_translation_dof,
        options=options,
        driven_options=options,
        assign_driven=True,
    )


def _import_humanoid_clip(
    clip: AnimClipIR,
    armature_obj: bpy.types.Object,
    *,
    bone_map: dict[str, str] | None,
    human_description: HumanDescription | None,
    auto_tpose: bool,
    fps: float | None,
    frame_start: float,
    action_name: str | None,
    assign: bool,
    has_translation_dof: bool,
    options: _ImportCurves,
    driven_options: _ImportCurves,
    assign_driven: bool,
    prepare_pose: _PoseImportFactory | None = None,
) -> bpy.types.Action:
    if clip.clip_type is not ClipType.HUMANOID:
        raise ValueError("Expected a Humanoid clip")
    rate = clip.sample_rate if fps is None else fps
    _validate_rate(rate)
    _validate_import_timing(clip, rate, frame_start)
    ensure_armature_pose(armature_obj)
    rig = inspect_armature(armature_obj)
    calibration, local_rest = _calibrate(rig, armature_obj, bone_map, human_description, auto_tpose)
    calibration.has_translation_dof |= has_translation_dof
    valid_humanoid = [
        track for track in clip.float_tracks if track.keyframes and is_humanoid_float_track(track)
    ]
    pose_import = (
        prepare_pose(calibration, valid_humanoid) if prepare_pose else _PoseImport(set(), set())
    )
    tracks = _humanoid_tracks(clip, pose_import.channels)
    driven = _driven_bones(tracks, calibration)
    with staged_import_action(action_name or clip.name, armature_obj) as (action, bindings, rollback):
        action[_RATE] = rate
        action[_START] = frame_start
        action[_TYPE] = ClipType.HUMANOID.value
        translated = {TDOF_CHANNELS[name] for name in tracks.keys() & TDOF_CHANNELS.keys()}
        if calibration.has_translation_dof:
            translated.update(human for human in TDOF_BONES if calibration.bone_map.get(human) in driven)
        if translated:
            action[_TRANSLATED] = dict.fromkeys(translated, True)
        slot, bag = ensure_slot_channelbag(action, 'OBJECT', armature_obj.name)
        if assign:
            bindings[armature_obj] = slot
        explicit = {track.attribute: track for track in valid_humanoid}
        consumed_names: set[str] = set()
        for prefix, axes in _MOTION.items():
            names = tuple(f'{prefix}.{axis}' for axis in axes)
            channels = tuple(explicit[name].keyframes if name in explicit else [] for name in names)
            if not any(channels):
                continue
            if prefix == 'MotionQ' and all(channels):
                channels = _align_rotation_keys(channels) or channels
            prop = 'unity_anim_' + prefix
            if prop not in armature_obj:
                armature_obj[prop] = [float(axis == 'w') for axis in axes]
                rollback.callback(armature_obj.__delitem__, prop)
            for index, keys in enumerate(channels):
                if keys:
                    consumed_names.add(names[index])
                    write_fcurve_bezier_bulk(
                        bag, f'["{prop}"]', index, unity_keyframes_to_blender_bezier(keys, rate, frame_start)
                    )
        consumed_names.update(_import_humanoid_curves(
            tracks,
            driven,
            armature_obj,
            bag,
            calibration,
            local_rest,
            rate,
            frame_start,
            None if clip.use_high_quality_curve else clip.sample_rate,
            pose_import,
            assign=assign_driven,
            options=driven_options,
        ))
        driven.update(pose_import.bones)
        consumed_floats = {id(explicit[name]) for name in consumed_names}
        unmatched_transforms: list[TransformTrack] = []
        extra = _import_extra_transforms(
            clip,
            armature_obj,
            rig,
            bag,
            rate,
            frame_start,
            exclude=driven,
            assign=assign,
            options=options,
            consumed_floats=consumed_floats,
            unmatched_transforms=unmatched_transforms,
        )
        if mapped_extras := extra.intersection(calibration.rig_to_human):
            action[_EXTRA_MAPPED] = {name: True for name in mapped_extras}
        _import_blendshapes(
            clip, rig, action, rate, frame_start, bindings if assign else None,
            consumed_floats=consumed_floats, options=options
        )
        _store_clip_metadata(
            action, clip, exclude_float_ids=consumed_floats, passthrough_transforms=unmatched_transforms
        )
    return action


def resolve_effective_limb_rotations(
    calibration: HumanoidCalibration,
    mapped_world_unity: dict[str, Quat],
    *,
    serial_helpers_unity: Mapping[str, Quat] | None = None,
    non_mapped_parent_unity: Callable[[str], Quat] | None = None,
    fold_limb_twist: bool = True,
) -> dict[str, Quat]:
    """Resolve visual limb rotations with the configured export behavior."""
    return _resolve_effective_limb_rotations(
        calibration,
        mapped_world_unity,
        serial_helpers_unity=serial_helpers_unity,
        non_mapped_parent_unity=non_mapped_parent_unity,
        fold_limb_twist=fold_limb_twist,
    )


def _visual_local_pose(
    arm: bpy.types.Object,
    calibration: HumanoidCalibration,
    translated: set[str],
    extra: set[str],
    fold_limb_twist: bool,
    helpers: dict[str, tuple[str, str]],
    *,
    include_ik_goals: bool = True,
) -> tuple[_LocalPose, dict[str, tuple[Vec3, Quat]] | None]:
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

    effective = resolve_effective_limb_rotations(
        calibration,
        {human: q for human, (_, q) in mapped.items()},
        serial_helpers_unity={
            parent: world_pose(bones[helper])[1] for parent, helper in helpers.values()
        }
        if fold_limb_twist
        else None,
        non_mapped_parent_unity=non_mapped_parent,
        fold_limb_twist=fold_limb_twist,
    )

    local = {}
    for human, bone in calibration.bones.items():
        if bone.rig_bone in extra:
            continue
        position = None
        pb = bones[bone.rig_bone]
        if human == 'Hips':
            parent_q = calibration.hips_parent_q
            offset = tuple(v - o for v, o in zip(mapped[human][0], calibration.hips_parent_pos))
            position = _rotate(quat_conjugate(parent_q), offset)
        elif bone.parent_human_bone is not None:
            parent_q = quat_mul(effective[bone.parent_human_bone], bone.parent_rest_offset_q)
            if human in helpers and not fold_limb_twist:
                parent_q = world_pose(pb.parent)[1]
            if human in translated:
                position = blender_pos_to_unity(
                    tuple(pb.parent.matrix.inverted_safe() @ pb.matrix.translation)
                )
        else:
            parent_q = non_mapped_parent(human)
        local[bone.rig_bone] = (
            position,
            quat_normalize(quat_mul(quat_conjugate(parent_q), effective[human])),
        )
    return local, {
        goal: mapped[goal] for goal in IK_GOALS if goal in mapped
    } if include_ik_goals else None


_VisualMotion = dict[tuple[str, int], list[float]]
_MotionEncoder = Callable[[_VisualMotion, _FCurves, _ExportGrid, float, float], list[FloatTrack]]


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
        options=_STANDARD_EXPORT,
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
    encode_motion: _MotionEncoder = _encode_motion_tracks,
) -> tuple[AnimClipIR, float, float, bool]:
    rate = _action_rate(action, sample_rate)
    _validate_rate(rate)
    rig = inspect_armature(armature_obj)
    calibration, local_rest = _calibrate(rig, armature_obj, bone_map, human_description, auto_tpose)
    fcurves = _slot_fcurves(action, find_action_slot(action, armature_obj, 'OBJECT'))
    extra = set(action.get(_EXTRA_MAPPED, ()))
    translated = set(action.get(_TRANSLATED, ()))
    if has_translation_dof or calibration.has_translation_dof:
        translated.update(TDOF_BONES)
    if translated and 'UpperChest' not in calibration.bones:
        translated.discard('UpperChest')
        (warn or logging.getLogger(__name__).warning)(
            Message('{name}: UpperChest is unmapped; omitting UpperChestTDOF channels', name=action.name)
        )
    motion = _human_motion(armature_obj, calibration, fcurves, extra, translated)
    clip = AnimClipIR(action.name, ClipType.HUMANOID, rate)
    visual = _use_visual_export(evaluation_mode, armature_obj, rig)
    if not visual:
        options.warn_fcurve(armature_obj, action, warn)
    names = set(motion)
    locations = {name for name, moved in motion.items() if any(moved.location)}
    exclude = set(calibration.rig_to_human) - extra
    visual_motion: _VisualMotion = {}
    if visual:
        visual_locations = {name for name in exclude if calibration.rig_to_human[name] in translated}
        samples = _HumanoidSamples(
            calibration,
            exclude,
            locations | visual_locations,
            include_ik_goals,
            visual=True,
            solve_goal=get_ik_goal_tq,
        )
        links = _twist_links(calibration)
        helpers = {
            child: (parent, helper.name)
            for parent, (child, _) in links.items()
            if (helper := armature_obj.pose.bones[calibration.bone_map[child]].parent) is not None
            and helper.name != calibration.bone_map[parent]
        }
        blended = options.visual_channels(armature_obj.animation_data, fcurves, include_action=False)
        for prefix, axes in _MOTION.items():
            for index in range(len(axes)):
                prop = 'unity_anim_' + prefix
                if (f'["{prop}"]', index) in blended and prop in armature_obj:
                    visual_motion[prefix, index] = []

        def sample(evaluated: bpy.types.Object) -> None:
            pose, goal_pose = _visual_local_pose(
                evaluated,
                calibration,
                translated,
                extra,
                fold_limb_twist,
                helpers,
                include_ik_goals=include_ik_goals,
            )
            samples.append(pose, goal_pose)
            for (prefix, index), values in visual_motion.items():
                values.append(evaluated['unity_anim_' + prefix][index])
            for name, (pos, q) in pose.items():
                bone = calibration.bones[calibration.rig_to_human[name]]
                if pos is not None and any(abs(a - b) > 1e-5 for a, b in zip(pos, bone.rest_local_pos)):
                    locations.add(name)
                if 1.0 - abs(quat_dot(q, bone.rest_local_q)) > 1e-11 or name in locations:
                    names.add(name)

        grid, frame_start = _sample_visual_export(
            clip,
            action,
            armature_obj,
            rig,
            include_armature_prefix,
            include_extra_transforms,
            include_blendshapes,
            exclude=exclude,
            sample_human=sample,
            options=options,
        )
        # Unity distributes twist downstream. Encode the child's residual even if its own local is at rest.
        for parent, (child, share) in links.items():
            if (
                share < 1.0
                and calibration.bone_map[parent] in names
                and calibration.bone_map[child] not in extra
            ):
                names.add(calibration.bone_map[child])
        rate = _action_rate(action, None)
    else:
        grid = _ExportGrid.from_curves(
            curve
            for moved in motion.values()
            for curve in (*moved.rotation, *moved.location)
            if curve is not None
        )
        samples = _HumanoidSamples(
            calibration, names, locations, include_ik_goals, solve_goal=get_ik_goal_tq
        )
        for frame in grid.probes:
            samples.append(_sample_local_pose(armature_obj, motion, calibration, local_rest, frame))
    clip.float_tracks.extend(
        _encode_humanoid_curves(samples, names, locations, grid, rate, frame_start, options=options)
    )
    clip.float_tracks.extend(encode_motion(visual_motion, fcurves, grid, rate, frame_start))
    if include_extra_transforms and not visual:
        clip.transform_tracks = _export_extra_transforms(
            rig,
            armature_obj,
            fcurves,
            rate,
            frame_start,
            include_armature_prefix,
            exclude=exclude,
            options=options,
        )
    if include_blendshapes and not visual:
        armature_action = armature_obj.animation_data.action if armature_obj.animation_data else None
        clip.float_tracks.extend(_export_blendshapes(
            rig, action, rate, frame_start, armature_action=armature_action, options=options
        ))
    _restore_clip_metadata(
        action,
        clip,
        include_transforms=include_extra_transforms,
        include_blendshapes=include_blendshapes,
        include_ik_goals=include_ik_goals,
    )
    return clip, frame_start, rate, visual
