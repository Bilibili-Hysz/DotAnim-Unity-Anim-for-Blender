# SPDX-License-Identifier: GPL-3.0-or-later
"""Bidirectional Humanoid and hybrid clip sync with Blender slotted Actions."""

from __future__ import annotations

import logging
from array import array
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import cast

import bpy

from ..core._edition import IS_PRO
from .namespace import rig_options
from ..core.humanoid import (
    HUMAN_BONES, IK_GOALS, MUSCLE_BY_NAME, MUSCLES, TDOF_BONES, TDOF_CHANNELS, HumanDescription, HumanLimit, HumanoidCalibration,
    auto_map_humanoid_bones, calibrate_humanoid_rig, get_ik_goal_tq, is_humanoid_root, posed_humanoid_world,
    solve_humanoid_frame_forward, solve_humanoid_frame_inverse,
)
from ..core._yaml_bindings import is_humanoid_float_track
from ..core.i18n_catalog import Message
from ..core.ir import AnimClipIR, ClipType, FloatTrack, TransformTrack
from ..core.humanoid.calibration import _rotate
from ..core.humanoid.muscle_solver import _carry, _child_twist, _twist_links, bone_local_quat_to_muscles
from ..core.humanoid.sampling import sample_human_track
from ..core.humanoid.visual_pose import fold_limb_twist_quats, visual_rotation_quat
from ..core.math_utils import (
    Mat4, Quat, Vec3, blender_mat4_to_unity, blender_pos_to_unity, blender_quat_to_unity,
    ensure_quat_continuity, mat4_inv_trs, mat4_mul, quat_conjugate, quat_dot, quat_mul, quat_normalize,
    unity_pos_to_blender, unity_quat_to_blender, unity_keyframes_to_blender_bezier, blender_bezier_to_unity_keyframes,
)
from .action_io import (assign_action_slot, create_slotted_action, ensure_slot_channelbag, find_action_slot,
                        read_fcurve_bezier, write_fcurve_bezier_bulk)
from .generic_io import (
    _ExportGrid, _FCurves, _RATE, _ROTATION_CHANNELS, _START, _TYPE, _action_rate, _align_rotation_keys, _basis_rotation,
    _active_nla_strips, _bone_channels, _evaluate_channels, _export_blendshapes, _export_extra_transforms, _nla_channels,
    _ImportCurves, _PoseChannels, _crop_export, _import_blendshapes, _import_extra_transforms, _rotation_channel,
    _rotation_from_quat, _target_rotation_channel,
    _orthogonal_quaternion, _uniform_rotation,
    _resolve_export_frame_range, _restore_clip_metadata, _sample_visual_export, _slot_fcurves, _store_clip_metadata,
    _use_visual_export, _validate_rate, _warn_fcurve_export, _write_import_curves, _write_pose_curves, _xyzw,
)
from .rig_inspector import RigInfo, estimate_rig_ground_y_unity, inspect_armature
from .rig_settings import get_stored_bone_map, hydrate_rig_profile

if IS_PRO:
    from ..core.humanoid import build_human_description_with_limits
    from ..core.humanoid.foot_lock import apply_limb_goals
    from ..core.humanoid.parallel_twist import rebalance_parallel_distal_twist

_ROOT_T = tuple(f"RootT.{axis}" for axis in "xyz")
_ROOT_Q = tuple(f"RootQ.{axis}" for axis in "xyzw")
_EXTRA_MAPPED = "unity_anim_clip_extra_mapped"
_TRANSLATED = "unity_anim_clip_translated_human_bones"
_FOOT_LENGTHS = 'unity_anim_clip_foot_lengths'
_AVATAR_DESCRIPTION = 'unity_anim_clip_avatar_description'
_MOTION = {'MotionT': 'xyz', 'MotionQ': 'wxyz'}
_IDENTITY = (1., 0., 0., 0.)
_Curves = tuple[bpy.types.FCurve | None, ...]


def _stored_avatar_description(armature_obj: bpy.types.Object) -> HumanDescription | None:
    settings = rig_options(armature_obj)
    payload = armature_obj.get(_AVATAR_DESCRIPTION)
    if not settings or settings.calibration_source != 'EXTERNAL_AVATAR' or payload is None:
        return None
    from ..core.humanoid.avatar_meta import SkeletonBonePose

    data = payload.to_dict()
    data['limits'] = {name: HumanLimit(**values) for name, values in data['limits'].items()}
    data['skeleton'] = {name: SkeletonBonePose(**values) for name, values in data['skeleton'].items()}
    return HumanDescription(**data)


def _calibrate(
    rig: RigInfo, armature_obj: bpy.types.Object, bone_map: dict[str, str] | None,
    description: HumanDescription | None, auto_tpose: bool,
) -> tuple[HumanoidCalibration, dict[str, Mat4]]:
    hydrate_rig_profile(armature_obj)
    parents = {name: bone.parent_name for name, bone in rig.bones.items()}
    if description is None:
        description = _stored_avatar_description(armature_obj)
    mapping = bone_map if bone_map is not None else get_stored_bone_map(armature_obj)
    if bone_map is None and not mapping:
        deform_bones = {name for name, info in rig.bones.items() if info.use_deform} or None
        mapping = auto_map_humanoid_bones(rig.bones, parent_map=parents, human_description=description,
                                          deform_bones=deform_bones)
    mapping = {human: name for human, name in mapping.items() if human in HUMAN_BONES and name in rig.bones}
    if "Hips" not in mapping:
        raise ValueError("Humanoid sync requires Hips mapped to an existing rig bone")

    rest = {name: blender_mat4_to_unity(bone.rest_local) for name, bone in rig.bones.items()}
    settings = rig_options(armature_obj)
    snapshot = {item.name: blender_mat4_to_unity(tuple(item.matrix[i:i+4] for i in range(0, 16, 4)))
                for item in settings.tpose_snapshot} if settings and settings.use_tpose_snapshot else None
    if description is None:
        description = HumanDescription(limits={human: HumanLimit(length=length) for human, length in
                                               armature_obj.get(_FOOT_LENGTHS, {}).items()},
                                       leg_stretch=armature_obj.get('unity_anim_leg_stretch', .05),
                                       arm_stretch=armature_obj.get('unity_anim_arm_stretch', .05))
    has_foot_height = any(human in mapping and (limit := description.limits.get(human)) and limit.length > 0.
                          for human in ('LeftFoot', 'RightFoot'))
    if IS_PRO:
        limits = {item.name: (item.min_deg, item.max_deg) for item in settings.muscles if item.override_limits} if settings else {}
        description = build_human_description_with_limits(description, limits)
    calibration = calibrate_humanoid_rig(rest, mapping, parent_map=parents, auto_tpose=auto_tpose,
                                         human_description=description,
                                         ground_y_unity=None if has_foot_height else estimate_rig_ground_y_unity(rig, armature_obj),
                                         tpose_world_mats_unity=snapshot)
    calibration.has_translation_dof |= bool(settings and settings.has_translation_dof)
    local_rest = {name: mat4_mul(mat4_inv_trs(rest[parent]), rest[name]) if (parent := parents[name]) else rest[name]
                  for name in mapping.values()}
    return calibration, local_rest


def _transform_position(matrix: Mat4, position: Vec3) -> Vec3:
    """Transform a point without mixing rest scale into the rotation conversion."""
    point = (*position, 1.0)
    return cast(Vec3, tuple(quat_dot(row, point) for row in matrix[:3]))


def _humanoid_tracks(clip: AnimClipIR, goals: set[str]) -> dict[str, FloatTrack]:
    tracks = {track.attribute: track for track in clip.float_tracks if track.keyframes and is_humanoid_float_track(track)
              and (track.attribute in MUSCLE_BY_NAME or track.attribute in TDOF_CHANNELS or
                   is_humanoid_root(track.attribute) or track.attribute in goals)}
    for prefix in ('Root', *IK_GOALS):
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
    translations = {TDOF_CHANNELS[name] for name in tracks.keys() & TDOF_CHANNELS.keys()} & calibration.bones.keys()
    if driven.intersection(('Spine', 'Chest', 'UpperChest', 'LeftShoulder', 'RightShoulder')) or translations:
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
            if share < 1. and bone and side + source in driven and (bone.center_deg[0] or (
                track and any(abs(key.value) > 1e-6 for key in track.keyframes)
            )):
                driven.add(side + child)
    return {calibration.bone_map[human] for human in driven if human in calibration.bone_map}


def _import_humanoid_curves(
    tracks: dict[str, FloatTrack], driven: set[str], armature_obj: bpy.types.Object, bag: bpy.types.ActionChannelbag,
    calibration: HumanoidCalibration, local_rest: dict[str, Mat4], rate: float, start: float, dense_rate: float | None,
    chains: list[tuple[str, str, str]], ik_weight: float, *, assign: bool, options: _ImportCurves,
    source_rate: float,
) -> None:
    outputs = driven.union(calibration.bone_map[human] for chain in chains for human in chain)
    if not outputs:
        return
    hips = calibration.bone_map['Hips']
    include_root = hips in driven or bool(chains)
    # The forward solve consumes muscles for every driven bone, including twist
    # children, plus the optional muscles folded into Chest or Head.
    humans = {calibration.rig_to_human[name] for name in driven}
    humans.update(source for target, source in (('Chest', 'UpperChest'), ('Head', 'Neck'))
                  if target in humans and source not in calibration.bones)
    goal_channels = {f'{end}{kind}.{axis}' for _, _, end in chains
                     for kind, axes in (('T', 'xyz'), ('Q', 'xyzw')) for axis in axes}
    tracks = {name: track for name, track in tracks.items() if (
        ((spec := MUSCLE_BY_NAME.get(name)) is not None and spec.bone in humans)
        or (name in TDOF_CHANNELS and calibration.bone_map.get(TDOF_CHANNELS[name]) in driven)
        or (include_root and is_humanoid_root(name)) or name in goal_channels
    )}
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
        root_q = cast(Quat, tuple(values.get(f'RootQ.{axis}', float(axis == 'w')) for axis in 'wxyz')) if has_root_q else None
        solved = solve_humanoid_frame_forward(values, root_t, root_q, calibration,
                                               active_bones=driven, include_root=include_root)
        if chains:
            if hips not in driven:
                del solved[hips]
            apply_limb_goals(solved, calibration, chains, values, ik_weight)
        pose = {}
        for name, (rotation_path, location_path, channel, order) in paths.items():
            rest_q = bones[name].rest_local_q
            position, quat = solved.get(name, (None, rest_q))
            orientation = unity_quat_to_blender(quat_normalize(quat_mul(quat_conjugate(rest_q), quat)))
            pose[rotation_path] = (orientation if options.mode == 'EDITABLE' and channel == 'rotation_euler' else
                                   _rotation_from_quat(orientation, channel, order))
            if position is not None:
                pose[location_path] = unity_pos_to_blender(_transform_position(inverse_rest[name], position))
        return pose

    if options.mode == 'EDITABLE':
        _write_pose_curves(bag, [track.keyframes for track in tracks.values()], rate, start, sample_pose, options,
                           dense_rate=dense_rate, dense_source_rate=source_rate, euler_orders=euler_orders)
    else:
        _write_import_curves(bag, (track.keyframes for track in tracks.values()), rate, start,
                             lambda time: sample_pose(time).copy(), dense_rate=dense_rate, euler_orders=euler_orders)


def import_humanoid_clip(
    clip: AnimClipIR, armature_obj: bpy.types.Object, *, bone_map: dict[str, str] | None = None,
    human_description: HumanDescription | None = None, auto_tpose: bool = True, fps: float | None = None,
    frame_start: float = 1.0, action_name: str | None = None, assign: bool = True,
    has_translation_dof: bool = False, apply_ik_goals: bool = False, ik_goal_weight: float = 1.0,
    preserve_rotation_modes: bool = False, curve_mode: str = 'EXACT', rotation_mode: str = 'QUATERNION',
    fit_tolerance_deg: float = 0.25,
) -> bpy.types.Action:
    """Import driven human bones, hybrid transforms and BlendShapes into one Action."""
    if clip.clip_type is not ClipType.HUMANOID:
        raise ValueError("Expected a Humanoid clip")
    if not IS_PRO:
        curve_mode, rotation_mode = 'EXACT', 'QUATERNION'
        preserve_rotation_modes = False
    rate = clip.sample_rate if fps is None else fps
    _validate_rate(rate)
    rig = inspect_armature(armature_obj)
    calibration, local_rest = _calibrate(rig, armature_obj, bone_map, human_description, auto_tpose)
    calibration.has_translation_dof |= has_translation_dof
    valid_humanoid = [track for track in clip.float_tracks if track.keyframes and is_humanoid_float_track(track)]
    chains = []
    goal_names = set()
    if IS_PRO and apply_ik_goals and ik_goal_weight > 0.:
        authored = {track.attribute for track in valid_humanoid}
        for end in IK_GOALS:
            side = end.removesuffix('Foot').removesuffix('Hand')
            upper, mid = (side + joint for joint in (('UpperLeg', 'LowerLeg') if end.endswith('Foot') else ('UpperArm', 'LowerArm')))
            channels = authored.intersection(f'{end}{kind}.{axis}' for kind, axes in (('T', 'xyz'), ('Q', 'xyzw')) for axis in axes)
            if (channels and all(name in calibration.bones for name in (upper, mid, end)) and
                    calibration.bones[mid].parent_human_bone == upper and calibration.bones[end].parent_human_bone == mid):
                chains.append((upper, mid, end))
                goal_names.update(channels)
    tracks = _humanoid_tracks(clip, goal_names)
    driven = _driven_bones(tracks, calibration)
    action = create_slotted_action(action_name or clip.name)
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
        assign_action_slot(armature_obj, action, slot)
    explicit = {track.attribute: track.keyframes for track in valid_humanoid}
    for prefix, axes in _MOTION.items():
        channels = tuple(explicit.get(f'{prefix}.{axis}', []) for axis in axes)
        if not any(channels):
            continue
        if prefix == 'MotionQ' and all(channels):
            channels = _align_rotation_keys(channels) or channels
        prop = 'unity_anim_' + prefix
        if prop not in armature_obj:
            armature_obj[prop] = [float(axis == 'w') for axis in axes]
        for index, keys in enumerate(channels):
            if keys:
                write_fcurve_bezier_bulk(bag, f'["{prop}"]', index, unity_keyframes_to_blender_bezier(keys, rate, frame_start))
    options = _ImportCurves(curve_mode, rotation_mode, fit_tolerance_deg)
    legacy_rotation = curve_mode == 'EXACT' and rotation_mode == 'QUATERNION'
    driven_options = replace(options, rotation='KEEP') if preserve_rotation_modes else options
    _import_humanoid_curves(tracks, driven, armature_obj, bag, calibration, local_rest, rate, frame_start,
                            None if clip.use_high_quality_curve else clip.sample_rate, chains, min(1., ik_goal_weight),
                            assign=(assign or legacy_rotation) and not preserve_rotation_modes, options=driven_options,
                            source_rate=clip.sample_rate)
    driven.update(calibration.bone_map[human] for chain in chains for human in chain)
    consumed_floats = {id(track) for track in valid_humanoid}
    unmatched_transforms: list[TransformTrack] = []
    extra = _import_extra_transforms(clip, armature_obj, rig, bag, rate, frame_start, exclude=driven,
                                     assign=assign, options=options, consumed_floats=consumed_floats,
                                     unmatched_transforms=unmatched_transforms)
    if mapped_extras := extra.intersection(calibration.rig_to_human):
        action[_EXTRA_MAPPED] = {name: True for name in mapped_extras}
    _import_blendshapes(clip, rig, action, rate, frame_start, assign, consumed_floats=consumed_floats)
    _store_clip_metadata(action, clip, exclude_float_ids=consumed_floats, passthrough_transforms=unmatched_transforms)
    return action


@dataclass(slots=True)
class _BoneMotion:
    rotation_mode: str
    rotation: _Curves
    rotation_default: tuple[float, ...]
    location: _Curves
    location_default: Vec3


def _human_motion(
    armature_obj: bpy.types.Object, calibration: HumanoidCalibration, fcurves: _FCurves, extra: set[str],
    translated: set[str],
) -> dict[str, _BoneMotion]:
    motion = {}
    for name, human in calibration.rig_to_human.items():
        if name in extra:
            continue
        bone = armature_obj.pose.bones[name]
        rotations = {channel: _bone_channels(bone, channel, count, fcurves) for channel, count in _ROTATION_CHANNELS.items()}
        channel = _rotation_channel(bone, rotations)
        location = _bone_channels(bone, "location", 3, fcurves) if human == "Hips" or human in translated else (None,) * 3
        if any(rotations[channel]) or any(location):
            motion[name] = _BoneMotion(channel, rotations[channel], tuple(getattr(bone, channel)), location,
                                       cast(Vec3, tuple(bone.location)))
    return motion


def _sample_local_pose(armature_obj: bpy.types.Object, motion: dict[str, _BoneMotion], calibration: HumanoidCalibration,
                       local_rest: dict[str, Mat4], frame: float) -> dict[str, tuple[Vec3 | None, Quat]]:
    local = {}
    for name, moved in motion.items():
        rotation_values = _evaluate_channels(moved.rotation, moved.rotation_default, frame)
        quat = _basis_rotation(armature_obj.pose.bones[name], moved.rotation_mode, rotation_values)
        rest = calibration.bones[calibration.rig_to_human[name]].rest_local_q
        local_position = None
        if any(moved.location):
            position = cast(Vec3, _evaluate_channels(moved.location, moved.location_default, frame))
            local_position = _transform_position(local_rest[name], blender_pos_to_unity(position))
        local[name] = local_position, quat_normalize(quat_mul(rest, blender_quat_to_unity(quat)))
    return local


_LocalPose = dict[str, tuple[Vec3 | None, Quat]]


def resolve_effective_limb_rotations(
    calibration: HumanoidCalibration, mapped_world_unity: dict[str, Quat], *,
    serial_helpers_unity: Mapping[str, Quat] | None = None,
    non_mapped_parent_unity: Callable[[str], Quat] | None = None,
    fold_limb_twist: bool = True,
) -> dict[str, Quat]:
    """Fold serial helpers and rebalance parallel twist in Unity WXYZ space."""
    effective = dict(mapped_world_unity)
    if not fold_limb_twist:
        return effective

    inherited: dict[str, Quat] = {}
    links = _twist_links(calibration)
    serial = serial_helpers_unity or {}
    # Wrists are the only distal links without their own twist DOF. Legs still fold serial helpers.
    parallel = ({parent for parent, (child, share) in links.items()
                 if child.endswith('Hand') and share > 0. and parent not in serial} if IS_PRO else set())
    for parent, (child, share) in links.items():
        parent_calib, child_calib = calibration.bones[parent], calibration.bones[child]
        needs_carry = child in parallel
        if parent in parallel or (needs_carry and share > 0.):
            grandparent = parent_calib.parent_human_bone
            if grandparent is not None and grandparent in effective:
                parent_frame = quat_mul(effective[grandparent], parent_calib.parent_rest_offset_q)
            else:
                parent_frame = non_mapped_parent_unity(parent) if non_mapped_parent_unity else _IDENTITY
            to_local = quat_mul(quat_conjugate(inherited.get(parent, _IDENTITY)), quat_conjugate(parent_frame))
        primary = effective[parent]
        if parent in serial:
            # The final helper's world frame contains the entire intermediate chain.
            chain = quat_mul(quat_conjugate(primary), serial[parent])
            effective[parent] = fold_limb_twist_quats(primary, chain, child_calib.parent_rest_offset_q)
        elif parent in parallel:
            # Preserve bind-pose wrist roll, including unkeyed wrists in sparse clips.
            child_frame = quat_mul(primary, child_calib.parent_rest_offset_q)
            bind_wrist = quat_mul(child_frame, child_calib.rest_local_q)
            if 1. - abs(quat_dot(bind_wrist, effective[child])) > 1e-12:
                parent_local = quat_normalize(quat_mul(to_local, primary))
                effective[parent] = rebalance_parallel_distal_twist(
                    primary, effective[child], parent_local, parent_calib, child_calib, share)

        if needs_carry:
            if share > 0.:
                updated_local = quat_normalize(quat_mul(to_local, effective[parent]))
                twist = bone_local_quat_to_muscles(parent, updated_local, parent_calib, twist_fraction=share)[0]
            else:
                child_frame = quat_mul(effective[parent], child_calib.parent_rest_offset_q)
                child_local = quat_normalize(quat_mul(quat_conjugate(child_frame), effective[child]))
                twist = _child_twist(parent_calib, child_calib, child_local, links[child][1])
            inherited[child] = _carry(parent_calib, child_calib, share, twist)
    return effective


def _visual_local_pose(
    arm: bpy.types.Object, calibration: HumanoidCalibration, translated: set[str], extra: set[str], fold_limb_twist: bool,
    helpers: dict[str, tuple[str, str]], *, include_ik_goals: bool = True,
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
        calibration, {human: q for human, (_, q) in mapped.items()},
        serial_helpers_unity={parent: world_pose(bones[helper])[1] for parent, helper in helpers.values()}
        if fold_limb_twist else None,
        non_mapped_parent_unity=non_mapped_parent, fold_limb_twist=fold_limb_twist,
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
                position = blender_pos_to_unity(tuple(pb.parent.matrix.inverted_safe() @ pb.matrix.translation))
        else:
            parent_q = non_mapped_parent(human)
        local[bone.rig_bone] = position, quat_normalize(quat_mul(quat_conjugate(parent_q), effective[human]))
    return local, {goal: mapped[goal] for goal in IK_GOALS if goal in mapped} if include_ik_goals else None


def _moving_human_bones(calibration: HumanoidCalibration, names: set[str]) -> set[str]:
    moving = set()
    for human, bone in calibration.bones.items():
        if bone.rig_bone in names or bone.parent_human_bone in moving:
            moving.add(human)
    return moving


def _append_components(series: tuple[array, ...], values: tuple[float, ...]) -> None:
    for channel, value in zip(series, values, strict=True):
        channel.append(value)


class _HumanoidSamples:
    """Retain solved channels only. Visual sampling discovers the final bindings as it runs."""

    def __init__(self, calibration: HumanoidCalibration, names: set[str], locations: set[str],
                 include_ik_goals: bool, *, visual: bool = False) -> None:
        self.calibration = calibration
        self.muscles = {spec.name: array('d') for spec in MUSCLES if calibration.bone_map.get(spec.bone) in names}
        self.muscles.update((name, array('d')) for name, human in TDOF_CHANNELS.items()
                            if calibration.bone_map.get(human) in locations)
        moving = calibration.bones.keys() if visual else _moving_human_bones(calibration, names)
        self.goals = {human: tuple(array('d') for _ in range(7)) for human in IK_GOALS
                      if include_ik_goals and human in moving}
        self.translation = tuple(array('d') for _ in _ROOT_T)
        self.rotation = tuple(array('d') for _ in _ROOT_Q)
        self.root_moved = self.root_turned = False
        self.rest = solve_humanoid_frame_inverse({}, calibration)[1:] if visual else None

    def append(self, local: _LocalPose, visual_goals: dict[str, tuple[Vec3, Quat]] | None = None) -> None:
        calibration = self.calibration
        values, root_t, root_q = solve_humanoid_frame_inverse(local, calibration)
        for name, samples in self.muscles.items():
            samples.append(values[name])
        _append_components(self.translation, root_t)
        _append_components(self.rotation, root_q)
        if self.rest is not None:
            rest_t, rest_q = self.rest
            self.root_moved |= any(abs(a - b) > 1e-5 for a, b in zip(root_t, rest_t))
            self.root_turned |= 1. - abs(quat_dot(root_q, rest_q)) > 1e-11
        if self.goals:
            world = visual_goals if visual_goals is not None else posed_humanoid_world(local, calibration)
            center = cast(Vec3, tuple(component * calibration.human_scale for component in root_t))
            for human, samples in self.goals.items():
                if human in world:
                    bone = calibration.bones[human]
                    position, rotation = get_ik_goal_tq(world[human], (center, root_q), calibration.human_scale,
                                                       bone.ik_post_q, bone.axis_length)
                    _append_components(samples, (*position, *rotation))


def _encode_humanoid_curves(samples: _HumanoidSamples, names: set[str], locations: set[str],
                            grid: _ExportGrid, rate: float, start: float) -> list[FloatTrack]:
    if not grid.frames:
        return []

    def encode(name: str, values: tuple[float, ...]) -> FloatTrack:
        return FloatTrack('', name, 95, grid.keys(values, rate, start))

    def rotations(prefix: str, channels: tuple[array, ...]) -> list[FloatTrack]:
        quats = list(zip(*channels, strict=True))
        xyzw = [_xyzw(quat) for quat in grid.align_quaternions(quats)]
        return [encode(f'{prefix}Q.{axis}', values) for axis, values in zip('xyzw', zip(*xyzw), strict=True)]

    calibration = samples.calibration
    tracks = [encode(name, tuple(values)) for name, values in samples.muscles.items()
              if (calibration.bone_map.get(TDOF_CHANNELS[name]) in locations if name in TDOF_CHANNELS
                  else calibration.bone_map.get(MUSCLE_BY_NAME[name].bone) in names)]
    hips = calibration.bone_map['Hips']
    # An IK or torso constraint can move the HumanPose body center while the Hips stay fixed.
    if hips in locations or samples.root_moved:
        tracks.extend(encode(name, tuple(values)) for name, values in zip(_ROOT_T, samples.translation, strict=True))
    if hips in names or samples.root_turned:
        tracks.extend(rotations('Root', samples.rotation))
    if samples.goals:
        moving = _moving_human_bones(calibration, names)
        for human, channels in samples.goals.items():
            if human in moving and channels[0]:
                tracks.extend(encode(f'{human}T.{axis}', tuple(values))
                              for axis, values in zip('xyz', channels[:3], strict=True))
                tracks.extend(rotations(human, channels[3:]))
    return tracks


def export_humanoid_clip(
    action: bpy.types.Action, armature_obj: bpy.types.Object, *, bone_map: dict[str, str] | None = None,
    human_description: HumanDescription | None = None, auto_tpose: bool = True, sample_rate: float | None = None,
    frame_start: float = 1.0, include_extra_transforms: bool = True, include_blendshapes: bool = True,
    include_armature_prefix: bool = True, include_ik_goals: bool = True, has_translation_dof: bool = False,
    warn: Callable[[str], None] | None = None, evaluation_mode: str = "AUTO", fold_limb_twist: bool = True,
    frame_range_mode: str = 'ACTION',
) -> AnimClipIR:
    """Export keyed human bones as muscle/root curves, plus optional hybrid tracks."""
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
            Message('{name}: UpperChest is unmapped; omitting UpperChestTDOF channels', name=action.name))
    motion = _human_motion(armature_obj, calibration, fcurves, extra, translated)
    clip = AnimClipIR(action.name, ClipType.HUMANOID, rate)
    frame_range = _resolve_export_frame_range(frame_range_mode, bpy.context.scene, warn)
    visual = _use_visual_export(evaluation_mode, armature_obj, rig, action)
    if not visual:
        _warn_fcurve_export(armature_obj, action, warn)
    names = set(motion)
    locations = {name for name, moved in motion.items() if any(moved.location)}
    exclude = set(calibration.rig_to_human) - extra
    visual_motion = {}
    if visual:
        visual_locations = {name for name in exclude if calibration.rig_to_human[name] in translated}
        samples = _HumanoidSamples(calibration, exclude, locations | visual_locations, include_ik_goals, visual=True)
        links = _twist_links(calibration)
        helpers = {child: (parent, helper.name) for parent, (child, _) in links.items()
                   if (helper := armature_obj.pose.bones[calibration.bone_map[child]].parent) is not None
                   and helper.name != calibration.bone_map[parent]}
        ad = armature_obj.animation_data
        strips = _active_nla_strips(ad)
        blended = _nla_channels(strips) | fcurves.keys() if strips else set()
        if ad:
            blended.update((fc.data_path, fc.array_index) for fc in ad.drivers if not fc.mute and fc.is_valid)
        for prefix, axes in _MOTION.items():
            for index in range(len(axes)):
                prop = 'unity_anim_' + prefix
                if (f'["{prop}"]', index) in blended and prop in armature_obj:
                    visual_motion[prefix, index] = []

        def sample(evaluated: bpy.types.Object) -> None:
            pose, goal_pose = _visual_local_pose(evaluated, calibration, translated, extra, fold_limb_twist, helpers,
                                                 include_ik_goals=include_ik_goals)
            samples.append(pose, goal_pose)
            for (prefix, index), values in visual_motion.items():
                values.append(evaluated['unity_anim_' + prefix][index])
            for name, (pos, q) in pose.items():
                bone = calibration.bones[calibration.rig_to_human[name]]
                if pos is not None and any(abs(a - b) > 1e-5 for a, b in zip(pos, bone.rest_local_pos)):
                    locations.add(name)
                if 1. - abs(quat_dot(q, bone.rest_local_q)) > 1e-11 or name in locations:
                    names.add(name)

        grid, frame_start = _sample_visual_export(clip, action, armature_obj, rig, frame_start, include_armature_prefix,
                                                  include_extra_transforms, include_blendshapes, exclude=exclude,
                                                  sample_human=sample, frame_range=frame_range)
        # Unity distributes twist downstream. Encode the child's residual even if its own local is at rest.
        for parent, (child, share) in links.items():
            if share < 1. and calibration.bone_map[parent] in names and calibration.bone_map[child] not in extra:
                names.add(calibration.bone_map[child])
        rate = _action_rate(action, None)
    else:
        grid = _ExportGrid.from_curves(curve for moved in motion.values() for curve in (*moved.rotation, *moved.location)
                                       if curve is not None)
        samples = _HumanoidSamples(calibration, names, locations, include_ik_goals)
        for frame in grid.probes:
            samples.append(_sample_local_pose(armature_obj, motion, calibration, local_rest, frame))
    clip.float_tracks.extend(_encode_humanoid_curves(samples, names, locations, grid, rate, frame_start))
    for prefix, axes in _MOTION.items():
        for index, axis in enumerate(axes):
            if (prefix, index) in visual_motion:
                keys = grid.keys(visual_motion[prefix, index], rate, frame_start)
            elif curve := fcurves.get((f'["unity_anim_{prefix}"]', index)):
                keys = blender_bezier_to_unity_keyframes(read_fcurve_bezier(curve), rate, frame_start)
            else:
                continue
            clip.float_tracks.append(FloatTrack('', f'{prefix}.{axis}', 95, keys))
    if include_extra_transforms and not visual:
        clip.transform_tracks = _export_extra_transforms(rig, armature_obj, fcurves, rate, frame_start,
                                                         include_armature_prefix, exclude=exclude)
    if include_blendshapes and not visual:
        clip.float_tracks.extend(_export_blendshapes(rig, action, rate, frame_start))
    _restore_clip_metadata(action, clip, include_transforms=include_extra_transforms, include_blendshapes=include_blendshapes)
    return _crop_export(clip, frame_range, frame_start, rate, visual=visual)
