# SPDX-License-Identifier: GPL-3.0-or-later
"""Sample Humanoid poses and encode their muscle, root and goal channels."""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import bpy
from mathutils import Euler, Quaternion

from ..core.humanoid import (
    IK_GOALS,
    MUSCLE_BY_NAME,
    MUSCLES,
    TDOF_CHANNELS,
    HumanoidCalibration,
    get_ik_goal_tq,
    posed_humanoid_world,
    solve_humanoid_frame_inverse,
)
from ..core.ir import FloatTrack, Keyframe
from ..core.math_utils import (
    Mat4,
    Quat,
    Vec3,
    blender_pos_to_unity,
    blender_quat_to_unity,
    ensure_quat_continuity, mat4_inv_trs, quat_conjugate, unity_pos_to_blender, unity_quat_to_blender,
    quat_dot,
    quat_mul,
    quat_normalize,
)
from .curve_import import rotation_from_quat, target_rotation_channel
from .curve_export import ExportGrid, encode_scalar, encode_vector
from .track_codec import (
    ROTATION_CHANNELS,
    basis_rotation,
    bone_channels,
    evaluate_channels,
    rotation_channel,
)
from .humanoid_calibration import transform_position
from .visual_binding import FCurves


ROOT_T = tuple(f"RootT.{axis}" for axis in "xyz")
ROOT_Q = tuple(f"RootQ.{axis}" for axis in "xyzw")
_Curves = tuple[bpy.types.FCurve | None, ...]
LocalPose = dict[str, tuple[Vec3 | None, Quat]]


@dataclass(slots=True)
class BoneMotion:
    rotation_mode: str
    rotation: _Curves
    rotation_default: tuple[float, ...]
    location: _Curves
    location_default: Vec3


def human_motion(
    armature_obj: bpy.types.Object,
    calibration: HumanoidCalibration,
    fcurves: FCurves,
    extra: set[str],
    translated: set[str],
    *, keyed_export: bool = False,
) -> dict[str, BoneMotion]:
    motion = {}
    for name, human in calibration.rig_to_human.items():
        if name in extra:
            continue
        bone = armature_obj.pose.bones[name]
        channel = rotation_channel(bone)
        rotation = bone_channels(bone, channel, ROTATION_CHANNELS[channel], fcurves)
        location = (
            bone_channels(bone, "location", 3, fcurves)
            if keyed_export or human == "Hips" or human in translated
            else (None,) * 3
        )
        if keyed_export or any(rotation) or any(location):
            motion[name] = BoneMotion(
                channel,
                rotation,
                tuple(getattr(bone, channel)),
                location,
                cast(Vec3, tuple(bone.location)),
            )
    return motion


def sample_local_pose(
    armature_obj: bpy.types.Object,
    motion: dict[str, BoneMotion],
    calibration: HumanoidCalibration,
    local_rest: dict[str, Mat4],
    frame: float,
    *, rotation_bones: set[str] | None = None, location_bones: set[str] | None = None,
) -> dict[str, tuple[Vec3 | None, Quat]]:
    local = {}
    for name, moved in motion.items():
        rotation = calibration.bones[calibration.rig_to_human[name]].rest_local_q
        if rotation_bones is None or name in rotation_bones:
            values = evaluate_channels(moved.rotation, moved.rotation_default, frame)
            quat = basis_rotation(armature_obj.pose.bones[name], moved.rotation_mode, values)
            rotation = quat_normalize(quat_mul(rotation, blender_quat_to_unity(quat)))
        local_position = None
        if (any(moved.location) if location_bones is None else name in location_bones):
            position = cast(Vec3, evaluate_channels(moved.location, moved.location_default, frame))
            local_position = transform_position(local_rest[name], blender_pos_to_unity(position))
        local[name] = local_position, rotation
    return local


def _moving_human_bones(calibration: HumanoidCalibration, names: set[str]) -> set[str]:
    moving = set()
    for human, bone in calibration.bones.items():
        if bone.rig_bone in names or bone.parent_human_bone in moving:
            moving.add(human)
    return moving


def _append_components(series: tuple[array, ...], values: tuple[float, ...]) -> None:
    for channel, value in zip(series, values, strict=True):
        channel.append(value)


class HumanoidSamples:
    """Retain solved channels only. Visual sampling discovers the final bindings as it runs."""

    def __init__(
        self,
        calibration: HumanoidCalibration,
        names: set[str],
        locations: set[str],
        include_ik_goals: bool,
        *,
        visual: bool = False,
        use_tdof: bool = True,
        groups: set[str] | None = None,
    ) -> None:
        self.groups = groups
        self.calibration = calibration
        self.muscles = {
            spec.name: array('d') for spec in MUSCLES if calibration.bone_map.get(spec.bone) in names
        }
        self.muscles.update(
            (name, array('d'))
            for name, human in TDOF_CHANNELS.items()
            if use_tdof and calibration.bone_map.get(human) in locations
        )
        moving = calibration.bones.keys() if visual else _moving_human_bones(calibration, names)
        self.goals = {
            human: tuple(array('d') for _ in range(7))
            for human in IK_GOALS
            if include_ik_goals and (human in moving if groups is None else f'ik_goal:{human}' in groups)
        }
        self.translation = tuple(array('d') for _ in ROOT_T)
        self.rotation = tuple(array('d') for _ in ROOT_Q)
        self.root_moved = groups is not None and 'root_t' in groups
        self.root_turned = groups is not None and 'root_q' in groups
        self.rest = solve_humanoid_frame_inverse({}, calibration)[1:] if visual else None

    def append(
        self, local: LocalPose, visual_goals: dict[str, tuple[Vec3, Quat]] | None = None
    ) -> None:
        calibration = self.calibration
        values, root_t, root_q = solve_humanoid_frame_inverse(local, calibration)
        for name, samples in self.muscles.items():
            samples.append(values[name])
        _append_components(self.translation, root_t)
        _append_components(self.rotation, root_q)
        if self.rest is not None:
            rest_t, rest_q = self.rest
            self.root_moved |= any(abs(a - b) > 1e-5 for a, b in zip(root_t, rest_t))
            self.root_turned |= 1.0 - abs(quat_dot(root_q, rest_q)) > 1e-11
        if self.goals:
            world = (
                visual_goals if visual_goals is not None else posed_humanoid_world(local, calibration)
            )
            center = cast(Vec3, tuple(component * calibration.human_scale for component in root_t))
            for human, samples in self.goals.items():
                if human in world:
                    bone = calibration.bones[human]
                    position, rotation = get_ik_goal_tq(
                        world[human],
                        (center, root_q),
                        calibration.human_scale,
                        bone.ik_post_q,
                        bone.axis_length,
                    )
                    _append_components(samples, (*position, *rotation))


def encode_humanoid_curves(
    samples: HumanoidSamples,
    names: set[str],
    locations: set[str],
    grid: ExportGrid,
    rate: float,
    start: float,
) -> list[FloatTrack]:
    if not grid.frames:
        return []

    def track(name: str, keys: list[Keyframe]) -> FloatTrack:
        return FloatTrack('', name, 95, keys)

    def encode(name: str, values: array) -> FloatTrack:
        keys = encode_scalar(grid, values, rate, start)
        return track(name, keys)

    def vector(
        names: Sequence[str],
        channels: tuple[array, ...],
        *,
        rotation: bool = False,
    ) -> list[FloatTrack]:
        keys = encode_vector(grid, channels, rate, start, quaternion=rotation)
        return [track(name, channel) for name, channel in zip(names, keys, strict=True)]

    calibration = samples.calibration
    tracks = []
    for name, values in samples.muscles.items():
        if name in TDOF_CHANNELS:
            rig_bone = calibration.bone_map.get(TDOF_CHANNELS[name])
            active_bones = locations
        else:
            rig_bone = calibration.bone_map.get(MUSCLE_BY_NAME[name].bone)
            active_bones = names
        if rig_bone in active_bones:
            tracks.append(encode(name, values))
    hips = calibration.bone_map['Hips']
    # An IK or torso constraint can move the HumanPose body center while the Hips stay fixed.
    if hips in locations or samples.root_moved:
        tracks.extend(vector(ROOT_T, samples.translation))
    if hips in names or samples.root_turned:
        tracks.extend(vector(ROOT_Q, samples.rotation, rotation=True))
    if samples.goals:
        moving = _moving_human_bones(calibration, names)
        for human, channels in samples.goals.items():
            if (samples.groups is not None or human in moving) and channels[0]:
                tracks.extend(vector([f'{human}T.{axis}' for axis in 'xyz'], channels[:3]))
                tracks.extend(
                    vector([f'{human}Q.{axis}' for axis in 'xyzw'], channels[3:], rotation=True)
                )
    return tracks


def local_pose_channels(armature, calibration, rest, poses, *, names=None, locations=None, references=None):
    """Convert solved Unity local transforms into continuous Blender basis channels."""
    for name in poses[0] if names is None else names:
        bone = armature.pose.bones[name]
        channel, order = target_rotation_channel(bone.rotation_mode)
        rest_bone = calibration.bones[calibration.rig_to_human[name]]
        inverse_q = quat_conjugate(rest_bone.rest_local_q)
        joints = [pose.get(name, (None, rest_bone.rest_local_q)) for pose in poses]
        rotations = ensure_quat_continuity([unity_quat_to_blender(quat_mul(inverse_q, q)) for _, q in joints])
        reference = references.get(name) if references else None
        yield bone.path_from_id(channel), _rotation_values(rotations, channel, order, reference)
        if (name in locations if locations is not None else joints[0][0] is not None):
            inverse = mat4_inv_trs(rest[name])
            yield bone.path_from_id('location'), [unity_pos_to_blender(transform_position(inverse, pos or rest_bone.rest_local_pos))
                                                  for pos, _ in joints]


def _rotation_values(rotations: list[Quat], channel: str, order: str,
                     reference: tuple[float, ...] | None = None) -> list[tuple[float, ...]]:
    if channel == 'rotation_quaternion' and reference and quat_dot(rotations[0], reference) < 0.:
        return [tuple(-component for component in q) for q in rotations]
    if channel != 'rotation_euler':
        return [rotation_from_quat(q, channel, order) for q in rotations]
    previous = Euler(reference, order) if reference else Quaternion(rotations[0]).to_euler(order)
    values = []
    for q in rotations:
        previous = Quaternion(q).to_euler(order, previous)
        values.append(tuple(previous))
    return values
