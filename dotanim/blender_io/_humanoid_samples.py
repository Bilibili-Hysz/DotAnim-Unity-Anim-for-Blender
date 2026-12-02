# SPDX-License-Identifier: GPL-3.0-or-later
"""Sample Humanoid poses and encode their muscle, root and goal channels."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

import bpy

from ..core.humanoid import (
    IK_GOALS,
    MUSCLE_BY_NAME,
    MUSCLES,
    TDOF_CHANNELS,
    HumanoidCalibration,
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
    quat_dot,
    quat_mul,
    quat_normalize,
)
from ._curve_export import _ExportGrid, _ExportOptions, _STANDARD_EXPORT
from ._generic_tracks import (
    _ROTATION_CHANNELS,
    _basis_rotation,
    _bone_channels,
    _evaluate_channels,
    _rotation_channel,
)
from ._humanoid_calibration import _transform_position
from ._visual_binding import _FCurves


_ROOT_T = tuple(f"RootT.{axis}" for axis in "xyz")
_ROOT_Q = tuple(f"RootQ.{axis}" for axis in "xyzw")
_Curves = tuple[bpy.types.FCurve | None, ...]
_LocalPose = dict[str, tuple[Vec3 | None, Quat]]
_GoalSolver = Callable[[tuple[Vec3, Quat], tuple[Vec3, Quat], float, Quat, float], tuple[Vec3, Quat]]


@dataclass(slots=True)
class _BoneMotion:
    rotation_mode: str
    rotation: _Curves
    rotation_default: tuple[float, ...]
    location: _Curves
    location_default: Vec3


def _human_motion(
    armature_obj: bpy.types.Object,
    calibration: HumanoidCalibration,
    fcurves: _FCurves,
    extra: set[str],
    translated: set[str],
) -> dict[str, _BoneMotion]:
    motion = {}
    for name, human in calibration.rig_to_human.items():
        if name in extra:
            continue
        bone = armature_obj.pose.bones[name]
        rotations = {
            channel: _bone_channels(bone, channel, count, fcurves)
            for channel, count in _ROTATION_CHANNELS.items()
        }
        channel = _rotation_channel(bone, rotations)
        location = (
            _bone_channels(bone, "location", 3, fcurves)
            if human == "Hips" or human in translated
            else (None,) * 3
        )
        if any(rotations[channel]) or any(location):
            motion[name] = _BoneMotion(
                channel,
                rotations[channel],
                tuple(getattr(bone, channel)),
                location,
                cast(Vec3, tuple(bone.location)),
            )
    return motion


def _sample_local_pose(
    armature_obj: bpy.types.Object,
    motion: dict[str, _BoneMotion],
    calibration: HumanoidCalibration,
    local_rest: dict[str, Mat4],
    frame: float,
) -> dict[str, tuple[Vec3 | None, Quat]]:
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

    def __init__(
        self,
        calibration: HumanoidCalibration,
        names: set[str],
        locations: set[str],
        include_ik_goals: bool,
        *,
        visual: bool = False,
        solve_goal: _GoalSolver,
    ) -> None:
        self.calibration = calibration
        self.solve_goal = solve_goal
        self.muscles = {
            spec.name: array('d') for spec in MUSCLES if calibration.bone_map.get(spec.bone) in names
        }
        self.muscles.update(
            (name, array('d'))
            for name, human in TDOF_CHANNELS.items()
            if calibration.bone_map.get(human) in locations
        )
        moving = calibration.bones.keys() if visual else _moving_human_bones(calibration, names)
        self.goals = {
            human: tuple(array('d') for _ in range(7))
            for human in IK_GOALS
            if include_ik_goals and human in moving
        }
        self.translation = tuple(array('d') for _ in _ROOT_T)
        self.rotation = tuple(array('d') for _ in _ROOT_Q)
        self.root_moved = self.root_turned = False
        self.rest = solve_humanoid_frame_inverse({}, calibration)[1:] if visual else None

    def append(
        self, local: _LocalPose, visual_goals: dict[str, tuple[Vec3, Quat]] | None = None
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
                    position, rotation = self.solve_goal(
                        world[human],
                        (center, root_q),
                        calibration.human_scale,
                        bone.ik_post_q,
                        bone.axis_length,
                    )
                    _append_components(samples, (*position, *rotation))


def _encode_humanoid_curves(
    samples: _HumanoidSamples,
    names: set[str],
    locations: set[str],
    grid: _ExportGrid,
    rate: float,
    start: float,
    *,
    options: _ExportOptions = _STANDARD_EXPORT,
) -> list[FloatTrack]:
    if not grid.frames:
        return []

    def track(name: str, keys: list[Keyframe]) -> FloatTrack:
        return FloatTrack('', name, 95, keys)

    def encode(name: str, values: array) -> FloatTrack:
        keys = options.encode_muscle(grid, values, rate, start)
        return track(name, keys)

    def vector(
        names: Sequence[str],
        channels: tuple[array, ...],
        *,
        rotation: bool = False,
    ) -> list[FloatTrack]:
        keys = options.encode_vector(grid, channels, rate, start, quaternion=rotation)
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
        tracks.extend(vector(_ROOT_T, samples.translation))
    if hips in names or samples.root_turned:
        tracks.extend(vector(_ROOT_Q, samples.rotation, rotation=True))
    if samples.goals:
        moving = _moving_human_bones(calibration, names)
        for human, channels in samples.goals.items():
            if human in moving and channels[0]:
                tracks.extend(vector([f'{human}T.{axis}' for axis in 'xyz'], channels[:3]))
                tracks.extend(
                    vector([f'{human}Q.{axis}' for axis in 'xyzw'], channels[3:], rotation=True)
                )
    return tracks
