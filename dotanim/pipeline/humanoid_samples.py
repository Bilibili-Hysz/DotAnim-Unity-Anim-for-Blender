# SPDX-License-Identifier: GPL-3.0-or-later
"""Sample Humanoid poses and encode their muscle, root and goal channels."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite
from typing import cast

import bpy

from ..core.humanoid import (
    IK_GOALS,
    MUSCLE_BY_NAME,
    MUSCLES,
    TDOF_CHANNELS,
    HumanoidCalibration,
    get_ik_goal_tq,
    posed_body_rotation,
    posed_humanoid_world,
)
from ..core.humanoid.muscle_solver import LimbBranchReview, prepare_humanoid_inverse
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
from ..platform.action_io import POSE_CHANNEL_DEFAULTS
from .curve_export import ExportGrid, encode_scalar, encode_vector
from .curve_infinity import CLAMPED, Infinity
from .humanoid_calibration import transform_position
from .track_codec import (
    ROTATION_CHANNELS,
    basis_rotation,
    bone_channels,
    evaluate_channels,
    rotation_channel,
)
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
    *,
    keyed_export: bool = False,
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
    *,
    is_active: bool,
    rotation_bones: set[str] | None = None,
    location_bones: set[str] | None = None,
) -> dict[str, tuple[Vec3 | None, Quat]]:
    sample = prepare_local_pose_sampler(
        armature_obj, motion, calibration, local_rest, is_active=is_active,
        rotation_bones=rotation_bones, location_bones=location_bones,
    )
    return sample(frame)


def prepare_local_pose_sampler(
    armature_obj: bpy.types.Object,
    motion: dict[str, BoneMotion],
    calibration: HumanoidCalibration,
    local_rest: dict[str, Mat4],
    *,
    is_active: bool,
    rotation_bones: set[str] | None = None,
    location_bones: set[str] | None = None,
) -> Callable[[float], LocalPose]:
    """Resolve the fixed bone selection, defaults and channels once per export grid."""
    bindings = []
    for name, moved in motion.items():
        rest = calibration.bones[calibration.rig_to_human[name]].rest_local_q
        rotation = None
        quaternion = None
        if rotation_bones is None or name in rotation_bones:
            if moved.rotation_mode == "rotation_quaternion" and all(moved.rotation):
                quaternion = tuple(curve.evaluate for curve in moved.rotation)
            else:
                defaults = moved.rotation_default if is_active else POSE_CHANNEL_DEFAULTS[moved.rotation_mode]
                rotation = armature_obj.pose.bones[name], moved.rotation_mode, moved.rotation, defaults
        location = fixed_position = None
        has_location = any(moved.location)
        include_location = has_location if location_bones is None else name in location_bones
        if include_location:
            defaults = moved.location_default if is_active else POSE_CHANNEL_DEFAULTS["location"]
            if has_location:
                location = local_rest[name], moved.location, defaults
            else:
                fixed_position = transform_position(local_rest[name], blender_pos_to_unity(defaults))
        bindings.append((name, rest, quaternion, rotation, location, fixed_position))

    def extract_pose(frame: float) -> LocalPose:
        local = {}
        for name, rest, quaternion, rotation, location, fixed_position in bindings:
            if quaternion:
                w, x, y, z = quaternion
                quat = quat_normalize((w(frame), x(frame), y(frame), z(frame)))
                local_q = quat_normalize(quat_mul(rest, blender_quat_to_unity(quat)))
            elif rotation:
                bone, mode, curves, defaults = rotation
                quat = basis_rotation(bone, mode, evaluate_channels(curves, defaults, frame))
                local_q = quat_normalize(quat_mul(rest, blender_quat_to_unity(quat)))
            else:
                local_q = rest
            local_position = fixed_position
            if location:
                matrix, curves, defaults = location
                position = cast(Vec3, evaluate_channels(curves, defaults, frame))
                local_position = transform_position(matrix, blender_pos_to_unity(position))
            local[name] = local_position, local_q
        return local

    return extract_pose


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
    """Retain solved channels and compact rotation probes for complete projected limbs."""

    def __init__(
        self,
        calibration: HumanoidCalibration,
        names: set[str],
        locations: set[str],
        include_ik_goals: bool,
        *,
        visual: bool = False,
        project_limbs: bool = True,
        review_limbs: bool = True,
        use_tdof: bool = True,
        groups: set[str] | None = None,
    ) -> None:
        self.groups = groups
        self.calibration = calibration
        self.muscles = {spec.name: array("d") for spec in MUSCLES if calibration.bone_map.get(spec.bone) in names}
        self.muscles.update(
            (name, array("d"))
            for name, human in TDOF_CHANNELS.items()
            if use_tdof and calibration.bone_map.get(human) in locations
        )
        moving = calibration.bones.keys() if visual else _moving_human_bones(calibration, names)
        self.goals = {
            human: tuple(array("d") for _ in range(7))
            for human in IK_GOALS
            if include_ik_goals and (human in moving if groups is None else f"ik_goal:{human}" in groups)
        }
        ancestors = set()
        for goal in self.goals:
            human = goal
            while human in calibration.bones and human not in ancestors:
                ancestors.add(human)
                human = calibration.bones[human].parent_human_bone
        self.goal_bones = {h: b for h, b in calibration.bones.items() if h in ancestors}
        self.translation = tuple(array("d") for _ in ROOT_T)
        self.rotation = tuple(array("d") for _ in ROOT_Q)
        self.root_moved = groups is not None and "root_t" in groups
        self.root_turned = groups is not None and "root_q" in groups
        self._solve = prepare_humanoid_inverse(
            calibration, continuous=True, project_bones=names if project_limbs else set(),
        )
        self._reviews = []
        if project_limbs and review_limbs:
            eligible = names if groups is None else {
                name for name in names if f"bone:{calibration.rig_to_human.get(name)}" in groups
            }
            self._reviews = LimbBranchReview.prepare(calibration, eligible)
        self.rest = self._solve({})[1:] if visual else None

    def append(self, local: LocalPose, visual_goals: dict[str, tuple[Vec3, Quat]] | None = None) -> None:
        calibration = self.calibration
        values, root_t, root_q = self._solve(local)
        for review in self._reviews:
            review.append(local)
        for name, samples in self.muscles.items():
            samples.append(values[name])
        _append_components(self.translation, root_t)
        _append_components(self.rotation, root_q)
        if self.rest is not None:
            rest_t, rest_q = self.rest
            self.root_moved |= any(abs(a - b) > 1e-5 for a, b in zip(root_t, rest_t, strict=True))
            self.root_turned |= 1.0 - abs(quat_dot(root_q, rest_q)) > 1e-11
        if self.goals:
            world = visual_goals if visual_goals is not None else posed_humanoid_world(
                local, calibration, bones=self.goal_bones,
            )
            center = cast(Vec3, tuple(component * calibration.human_scale for component in root_t))
            body_frame = center, posed_body_rotation(root_q, calibration.body_rest_q)
            for human, samples in self.goals.items():
                if human in world:
                    bone = calibration.bones[human]
                    position, rotation = get_ik_goal_tq(
                        world[human],
                        body_frame,
                        calibration.human_scale,
                        bone.ik_post_q,
                        bone.axis_length,
                    )
                    _append_components(samples, (*position, *rotation))

    def limb_overrides(self, names: set[str], grid: ExportGrid) -> dict[str, array]:
        if not self._reviews or grid.pre_jump_probe or grid.guard_probe or grid.held_values:
            return {}
        if grid.main_len != len(grid.probes) or not all(
            isfinite(first) and first < last and isfinite(last) for first, last in pairwise(grid.probes)
        ):
            return {}
        overrides = {}
        dense_cubic = grid.main_len == 3 * (len(grid.frames) - 1) + 1 and all(
            grid.probes[3 * i] == frame and (not i or frame - grid.frames[i - 1] <= 1)
            for i, frame in enumerate(grid.frames)
        )
        probes = grid.probes if dense_cubic else None
        for review in self._reviews:
            overrides.update(review.alternative(
                self.muscles, grid.main_len, cubic_probes=probes, emitted_bones=names,
            ))
        return overrides


def encode_humanoid_curves(
    samples: HumanoidSamples,
    names: set[str],
    locations: set[str],
    grid: ExportGrid,
    rate: float,
    start: float,
    *,
    emitted_bones: set[str] | None = None,
    infinity: Infinity = CLAMPED,
) -> list[FloatTrack]:
    if not grid.frames:
        return []

    def track(name: str, keys: list[Keyframe]) -> FloatTrack:
        return FloatTrack("", name, 95, keys, *infinity)

    def vector(
        names: Sequence[str],
        channels: tuple[array, ...],
        *,
        rotation: bool = False,
    ) -> list[FloatTrack]:
        keys = encode_vector(grid, channels, rate, start, quaternion=rotation)
        return [track(name, channel) for name, channel in zip(names, keys, strict=True)]

    calibration = samples.calibration
    overrides = samples.limb_overrides(names if emitted_bones is None else names & emitted_bones, grid)
    selected = {}
    for name, values in samples.muscles.items():
        if name in TDOF_CHANNELS:
            rig_bone = calibration.bone_map.get(TDOF_CHANNELS[name])
            active_bones = locations
        else:
            rig_bone = calibration.bone_map.get(MUSCLE_BY_NAME[name].bone)
            active_bones = names
        if rig_bone in active_bones:
            selected[name] = overrides.get(name, values)
    # Every muscle in a batch has the same probe times and jump guards.
    if len(selected) == 1:
        channels = (encode_scalar(grid, next(iter(selected.values())), rate, start),)
    else:
        channels = grid.keys_group(selected.values(), rate, start) if selected else ()
    tracks = [track(name, keys) for name, keys in zip(selected, channels, strict=True)]
    hips = calibration.bone_map["Hips"]
    # An IK or torso constraint can move the HumanPose body center while the Hips stay fixed.
    if hips in locations or samples.root_moved:
        tracks.extend(vector(ROOT_T, samples.translation))
    if hips in names or samples.root_turned:
        tracks.extend(vector(ROOT_Q, samples.rotation, rotation=True))
    if samples.goals:
        moving = _moving_human_bones(calibration, names)
        for human, channels in samples.goals.items():
            if channels[0] and (samples.groups is not None or human in moving or _goal_changed(channels)):
                tracks.extend(vector([f"{human}T.{axis}" for axis in "xyz"], channels[:3]))
                tracks.extend(vector([f"{human}Q.{axis}" for axis in "xyzw"], channels[3:], rotation=True))
    return tracks


def _goal_changed(channels):
    return any(max(channel) - min(channel) > 1e-6 for channel in channels)
