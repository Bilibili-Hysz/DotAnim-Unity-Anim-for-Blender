# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Geometry of the Humanoid body frame, independent of the Hips bone's roll."""

from math import hypot
from typing import cast

from ..math_utils import Quat, Vec3, cross, divide, mat3_to_quat

HUMAN_BONE_DEFAULT_MASS: dict[str, float] = {
    "Hips": 12.0,
    "Spine": 2.5,
    "Chest": 12.0,
    "UpperChest": 12.0,
    "Neck": 1.0,
    "Head": 4.0,
    "LeftUpperLeg": 10.0,
    "RightUpperLeg": 10.0,
    "LeftLowerLeg": 4.0,
    "RightLowerLeg": 4.0,
    "LeftFoot": 0.8,
    "RightFoot": 0.8,
    "LeftToes": 0.2,
    "RightToes": 0.2,
    "LeftShoulder": 0.5,
    "RightShoulder": 0.5,
    "LeftUpperArm": 2.0,
    "RightUpperArm": 2.0,
    "LeftLowerArm": 1.5,
    "RightLowerArm": 1.5,
    "LeftHand": 0.5,
    "RightHand": 0.5,
}
_TOTAL_MASS = sum(HUMAN_BONE_DEFAULT_MASS.values())


def _avg(*points: Vec3) -> Vec3:
    return cast(Vec3, tuple(sum(axis) / len(points) for axis in zip(*points, strict=True)))


def _mass_center(positions: dict[str, Vec3]) -> Vec3:
    hips = positions["Hips"]
    spine = positions.get("Spine", hips)
    chest = positions.get("Chest", spine)
    neck = positions.get("Neck", positions.get("Head", chest))
    head = positions.get("Head", neck)
    upper_torso = _avg(
        neck,
        positions.get("LeftShoulder", positions["LeftUpperArm"]),
        positions.get("RightShoulder", positions["RightUpperArm"]),
    )
    centers = {
        "Hips": _avg(positions["LeftUpperLeg"], positions["RightUpperLeg"], spine),
        "UpperChest": upper_torso,
        "Neck": _avg(neck, head),
        "Head": head,
    }
    if "Chest" in positions:
        centers["Spine"] = _avg(spine, chest)
        centers["Chest"] = _avg(chest, positions.get("UpperChest", upper_torso))
    else:
        centers["Spine"] = centers["Chest"] = _avg(spine, upper_torso) if "Spine" in positions else upper_torso

    for side in ("Left", "Right"):
        thigh = positions[side + "UpperLeg"]
        shin = positions.get(side + "LowerLeg", thigh)
        foot = positions.get(side + "Foot", shin)
        toes = positions.get(side + "Toes", foot)
        centers[side + "UpperLeg"] = _avg(thigh, shin)
        centers[side + "LowerLeg"] = _avg(shin, foot)
        centers[side + "Foot"] = _avg(foot, toes)
        centers[side + "Toes"] = toes

        arm = positions[side + "UpperArm"]
        forearm = positions.get(side + "LowerArm", arm)
        hand = positions.get(side + "Hand", forearm)
        centers[side + "Shoulder"] = _avg(positions.get(side + "Shoulder", arm), arm)
        centers[side + "UpperArm"] = _avg(arm, forearm)
        centers[side + "LowerArm"] = _avg(forearm, hand)
        centers[side + "Hand"] = hand

    return cast(
        Vec3,
        tuple(
            sum(centers[name][axis] * mass for name, mass in HUMAN_BONE_DEFAULT_MASS.items()) / _TOTAL_MASS
            for axis in range(3)
        ),
    )


def body_frame(positions: dict[str, Vec3]) -> tuple[Vec3, Quat]:
    """Return Unity's segment mass center and shoulder/pelvis orientation."""
    if not all(side + joint in positions for side in ("Left", "Right") for joint in ("UpperArm", "UpperLeg")):
        return positions["Hips"], (1.0, 0.0, 0.0, 0.0)
    center = _mass_center(positions)
    left, right, hip_l, hip_r = (
        positions[name] for name in ("LeftUpperArm", "RightUpperArm", "LeftUpperLeg", "RightUpperLeg")
    )
    up = cast(Vec3, tuple(left[axis] + right[axis] - hip_l[axis] - hip_r[axis] for axis in range(3)))
    across = cast(Vec3, tuple(right[axis] - left[axis] + hip_r[axis] - hip_l[axis] for axis in range(3)))
    forward = cross(across, up)
    if min(hypot(*up), hypot(*forward)) < 1e-10:
        return center, (1.0, 0.0, 0.0, 0.0)
    up, forward = divide(up, hypot(*up)), divide(forward, hypot(*forward))
    return center, mat3_to_quat(cast(tuple[Vec3, Vec3, Vec3], tuple(zip(cross(up, forward), up, forward, strict=True))))
