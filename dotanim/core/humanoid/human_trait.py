# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Unity HumanBodyBones and HumanTrait DOFs, in Unity's +Y up, +Z forward space."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from math import sqrt

from ..math_utils import Vec3

_SIDES = ("Left", "Right")
_FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
_PHALANGES = ("Proximal", "Intermediate", "Distal")
FINGER_BONES: tuple[str, ...] = tuple(side + digit + joint for side in _SIDES
                                      for digit in _FINGERS for joint in _PHALANGES)
HUMAN_BONES: tuple[str, ...] = (
    "Hips", "LeftUpperLeg", "RightUpperLeg", "LeftLowerLeg", "RightLowerLeg", "LeftFoot", "RightFoot",
    "Spine", "Chest", "Neck", "Head", "LeftShoulder", "RightShoulder", "LeftUpperArm", "RightUpperArm",
    "LeftLowerArm", "RightLowerArm", "LeftHand", "RightHand", "LeftToes", "RightToes", "LeftEye", "RightEye",
    "Jaw", *FINGER_BONES, "UpperChest",
)


def unity_human_bone_name(human: str) -> str:
    """Return the HumanTrait name Unity serializes for a HumanBodyBones key."""
    return re.sub(r'(?<!^)(?=[A-Z])', ' ', human) if human in FINGER_BONES else human


def _build_bone_parents() -> dict[str, str | None]:
    parents = {
        "Hips": None, "Spine": "Hips", "Chest": "Spine", "UpperChest": "Chest", "Neck": "UpperChest",
        "Head": "Neck", "Jaw": "Head",
    }
    for side in _SIDES:
        for chain in (("Hips", "UpperLeg", "LowerLeg", "Foot", "Toes"),
                       ("UpperChest", "Shoulder", "UpperArm", "LowerArm", "Hand"), ("Head", "Eye")):
            parent = chain[0]
            for joint in chain[1:]:
                parents[side + joint] = parent
                parent = side + joint
        for finger in _FINGERS:
            parent = side + "Hand"
            for joint in _PHALANGES:
                parents[side + finger + joint] = parent
                parent = side + finger + joint
    return parents


HUMAN_BONE_PARENTS = _build_bone_parents()
REQUIRED_HUMAN_BONES: frozenset[str] = frozenset((
    "Hips", "Spine", "Head", *(side + bone for side in _SIDES for bone in
                              ("UpperLeg", "LowerLeg", "Foot", "UpperArm", "LowerArm", "Hand")),
))
OPTIONAL_HUMAN_BONES: frozenset[str] = frozenset(HUMAN_BONES) - REQUIRED_HUMAN_BONES
TDOF_BONES = ('Chest', 'UpperChest', 'Neck', 'LeftUpperLeg', 'RightUpperLeg', 'LeftShoulder', 'RightShoulder')
TDOF_CHANNELS = {f'{bone}TDOF.{axis}': bone for bone in TDOF_BONES for axis in 'xyz'}
IK_GOALS = ('LeftFoot', 'RightFoot', 'LeftHand', 'RightHand')


@dataclass(slots=True, frozen=True)
class MuscleSpec:
    """One HumanTrait DOF: limits are excursions from center, not absolute T-pose angles."""

    index: int
    name: str
    bone: str
    dof_axis: int
    default_min: float
    default_max: float
    sign: float = 1.0
    default_center: float = 0.0


def _definitions() -> Iterator[tuple[str, str, int, float, float, float, float]]:
    for bone in ("Spine", "Chest", "UpperChest", "Neck", "Head"):
        motions = (("Nod Down-Up", "Tilt Left-Right", "Turn Left-Right") if bone in ("Neck", "Head")
                   else ("Front-Back", "Left-Right", "Twist Left-Right"))
        limit = 20.0 if bone == "UpperChest" else 40.0
        for motion, axis in zip(motions, (2, 1, 0), strict=True):
            yield f"{bone} {motion}", bone, axis, -limit, limit, 1., 0.
    for side in _SIDES:
        yield f"{side} Eye Down-Up", side + "Eye", 2, -10., 15., -1., 0.
        yield f"{side} Eye In-Out", side + "Eye", 1, -20., 20., 1. if side == "Left" else -1., 0.
    yield "Jaw Close", "Jaw", 2, -10., 10., -1., -10.
    yield "Jaw Left-Right", "Jaw", 1, -10., 10., 1., 0.
    for side in _SIDES:
        outward = 1. if side == "Left" else -1.
        for motion, bone, axis, low, high, sign, center in (
            ("Upper Leg Front-Back", "UpperLeg", 2, -90., 50., 1., -30.),
            ("Upper Leg In-Out", "UpperLeg", 1, -60., 60., outward, 0.),
            ("Upper Leg Twist In-Out", "UpperLeg", 0, -60., 60., outward, 0.),
            ("Lower Leg Stretch", "LowerLeg", 2, -80., 80., -1., -80.),
            ("Lower Leg Twist In-Out", "LowerLeg", 0, -90., 90., outward, 0.),
            ("Foot Up-Down", "Foot", 2, -50., 50., 1., 0.),
            ("Foot Twist In-Out", "Foot", 1, -30., 30., outward, 0.),
            ("Toes Up-Down", "Toes", 2, -50., 50., 1., 0.),
        ):
            yield f"{side} {motion}", side + bone, axis, low, high, sign, center
    for side in _SIDES:
        mirror = -1. if side == "Left" else 1.
        for motion, bone, axis, low, high, sign, center in (
            ("Shoulder Down-Up", "Shoulder", 2, -15., 30., 1., 0.),
            ("Shoulder Front-Back", "Shoulder", 1, -15., 15., mirror, 0.),
            ("Arm Down-Up", "UpperArm", 2, -60., 100., 1., -40.),
            ("Arm Front-Back", "UpperArm", 1, -100., 100., mirror, -30.),
            ("Arm Twist In-Out", "UpperArm", 0, -90., 90., -mirror, 0.),
            ("Forearm Stretch", "LowerArm", 2, -80., 80., 1., -80.),
            ("Forearm Twist In-Out", "LowerArm", 0, -90., 90., -mirror, 0.),
            ("Hand Down-Up", "Hand", 2, -80., 80., 1., 0.),
            ("Hand In-Out", "Hand", 1, -40., 40., mirror, 0.),
        ):
            yield f"{side} {motion}", side + bone, axis, low, high, sign, center
    for side in _SIDES:
        for digit, spread in zip(_FINGERS, (25., 20., 7.5, 7.5, 20.), strict=True):
            thumb = digit == "Thumb"
            mirror = -1. if side == "Left" else 1.
            prefix = f"{side}Hand.{digit}."
            bone = side + digit
            yield (prefix + "1 Stretched", bone + "Proximal", 2, -20. if thumb else -50., 20. if thumb else 50.,
                   1., 14.25 if thumb else -33.40)
            spread_sign = -mirror if digit in ("Index", "Middle") else mirror
            spread_center = -14.25 if thumb else 9.15 if digit in ("Index", "Little") else 4.58
            yield prefix + "Spread", bone + "Proximal", 1, -spread, spread, spread_sign, spread_center
            for number, joint in enumerate(_PHALANGES[1:], 2):
                yield (prefix + f"{number} Stretched", bone + joint, 2, -40. if thumb else -45.,
                       35. if thumb else 45., 1., -22.62 if thumb else -36.53)


MUSCLES: tuple[MuscleSpec, ...] = tuple(MuscleSpec(index, *row) for index, row in enumerate(_definitions()))
MUSCLE_BY_NAME = {spec.name: spec for spec in MUSCLES}
MUSCLE_BY_INDEX = {spec.index: spec for spec in MUSCLES}
_BY_DOF = {(spec.bone, spec.dof_axis): spec for spec in MUSCLES}
BONE_MUSCLES: dict[str, tuple[MuscleSpec | None, MuscleSpec | None, MuscleSpec | None]] = {
    bone: (_BY_DOF.get((bone, 0)), _BY_DOF.get((bone, 1)), _BY_DOF.get((bone, 2))) for bone in HUMAN_BONES
}


def _tpose_axes(bone: str) -> tuple[Vec3, Vec3]:
    """World directions of muscle-frame X (longitudinal) and Y (swing normal)."""
    up, back, forward, down = (0., 1., 0.), (0., 0., -1.), (0., 0., 1.), (0., -1., 0.)
    if bone.endswith(("Leg", "Foot")):
        return down, back
    if bone.endswith(("Toes", "Eye")) or bone == "Jaw":
        return forward, down
    if bone.startswith(_SIDES):
        lateral = -1. if bone.startswith("Left") else 1.
        if "Thumb" in bone:
            diagonal = sqrt(0.5)
            return (lateral * diagonal, 0., diagonal), (lateral * -diagonal, 0., diagonal)
        return (lateral, 0., 0.), back if bone.endswith("LowerArm") else up
    return up, back


CANONICAL_TPOSE_AXES: dict[str, tuple[Vec3, Vec3]] = {bone: _tpose_axes(bone) for bone in HUMAN_BONES}
_ROOT_ATTRIBUTES = frozenset([*(f"RootT.{axis}" for axis in "xyz"), *(f"RootQ.{axis}" for axis in "xyzw")])


def is_humanoid_muscle(attribute: str) -> bool:
    """Whether the attribute is one of the 95 serialized muscle names."""
    return attribute in MUSCLE_BY_NAME


def is_humanoid_root(attribute: str) -> bool:
    """Whether the attribute is a RootT or RootQ component (not an IK goal)."""
    return attribute in _ROOT_ATTRIBUTES
