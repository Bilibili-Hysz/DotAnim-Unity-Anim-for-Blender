# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Origin-ground HumanScale follows the actual automatic reference, not a level-arm proxy."""

import unittest
from math import cos, radians, sin

import _core_import  # noqa: F401

from dotanim.core.humanoid import (
    HumanDescription,
    HumanLimit,
    calibrate_humanoid_rig,
    posed_humanoid_world,
    solve_humanoid_frame_forward,
    solve_humanoid_frame_inverse,
)
from dotanim.core.math_utils import compose_trs

IDENTITY = (1.0, 0.0, 0.0, 0.0)


def skeleton(directions=(-1, 1), *, units=1.0, upper_chest=True, toes=True):
    points = {
        "Hips": (0, 1, 0), "Spine": (0, 1.15, 0), "Chest": (0, 1.32, 0),
        "Neck": (0, 1.56, 0), "Head": (0, 1.72, 0),
    }
    if upper_chest:
        points["UpperChest"] = (0, 1.44, 0)
    for side, sign, direction in zip(("Left", "Right"), (-1, 1), directions, strict=True):
        for joint, height in (("UpperLeg", 0.95), ("LowerLeg", 0.55), ("Foot", 0.12)):
            points[side + joint] = (sign * 0.1, height, 0)
        if toes:
            points[side + "Toes"] = (sign * 0.1, 0.03, 0.15)
        width, height = 0.08, 1.5
        points[side + "Shoulder"] = (sign * width, height, 0)
        for joint, length, angle in (("UpperArm", 0.12, 30), ("LowerArm", 0.3, 45), ("Hand", 0.2, 45)):
            width += length * cos(radians(direction * angle))
            height += length * sin(radians(direction * angle))
            points[side + joint] = (sign * width, height, 0)
    mapping = {name: "rig_" + name for name in points}
    rest = {
        mapping[name]: compose_trs(tuple(value * units for value in point), IDENTITY, (1, 1, 1))
        for name, point in points.items()
    }
    rest["helper"] = compose_trs((-0.15 * units, 1.47 * units, 0), (cos(0.2), 0, 0, sin(0.2)), (1, 1, 1))
    parents = {mapping["LeftUpperArm"]: "helper", "helper": mapping["LeftShoulder"]}
    return rest, mapping, parents


def arm_heights(direction):
    """30 degrees leaves 18.5; the inherited 11.5 correction leaves 33.5 before arm fitting."""
    upper = 1.5 + direction * 0.12 * sin(radians(18.5))
    slope = direction * sin(radians(3.325))
    return upper, upper + 0.3 * slope, upper + 0.5 * slope


def reference_height(directions, *, upper_chest=True, toes=True):
    torso = 5.25 * 1.15 + 7.25 * 1.32 + 4.5 * 1.72
    if upper_chest:
        torso += 9 * 1.44 + 3.5 * 1.56 + 2 * 3.25 * 1.5
    else:
        torso += 6.5 * 1.56 + 2 * 6.25 * 1.5
    leg = 9 * 0.95 + 7 * 0.55 + 2.8 * 0.12 + 0.2 * (0.03 if toes else 0.12)
    upper, elbow, hand = arm_heights(directions[0])
    left = 2 * upper + elbow + 1.25 * hand
    upper, elbow, hand = arm_heights(directions[1])
    right = 1.25 * upper + 1.75 * elbow + 1.25 * hand
    return (torso + 2 * leg + left + right) / 82.5


def calibrate(rig, mesh=0.0, **options):
    rest, mapping, parents = rig
    return calibrate_humanoid_rig(rest, mapping, parent_map=parents, mesh_ground_y_unity=mesh, **options)


class ReferenceScale(unittest.TestCase):
    def test_virtual_landmarks_and_asymmetric_direction(self):
        for directions in ((-1, -1), (-1, 1), (1, -1), (0, 1)):
            with self.subTest(directions=directions):
                rig = skeleton(directions)
                fit = calibrate(rig, mesh=-0.2)
                neutral = {bone.rig_bone: (None, bone.tpose_local_q) for bone in fit.bones.values()}
                world = posed_humanoid_world(neutral, fit)
                for side, direction in zip(("Left", "Right"), directions, strict=True):
                    for joint, height in zip(("UpperArm", "LowerArm", "Hand"), arm_heights(direction), strict=True):
                        self.assertAlmostEqual(world[side + joint][0][1], height, places=12)
                self.assertAlmostEqual(fit.human_scale, reference_height(directions), places=12)
                self.assertNotAlmostEqual(fit.human_scale, fit.body_rest_pos[1])
                self.assertAlmostEqual(solve_humanoid_frame_inverse(neutral, fit)[1][1], 1.0, places=12)
                authored = calibrate(rig, ground_y_unity=0.0)
                self.assertEqual(fit.body_rest_pos, authored.body_rest_pos)
                self.assertEqual(fit.body_rest_q, authored.body_rest_q)
                self.assertEqual(fit.bones, authored.bones)

    def test_root_travel_covaries_with_units_and_optional_landmarks(self):
        for units in (0.01, 1.0, 100.0):
            for upper_chest, toes in ((False, True), (True, False)):
                with self.subTest(units=units, upper_chest=upper_chest, toes=toes):
                    options = dict(upper_chest=upper_chest, toes=toes)
                    fit = calibrate(skeleton(units=units, **options))
                    expected = reference_height((-1, 1), **options)
                    self.assertAlmostEqual(fit.human_scale / units, expected, places=12)
                    hips = fit.bone_map["Hips"]
                    shift = (0.4, 0.2, -1.5)
                    moved = (0.4 * units, 1.2 * units, -1.5 * units)
                    pose = solve_humanoid_frame_forward({}, None, None, fit, include_root=False)
                    start = solve_humanoid_frame_inverse(pose, fit)[1]
                    pose[hips] = moved, IDENTITY
                    channels = solve_humanoid_frame_inverse(pose, fit)
                    for before, after, delta in zip(start, channels[1], shift, strict=True):
                        self.assertAlmostEqual(after - before, delta / expected, places=12)
                    decoded = solve_humanoid_frame_forward(*channels, fit)[hips][0]
                    for actual, target in zip(decoded, moved, strict=True):
                        self.assertAlmostEqual(actual / units, target / units, places=10)

    def test_sparse_nonstandard_and_invalid_chains_keep_previous_scale(self):
        for missing in ("Chest", "Neck", "RightShoulder", "RightHand"):
            with self.subTest(missing=missing):
                rig = skeleton()
                del rig[1][missing]
                self.assertEqual(calibrate(rig), calibrate(rig, ground_y_unity=0.0))
        for joint, parent in (("RightShoulder", "Spine"), ("RightToes", "LeftFoot"), ("Head", None)):
            with self.subTest(joint=joint):
                rig = skeleton()
                _, mapping, parents = rig
                parents[mapping[joint]] = mapping.get(parent)
                self.assertEqual(calibrate(rig), calibrate(rig, ground_y_unity=0.0))
        for joint, height in (("LeftFoot", 0.0), ("RightFoot", 1.1), ("Hips", 0.0), ("Head", 0.9)):
            with self.subTest(joint=joint):
                rig = skeleton()
                rest, mapping, _ = rig
                rest[mapping[joint]] = compose_trs((0, height, 0), IDENTITY, (1, 1, 1))
                self.assertEqual(calibrate(rig), calibrate(rig, ground_y_unity=0.0))

    def test_nonzero_ground_and_reference_precedence(self):
        rig = skeleton()
        for options in (
            {"auto_tpose": False}, {"ground_y_unity": 0.0}, {"human_description": HumanDescription()},
            {"tpose_world_mats_unity": {}}, {"tpose_world_mats_unity": rig[0]},
        ):
            with self.subTest(source=list(options)):
                fit = calibrate(rig, **options)
                self.assertAlmostEqual(fit.human_scale, fit.body_rest_pos[1], places=12)
        for mesh, ground in ((None, 0.03), (0.02, 0.02)):
            fit = calibrate(rig, mesh)
            self.assertAlmostEqual(fit.human_scale, fit.body_rest_pos[1] - ground, places=12)
            self.assertAlmostEqual(fit.bones["LeftFoot"].axis_length, 0.12 - ground)
        avatar = HumanDescription(limits={"RightFoot": HumanLimit(length=0.17)})
        fit = calibrate(rig, human_description=avatar)
        self.assertAlmostEqual(fit.human_scale, fit.body_rest_pos[1] + 0.05, places=12)
        self.assertAlmostEqual(fit.bones["LeftFoot"].axis_length, 0.17)

    def test_nonzero_ground_retains_bilateral_arm_estimate(self):
        fit = calibrate(skeleton((-1, -1)), mesh=0.02)
        level = reference_height((0, 0)) - 2 * 4.25 * 0.12 * sin(radians(30)) / 82.5
        self.assertAlmostEqual(fit.human_scale, level - 0.02, places=12)
        self.assertNotAlmostEqual(fit.human_scale, reference_height((-1, -1)) - 0.02)
