# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Only a complete upright automatic reference can reject an above-knee mesh minimum."""

import unittest
from math import cos, radians, sin

from test_h11_reference_scale import IDENTITY, calibrate, skeleton

from dotanim.core.humanoid import HumanDescription, HumanLimit, solve_humanoid_frame_inverse
from dotanim.core.math_utils import compose_trs, mat4_mul


def set_height(rig, joint, height):
    rest, mapping, _ = rig
    name = mapping[joint]
    matrix = rest[name]
    rest[name] = compose_trs((matrix[0][3], height, matrix[2][3]), IDENTITY, (1, 1, 1))


class PartialMesh(unittest.TestCase):
    def test_above_knees_matches_origin_scale_feet_and_travel(self):
        for units in (0.01, 1.0, 100.0):
            for toes in (False, True):
                with self.subTest(units=units, toes=toes):
                    rig = skeleton(units=0.724 * units, toes=toes, upper_chest=not toes)
                    for side in ("Left", "Right"):
                        set_height(rig, side + "LowerLeg", 0.386 * units)
                        set_height(rig, side + "Foot", 0.08 * units)
                        if toes:
                            set_height(rig, side + "Toes", 0.04 * units)
                    origin = calibrate(rig, 0.0)
                    fit = calibrate(rig, 0.65 * units)
                    self.assertAlmostEqual(fit.human_scale / units, origin.human_scale / units)
                    self.assertEqual(fit, origin)
                    hips = fit.bone_map["Hips"]
                    start = solve_humanoid_frame_inverse({}, fit)[1]
                    moved = {hips: ((0, 0.724 * units, 2 * units), IDENTITY)}
                    end = solve_humanoid_frame_inverse(moved, fit)[1]
                    self.assertAlmostEqual((end[2] - start[2]) * origin.human_scale / units, 2.0)

    def assert_mesh_retained(self, rig, minimum=0.9, **options):
        expected = calibrate(rig, None, ground_y_unity=minimum, **options)
        self.assertEqual(calibrate(rig, minimum, **options), expected)

    def test_strictly_above_both_knees(self):
        for side in ("Left", "Right"):
            rig = skeleton(toes=False)
            set_height(rig, side + "LowerLeg", 0.58)
            for minimum in (0.2, 0.55, 0.56, 0.58):
                with self.subTest(side=side, minimum=minimum):
                    self.assert_mesh_retained(rig, minimum)
            self.assertEqual(calibrate(rig, 0.59), calibrate(rig, 0.0))

    def test_rotated_raised_and_inverted(self):
        for pitch, elevation in ((35, 0), (0, 0.3), (180, 1.1)):
            with self.subTest(pitch=pitch, elevation=elevation):
                rest, mapping, parents = skeleton(toes=False)
                half = radians(pitch) / 2
                transform = compose_trs((0, elevation, 0), (cos(half), sin(half), 0, 0), (1, 1, 1))
                rotated = {name: mat4_mul(transform, matrix) for name, matrix in rest.items()}
                self.assert_mesh_retained((rotated, mapping, parents), 0.9 + elevation)

    def test_invalid_landmarks_and_unsupported_chains(self):
        for joint, height in (
            ("Head", 0.98), ("LeftFoot", 0.0), ("RightFoot", 0.28), ("LeftLowerLeg", 0.1),
            ("RightLowerLeg", 0.72), ("LeftLowerLeg", 1.1), ("LeftToes", -0.01), ("RightToes", 0.13),
        ):
            with self.subTest(joint=joint, height=height):
                rig = skeleton(toes=joint.endswith("Toes"))
                set_height(rig, joint, height)
                self.assert_mesh_retained(rig, 1.2)
        for missing in ("Chest", "RightShoulder", "LeftHand"):
            rig = skeleton(toes=False)
            del rig[1][missing]
            self.assert_mesh_retained(rig)
        rig = skeleton(toes=False)
        _, mapping, parents = rig
        parents[mapping["RightFoot"]] = mapping["LeftLowerLeg"]
        self.assert_mesh_retained(rig)

    def test_manual_metadata_and_explicit_ground_take_precedence(self):
        rig = skeleton(toes=False)
        for options in (
            {"auto_tpose": False}, {"tpose_world_mats_unity": {}}, {"tpose_world_mats_unity": rig[0]},
            {"human_description": HumanDescription()}, {"human_description": HumanDescription(arm_stretch=0.2)},
            {"human_description": HumanDescription(limits={"LeftFoot": HumanLimit(length=0.16)})},
        ):
            with self.subTest(source=list(options)):
                self.assert_mesh_retained(rig, **options)
        for ground in (0.02, 0.9):
            expected = calibrate(rig, None, ground_y_unity=ground)
            self.assertEqual(calibrate(rig, 0.9, ground_y_unity=ground), expected)
