# SPDX-License-Identifier: GPL-3.0-or-later
"""Unity shoulder muscle folding on rigs with optional clavicles."""

from math import dist
import unittest

from test_h11_reference_scale import skeleton

from dotanim.core.humanoid import (
    calibrate_humanoid_rig,
    solve_humanoid_frame_forward,
    solve_humanoid_frame_inverse,
)
from dotanim.core.humanoid.bone_mapper import auto_map_humanoid_bones


def calibration(*missing_sides):
    rest, mapping, _ = skeleton()
    for side in missing_sides:
        del rest[mapping.pop(side + "Shoulder")]
    return calibrate_humanoid_rig(rest, mapping)


class ShoulderFold(unittest.TestCase):
    def test_unmapped_swings_and_twist(self):
        fit = calibration("Left", "Right")
        cases = (
            # Arm down-up, front-back, then shoulder down-up, front-back.
            (0, 0, 1, 0), (0, 0, -1, 0), (0, 0, 0, 1), (0, 0, 0, -1),
            (-0.4, 0.3, 1, 1), (0.4, -0.3, 1, -1), (0.1, -0.1, -1, 0.75),
        )
        for side in ("Left", "Right"):
            for arm_du, arm_fb, shoulder_du, shoulder_fb in cases:
                with self.subTest(side=side, down_up=shoulder_du, front_back=shoulder_fb, arm=arm_du):
                    inputs = {
                        side + " Arm Twist In-Out": 0.2,
                        side + " Arm Down-Up": arm_du,
                        side + " Arm Front-Back": arm_fb,
                        side + " Shoulder Down-Up": shoulder_du,
                        side + " Shoulder Front-Back": shoulder_fb,
                    }
                    expected = {
                        side + " Arm Twist In-Out": 0.2,
                        side + " Arm Down-Up": arm_du + 0.15 * shoulder_du,
                        side + " Arm Front-Back": arm_fb + 0.28125 * shoulder_fb,
                    }
                    self.assertEqual(
                        solve_humanoid_frame_forward(inputs, None, None, fit),
                        solve_humanoid_frame_forward(expected, None, None, fit),
                    )

    def test_fold_before_clamping(self):
        fit = calibration("Left")
        inputs = {"Left Arm Down-Up": 0.95, "Left Shoulder Down-Up": 1.0,
                  "Left Arm Front-Back": -0.9, "Left Shoulder Front-Back": -1.0}
        expected = {"Left Arm Down-Up": 1.0, "Left Arm Front-Back": -1.0}
        self.assertEqual(
            solve_humanoid_frame_forward(inputs, None, None, fit, clamp_to_limits=True),
            solve_humanoid_frame_forward(expected, None, None, fit),
        )

    def test_mapped_shoulder_moves_independently(self):
        for missing in ((), ("Left",), ("Right",)):
            fit = calibration(*missing)
            for side in ("Left", "Right"):
                if side in missing:
                    continue
                with self.subTest(side=side, missing=missing):
                    inputs = {side + " Arm Down-Up": -0.4, side + " Arm Front-Back": 0.2}
                    before = solve_humanoid_frame_forward(inputs, None, None, fit)
                    inputs.update({side + " Shoulder Down-Up": 1.0, side + " Shoulder Front-Back": -1.0})
                    after = solve_humanoid_frame_forward(inputs, None, None, fit)
                    arm = fit.bone_map[side + "UpperArm"]
                    shoulder = fit.bone_map[side + "Shoulder"]
                    self.assertEqual(before[arm], after[arm])
                    self.assertNotEqual(before[shoulder][1], after[shoulder][1])

    def test_inverse_round_trip(self):
        fit = calibration("Left", "Right")
        inputs = {
            "Left Shoulder Down-Up": 1.0, "Left Arm Down-Up": -0.4, "Left Shoulder Front-Back": -1.0,
            "Right Shoulder Down-Up": -1.0, "Right Shoulder Front-Back": 1.0,
        }
        pose = solve_humanoid_frame_forward(inputs, (0, 1, 0), None, fit)
        muscles, root_t, root_q = solve_humanoid_frame_inverse(pose, fit)
        self.assertFalse(any(" Shoulder " in name for name in muscles))
        self.assertAlmostEqual(muscles["Left Arm Down-Up"], -0.25)
        self.assertAlmostEqual(muscles["Left Arm Front-Back"], -0.28125)
        self.assertAlmostEqual(muscles["Right Arm Down-Up"], -0.15)
        self.assertAlmostEqual(muscles["Right Arm Front-Back"], 0.28125)
        decoded = solve_humanoid_frame_forward(muscles, root_t, root_q, fit)
        for name, (position, rotation) in pose.items():
            self.assertLess(dist(decoded[name][1], rotation), 1e-10, name)
            if position is not None:
                self.assertLess(dist(decoded[name][0], position), 1e-10, name)

    def test_sholder_alias_and_upper_arm(self):
        mapping = auto_map_humanoid_bones(["sholder_L", "sholder_R", "ShldrBend_L", "ShldrBend_R"])
        for side, suffix in (("Left", "_L"), ("Right", "_R")):
            self.assertEqual(mapping[side + "Shoulder"], "sholder" + suffix)
            self.assertEqual(mapping[side + "UpperArm"], "ShldrBend" + suffix)
