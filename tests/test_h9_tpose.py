# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Virtual arm alignment is parent-relative and independent of bind length and side."""

import math
import unittest

import _core_import  # noqa: F401

from dotanim.core.humanoid import calibrate_humanoid_rig, estimate_tpose_world_mats_unity, muscle_solver
from dotanim.core.humanoid.avatar_meta import HumanDescription
from dotanim.core.math_utils import compose_trs


def arm(shoulder, upper, lower, side="Left"):
    lateral = -1 if side == "Left" else 1
    origin = (lateral * 0.1, 1.5, 0.0)
    points = {"Hips": (0.0, 1.0, 0.0), side + "Shoulder": origin}
    for joint, angle, length in (
        ("UpperArm", shoulder, 0.1), ("LowerArm", upper, 0.3), ("Hand", lower, 0.2),
        ("IndexProximal", lower, 0.07), ("IndexIntermediate", lower, 0.04),
    ):
        offset = length * math.cos(math.radians(angle)), length * math.sin(math.radians(angle))
        origin = origin[0] + lateral * offset[0], origin[1] + offset[1], 0.0
        points[side + joint] = origin
    rest = {name: compose_trs(point, (1., 0., 0., 0.), (1., 1., 1.)) for name, point in points.items()}
    return rest, {name: name for name in rest}


def elevation(pose, start, end):
    height = pose[end][1][3] - pose[start][1][3]
    return math.degrees(math.atan2(height, abs(pose[end][0][3] - pose[start][0][3])))


class VirtualArmFit(unittest.TestCase):
    def test_inherited_swing_is_measured_before_correcting_each_segment(self):
        for side in ("Left", "Right"):
            chain = [side + joint for joint in ("Shoulder", "UpperArm", "LowerArm", "Hand")]
            for angles, expected in (
                ((0, -45, -45), (0, -2.75, -2.75)),
                ((-22, 0, 0), (-18.9, 3.1, 3.1)),
                ((-24, 0, 0), (-18.8, 4.74, 4.74)),
                ((0, 30, 42), (0, 3.5, 4.225)),
                ((20, 5, -5), (20, 5, -5)),
                ((0, 0, 0), (0, 0, 0)),
            ):
                with self.subTest(side=side, angles=angles):
                    pose = estimate_tpose_world_mats_unity(*arm(*angles, side))
                    for start, end, angle in zip(chain[:-1], chain[1:], expected, strict=True):
                        self.assertAlmostEqual(elevation(pose, start, end), angle)

    def test_shoulder_does_not_aim_at_elbow_when_upper_arm_is_unavailable(self):
        for missing in (True, False):
            rest, mapping = arm(0, -60, -60)
            if missing:
                del mapping["LeftUpperArm"]
            else:
                rest["LeftUpperArm"] = rest["LeftShoulder"]
            calibration = calibrate_humanoid_rig(rest, mapping)
            shoulder = calibration.bones["LeftShoulder"]
            self.assertEqual(shoulder.tpose_local_q, shoulder.rest_local_q)

    def test_explicit_calibration_keeps_previous_aim_policy(self):
        rest, mapping = arm(-25, -45, -45)
        for options in ({"aim_tolerance_deg": 15.0}, {"human_description": HumanDescription()}):
            pose = estimate_tpose_world_mats_unity(rest, mapping, **options)
            self.assertAlmostEqual(elevation(pose, "LeftShoulder", "LeftUpperArm"), -25)
            self.assertAlmostEqual(elevation(pose, "LeftUpperArm", "LeftLowerArm"), 0)
        manual = calibrate_humanoid_rig(rest, mapping, auto_tpose=False)
        for bone in manual.bones.values():
            self.assertEqual(bone.rest_local_q, bone.tpose_local_q)
        partial = calibrate_humanoid_rig(rest, mapping, tpose_world_mats_unity={"Hips": rest["Hips"]})
        self.assertEqual(partial.bones["LeftShoulder"].tpose_local_q, manual.bones["LeftShoulder"].rest_local_q)
        self.assertAlmostEqual(partial.bones["LeftUpperArm"].tpose_local_q[0], math.cos(math.radians(22.5)))

    def test_finger_inherits_arm_swing_and_muscles_round_trip(self):
        calibration = calibrate_humanoid_rig(*arm(-24, -45, -45))
        for name in ("LeftHand", "LeftIndexProximal", "LeftIndexIntermediate"):
            self.assertAlmostEqual(calibration.bones[name].tpose_local_q[0], 1.0)
        values = {
            "Left Shoulder Down-Up": 0.1, "Left Arm Down-Up": 0.3, "Left Arm Twist In-Out": 0.4,
            "Left Forearm Twist In-Out": 0.2, "Left Forearm Stretch": 0.15, "Left Hand Down-Up": 0.1,
        }
        pose = muscle_solver.solve_humanoid_frame_forward(values, None, None, calibration)
        recovered, _, _ = muscle_solver.solve_humanoid_frame_inverse(pose, calibration)
        for name, value in values.items():
            self.assertAlmostEqual(recovered[name], value)
