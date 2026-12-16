# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Default virtual hand fitting limits elevation without leveling the palm."""

import math
import unittest

import _core_import  # noqa: F401

from dotanim.core.humanoid import calibrate_humanoid_rig, estimate_tpose_world_mats_unity
from dotanim.core.humanoid.avatar_meta import HumanDescription, SkeletonBonePose
from dotanim.core.math_utils import compose_trs


def hand_rig(side, elevation, azimuth=0.0, forearm=0.0):
    sign = -1 if side == "Left" else 1
    pitch, yaw, slope = map(math.radians, (elevation, azimuth, forearm))
    wrist = (sign * 0.6, 1.5, 0.0)
    span = 0.08 * math.cos(pitch)
    points = {
        "Hips": (0.0, 1.0, 0.0),
        side + "LowerArm": (wrist[0] - sign * 0.3 * math.cos(slope), wrist[1] - 0.3 * math.sin(slope), 0.0),
        side + "Hand": wrist,
        side + "MiddleProximal": (
            wrist[0] + sign * span * math.cos(yaw), wrist[1] + 0.08 * math.sin(pitch), span * math.sin(yaw),
        ),
    }
    rest = {name: compose_trs(point, (1., 0., 0., 0.), (1., 1., 1.)) for name, point in points.items()}
    return rest, {name: name for name in rest}


def angles(pose, side):
    wrist, middle = pose[side + "Hand"], pose[side + "MiddleProximal"]
    lateral, height, depth = (middle[row][3] - wrist[row][3] for row in range(3))
    elevation = math.asin(height / math.hypot(lateral, height, depth))
    return math.degrees(elevation), math.degrees(math.atan2(depth, abs(lateral)))


class VirtualHandFit(unittest.TestCase):
    def test_signed_latitude_limit_preserves_azimuth(self):
        for side in ("Left", "Right"):
            for pitch, yaw, expected in (
                (-3.84, 9.03, -3.84), (0, 35, 0), (10, 25, 10), (-10, -25, -10),
                (10.01, 0, 9.4995), (-10.01, 0, -9.4995), (14, 30, 9.3), (-24, -32, -8.8),
            ):
                with self.subTest(side=side, pitch=pitch, yaw=yaw):
                    pose = estimate_tpose_world_mats_unity(*hand_rig(side, pitch, yaw))
                    elevation, azimuth = angles(pose, side)
                    self.assertAlmostEqual(elevation, expected)
                    self.assertAlmostEqual(azimuth, yaw)

    def test_hand_measured_after_forearm_and_inherited_by_finger(self):
        rest, mapping = hand_rig("Right", 12, forearm=30)
        pose = estimate_tpose_world_mats_unity(rest, mapping)
        self.assertAlmostEqual(angles(pose, "Right")[0], -9.275)
        finger = calibrate_humanoid_rig(rest, mapping).bones["RightMiddleProximal"]
        self.assertAlmostEqual(finger.tpose_local_q[0], 1.0)

    def test_no_guess_from_other_digit_tip_or_vertical_direction(self):
        for case in ("missing", "coincident", "tip", "vertical"):
            with self.subTest(case=case):
                rest, mapping = hand_rig("Left", 90 if case == "vertical" else 40)
                tip = tuple(row[3] for row in rest["LeftMiddleProximal"][:3])
                if case != "tip":
                    mapping["LeftIndexProximal"] = "index"
                    rest["index"] = rest["LeftMiddleProximal"]
                if case in ("missing", "tip"):
                    del mapping["LeftMiddleProximal"]
                elif case == "coincident":
                    rest["LeftMiddleProximal"] = rest["LeftHand"]
                fit = calibrate_humanoid_rig(rest, mapping, end_sites_unity={"LeftHand": tip})
                hand = fit.bones["LeftHand"]
                self.assertEqual(hand.tpose_local_q, hand.rest_local_q)

    def test_explicit_and_authored_pose_paths_keep_previous_policy(self):
        rest, mapping = hand_rig("Left", 24)
        for options in ({"aim_tolerance_deg": 15.0}, {"human_description": HumanDescription()}):
            pose = estimate_tpose_world_mats_unity(rest, mapping, **options)
            self.assertAlmostEqual(angles(pose, "Left")[0], 0)
        identity, scale = (1., 0., 0., 0.), (1., 1., 1.)
        description = HumanDescription(skeleton={
            "LeftLowerArm": SkeletonBonePose("LeftLowerArm", (-0.3, 1.5, 0.), identity, scale),
            "LeftHand": SkeletonBonePose("LeftHand", (-0.3, 0., 0.), identity, scale, "LeftLowerArm"),
        })
        for options in ({"human_description": description}, {"auto_tpose": False}, {"tpose_world_mats_unity": rest}):
            hand = calibrate_humanoid_rig(rest, mapping, **options).bones["LeftHand"]
            self.assertEqual(hand.tpose_local_q, hand.rest_local_q)
