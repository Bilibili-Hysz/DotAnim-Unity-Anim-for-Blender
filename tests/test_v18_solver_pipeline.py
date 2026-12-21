# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Curve cursor, rotation math and Humanoid regression vectors from c3536ff."""

import math
import random
import unittest
from unittest.mock import patch

import _core_import  # noqa: F401

from dotanim.core.evaluator import evaluate_curve, evaluate_curve_at_times
from dotanim.core.humanoid import calibrate_humanoid_rig, solve_humanoid_frame_forward, solve_humanoid_frame_inverse
from dotanim.core.humanoid.muscle_solver import prepare_humanoid_forward, prepare_humanoid_inverse
from dotanim.core.humanoid.sampling import prepare_human_track, sample_human_track
from dotanim.core.ir import FloatTrack, Keyframe
from dotanim.core.math_utils import (
    compose_trs, decompose_trs, mat3_to_quat, quat_dot, quat_mul, quat_normalize, quat_to_mat3,
)


class CurveSampling(unittest.TestCase):
    def setUp(self):
        self.keys = [
            Keyframe(0., .25, out_slope=2., weighted_mode=2, out_weight=.78),
            Keyframe(.5, 1., in_slope=-.7, out_slope=math.inf, weighted_mode=1, in_weight=.45),
            Keyframe(1., 3.), Keyframe(1., 4., out_slope=-2.), Keyframe(2., -.8, in_slope=.5),
        ]
        self.times = [i / 12 for i in range(-55, 86)] + [1., .5, .5, 2., 0., -.1, 1.2, .25, 1.]

    def test_modes_reversals_and_duplicate_knots(self):
        for keys in ([], self.keys[:1], self.keys[2:4], self.keys):
            for pre in range(5):
                for post in range(5):
                    for times in (self.times, sorted(self.times)):
                        expected = [evaluate_curve(keys, time, pre, post) for time in times]
                        actual = evaluate_curve_at_times(keys, iter(times), pre_infinity=pre, post_infinity=post)
                        self.assertEqual(actual, expected)

    def test_sorted_grid_scans_once(self):
        times = sorted(self.times)
        expected = [evaluate_curve(self.keys, time) for time in times]
        with patch('dotanim.core.evaluator.bisect_right', side_effect=AssertionError('unexpected search')):
            self.assertEqual(evaluate_curve_at_times(self.keys, times), expected)

    def test_dense_cells_and_jumps(self):
        for pre, post in ((2, 2), (0, 1), (1, 0)):
            track = FloatTrack('', 'RootT.x', 95, self.keys, pre, post)
            for rate in (None, 0., 2., 3.125, 30.):
                sample = prepare_human_track(track, rate)
                for time in self.times:
                    self.assertEqual(sample(time), sample_human_track(track, time, rate))


class RotationMath(unittest.TestCase):
    def assert_vector(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-14)

    def test_quaternion_primitives(self):
        rng = random.Random(1802)
        inputs = [(0., 0., 0., 0.), (5e-324, 0., 0., 0.), (0., 1., 1., 1.)]
        inputs.extend(tuple(rng.uniform(-1., 1.) for _ in range(4)) for _ in range(300))
        for q in inputs:
            length = math.hypot(*q)
            unit = tuple(v / length for v in q) if length else (1., 0., 0., 0.)
            self.assert_vector(quat_normalize(q), unit)
            w, x, y, z = unit
            right = (.3, -.7, .5, .6)
            rows = ((w, -x, -y, -z), (x, w, -z, y), (y, z, w, -x), (z, -y, x, w))
            expected = [math.fsum(a * b for a, b in zip(row, right)) for row in rows]
            self.assert_vector(quat_mul(unit, right), expected)
            self.assertAlmostEqual(quat_dot(unit, right), math.fsum(a * b for a, b in zip(unit, right)), delta=1e-14)
            matrix = (
                (1 - 2 * (y**2 + z**2), 2 * (x*y - w*z), 2 * (x*z + w*y)),
                (2 * (x*y + w*z), 1 - 2 * (x**2 + z**2), 2 * (y*z - w*x)),
                (2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x**2 + y**2)),
            )
            for actual, reference in zip(quat_to_mat3(q), matrix):
                self.assert_vector(actual, reference)
            axis = 0 if sum(matrix[i][i] for i in range(3)) > 0 else max(range(1, 4), key=lambda i: abs(unit[i]))
            self.assert_vector(mat3_to_quat(matrix), unit if unit[axis] >= 0 else tuple(-v for v in unit))

    def test_zero_and_reflected_scale(self):
        for scale in ((0., 0., 0.), (-2., 0., 0.), (0., 1., -1.), (2., 3., -4.)):
            matrix = compose_trs((1., 2., 3.), (.5, -.3, .1, .2), scale)
            for actual, expected in zip(compose_trs(*decompose_trs(matrix)), matrix):
                self.assert_vector(actual, expected)


class HumanoidReference(unittest.TestCase):
    def assert_vector(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-12)

    def test_folded_channels_twist_translation_and_projection(self):
        points = {
            'LeftUpperLeg': (-.1, .95, 0.),
            'Hips': (0., 1., 0.), 'Spine': (0., 1.25, 0.), 'Head': (0., 1.7, 0.),
            'LeftUpperArm': (-.18, 1.51, .02), 'LeftLowerArm': (-.43, 1.39, .08), 'LeftHand': (-.63, 1.26, .1),
        }
        rest = {name: compose_trs(p, (1., 0., 0., 0.), (1., 1., 1.)) for name, p in points.items()}
        calib = calibrate_humanoid_rig(rest, {name: name for name in points}, auto_tpose=False)
        values = {
            'Chest Front-Back': .34, 'Spine Left-Right': -.16, 'Neck Turn Left-Right': .2,
            'Left Shoulder Down-Up': -.5, 'Left Arm Twist In-Out': .63, 'Left Arm Front-Back': -.43,
            'Left Forearm Twist In-Out': -.32, 'Left Forearm Stretch': .28, 'Left Hand In-Out': .52,
            'LeftUpperLegTDOF.x': .03,
        }
        root_t = (.2, 1.1, -.4)
        root_q = (.81, .32, -.27, .16)
        orientation = (.8749729117327258, .34566831080799043, -.29165763724424193, .17283415540399522)
        expected = {
            'LeftUpperLeg': ((-.1, -.02, 0.), (.9659258262890683, -.25881904510252074, 0., 0.)),
            'Spine': (None, (.9914388966233314, -.11822193090822469, 0., .055430039821760355)),
            'Head': (None, (.9975640502598242, 0., .06975647374412536, 0.)),
            'LeftUpperArm': (None, (.7007530296195541, -.30823637848457464, .31412032354476077, .5614837030527826)),
            'LeftLowerArm': (None, (.8815568447820247, -.02542840783867631, .4355219491617803, -.18036506671491315)),
            'LeftHand': (None, (.9758157159874641, .19752687908726854, -.0834348313750603, -.04249057993640306)),
            'Hips': (root_t, orientation),
        }
        forward = prepare_humanoid_forward(calib)
        forward({}, None, None)
        for pose in (forward(values, root_t, root_q), solve_humanoid_frame_forward(values, root_t, root_q, calib)):
            self.assertEqual(pose.keys(), expected.keys())
            for name, (position, quat) in expected.items():
                self.assert_vector(pose[name][1], quat)
                if position is None:
                    self.assertIsNone(pose[name][0])
                else:
                    self.assert_vector(pose[name][0], position)

        # Edit the wrist to exercise the inverse limb projection independently of the forward solve.
        expected['LeftHand'] = None, (.9, .1, -.3, .2)
        muscles = {
            'LeftUpperLegTDOF.x': .03, 'LeftUpperLegTDOF.y': 0., 'LeftUpperLegTDOF.z': 0.,
            'Left Upper Leg Twist In-Out': 0., 'Left Upper Leg In-Out': 0., 'Left Upper Leg Front-Back': 0.,
            'Spine Twist Left-Right': 0., 'Spine Left-Right': -.16, 'Spine Front-Back': .34,
            'Head Turn Left-Right': .2, 'Head Tilt Left-Right': 0., 'Head Nod Down-Up': 0.,
            'Left Arm Twist In-Out': .63, 'Left Arm Front-Back': -.43, 'Left Arm Down-Up': -.075,
            'Left Forearm Twist In-Out': -.024582046750437757, 'Left Forearm Stretch': .28,
            'Left Hand In-Out': .9612845505364762, 'Left Hand Down-Up': -.27577786860181186,
        }
        inverse = prepare_humanoid_inverse(calib)
        inverse({})
        for result in (inverse(expected), solve_humanoid_frame_inverse(expected, calib)):
            actual, translation, rotation = result
            self.assertEqual(actual.keys(), muscles.keys())
            self.assert_vector([actual[name] for name in muscles], muscles.values())
            self.assert_vector(translation, root_t)
            self.assert_vector(rotation, orientation)
