# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
'''Centered twist recovery and clip-local branch selection.'''

import unittest
from math import cos, dist, sin

from test_limb_projection import authored, euler, limb

from dotanim.core.humanoid import muscle_solver
from dotanim.core.humanoid.human_trait import BONE_MUSCLES
from dotanim.core.math_utils import quat_dot


def custom_limits(calibration, chain, centers):
    for name, center in zip(chain[:2], centers, strict=True):
        bone = calibration.bones[name]
        bone.min_deg = (-104., *bone.min_deg[1:])
        bone.max_deg = (66., *bone.max_deg[1:])
        bone.center_deg = (center, *bone.center_deg[1:])


def total_rolls(calibration, chain, muscles):
    for name in chain[:2]:
        bone = calibration.bones[name]
        value = muscles[BONE_MUSCLES[name][0].name]
        yield bone.center_deg[0] + value * (bone.max_deg[0] if value >= 0 else -bone.min_deg[0])


class ZeroShare(unittest.TestCase):
    def test_centered_source_and_out_of_range_totals(self):
        for shares in ((0., .5), (.37, .62)):
            calibration, chain = limb('Right', 'Arm', *shares)
            custom_limits(calibration, chain, (35., -18.))
            solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
            forward = muscle_solver.prepare_humanoid_forward(calibration)
            for upper, lower in [(2., -1.5), (-1.5, .25)]:
                muscles = {
                    'Right Arm Twist In-Out': upper,
                    'Right Forearm Twist In-Out': lower,
                    'Right Forearm Stretch': .6,
                }
                pose = forward(muscles, None, None)
                recovered = solve(pose)[0]
                single = muscle_solver.solve_humanoid_frame_inverse(pose, calibration)[0]
                for name, value in muscles.items():
                    self.assertAlmostEqual(recovered[name], value)
                    self.assertAlmostEqual(single[name], value)
            outside = {
                'Right Arm Twist In-Out': 2.4,
                'Right Forearm Twist In-Out': -1.7,
                'Right Forearm Stretch': .6,
            }
            self.assertGreater(min(map(abs, total_rolls(calibration, chain, outside))), 180.)
            self.check_projection(calibration, chain, forward(outside, None, None))

    def check_projection(self, calibration, chain, pose):
        result = muscle_solver.solve_humanoid_frame_inverse(pose, calibration)
        self.assertLess(max(map(abs, total_rolls(calibration, chain, result[0]))), 180.)
        target = muscle_solver.posed_humanoid_world(pose, calibration)
        decoded = muscle_solver.solve_humanoid_frame_forward(*result, calibration)
        world = muscle_solver.posed_humanoid_world(decoded, calibration)
        for name in chain:
            self.assertLess(dist(target[name][0], world[name][0]), 1e-7)
        self.assertAlmostEqual(abs(quat_dot(target[chain[2]][1], world[chain[2]][1])), 1., places=9)
        return result

    def test_single_frame_and_new_clip_ignore_preceding_branch(self):
        calibration, chain = limb('Right', 'Arm', .37, .62)
        custom_limits(calibration, chain, (35., -18.))
        rotations = euler(67, 17, -13), euler(40, 60, 15), euler(-42, 12, 16)
        pose = authored(calibration, chain, rotations)
        expected = self.check_projection(calibration, chain, pose)
        solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
        preceding = euler(12 + 5 * sin(1.), -14, 18), euler(3, 3.2 * cos(1.), 3.2 * sin(1.)), euler(17, -7, 12)
        solve(authored(calibration, chain, preceding))
        fresh = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
        self.assertEqual(fresh(pose), expected)
