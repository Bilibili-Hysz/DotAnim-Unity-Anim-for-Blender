# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Continuous limb projection under pole ambiguity and centered twist limits."""

from itertools import product
from math import dist
import unittest

from test_h9_continuity import angle, playback
from test_limb_projection import authored, limb, rotation

from dotanim.core.humanoid import muscle_solver
from dotanim.core.humanoid.human_trait import BONE_MUSCLES
from dotanim.core.math_utils import quat_conjugate, quat_mul


def totals(calibration, chain, values):
    result = []
    for name in chain[:2]:
        bone = calibration.bones[name]
        value = values[BONE_MUSCLES[name][0].name]
        result.append(bone.center_deg[0] + value * (bone.max_deg[0] if value >= 0 else -bone.min_deg[0]))
    return result


class SwivelProjection(unittest.TestCase):
    def test_small_wrist_edit_with_both_rolls_near_half_turn(self):
        calibration, chain = limb('Right', 'Arm', .5, .5)
        for sign in (-1, 1):
            solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
            source = {
                'Right Arm Twist In-Out': sign * 179.5 / 90,
                'Right Forearm Twist In-Out': sign * 179.5 / 90,
                'Right Forearm Stretch': .6,
            }
            pose = muscle_solver.solve_humanoid_frame_forward(source, None, None, calibration)
            before = totals(calibration, chain, solve(pose)[0])
            pose[chain[2]] = None, quat_mul(pose[chain[2]][1], rotation(0, -sign * .1))
            values = solve(pose)[0]
            self.assertLess(dist(before, totals(calibration, chain, values)), .2)
            actual = playback(calibration, chain, values)
            target = muscle_solver.posed_humanoid_world(pose, calibration)
            for name in chain:
                self.assertLess(angle(actual[name][1], target[name][1]), .1)

    def test_pole_revolution_near_extension_does_not_wind_up(self):
        calibration, chain = limb('Right', 'Arm', .5, .5)
        for direction, density in product((-1, 1), (1, 3)):
            solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
            previous = None
            for tick in range(60 * density + 1):
                time = tick / density
                azimuth = rotation(0, direction * min(360, time * 9))
                bend = rotation(1, 5 + 2 * max(0, time - 40))
                hinge = quat_mul(quat_mul(azimuth, bend), quat_conjugate(azimuth))
                pose = authored(calibration, chain, (
                    rotation(0, 15), quat_mul(hinge, rotation(0, 20)), rotation(0, 5),
                ))
                values = solve(pose)[0]
                current = totals(calibration, chain, values)
                self.assertLess(max(map(abs, current)), 70.)
                if previous:
                    self.assertLess(max(abs(first - second) for first, second in zip(current, previous)), 17.)
                actual = playback(calibration, chain, values)
                target = muscle_solver.posed_humanoid_world(pose, calibration)
                self.assertLess(dist(actual[chain[1]][0], target[chain[1]][0]), .021)
                self.assertLess(dist(actual[chain[2]][0], target[chain[2]][0]), 1e-7)
                self.assertLess(angle(actual[chain[2]][1], target[chain[2]][1]), .001)
                previous = current
            self.assertAlmostEqual(current[0], -15.)

    def test_centered_twist_crosses_and_returns_on_both_joints(self):
        for joint, sign in product((0, 1), (-1, 1)):
            calibration, chain = limb('Right', 'Arm', .5, .5)
            bone = calibration.bones[chain[joint]]
            bone.center_deg = sign * 25., *bone.center_deg[1:]
            bone.min_deg = -65., *bone.min_deg[1:]
            bone.max_deg = 75., *bone.max_deg[1:]
            solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
            previous = None
            for excursion in (*range(168, 187, 2), *range(184, 167, -2)):
                source = {'Right Arm Front-Back': .3, 'Right Arm Down-Up': .4, 'Right Forearm Stretch': 1.05}
                source[BONE_MUSCLES[chain[1 - joint]][0].name] = -sign * 100 / 90
                source[BONE_MUSCLES[chain[joint]][0].name] = sign * (excursion - 25) / (75 if sign > 0 else 65)
                pose = muscle_solver.solve_humanoid_frame_forward(source, None, None, calibration)
                pose[chain[2]] = None, quat_mul(pose[chain[2]][1], rotation(0, .3))
                values = solve(pose)[0]
                current = totals(calibration, chain, values)
                self.assertLess(max(map(abs, current)), 180.)
                if previous:
                    self.assertLess(dist(current, previous), 4.)
                target = muscle_solver.posed_humanoid_world(pose, calibration)
                actual = playback(calibration, chain, values)
                self.assertLess(dist(actual[chain[2]][0], target[chain[2]][0]), 1e-7)
                self.assertLess(angle(actual[chain[2]][1], target[chain[2]][1]), .001)
                for name in chain[:2]:
                    self.assertLess(angle(actual[name][1], target[name][1]), 5.)
                previous = current
            self.assertAlmostEqual(current[joint], sign * 168, delta=.4)
