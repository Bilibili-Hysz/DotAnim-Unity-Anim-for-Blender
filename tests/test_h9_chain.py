# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Endpoint and interpolation checks for incompatible two-bone poses."""

import unittest
from itertools import product
from math import dist

from test_limb_projection import authored, euler, limb, rotation

from dotanim.core.humanoid import muscle_solver
from dotanim.core.humanoid.human_trait import BONE_MUSCLES
from dotanim.core.math_utils import quat_dot, quat_mul


def rolls(calibration, chain, muscles):
    result = []
    for name in chain[:2]:
        bone = calibration.bones[name]
        value = muscles[BONE_MUSCLES[name][0].name]
        result.append(muscle_solver.muscle_to_angle_deg(value, bone.min_deg[0], bone.max_deg[0]))
    return result


class ChainSwivel(unittest.TestCase):
    def check_endpoint(self, calibration, chain, pose, result, tolerance=1e-7):
        target = muscle_solver.posed_humanoid_world(pose, calibration)
        decoded = muscle_solver.solve_humanoid_frame_forward(*result, calibration)
        world = muscle_solver.posed_humanoid_world(decoded, calibration)
        _, middle, end = chain
        self.assertLess(dist(world[end][0], target[end][0]), tolerance)
        self.assertAlmostEqual(abs(quat_dot(world[end][1], target[end][1])), 1., places=9)
        return dist(world[middle][0], target[middle][0])

    def test_shallow_bend_orbits_with_calibrated_shares(self):
        for kind, shares in product(('Arm', 'Leg'), ((0., 1.), (.3, .65), (1., 0.))):
            with self.subTest(kind=kind, shares=shares):
                axis = 0 if kind == 'Arm' else 1
                calibration, chain = limb('Right' if not axis else 'Left', kind, *shares, flipped=True)
                for name in chain[:2]:
                    bone = calibration.bones[name]
                    bone.min_deg = (-51., *bone.min_deg[1:])
                    bone.max_deg = (73., *bone.max_deg[1:])
                    bone.limit_sign = (-bone.limit_sign[0], *bone.limit_sign[1:])
                upper = calibration.bones[chain[0]]
                upper.center_deg = (3., *upper.center_deg[1:])
                solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
                previous = None
                for angle in range(0, 361, 5):
                    orbit = quat_mul(rotation(axis, angle), quat_mul(rotation(1 - axis, 2), rotation(axis, -angle)))
                    pose = authored(calibration, chain, (euler(16, -11, 23), orbit, euler(17, -25, 9)))
                    result = solve(pose)
                    self.assertLess(self.check_endpoint(calibration, chain, pose, result), .011)
                    current = rolls(calibration, chain, result[0])
                    self.assertLess(max(map(abs, current)), 45.)
                    if previous:
                        self.assertLess(dist(current, previous), 5.)
                    previous = current
                exact = muscle_solver.solve_humanoid_frame_inverse(pose, calibration)
                self.assertLess(self.check_endpoint(calibration, chain, pose, exact), 1e-7)

    def test_slow_pole_orbit_is_not_a_full_twist(self):
        calibration, chain = limb('Right', 'Arm', .5, .5)
        solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
        for angle in range(361):
            orbit = quat_mul(rotation(0, angle), quat_mul(rotation(1, 1), rotation(0, -angle)))
            pose = authored(calibration, chain, (rotation(0, 0), orbit, rotation(0, 10)))
            result = solve(pose)
            self.assertLess(max(map(abs, rolls(calibration, chain, result[0]))), 15.)
            self.assertLess(self.check_endpoint(calibration, chain, pose, result), .004)

    def test_wrist_turn_stays_on_one_sheet_between_keys(self):
        calibration, chain = limb('Right', 'Arm', .5, .5)
        solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)

        def sample(angle):
            return authored(calibration, chain, (rotation(0, 0), rotation(1, 6), rotation(0, angle)))

        previous = None
        for angle in range(140, 201, 2):
            pose = sample(angle)
            result = solve(pose)
            self.check_endpoint(calibration, chain, pose, result)
            muscles, root_t, root_q = result
            current = rolls(calibration, chain, muscles)
            self.assertLess(max(map(abs, current)), 179.)
            if previous:
                self.assertLess(dist(current, rolls(calibration, chain, previous)), 4.)
                midpoint = {name: (value + previous[name]) / 2 for name, value in muscles.items()}
                self.check_endpoint(calibration, chain, sample(angle - 1), (midpoint, root_t, root_q), 1e-4)
            previous = muscles

    def test_tiny_edit_near_extension_keeps_exact_prior(self):
        calibration, chain = limb('Right', 'Arm', .5, .5)
        solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
        muscles = {'Right Arm Twist In-Out': 1.5, 'Right Forearm Twist In-Out': .7, 'Right Forearm Stretch': .96}
        pose = muscle_solver.solve_humanoid_frame_forward(muscles, None, None, calibration)
        initial = solve(pose)[0]
        pose[chain[-1]] = None, quat_mul(pose[chain[-1]][1], rotation(0, .1))
        result = solve(pose)
        self.assertLess(self.check_endpoint(calibration, chain, pose, result), 1e-7)
        self.assertLess(dist(rolls(calibration, chain, result[0]), rolls(calibration, chain, initial)), .11)
