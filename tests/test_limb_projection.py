# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Exercise the export inverse with local rotations independent of the muscle decoder."""

import unittest
from itertools import product
from math import cos, dist, isfinite, radians, sin
from struct import pack, unpack
from unittest.mock import patch

import _core_import  # noqa: F401

from dotanim.core.humanoid import calibrate_humanoid_rig, muscle_solver
from dotanim.core.humanoid.human_trait import BONE_MUSCLES
from dotanim.core.math_utils import compose_trs, quat_conjugate, quat_dot, quat_mul, quat_normalize


def rotation(axis, angle):
    half = radians(angle) / 2
    return (cos(half), *(sin(half) if index == axis else 0. for index in range(3)))


def euler(first, second, third):
    return quat_mul(rotation(2, third), quat_mul(rotation(1, second), rotation(0, first)))


def limb(side, kind, upper_share, lower_share, flipped=False):
    arm = kind == 'Arm'
    sign = -1 if side == 'Left' else 1
    chain = side + 'Upper' + kind, side + 'Lower' + kind, side + ('Hand' if arm else 'Foot')
    rest = {'Hips': compose_trs((0., 1., 0.), euler(0, 0, 0), (1., 1., 1.))}
    parents = {'Hips': None}
    parent = 'Hips'
    for index, name in enumerate(chain):
        position = (sign * (.2 + .3 * index), 1.5, 0.) if arm else (sign * .15, 1. - .4 * index, 0.)
        roll = rotation(0 if arm else 1, (179, -44, 95)[index] if flipped else 0.)
        rest[name] = compose_trs(position, roll, (1., 1., 1.))
        parents[name], parent = parent, name
    calibration = calibrate_humanoid_rig(rest, {name: name for name in rest}, parent_map=parents, auto_tpose=False)
    calibration.upper_arm_twist = calibration.upper_leg_twist = upper_share
    calibration.lower_arm_twist = calibration.lower_leg_twist = lower_share
    return calibration, chain


def authored(calibration, chain, rotations):
    return {
        name: (None, quat_mul(calibration.bones[name].rest_local_q, delta))
        for name, delta in zip(chain, rotations, strict=True)
    }


class LimbProjection(unittest.TestCase):
    def terminal_noise(self, fit, chain, angle, stretch=.2):
        hinge = BONE_MUSCLES[chain[1]][2].name
        pose = muscle_solver.solve_humanoid_frame_forward({hinge: stretch}, None, None, fit)
        end = chain[-1]
        post = fit.bones[end].post_q
        twist = quat_mul(quat_mul(post, rotation(0, angle)), quat_conjugate(post))
        local = quat_mul(pose[end][1], twist)
        pose[end] = None, quat_normalize(unpack('4f', pack('4f', *local)))
        return pose

    def test_float32_terminal_residual_and_projection_trigger(self):
        for kind, scale, share in product(('Arm', 'Leg'), (.001, 1., 1000.), (.5, 1.)):
            fit, chain = limb('Right', kind, share, share)
            for name in chain:
                bone = fit.bones[name]
                bone.ancestor_offset = tuple(scale*x for x in bone.ancestor_offset)
            links = muscle_solver.twist_links(fit)
            solve = muscle_solver.prepare_humanoid_inverse(fit, continuous=True)
            for microdegrees in (.09, .11, .49, .51):
                with self.subTest(kind=kind, scale=scale, share=share, microdegrees=microdegrees):
                    pose = self.terminal_noise(fit, chain, microdegrees * 1e-6)
                    requires = muscle_solver.limb_requires_projection(pose, fit, links, chain)
                    self.assertEqual(requires, microdegrees > .1)
                    with patch.object(muscle_solver, '_child_rolls', wraps=muscle_solver._child_rolls) as rolls:
                        result = solve(pose)
                    self.assertEqual(rolls.called, microdegrees > .5)
                    actual = muscle_solver.solve_humanoid_frame_forward(*result, fit)
                    for name in chain:
                        self.assertLess(min(dist(actual[name][1], pose[name][1]),
                                            dist(actual[name][1], tuple(-x for x in pose[name][1]))), radians(1e-6)/2)

    def test_projection_guards_keep_branch_search(self):
        for guard in ('hint', 'outside', 'prior', 'straight', 'carried'):
            with self.subTest(guard=guard):
                fit, chain = limb('Right', 'Arm', 0. if guard == 'carried' else .5, .5)
                pose = self.terminal_noise(fit, chain, .25e-6, 1. if guard == 'straight' else .2)
                links = muscle_solver.twist_links(fit)
                bindings, _ = muscle_solver._inverse_bindings(fit, links, fit.bones, ())
                _, values, _ = muscle_solver._encode_local_muscles(pose, fit, links, bindings)
                prior = (radians(50), 0., (0.,)*3, (0.,)*3) if guard == 'prior' else None
                with patch.object(muscle_solver, '_child_rolls', wraps=muscle_solver._child_rolls) as rolls:
                    muscle_solver._project_limb(
                        *(fit.bones[n] for n in chain), fit.upper_arm_twist, fit.lower_arm_twist,
                        pose, values, fit, prior, True, guard == 'outside', (0., -1.) if guard == 'hint' else None,
                    )
                self.assertTrue(rolls.called)

    def check_pose(self, calibration, chain, pose, solve=None):
        target = muscle_solver.posed_humanoid_world(pose, calibration)
        result = solve(pose) if solve else muscle_solver.solve_humanoid_frame_inverse(pose, calibration)
        self.assertTrue(all(isfinite(value) for value in result[0].values()))
        decoded = muscle_solver.solve_humanoid_frame_forward(*result, calibration)
        world = muscle_solver.posed_humanoid_world(decoded, calibration)
        for name in chain:
            self.assertLess(dist(world[name][0], target[name][0]), 1e-7, name)
        self.assertAlmostEqual(abs(quat_dot(world[chain[-1]][1], target[chain[-1]][1])), 1., places=9)
        return result[0]

    def test_independent_local_rotations(self):
        shares = (0., .5, 1.)
        for args in product(('Left', 'Right'), ('Arm', 'Leg'), shares, shares, (False, True)):
            with self.subTest(args=args):
                calibration, chain = limb(*args)
                for bend in (euler(39, 51, -23), euler(0, 0, 0), euler(.00001, -.00002, .00001)):
                    pose = authored(calibration, chain, (euler(87, -26, 34), bend, euler(-32, 14, 23)))
                    values = self.check_pose(calibration, chain, pose)
                    self.assertLess(max(map(abs, values.values())), 5.)

    def test_roll_continuity_through_half_turn_and_straight_hinge(self):
        for share in (0., .5, 1.):
            calibration, chain = limb('Right', 'Arm', share, share)
            solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
            previous = None
            for step in range(-10, 11):
                pose = authored(calibration, chain, (rotation(0, 40), rotation(1, step), rotation(0, 180 + step)))
                if step % 2:
                    pose[chain[2]] = None, tuple(-value for value in pose[chain[2]][1])
                current = self.check_pose(calibration, chain, pose, solve)
                if previous:
                    self.assertLess(max(abs(value - previous[key]) for key, value in current.items()), .05)
                previous = current

    def test_small_wrist_edit_keeps_the_exact_preceding_branch(self):
        calibration, chain = limb('Right', 'Arm', .5, .5)
        muscles = {'Right Arm Twist In-Out': 1.9, 'Right Forearm Twist In-Out': 1.9, 'Right Forearm Stretch': .6}
        pose = muscle_solver.solve_humanoid_frame_forward(muscles, None, None, calibration)
        solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
        first = self.check_pose(calibration, chain, pose, solve)
        pose[chain[2]] = None, quat_mul(pose[chain[2]][1], rotation(0, .1))
        second = self.check_pose(calibration, chain, pose, solve)
        self.assertLess(max(abs(value - first[name]) for name, value in second.items()), .002)

    def test_exact_source_and_missing_joint_unchanged(self):
        for upper, lower in product((0., .5, 1.), repeat=2):
            calibration, chain = limb('Left', 'Arm', upper, lower, True)
            muscles = {spec.name: .3 for name in chain for spec in BONE_MUSCLES[name] if spec}
            muscles['Left Forearm Twist In-Out'] = 1.25
            pose = muscle_solver.solve_humanoid_frame_forward(muscles, None, None, calibration)
            original = muscle_solver.prepare_humanoid_inverse(calibration, project_bones=set())
            solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
            self.assertEqual(solve(pose), original(pose))
            self.assertAlmostEqual(solve(pose)[0]['Left Forearm Twist In-Out'], 1.25)
            for omitted in chain:
                partial = {name: local for name, local in pose.items() if name != omitted}
                self.assertEqual(solve(partial), original(partial))
