# SPDX-License-Identifier: GPL-3.0-or-later
"""Heading, snapshot and serial twist precision through the Humanoid solvers."""

import json
from math import dist
import unittest

import test_v19_m3_unity_golden as golden
from test_h11_reference_scale import IDENTITY, skeleton
from test_h25_level import fidelity, sampling
from test_h37c_solver_mapping import UNIT, error_deg, rotated
from test_limb_projection import limb, rotation

from dotanim.core.humanoid import (
    IK_GOALS, HumanDescription, SkeletonBonePose, calibrate_humanoid_rig, ik_goal_tq_to_world,
    measure_parallel_twist_error, posed_body_rotation, posed_humanoid_world, resolve_effective_limb_rotations,
    solve_humanoid_frame_forward, solve_humanoid_frame_inverse,
)
from dotanim.core.humanoid.muscle_solver import prepare_humanoid_forward
from dotanim.core.humanoid.parallel_twist import strip_limb_twist
from dotanim.core.math_utils import compose_trs, mat4_mul, quat_mul

HEADINGS = (0, 90, -90, 180)


class Heading(unittest.TestCase):
    def test_unity_neutral_thumbs_and_posed_muscles(self):
        rig = json.loads(golden.FIXTURE.read_text(encoding='utf-8'))['rigs'][0]
        mapping = golden.calibrate(rig).bone_map
        rest = {b['name']: compose_trs(tuple(b['world_pos']), golden.xyzw_to_wxyz(b['world_rot_xyzw']), UNIT)
                for b in rig['rest_bones']}
        parents = {b['name']: b['parent'] or None for b in rig['rest_bones']}
        neutral = golden.local_pose(next(p for p in rig['poses'] if p['name'] == 'neutral'))
        inputs = {'Left Arm Down-Up': .3, 'Right Forearm Twist In-Out': .4, 'Left Lower Leg Stretch': .4}
        for mode in ('AUTO_VIRTUAL', 'AUTO_REST', 'MANUAL_SNAPSHOT'):
            for yaw in HEADINGS:
                with self.subTest(mode=mode, yaw=yaw):
                    matrices = rotated(rest, rotation(1, yaw))
                    fit = calibrate_humanoid_rig(
                        matrices, mapping, parent_map=parents, ground_y_unity=0., auto_tpose=mode != 'AUTO_REST',
                        tpose_world_mats_unity=matrices if mode == 'MANUAL_SNAPSHOT' else None,
                    )
                    zero = solve_humanoid_frame_forward({}, None, None, fit)
                    for side in ('Left', 'Right'):
                        name = mapping[side + 'ThumbProximal']
                        self.assertLess(error_deg(zero[name][1], neutral[name][1]), .001, name)
                    pose = solve_humanoid_frame_forward(inputs, None, None, fit)
                    if yaw == 0:
                        reference = pose
                    for human, name in mapping.items():
                        if human != 'Hips':
                            self.assertLess(error_deg(pose[name][1], reference[name][1]), .001, name)
                    recovered = solve_humanoid_frame_inverse(pose, fit)[0]
                    for channel, value in inputs.items():
                        self.assertAlmostEqual(recovered[channel], value, delta=1e-6)

    def test_explicit_avatar_owns_heading(self):
        rest, mapping, _ = skeleton((0, 0))
        matrices = rotated(rest, rotation(1, 90))
        authored = rotation(2, 32)
        hand, forearm = mapping['LeftHand'], mapping['LeftLowerArm']
        avatar = HumanDescription(skeleton={
            forearm: SkeletonBonePose(forearm, (0., 0., 0.), IDENTITY, UNIT),
            hand: SkeletonBonePose(hand, (-.2, 0., 0.), authored, UNIT, forearm),
        })
        fit = calibrate_humanoid_rig(matrices, mapping, human_description=avatar)
        self.assertLess(error_deg(fit.bones['LeftHand'].tpose_local_q, authored), 1e-6)
        self.assertGreater(error_deg(fit.bones['RightUpperArm'].tpose_local_q), 80.)

    def test_canonical_goals_and_rig_world_round_trip(self):
        rest, mapping, _ = skeleton((0, 0))
        for turn in (0, 30):
            for yaw in HEADINGS:
                fit = calibrate_humanoid_rig(rotated(rest, rotation(1, yaw)), mapping, auto_tpose=False)
                local = {b.rig_bone: (None, b.rest_local_q) for b in fit.bones.values()}
                local[mapping['Hips']] = None, rotation(1, yaw + turn)
                world = posed_humanoid_world(local, fit)
                for visual in (False, True):
                    with self.subTest(turn=turn, yaw=yaw, visual=visual):
                        samples = sampling.HumanoidSamples(fit, set(mapping.values()), set(), True, visual=visual)
                        samples.append(local, world if visual else None)
                        center = tuple(c[0] * fit.human_scale for c in samples.translation)
                        root = tuple(c[0] for c in samples.rotation)
                        self.assertLess(error_deg(root, rotation(1, turn)), 1e-6)
                        body = center, posed_body_rotation(root, fit.body_rest_q)
                        goals = {h: tuple(c[0] for c in channels) for h, channels in samples.goals.items()}
                        if yaw == 0 and not visual:
                            reference = goals
                        for human in IK_GOALS:
                            bone = fit.bones[human]
                            goal = goals[human]
                            self.assertLess(dist(goal[:3], reference[human][:3]), 1e-4)
                            self.assertLess(error_deg(goal[3:], reference[human][3:]), 1e-4)
                            pos, q = ik_goal_tq_to_world(goal[:3], goal[3:], body, fit.human_scale,
                                                         bone.ik_post_q, bone.axis_length)
                            self.assertLess(dist(pos, world[human][0]), 1e-5)
                            self.assertLess(error_deg(q, world[human][1]), 1e-5)


class Snapshot(unittest.TestCase):
    def test_sparse_root_uses_translated_subtree(self):
        rest, mapping, _ = skeleton((0, 0))
        pose = dict(rest)
        for joint in ('LeftUpperArm', 'LeftLowerArm', 'LeftHand'):
            name = mapping[joint]
            pose[name] = mat4_mul(compose_trs((0., .03, 0.), IDENTITY, UNIT), rest[name])
        fit = calibrate_humanoid_rig(rest, mapping, tpose_world_mats_unity=pose)
        root = tuple(x / fit.human_scale for x in fit.body_rest_pos)
        sparse = solve_humanoid_frame_forward({}, root, None, fit, active_bones=set())
        self.assertEqual(sparse, prepare_humanoid_forward(fit, active_bones=set())({}, root, None))
        self.assertEqual(set(sparse), {mapping['Hips']})
        self.assertLess(1000 * dist(sparse[mapping['Hips']][0], fit.hips_rest_pos_unity), 1e-4)
        world = posed_humanoid_world(sparse, fit)
        self.assertAlmostEqual(world['LeftHand'][0][1], 1.53)
        deps = fidelity.root_t_dependency_bones(fit)
        before = fidelity.calibration_group_digest(deps, fit, include_root_frame=True)
        fit.bones['LeftUpperArm'].tpose_local_pos = None
        self.assertNotEqual(before, fidelity.calibration_group_digest(deps, fit, include_root_frame=True))

    def test_explicit_zero_ground_overrides_mesh_and_virtual_scale(self):
        rest, mapping, _ = skeleton((-1, -1))
        for snapshot in (None, rest):
            options = dict(ground_y_unity=0., tpose_world_mats_unity=snapshot)
            fit = calibrate_humanoid_rig(rest, mapping, **options)
            self.assertEqual(fit.human_scale, fit.body_rest_pos[1])
            for ground in (0., -.2, .05):
                self.assertEqual(fit, calibrate_humanoid_rig(rest, mapping, mesh_ground_y_unity=ground, **options))


class SerialTwist(unittest.TestCase):
    def test_roll_allocation_and_helper_swing(self):
        fit, (_, lower, hand) = limb('Left', 'Arm', .5, .5)
        for roll, wrist in ((60, 0), (0, 45), (30, 15)):
            world = dict.fromkeys(fit.bones, IDENTITY)
            world[hand] = rotation(0, roll + wrist)
            serial = {lower: rotation(0, roll)}
            metrics = measure_parallel_twist_error(fit, world, serial_helpers_unity=serial)
            self.assertLess(metrics.max_residual_twist_deg, 1e-5)
            self.assertLess(metrics.after_wrist_err_deg, 1e-5)
            result = resolve_effective_limb_rotations(fit, world, serial_helpers_unity=serial, fold_limb_twist=False)
            self.assertEqual(result, world)
        rest, swing = rotation(1, 35), rotation(2, 20)
        helper = quat_mul(rest, quat_mul(swing, rotation(0, 60)))
        self.assertLess(error_deg(strip_limb_twist(helper, rest, (1., 0., 0.)), quat_mul(rest, swing)), 1e-6)
