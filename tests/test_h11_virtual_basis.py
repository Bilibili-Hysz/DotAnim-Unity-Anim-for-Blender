# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
'''RootQ uses the automatic virtual shoulder frame, not the bind shoulder frame.'''

import math
import unittest

import _core_import  # noqa: F401

from dotanim.core.humanoid import (
    HumanDescription,
    calibrate_humanoid_rig,
    posed_humanoid_world,
    solve_humanoid_frame_forward,
    solve_humanoid_frame_inverse,
)
from dotanim.core.math_utils import compose_trs, quat_dot, quat_mul

IDENTITY = (1., 0., 0., 0.)


def matrix(point, rotation=IDENTITY):
    return compose_trs(point, rotation, (1., 1., 1.))


def skeleton(depth=0.1):
    points = {'Hips': (0., 1., 0.), 'Spine': (0., 1.2, 0.), 'Head': (0., 1.7, 0.)}
    for side, sign in (('Left', -1), ('Right', 1)):
        for joint, height in (('UpperLeg', .95), ('LowerLeg', .55), ('Foot', .1)):
            points[side + joint] = (sign * .1, height, 0.)
        points[side + 'Shoulder'] = (sign * .08, 1.5, 0.)
        for joint, width, height in (('UpperArm', .18, 1.5), ('LowerArm', .43, 1.35), ('Hand', .63, 1.23)):
            points[side + joint] = (sign * width, height, depth)
    mapping = {human: 'rig_' + human for human in points}
    rest = {mapping[human]: matrix(point) for human, point in points.items()}
    rest['helper'] = matrix((-.12, 1.49, .03), (math.cos(.3), 0., 0., math.sin(.3)))
    parents = {'helper': mapping['LeftShoulder'], mapping['LeftUpperArm']: 'helper'}
    return rest, mapping, parents


def pitch(angle):
    return math.cos(angle / 2), math.sin(angle / 2), 0., 0.


class VirtualBodyBasis(unittest.TestCase):
    def assertRotation(self, actual, expected):
        self.assertAlmostEqual(abs(quat_dot(actual, expected)), 1., places=12)

    def test_pivot_changes_root_once_and_round_trips(self):
        rest, mapping, parents = skeleton()
        original = rest.copy(), mapping.copy(), parents.copy()
        fit = calibrate_humanoid_rig(rest, mapping, parent_map=parents, mesh_ground_y_unity=0.)
        self.assertEqual((rest, mapping, parents), original)
        neutral = {bone.rig_bone: (None, bone.tpose_local_q) for bone in fit.bones.values()}
        world = posed_humanoid_world(neutral, fit)
        arm = world['LeftUpperArm'][0]
        thigh = world['LeftUpperLeg'][0]
        self.assertLess(arm[2], .08)
        self.assertAlmostEqual(arm[2], world['RightUpperArm'][0][2])
        virtual_pitch = math.atan2(arm[2] - thigh[2], arm[1] - thigh[1])
        bind_pitch = math.atan2(.1, .55)
        self.assertRotation(fit.body_rest_q, pitch(virtual_pitch))
        self.assertRotation(solve_humanoid_frame_inverse(neutral, fit)[2], IDENTITY)
        self.assertRotation(solve_humanoid_frame_inverse({}, fit)[2], pitch(bind_pitch - virtual_pitch))

        turn = (math.cos(.2), 0., math.sin(.2), 0.)
        muscles = {'Left Arm Down-Up': .2, 'Right Forearm Stretch': .15}
        pose = solve_humanoid_frame_forward(muscles, None, None, fit, include_root=False)
        for side in ('Left', 'Right'):
            pose[mapping[side + 'Shoulder']] = (None, IDENTITY)
        pose[mapping['Hips']] = ((.1, 1.2, -.3), turn)
        channels = solve_humanoid_frame_inverse(pose, fit)
        self.assertRotation(channels[2], quat_mul(turn, pitch(bind_pitch - virtual_pitch)))
        decoded = posed_humanoid_world(solve_humanoid_frame_forward(*channels, fit), fit)
        for human, (point, rotation) in posed_humanoid_world(pose, fit).items():
            actual_point, actual_rotation = decoded[human]
            self.assertLess(math.dist(actual_point, point), 1e-8, human)
            self.assertRotation(actual_rotation, rotation)

    def test_arm_swing_without_shoulder_motion_preserves_bind_reference(self):
        rest, mapping, parents = skeleton(.02)
        fit = calibrate_humanoid_rig(rest, mapping, parent_map=parents)
        authored = calibrate_humanoid_rig(rest, mapping, parent_map=parents, auto_tpose=False)
        arm = fit.bones['RightUpperArm']
        self.assertNotEqual(arm.tpose_local_q, arm.rest_local_q)
        self.assertEqual(fit.body_rest_q, authored.body_rest_q)
        self.assertRotation(solve_humanoid_frame_inverse({}, fit)[2], IDENTITY)

    def test_only_reference_rotation_changes_with_complete_mapping(self):
        rest, mapping, parents = skeleton()
        fit = calibrate_humanoid_rig(rest, mapping, parent_map=parents)
        partial = mapping.copy()
        del partial['Head']
        control = calibrate_humanoid_rig(rest, partial, parent_map=parents)
        self.assertNotEqual(fit.body_rest_q, control.body_rest_q)
        self.assertEqual(fit.hips_tpose_q, control.hips_tpose_q)
        self.assertEqual(fit.hips_rest_rot_unity, control.hips_rest_rot_unity)
        for human, bone in control.bones.items():
            self.assertEqual(fit.bones[human], bone)
        authored = calibrate_humanoid_rig(rest, mapping, parent_map=parents, auto_tpose=False)
        self.assertEqual(fit.body_rest_pos, authored.body_rest_pos)
        self.assertEqual(fit.human_scale, authored.human_scale)

    def test_negligible_pivot_displacement_keeps_exact_bind_quaternion(self):
        rest, mapping, parents = skeleton()
        for side, sign in (('Left', -1), ('Right', 1)):
            rest[mapping[side + 'Shoulder']] = matrix((sign * (.18 - 1e-8), 1.5, .1 - 1e-8))
        fit = calibrate_humanoid_rig(rest, mapping, parent_map=parents)
        authored = calibrate_humanoid_rig(rest, mapping, parent_map=parents, auto_tpose=False)
        self.assertNotEqual(fit.bones['LeftShoulder'].tpose_local_q, IDENTITY)
        self.assertEqual(fit.body_rest_q, authored.body_rest_q)

    def test_snapshot_with_distinct_pivots_takes_precedence(self):
        rest, mapping, parents = skeleton()
        snapshot, _, _ = skeleton(-.04)
        fit = calibrate_humanoid_rig(rest, mapping, parent_map=parents, tpose_world_mats_unity=snapshot)
        self.assertRotation(fit.body_rest_q, pitch(math.atan2(-.04, .55)))

    def test_explicit_references_and_incomplete_rigs_keep_bind_frame(self):
        rest, mapping, parents = skeleton()
        for options in (
            {'auto_tpose': False}, {'human_description': HumanDescription()},
            {'human_description': HumanDescription(bone_map=mapping)},
            {'tpose_world_mats_unity': {}}, {'tpose_world_mats_unity': rest},
        ):
            with self.subTest(source=list(options)):
                fit = calibrate_humanoid_rig(rest, mapping, parent_map=parents, **options)
                self.assertRotation(fit.body_rest_q, pitch(math.atan2(.1, .55)))
        disconnected = {**parents, mapping['RightUpperLeg']: None}
        fit = calibrate_humanoid_rig(rest, mapping, parent_map=disconnected)
        self.assertRotation(fit.body_rest_q, pitch(math.atan2(.1, .55)))
        del mapping['RightHand']
        fit = calibrate_humanoid_rig(rest, mapping, parent_map=parents)
        self.assertRotation(fit.body_rest_q, pitch(math.atan2(.1, .55)))

    def test_degenerate_bind_or_virtual_frame_keeps_bind_reference(self):
        rest, mapping, parents = skeleton()
        fit = calibrate_humanoid_rig(rest, mapping, parent_map=parents)
        neutral = {bone.rig_bone: (None, bone.tpose_local_q) for bone in fit.bones.values()}
        for pose in ({}, neutral):
            world = posed_humanoid_world(pose, fit)
            for side in ('Left', 'Right'):
                rest[mapping[side + 'UpperLeg']] = matrix(world[side + 'UpperArm'][0])
            authored = calibrate_humanoid_rig(rest, mapping, parent_map=parents, auto_tpose=False)
            automatic = calibrate_humanoid_rig(rest, mapping, parent_map=parents)
            self.assertEqual(automatic.body_rest_q, authored.body_rest_q)
