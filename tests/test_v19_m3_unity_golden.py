# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Compare local poses and recovered channels with Unity 6 HumanPoseHandler."""

import json
from math import atan2, degrees, dist, hypot, isfinite
from pathlib import Path
import unittest

import _core_import  # noqa: F401
from dotanim.core.humanoid import (
    HUMAN_BONES, MUSCLES, HumanDescription, calibrate_humanoid_rig,
    solve_humanoid_frame_forward, solve_humanoid_frame_inverse,
)
from dotanim.core.humanoid.avatar_meta import SkeletonBonePose
from dotanim.core.humanoid.calibration import rotate_vector
from dotanim.core.humanoid.human_trait import unity_human_bone_name
from dotanim.core.humanoid.muscle_solver import folded_muscle_sources
from dotanim.core.math_utils import compose_trs, quat_conjugate, quat_mul, quat_normalize

FIXTURE = Path(__file__).parent / 'fixtures/unity6_humanpose_golden/unity6_humanpose_golden.json'
HIPS_LIMIT_MM = {
    'full_55_default': 0.05,
    'full_55_zero_twist': 0.05,
    'folded_no_upperchest_no_neck': 0.05,
    'folded_no_shoulders': 0.05,
}
NEUTRAL_OFFSETS = {'Jaw': 0.35}
SINGULAR = 'elbow_near_straight_twist'


def xyzw_to_wxyz(rotation):
    x, y, z, w = rotation
    return quat_normalize((w, x, y, z))


def delta(reference, rotation):
    return quat_mul(quat_conjugate(reference), rotation)


def quat_angle_deg(first, second):
    w, x, y, z = delta(first, second)
    return degrees(2 * atan2(hypot(x, y, z), abs(w)))


def calibrate(rig):
    canonical = {unity_human_bone_name(name): name for name in HUMAN_BONES}
    rest, mapping, parents = {}, {}, {}
    for bone in rig['rest_bones']:
        name = bone['name']
        mapping[canonical[bone['human_name']]] = name
        parents[name] = bone['parent'] or None
        rest[name] = compose_trs(tuple(bone['world_pos']), xyzw_to_wxyz(bone['world_rot_xyzw']), (1, 1, 1))
    desc = HumanDescription(**{name + '_twist': value for name, value in rig['twist'].items()})
    return calibrate_humanoid_rig(rest, mapping, parent_map=parents, human_description=desc,
                                  auto_tpose=False, ground_y_unity=0.0)


def local_pose(pose):
    return {name: (tuple(bone['local_pos']), xyzw_to_wxyz(bone['local_rot_xyzw']))
            for name, bone in pose['bones'].items()}


class UnityGolden(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(FIXTURE.read_text(encoding='utf-8'))
        cls.attributes = {name: spec.name for name, spec in zip(cls.data['muscle_names'], MUSCLES, strict=True)}

    def test_fixture_integrity(self):
        self.assertEqual(self.data['unity_version'], '6000.6.11f1')
        self.assertEqual(len(MUSCLES), 95)
        self.assertEqual(len(self.attributes), 95)
        self.assertCountEqual([rig['name'] for rig in self.data['rigs']], HIPS_LIMIT_MM)
        for rig in self.data['rigs']:
            names = {bone['name'] for bone in rig['rest_bones']}
            self.assertEqual(len(names), 55 if rig['name'].startswith('full_') else 53)
            poses = {pose['name'] for pose in rig['poses']}
            self.assertEqual(len(rig['poses']), 10)
            self.assertEqual(len(poses), 10)
            self.assertLessEqual({'neutral', SINGULAR}, poses)
            for pose in rig['poses']:
                self.assertEqual(names, pose['bones'].keys())
                self.assertEqual(len(pose['unity_readback_muscles']), 95)

    def forward(self, pose, cal):
        muscles = {self.attributes[name]: value for name, value in pose['input_muscles'].items()}
        return solve_humanoid_frame_forward(muscles, tuple(pose['input_body_pos']),
                                            xyzw_to_wxyz(pose['input_body_rot_xyzw']), cal)

    def test_thumb_frames_follow_heading_and_virtual_pose(self):
        identity = (1., 0., 0., 0.)
        yaw = (0.8, 0., 0.6, 0.)
        for side, sign in (('Left', -1), ('Right', 1)):
            for case in ('heading', 'A-pose', 'missing distal', 'meta aim', 'compatible meta'):
                with self.subTest(side=side, case=case):
                    heading = yaw if case == 'heading' else identity
                    drop = 0.3 if case == 'A-pose' else 0.
                    thumb = side + 'ThumbProximal'
                    tip = side + 'ThumbIntermediate'
                    positions = {
                        'Hips': (0, 1, 0), 'Head': (0, 1.7, 0),
                        'LeftUpperLeg': (-.1, .9, 0), 'RightUpperLeg': (.1, .9, 0),
                        'LeftUpperArm': (-.2, 1.5, 0), 'RightUpperArm': (.2, 1.5, 0),
                        side + 'LowerArm': (.5*sign, 1.5-drop/2, 0),
                        side + 'Hand': (.8*sign, 1.5-drop, 0),
                        thumb: (.84*sign, 1.49-drop, .02), tip: (.87*sign, 1.48-drop, .06),
                    }
                    if case != 'missing distal':
                        positions[side + 'ThumbDistal'] = (.9*sign, 1.47-drop, .1)
                    rest = {name: compose_trs(rotate_vector(heading, p), heading, (1, 1, 1))
                            for name, p in positions.items()}
                    desc = HumanDescription()
                    if 'meta' in case:
                        for name in ('Hips', 'Head', thumb, tip):
                            desc.skeleton[name] = SkeletonBonePose(name, positions[name], identity, (1, 1, 1))
                        desc.skeleton[tip] = SkeletonBonePose(tip, (.01*sign, .03, .04), identity, (1, 1, 1), thumb)
                        if case == 'compatible meta':
                            hand = side + 'Hand'
                            desc.skeleton[hand] = SkeletonBonePose(hand, positions[hand], identity, (1, 1, 1))
                            desc.skeleton[thumb] = SkeletonBonePose(thumb, (.04*sign, -.01, .02), yaw, (1, 1, 1), hand)
                    cal = calibrate_humanoid_rig(rest, {n: n for n in rest}, human_description=desc)
                    parent = heading
                    for joint in ('UpperArm', 'LowerArm', 'Hand'):
                        parent = quat_mul(parent, cal.bones[side + joint].tpose_local_q)
                    bone = cal.bones[thumb]
                    frame = quat_mul(parent, bone.pre_q)
                    target = quat_mul(parent, bone.tpose_local_q)
                    self.assertLess(quat_angle_deg(frame, quat_mul(target, bone.neutral_frame_q)), 1e-6)
                    for axis, expected in (((1, 0, 0), (sign, 0, 0)), ((0, 1, 0), (0, 0, 1))):
                        self.assertLess(dist(rotate_vector(frame, axis), rotate_vector(heading, expected)), 1e-7)
                    direction = rotate_vector(bone.post_q, (1, 0, 0))
                    self.assertLess(dist(direction, tuple(x/hypot(3, 1, 4) for x in (3*sign, -1, 4))), 1e-7)
                    if case == 'meta aim':
                        aim = tuple(x/hypot(1, 3, 4) for x in (sign, 3, 4))
                        self.assertLess(dist(rotate_vector(target, direction), aim), 1e-7)
                    if case == 'compatible meta':
                        self.assertLess(quat_angle_deg(bone.tpose_local_q, yaw), 1e-6)

    def test_forward_solve_matches_unity6_within_quantitative_bounds(self):
        for rig in self.data['rigs']:
            cal = calibrate(rig)
            neutral = next(p for p in rig['poses'] if p['name'] == 'neutral')
            reference, baseline = local_pose(neutral), self.forward(neutral, cal)
            normalized = tuple(x / cal.human_scale for x in cal.body_rest_pos)
            self.assertLess(dist(normalized, rig['neutral_body_pos']), 1e-7)
            self.assertEqual(set(cal.bone_map.values()), reference.keys())
            for pose in rig['poses']:
                with self.subTest(rig=rig['name'], pose=pose['name']):
                    expected, actual = local_pose(pose), self.forward(pose, cal)
                    for human, name in cal.bone_map.items():
                        unity, solved = expected[name][1], actual[name][1]
                        if human not in NEUTRAL_OFFSETS or pose is neutral:
                            limit = 0.001 if human.endswith('ThumbProximal') else NEUTRAL_OFFSETS.get(human, 0.02)
                            self.assertLessEqual(quat_angle_deg(unity, solved), limit, name)
                        excursion = delta(reference[name][1], unity)
                        predicted = delta(baseline[name][1], solved)
                        self.assertLessEqual(quat_angle_deg(excursion, predicted), 0.02, name)
                    hips = cal.bone_map['Hips']
                    self.assertLessEqual(dist(expected[hips][0], actual[hips][0]) * 1000, HIPS_LIMIT_MM[rig['name']])

    def test_inverse_solve_matches_unity6_root_and_muscles(self):
        for rig in self.data['rigs']:
            cal = calibrate(rig)
            for pose in rig['poses']:
                with self.subTest(rig=rig['name'], pose=pose['name']):
                    muscles, root_t, root_q = solve_humanoid_frame_inverse(local_pose(pose), cal)
                    expected_q = xyzw_to_wxyz(pose['unity_readback_body_rot_xyzw'])
                    self.assertLessEqual(quat_angle_deg(root_q, expected_q), 0.01)
                    error = dist(root_t, pose['unity_readback_body_pos']) * cal.human_scale * 1000
                    self.assertLessEqual(error, 0.1 if rig['name'].startswith('folded_') else 0.25)
                    recovered = solve_humanoid_frame_forward(muscles, root_t, root_q, cal)
                    hips = cal.bone_map['Hips']
                    self.assertLessEqual(dist(recovered[hips][0], pose['bones'][hips]['local_pos']) * 1000, 0.001)
                    if pose['name'] == SINGULAR:
                        # Unity redistributes twist near extension. Check the authored upper arm values.
                        self.assertTrue(all(isfinite(value) for value in muscles.values()))
                        self.assertAlmostEqual(muscles['Left Arm Twist In-Out'], 0.75, delta=0.005)
                        self.assertAlmostEqual(muscles['Right Arm Twist In-Out'], -0.70, delta=0.005)
                    authored = {self.attributes[name]: v for name, v in pose['input_muscles'].items()}
                    for spec, value in zip(MUSCLES, pose['unity_readback_muscles'], strict=True):
                        if spec.bone not in cal.bones:
                            self.assertNotIn(spec.name, muscles)
                            continue
                        if spec.bone in NEUTRAL_OFFSETS:
                            continue
                        with self.subTest(muscle=spec.name):
                            actual = muscles[spec.name]
                            expected = authored.get(spec.name, 0.0)
                            if spec.bone.endswith('ThumbProximal'):
                                self.assertLessEqual(abs(actual - expected), 0.0001)
                                self.assertLessEqual(abs(actual - value), 0.0001)
                            elif folded_muscle_sources(spec.bone, cal.bones):
                                # Compare directly to authored channels when Unity redistributes arm twist.
                                target = expected if pose['name'] in {SINGULAR, 'arms_extreme_limits'} else value
                                self.assertLessEqual(abs(actual - target), 0.002)
                            else:
                                self.assertLessEqual(abs(actual - expected), 0.002)
                                if pose['name'] not in {SINGULAR, 'arms_extreme_limits'}:
                                    self.assertLessEqual(abs(actual - value), 0.01)
