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
from dotanim.core.humanoid.human_trait import unity_human_bone_name
from dotanim.core.math_utils import compose_trs, quat_conjugate, quat_mul, quat_normalize

FIXTURE = Path(__file__).parent / 'fixtures/unity6_humanpose_golden/unity6_humanpose_golden.json'
HIPS_LIMIT_MM = {
    'full_55_default': 0.05,
    'full_55_zero_twist': 0.05,
    'folded_no_upperchest_no_neck': 16.0,
    'folded_no_shoulders': 7.0,
}
NEUTRAL_OFFSETS = {'Jaw': 0.35, 'LeftThumbProximal': 10.0, 'RightThumbProximal': 10.0}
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

    def test_forward_solve_matches_unity6_within_quantitative_bounds(self):
        for rig in self.data['rigs']:
            cal = calibrate(rig)
            neutral = next(p for p in rig['poses'] if p['name'] == 'neutral')
            reference, baseline = local_pose(neutral), self.forward(neutral, cal)
            self.assertEqual(set(cal.bone_map.values()), reference.keys())
            for pose in rig['poses']:
                with self.subTest(rig=rig['name'], pose=pose['name']):
                    expected, actual = local_pose(pose), self.forward(pose, cal)
                    for human, name in cal.bone_map.items():
                        unity, solved = expected[name][1], actual[name][1]
                        if human not in NEUTRAL_OFFSETS or pose is neutral:
                            self.assertLessEqual(quat_angle_deg(unity, solved), NEUTRAL_OFFSETS.get(human, 0.02), name)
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
                    if not rig['name'].startswith('full_'):
                        continue
                    error = dist(root_t, pose['unity_readback_body_pos']) * cal.human_scale * 1000
                    self.assertLessEqual(error, 0.25)
                    if pose['name'] == SINGULAR:
                        # Unity redistributes twist near extension. Check the authored upper arm values.
                        self.assertTrue(all(isfinite(value) for value in muscles.values()))
                        self.assertAlmostEqual(muscles['Left Arm Twist In-Out'], 0.75, delta=0.005)
                        self.assertAlmostEqual(muscles['Right Arm Twist In-Out'], -0.70, delta=0.005)
                    if rig['name'] == 'full_55_default':
                        authored = {
                            self.attributes[name]: value
                            for name, value in pose['input_muscles'].items()
                        }
                        for spec, value in zip(MUSCLES, pose['unity_readback_muscles'], strict=True):
                            if spec.bone not in NEUTRAL_OFFSETS:
                                with self.subTest(muscle=spec.name):
                                    expected = authored.get(spec.name, 0.0)
                                    self.assertLessEqual(abs(muscles[spec.name] - expected), 0.002)
                                    if pose['name'] not in {SINGULAR, 'arms_extreme_limits'}:
                                        self.assertLessEqual(abs(muscles[spec.name] - value), 0.01)
