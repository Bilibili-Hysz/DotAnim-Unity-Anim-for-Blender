# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic HumanScale and RootT checks in Unity Y-up coordinates."""

import unittest
from math import asin, degrees, radians, sin

import _core_import

from dotanim.core.humanoid import (
    HumanDescription,
    HumanLimit,
    calibrate_humanoid_rig,
    estimate_tpose_world_mats_unity,
    muscle_solver,
)
from dotanim.core.math_utils import compose_trs

del _core_import

IDENTITY = (1.0, 0.0, 0.0, 0.0)


def skeleton(*, units=1.0, elevation=0.0, torso=0.5, arm_drop=0.0):
    shoulder = 1.0 + torso
    joints = {'Hips': (0, 1, 0), 'Spine': (0, 1.1, 0), 'Head': (0, shoulder + 0.2, 0)}
    reach = (0.25**2 - arm_drop**2) ** 0.5
    for side, sign in (('Left', -1), ('Right', 1)):
        joints[side + 'UpperLeg'] = (sign * 0.1, 0.95, 0)
        joints[side + 'LowerLeg'] = (sign * 0.1, 0.55, 0)
        joints[side + 'Foot'] = (sign * 0.1, 0.12, 0)
        joints[side + 'Toes'] = (sign * 0.1, 0.03, 0.15)
        for index, joint in enumerate(('UpperArm', 'LowerArm', 'Hand')):
            joints[side + joint] = (sign * (0.2 + index * reach), shoulder - index * arm_drop, 0)
    return {
        'rig_' + name: compose_trs((lateral * units, (height + elevation) * units, depth * units), IDENTITY, (1, 1, 1))
        for name, (lateral, height, depth) in joints.items()
    }


def calibrate(rest, mesh=None, **options):
    mapping = {name.removeprefix('rig_'): name for name in rest}
    return calibrate_humanoid_rig(rest, mapping, mesh_ground_y_unity=mesh, **options)


class HumanScale(unittest.TestCase):
    def test_low_accessory_and_missing_sole_use_supported_origin_at_each_scale(self):
        for torso in (0.3, 0.8):
            expected = calibrate(skeleton(torso=torso), ground_y_unity=0.0).human_scale
            self.assertNotAlmostEqual(expected, 1.0)
            for units in (0.01, 0.5, 1.0, 100.0):
                rest = skeleton(units=units, torso=torso)
                for minimum in (-0.15, 0.0, 0.06):
                    with self.subTest(units=units, minimum=minimum, torso=torso):
                        fit = calibrate(rest, minimum * units, human_description=HumanDescription())
                        self.assertAlmostEqual(fit.human_scale / units, expected)
                        self.assertAlmostEqual(fit.bones['LeftFoot'].axis_length / units, 0.12)
                        hip = fit.bone_map['Hips']
                        encode = muscle_solver.solve_humanoid_frame_inverse
                        start = encode({}, fit)[1]
                        end = encode({hip: ((0, units, 2 * units), IDENTITY)}, fit)[1]
                        self.assertAlmostEqual(end[2] - start[2], 2.0 / expected)
                        decode = muscle_solver.solve_humanoid_frame_forward
                        initial = decode({}, start, IDENTITY, fit)[hip][0]
                        final = decode({}, end, IDENTITY, fit)[hip][0]
                        self.assertAlmostEqual((final[2] - initial[2]) / units, 2.0)

    def test_elevation_and_ambiguous_support_keep_mesh_ground(self):
        for elevation in (-0.4, 0.01, 0.4):
            with self.subTest(elevation=elevation):
                rest = skeleton(elevation=elevation)
                self.assertEqual(calibrate(rest, elevation), calibrate(rest, ground_y_unity=elevation))
        for toe in (None, -0.02, 0.08):
            rest = skeleton()
            if toe is None:
                del rest['rig_RightToes']
            else:
                rest['rig_RightToes'] = compose_trs((0.1, toe, 0.15), IDENTITY, (1, 1, 1))
            self.assertEqual(calibrate(rest, -0.1), calibrate(rest, ground_y_unity=-0.1))
        sparse = {name: rest[name] for name in ('rig_Hips', 'rig_LeftFoot', 'rig_LeftToes')}
        self.assertAlmostEqual(calibrate(sparse, -0.1).human_scale, 1.1)

    def test_authored_ground_avatar_and_manual_pose_are_not_mesh_estimates(self):
        rest = skeleton(arm_drop=0.15)
        for ground in (-0.2, 0.0, 0.06):
            fit = calibrate(rest, -0.1, ground_y_unity=ground)
            self.assertAlmostEqual(fit.human_scale, fit.body_rest_pos[1] - ground)
        avatar = HumanDescription(limits={'RightFoot': HumanLimit(length=0.16)})
        fit = calibrate(rest, -0.2, ground_y_unity=0.06, human_description=avatar)
        self.assertAlmostEqual(fit.human_scale, fit.body_rest_pos[1] + 0.04)
        self.assertAlmostEqual(fit.bones['LeftFoot'].axis_length, 0.16)
        for options in ({'human_description': HumanDescription(arm_stretch=0.2)}, {'tpose_world_mats_unity': rest}):
            self.assertEqual(calibrate(rest, -0.1, **options), calibrate(rest, ground_y_unity=-0.1, **options))

    def test_missing_mesh_retains_toe_and_ankle_fallbacks(self):
        rest = skeleton(elevation=0.3)
        fit = calibrate(rest)
        self.assertAlmostEqual(fit.human_scale, fit.body_rest_pos[1] - 0.33)
        del rest['rig_LeftToes'], rest['rig_RightToes']
        fit = calibrate(rest)
        self.assertAlmostEqual(fit.human_scale, fit.body_rest_pos[1] - (1.3 - 1.13 * 0.88))

    def test_fitted_arm_height_changes_only_scale(self):
        rest = skeleton(arm_drop=0.15)
        bind = calibrate(rest, ground_y_unity=0.01)
        fitted = calibrate(rest, 0.01)
        incoming_deg = degrees(asin(0.15 / 0.25))
        residual_deg = 5.0 - 0.05 * incoming_deg
        inherited_drop = 0.25 * sin(radians(residual_deg))
        pose = estimate_tpose_world_mats_unity(rest, fitted.bone_map)
        explicit = estimate_tpose_world_mats_unity(rest, fitted.bone_map, human_description=HumanDescription())
        for side in ('Left', 'Right'):
            for segments, joint in enumerate(('LowerArm', 'Hand'), start=1):
                name = fitted.bone_map[side + joint]
                self.assertAlmostEqual(pose[name][1][3], 1.5 - segments * inherited_drop, places=7)
                self.assertAlmostEqual(explicit[name][1][3], 1.5, places=7)
        self.assertAlmostEqual(fitted.human_scale, calibrate(skeleton(), 0.01).human_scale, places=7)
        self.assertGreater(fitted.human_scale, bind.human_scale)
        self.assertEqual(fitted.body_rest_pos, bind.body_rest_pos)
        self.assertEqual(fitted.bones, bind.bones)
        self.assertEqual(calibrate(rest, 0.01, auto_tpose=False).human_scale, bind.human_scale)
        rest.update({name: matrix for name, matrix in skeleton().items() if name.startswith('rig_Right')})
        self.assertEqual(calibrate(rest, 0.01), calibrate(rest, ground_y_unity=0.01))
