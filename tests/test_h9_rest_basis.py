# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
'''A rigidly tilted bind can be intentional or have a separate Avatar reference.'''

import math
import unittest

import _core_import  # noqa: F401

from dotanim.core.humanoid import (
    calibrate_humanoid_rig,
    posed_humanoid_world,
    solve_humanoid_frame_forward,
    solve_humanoid_frame_inverse,
)
from dotanim.core.math_utils import compose_trs, mat4_mul, quat_dot


def skeletons(pitch, elevation):
    points = {'Hips': (0., 1., 0.), 'Spine': (0., 1.15, 0.), 'Chest': (0., 1.35, 0.), 'Head': (0., 1.7, 0.)}
    for side, sign in (('Left', -1), ('Right', 1)):
        for joint, height in (('UpperLeg', .94), ('LowerLeg', .52), ('Foot', .1)):
            points[side + joint] = (sign * .1, height, 0.)
        points[side + 'Toes'] = (sign * .1, .03, .15)
        for joint, width in (('Shoulder', .08), ('UpperArm', .2), ('LowerArm', .5), ('Hand', .75)):
            points[side + joint] = (sign * width, 1.5, 0.)
    half = math.radians(pitch) / 2
    basis = compose_trs((0., elevation, .3), (math.cos(half), math.sin(half), 0., 0.), (1., 1., 1.))
    neutral = {name: compose_trs(point, (1., 0., 0., 0.), (1., 1., 1.)) for name, point in points.items()}
    bind = {name: mat4_mul(basis, matrix) for name, matrix in neutral.items()}
    return bind, neutral, {name: name for name in points}


class RestBasis(unittest.TestCase):
    def test_collinear_pelvis_and_spine_do_not_imply_a_basis_error(self):
        for pitch, elevation in ((-8., -1.5), (5., .4), (0., -2.)):
            with self.subTest(pitch=pitch, elevation=elevation):
                bind, _, mapping = skeletons(pitch, elevation)
                fit = calibrate_humanoid_rig(bind, mapping)
                _, _, root = solve_humanoid_frame_inverse({}, fit)
                self.assertAlmostEqual(abs(root[0]), 1.)
                self.assertAlmostEqual(abs(quat_dot(fit.body_rest_q, fit.hips_rest_rot_unity)), 1.)
                self.assertAlmostEqual(fit.hips_rest_pos_unity[1], bind['Hips'][1][3])

    def test_independent_neutral_and_ground_preserve_bind_motion_across_avatars(self):
        bind, neutral, mapping = skeletons(-8., -1.5)
        source = calibrate_humanoid_rig(bind, mapping, tpose_world_mats_unity=neutral, ground_y_unity=0.)
        target = calibrate_humanoid_rig(neutral, mapping, ground_y_unity=0.)
        self.assertAlmostEqual(source.human_scale, target.human_scale)
        self.assertAlmostEqual(source.hips_rest_pos_unity[1], bind['Hips'][1][3])
        pose = {name: (None, bone.rest_local_q) for name, bone in source.bones.items()}
        pose['LeftShoulder'] = None, (math.cos(.1), 0., 0., math.sin(.1))
        pose['LeftUpperArm'] = None, (math.cos(.2), 0., math.sin(.2), 0.)
        expected = posed_humanoid_world(pose, source)
        channels = solve_humanoid_frame_inverse(pose, source)
        decoded = solve_humanoid_frame_forward(*channels, target)
        actual = posed_humanoid_world(decoded, target)
        for name in ('Hips', 'LeftShoulder', 'LeftHand', 'RightHand', 'LeftFoot', 'RightFoot'):
            with self.subTest(name=name):
                self.assertLess(math.dist(expected[name][0], actual[name][0]), 1e-8)
                self.assertAlmostEqual(abs(quat_dot(expected[name][1], actual[name][1])), 1.)
