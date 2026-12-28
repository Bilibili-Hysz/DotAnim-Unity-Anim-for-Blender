# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Proper visual rotations and roll helpers on evaluated pose chains."""

from math import inf, nan, sqrt
import unittest

import _core_import  # noqa: F401
from dotanim.core.humanoid.visual_pose import (
    compose_visual_chain_quats,
    fold_limb_twist_quats,
    mat3_polar_rotation,
    visual_rotation_quat,
)
from dotanim.core.math_utils import cross, dot, quat_mul


IDENTITY = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
TURN = ((0., -1., 0.), (1., 0., 0.), (0., 0., 1.))
REST = (1., 0., 0., 0.)
HALF = sqrt(.5)
X = (HALF, HALF, 0., 0.)
Y = (HALF, 0., HALF, 0.)
Z = (HALF, 0., 0., HALF)


class VisualPoseTests(unittest.TestCase):
    def assert_components(self, actual, expected):
        for value, target in zip(actual, expected, strict=True):
            self.assertAlmostEqual(value, target, places=11)

    def test_affine_translation_and_symmetric_stretch(self):
        # A 90 degree Z rotation multiplied by a positive definite stretch with shear.
        matrix = ((-.5, -3., 0., 17.), (2., .5, 0., -3.), (0., 0., .25, 6.), (0., 0., 0., 1.))
        for scale in (1., 1e-200, 1e200):
            affine = [[value * scale for value in row] for row in matrix]
            for row, expected in zip(mat3_polar_rotation(affine), TURN, strict=True):
                self.assert_components(row, expected)
            self.assert_components(visual_rotation_quat(affine), Z)

    def test_reflection_is_assigned_to_x(self):
        self.assert_components(visual_rotation_quat(((0, -2, 0), (-3, 0, 0), (0, 0, 4))), Z)
        self.assert_components(visual_rotation_quat(((1, 0, 0), (0, -1, 0), (0, 0, 1))), (0, 0, 0, 1))

    def test_empty_and_nonfinite_linear_parts(self):
        for value in (0., inf, -inf, nan):
            matrix = ((value, 0., 0.), (0., 0., 0.), (0., 0., 0.))
            self.assertEqual(mat3_polar_rotation(matrix), IDENTITY)
            self.assertEqual(visual_rotation_quat(matrix), REST)

    def test_rank_deficient_frames_recover_surviving_axes(self):
        for scales in ((0, 2, 1), (3, 0, 2), (1, 2, 0), (1e-18, 3, 2), (0, 0, 2), (2, 0, 0)):
            with self.subTest(scales=scales):
                matrix = [[v * s for v, s in zip(row, scales, strict=True)] for row in TURN]
                rows = mat3_polar_rotation(matrix)
                for row in rows:
                    self.assertAlmostEqual(dot(row, row), 1.)
                self.assert_components(cross(rows[0], rows[1]), rows[2])
                for index, scale in enumerate(scales):
                    if scale:
                        self.assert_components([r[index] for r in rows], [r[index] for r in TURN])

    def test_chain_order_generator_and_normalization(self):
        self.assertEqual(compose_visual_chain_quats([]), REST)
        scaled = (tuple(2 * v for v in q) for q in (X, Y))
        self.assert_components(compose_visual_chain_quats(scaled), (.5, .5, .5, .5))
        self.assert_components(compose_visual_chain_quats([Y, X]), (.5, .5, .5, -.5))

    def test_twist_removes_helper_rest_and_swing(self):
        pose = quat_mul(quat_mul(Y, X), Z)
        self.assert_components(fold_limb_twist_quats(Y, pose, Z), (.5, .5, .5, -.5))
        self.assert_components(fold_limb_twist_quats(REST, pose, Z, axis=(0., 1., 0.)), Y)
        self.assert_components(fold_limb_twist_quats(Z, Y, REST), Z)
        self.assertEqual(fold_limb_twist_quats(Z, (0., 0., 1., 0.), REST), Z)
        self.assertEqual(fold_limb_twist_quats(Z, X, REST, fold_limb_twist=False), Z)
