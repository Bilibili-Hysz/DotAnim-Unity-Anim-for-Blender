# SPDX-License-Identifier: GPL-3.0-or-later
"""Bezier controls for Blender FREE handles exported as Unity curves."""

import unittest

import _core_import  # noqa: F401
from dotanim.core.math_utils import BezierPoint, blender_bezier_to_unity_keyframes


class FreeHandles(unittest.TestCase):
    def test_correct_each_span_and_keep_slopes(self):
        points = [
            BezierPoint(1, 0, (-20, 1), (4, 15)),
            BezierPoint(3, 1, (0, -5), (7, 9)),
            BezierPoint(8, 3, (4, -1), (18, 1)),
        ]
        a, b, c = blender_bezier_to_unity_keyframes(points, 2, value_scale=2)
        self.assertEqual((a.out_weight, b.in_weight), (1, 1))
        self.assertEqual((a.out_slope, b.in_slope), (5, 2))
        self.assertEqual((b.out_weight, c.in_weight), (.8, .8))
        self.assertEqual((a.in_weight, c.out_weight), (1, 1))
        self.assertEqual(points[0].handle_right, (4, 15))

    def test_vertical_and_unweighted(self):
        a, b = blender_bezier_to_unity_keyframes([
            BezierPoint(0, 0, (-1, 0), (0, 2)),
            BezierPoint(3, 1, (2.000001, 0), (4, 1)),
        ], 3, 0)
        self.assertEqual(a.weighted_mode, 2)
        self.assertAlmostEqual(a.out_weight * a.out_slope, 2)
        self.assertEqual(b.weighted_mode, 0)
