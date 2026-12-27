# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Frame precision at the Unity to Blender curve boundary."""

from dataclasses import replace
from math import inf, isnan, nan
import unittest

import _core_import  # noqa: F401
from dotanim.core.evaluator import evaluate_curve
from dotanim.core.ir import Keyframe
from dotanim.core.math_utils import (
    blender_bezier_to_unity_keyframes,
    float32_ulp,
    snap_near_integer_frames,
    unity_keyframes_to_blender_bezier,
)


class FramePrecision(unittest.TestCase):
    def test_float32_ulp(self):
        for value, exponent in ((0, -149), (1, -23), (100, -17), (1023, -14),
                                (1024, -13), (1039, -13), (5000, -11)):
            self.assertEqual(float32_ulp(value), 2.0 ** exponent)
            self.assertEqual(float32_ulp(-value), 2.0 ** exponent)
        self.assertEqual(float32_ulp(-inf), inf)
        self.assertTrue(isnan(float32_ulp(nan)))

    def test_snap_preserves_subframes_and_caps_tolerance(self):
        frames = [0.0005, 1.0001, 10.5, 1039.0001220703125, 1039.25, 1044.0001220703125, 5000.00048828125]
        self.assertEqual(snap_near_integer_frames(frames), [0.0005, 1.0001, 10.5, 1039., 1039.25, 1044., 5000.])
        step = float32_ulp(5000)
        self.assertEqual(snap_near_integer_frames([5000 - 4 * step]), [5000.])
        for frame in (5000 + 5 * step, 1_000_000.02):
            self.assertEqual(snap_near_integer_frames([frame]), [frame])

    def test_snap_cannot_cross_or_merge_neighbors(self):
        step = float32_ulp(1039)
        for frames in ([1039., 1039 + step], [1039 - step, 1039.], [1039 - 2 * step, 1039 - step, 1039.]):
            self.assertEqual(snap_near_integer_frames(frames), frames)
        self.assertEqual(snap_near_integer_frames([1039 - step, 1039 + 1e-6]), [1039 - step, 1039.])
        repeated = [1039 - step, 1039 - step, 1039., 1039 + step, 1039 + step]
        self.assertEqual(snap_near_integer_frames(repeated), repeated)
        self.assertEqual(snap_near_integer_frames([1039 - step, 1039 + step]), [1039 - step, 1039.])

    def test_decimal_frames_and_closest_snap(self):
        self.assertEqual(snap_near_integer_frames([4095.999, 4096.00048828125], fps=60), [4095.999, 4096.])
        for frames in ([-1e100, 1039.0001], [1039.0001, 1e100]):
            self.assertLess(*snap_near_integer_frames(frames))
        frames = [1 + float(f'{n / 23.976:.7g}') * 23.976 for n in range(1000, 2501)]
        self.assertEqual(snap_near_integer_frames(frames, fps=23.976), list(range(1001, 2502)))

    def test_serialized_times_preserve_hermite_tangents(self):
        for mode in (0, 3):
            with self.subTest(weighted_mode=mode):
                keys = [Keyframe(16.950005, 1., out_slope=2., weighted_mode=mode, out_weight=.2),
                        Keyframe(17.300003, 2., in_slope=-1., weighted_mode=mode, in_weight=.45)]
                points = unity_keyframes_to_blender_bezier(keys, 60)
                self.assertEqual([p.frame for p in points], [1018., 1039.])
                restored = blender_bezier_to_unity_keyframes(points, 60)
                self.assertAlmostEqual(restored[0].out_slope, 2.)
                self.assertAlmostEqual(restored[1].in_slope, -1.)
                reference = [replace(keys[0], time=1017 / 60), replace(keys[1], time=1038 / 60)]
                for i in range(101):
                    time = (1017 + 21 * i / 100) / 60
                    self.assertLess(abs(evaluate_curve(restored, time) - evaluate_curve(reference, time)), 1e-6)
