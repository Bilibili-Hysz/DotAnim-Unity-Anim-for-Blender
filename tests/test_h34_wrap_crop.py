# SPDX-License-Identifier: GPL-3.0-or-later
"""Range export of Unity loops, reflected holds and subframe turns."""

import sys
import unittest
from math import inf
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import _core_import  # noqa: F401
from dotanim.core.evaluator import evaluate_curve
from dotanim.core.ir import AnimClipIR, FloatTrack, Keyframe, TransformTrack


def load_pipeline():
    if hasattr(sys.modules.get('bpy'), 'types'):
        from dotanim.pipeline import curve_export, service
        return curve_export, service

    package = ModuleType('dotanim.pipeline')
    package.__path__ = [str(Path(__file__).resolve().parents[1] / 'dotanim' / 'pipeline')]
    stubs = {f'dotanim.{name}': MagicMock() for name in (
        'state', 'platform.rig_inspector', 'pipeline.clip_inspector', 'pipeline.generic_pipeline',
        'pipeline.humanoid_pipeline', 'pipeline.track_codec',
    )}
    stubs['dotanim.pipeline'] = package
    stubs['idprop.types'] = SimpleNamespace(IDPropertyGroup=dict, IDPropertyArray=list)
    with patch.dict(sys.modules, stubs, bpy=MagicMock(), mathutils=MagicMock()):
        from dotanim.pipeline import curve_export, service
        return curve_export, service


curve_export, service = load_pipeline()


def ramp():
    return [Keyframe(.125, 0., out_slope=1.), Keyframe(1.125, 1., in_slope=1.)]


def crop(keys, pre, post, start=0., end=1.5, *, zero=False):
    track = FloatTrack('Face', 'blendShape.Smile', 137, keys, pre, post)
    clip = AnimClipIR('Cycle', sample_rate=60, float_tracks=[track])
    service._sample_crop_clip_range(clip, start, end, zero_origin=zero)
    return track.keyframes


class WrapCropTests(unittest.TestCase):
    def assert_jump(self, keys, time, before, after):
        index = next(i for i, key in enumerate(keys) if key.time == time)
        self.assertEqual(keys[index - 1].out_slope, inf)
        self.assertEqual(keys[index].in_slope, inf)
        self.assertAlmostEqual(evaluate_curve(keys, time - 1e-6), before, places=5)
        self.assertAlmostEqual(evaluate_curve(keys, time), after, places=12)

    def test_ping_pong_turns(self):
        keys = crop(ramp(), 0, 0, -1., 2.5)
        for time, expected in ((-.875, 1.), (0., .125), (.125, 0.), (1.125, 1.), (1.375, .75), (2.125, 0.)):
            self.assertEqual(evaluate_curve(keys, time), expected)

    def test_loop_seams_and_endpoint(self):
        keys = crop(ramp(), 1, 1)
        self.assertEqual(evaluate_curve(keys, 0.), .875)
        self.assertAlmostEqual(evaluate_curve(keys, 1.375), .25)
        for time in (.125, 1.125):
            self.assert_jump(keys, time, 1., 0.)
            self.assertEqual(evaluate_curve(keys, time), 0.)
        self.assertEqual(crop(ramp(), 1, 1, end=1.125)[-1].value, 1.)
        self.assert_jump(crop(ramp(), 1, 1, end=.125), .125, 1., 0.)
        shifted = crop(ramp(), 1, 1, -.25, 2.25, zero=True)
        self.assert_jump(shifted, 2.375, 1., 0.)

    def test_projected_seams_coinciding_with_frame_ticks(self):
        source = [Keyframe(.1, 0., out_slope=5.), Keyframe(.3, 1., in_slope=5.)]
        keys = crop(source, 1, 1)
        self.assertEqual(len(keys), 91 + 8)
        for frame in range(6, 91, 12):
            self.assert_jump(keys, frame / 60, 1., 0.)

    def test_equal_loop_endpoints_keep_the_corner(self):
        triangle = [Keyframe(0, 0, out_slope=2), Keyframe(.5, 1, 2, -2), Keyframe(1, 0, in_slope=-2)]
        keys = crop(triangle, 1, 1, -.125, 2.125)
        for time in (0., 1., 2.):
            key = next(key for key in keys if key.time == time)
            self.assertEqual(key.value, 0.)
            self.assertAlmostEqual(key.in_slope, -2.)
            self.assertAlmostEqual(key.out_slope, 2.)

    def test_mixed_sides(self):
        for pre, post, start, end in ((0, 0, .125, .75), (0, 1, .125, .25), (1, 0, .875, .75),
                                      (2, 1, 0., .25), (0, 2, .125, 1.)):
            with self.subTest(pre=pre, post=post):
                keys = crop(ramp(), pre, post)
                self.assertEqual(evaluate_curve(keys, 0.), start)
                self.assertAlmostEqual(evaluate_curve(keys, 1.375), end)
                if pre == 1:
                    self.assert_jump(keys, .125, 1., 0.)
                if post == 1:
                    self.assert_jump(keys, 1.125, 1., 0.)
                elif post == 0:
                    self.assertEqual(evaluate_curve(keys, 1.125), 1.)

    def test_repeated_and_reflected_holds(self):
        source = [Keyframe(0., 0., out_slope=inf), Keyframe(.375, 1., inf, inf), Keyframe(1., 1.)]
        loop = crop(source, 1, 1, -2., 2.5)
        for time in (-1.625, -.625, .375, 1.375, 2.375):
            self.assert_jump(loop, time, 0., 1.)
        mirror = crop(source, 0, 0, -2., 2.5)
        for time in (-1.625, .375, 2.375):
            self.assert_jump(mirror, time, 0., 1.)
        for time in (-.375, 1.625):
            self.assert_jump(mirror, time, 1., 0.)

    def test_quaternion_seams_and_reflected_steps(self):
        for mode, stepped in ((0, False), (1, False), (0, True), (1, True)):
            with self.subTest(mode=mode, stepped=stepped):
                rotation = []
                for start, end in zip((0., 0., 0., 1.), (0., 0., 1., 0.), strict=True):
                    if stepped:
                        keys = [Keyframe(.125, start, out_slope=inf), Keyframe(.375, end), Keyframe(1.125, end)]
                    else:
                        keys = [Keyframe(.125, start, out_slope=end-start), Keyframe(1.125, end, in_slope=end-start)]
                    rotation.append(keys)
                track = TransformTrack('', rotation=tuple(rotation), pre_infinity=mode, post_infinity=mode)
                clip = AnimClipIR('Rotation', sample_rate=60, transform_tracks=[track])
                service._sample_crop_clip_range(clip, 0., 2., zero_origin=False)
                z = track.rotation[2]
                if mode == 1:
                    self.assert_jump(z, 1.125, 1., 0.)
                    if stepped:
                        self.assert_jump(z, 1.375, 0., 1.)
                elif stepped:
                    self.assert_jump(z, 1.875, 1., 0.)
                else:
                    self.assertEqual(evaluate_curve(z, 1.125), 1.)
                    self.assertEqual(evaluate_curve(z, .125), 0.)

    def test_tiny_period_rejected_before_projection(self):
        for mode in (0, 1):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, 'Range export exceeds the limit'):
                    crop([Keyframe(0., 0.), Keyframe(1e-20, 1.)], mode, mode)
                curve = SimpleNamespace(range=lambda: (0., 1e-20), keyframe_points=[1])
                with (
                    patch.object(curve_export, 'curve_infinity', return_value=(mode, mode)),
                    self.assertRaisesRegex(ValueError, 'sampling limit'),
                ):
                    curve_export.sampled_range_grid([curve], 1., 91., 60., 60., start=1.)

    def test_guards_count_towards_clip_budget(self):
        tracks = [FloatTrack('Face', name, 137, ramp(), 1, 1) for name in ('Smile', 'Blink')]
        clip = AnimClipIR('Budget', sample_rate=60, float_tracks=tracks)
        with patch.object(service, '_MAX_CROP_KEYS', 189), self.assertRaisesRegex(ValueError, 'output keys'):
            service._sample_crop_clip_range(clip, 0., 1.5, zero_origin=True)
