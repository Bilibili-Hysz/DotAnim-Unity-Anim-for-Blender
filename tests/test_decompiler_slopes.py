# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression coverage for decompiler slope spelling and conservative repairs."""

from copy import deepcopy
from math import inf
import unittest

import _core_import  # noqa: F401 - expose the standalone kernel

from dotanim.core.codec import parse_anim_text
from dotanim.core.evaluator import (
    DecompilerSlopeReport,
    evaluate_curve,
    inspect_decompiler_sentinel_slopes,
    packed_rotation_samples,
    sanitize_decompiler_sentinel_slopes,
)
from dotanim.core.ir import AnimClipIR, FloatTrack, Keyframe, TransformTrack


def forearm():
    return tuple(
        [Keyframe(0, start), Keyframe(1, end, in_slope=slope)]
        for start, end, slope in zip((0, 0, 0, 1), (0, 0, .6, .8), (inf, -inf, 0, 0), strict=True)
    )


class DecompilerSlopes(unittest.TestCase):
    def test_only_effective_slope_tokens_set_flag(self):
        source = '''AnimationClip:
  m_Name: Motion ∞
  # inSlope: ∞
  m_PositionCurves:
  - curve:
      m_Curve:
      - time: 0
        value: {x: 0, y: 0, z: 0}
        inSlope: {x: ∞, x: Infinity, y: 0, z: 0} # ∞
        outSlope: 0
    path: Arm
  m_FloatCurves:
  - curve:
      m_Curve:
      - time: 0
        value: 1
        inSlope: Infinity # −∞
        outSlope: -Infinity
    attribute: Weight
'''
        self.assertFalse(parse_anim_text(source).has_unicode_infinity)
        for old, new, scalar, field, expected in (
            ('x: Infinity', 'x: −∞', False, 'in_slope', -inf),
            ('outSlope: 0', 'outSlope: ∞', False, 'out_slope', inf),
            ('inSlope: Infinity', 'inSlope: +∞', True, 'in_slope', inf),
            ('outSlope: -Infinity', 'outSlope: −∞', True, 'out_slope', -inf),
        ):
            with self.subTest(new=new):
                clip = parse_anim_text(source.replace(old, new))
                self.assertTrue(clip.has_unicode_infinity)
                keys = clip.float_tracks[0].keyframes if scalar else clip.transform_tracks[0].position[0]
                self.assertEqual(getattr(keys[0], field), expected)

    def test_forearm_repair_is_immutable_and_idempotent(self):
        rotation = forearm()
        for keys in rotation:
            keys[0].in_slope = inf
        rotation[0][1].weighted_mode = 1
        rotation[0][1].in_weight = .15
        track = TransformTrack('Bip001 L Forearm', rotation=rotation)
        clip = AnimClipIR('Arm', transform_tracks=[track], has_unicode_infinity=True)
        original = deepcopy(clip)
        expected = DecompilerSlopeReport(partial_rotation_holds=1, affected_rotation_tracks=1, initial_key_sentinels=4,
                                         affected_tracks=1, has_unicode_infinity=True)
        self.assertEqual(inspect_decompiler_sentinel_slopes(clip), expected)
        repaired, report = sanitize_decompiler_sentinel_slopes(clip)
        self.assertEqual(report, expected)
        self.assertTrue(report.has_false_holds)
        self.assertEqual(clip, original)
        self.assertIsNot(repaired.transform_tracks[0], track)
        clean = repaired.transform_tracks[0].rotation
        self.assertEqual(evaluate_curve(packed_rotation_samples(rotation)[2], .5), 0)
        self.assertAlmostEqual(evaluate_curve(packed_rotation_samples(clean)[2], .5), .3)
        self.assertTrue(all(key.in_slope == 0 for keys in clean for key in keys))
        self.assertEqual((clean[0][1].weighted_mode, clean[0][1].in_weight), (1, .15))
        again, empty = sanitize_decompiler_sentinel_slopes(repaired)
        self.assertIs(again, repaired)
        self.assertEqual(empty, DecompilerSlopeReport(has_unicode_infinity=True))

    def test_adjacent_genuine_step_keeps_its_tangents(self):
        rotation = forearm()
        rotation[2][0].out_slope = .7
        rotation[2][1].in_slope = .25
        rotation[3][1].out_slope = -inf
        for keys, value in zip(rotation, (0, 0, .8, .6), strict=True):
            keys.append(Keyframe(2, value, inf))
        clip = AnimClipIR('Mixed', transform_tracks=[TransformTrack('Arm', rotation=rotation)])
        repaired, report = sanitize_decompiler_sentinel_slopes(clip)
        self.assertEqual(report, DecompilerSlopeReport(partial_rotation_holds=1, affected_rotation_tracks=1, affected_tracks=1))
        clean = repaired.transform_tracks[0].rotation
        self.assertEqual(clean[2:], rotation[2:])
        self.assertTrue(all(keys[2].in_slope == inf for keys in clean))
        samples = packed_rotation_samples(clean)
        self.assertGreater(evaluate_curve(samples[2], .5), 0)
        self.assertEqual(evaluate_curve(samples[2], 1.5), .6)

    def test_preserve_packed_steps_and_unaligned_axes(self):
        for case in ('outgoing', 'negative', 'all', 'jump', 'still', 'time', 'length', 'three'):
            with self.subTest(case=case):
                rotation = forearm()
                if case in ('outgoing', 'negative'):
                    rotation[3][0].out_slope = inf if case == 'outgoing' else -inf
                elif case == 'all':
                    for keys in rotation:
                        keys[1].in_slope = inf
                elif case == 'jump':
                    rotation[0][1].value = 1.01e-6
                elif case == 'still':
                    rotation[2][1].value = 1e-5
                    rotation[3][1].value = 1
                else:
                    rotation[0][0].in_slope = inf
                    if case == 'time':
                        rotation[0][1].time = .99
                    elif case == 'length':
                        rotation[0].pop()
                    else:
                        rotation = rotation[:3]
                clip = AnimClipIR('Hold', transform_tracks=[TransformTrack('Arm', rotation=rotation)])
                original = deepcopy(clip)
                result, report = sanitize_decompiler_sentinel_slopes(clip)
                self.assertIs(result, clip)
                self.assertEqual(result, original)
                self.assertEqual(report, DecompilerSlopeReport())

    def test_vector_channels_and_float_tracks_count_separately(self):
        def vector():
            return (
                [Keyframe(0, 0, -inf), Keyframe(1, 1e-6, inf)],
                [Keyframe(0, 0, inf, -inf), Keyframe(1, 0, -inf)],
                [Keyframe(0, 0), Keyframe(1, 1.01e-6, inf)],
            )

        tracks = [TransformTrack('One', position=vector(), scale=vector()), TransformTrack('Two', euler=vector())]
        scalar = FloatTrack('One', 'm_LocalScale.x', 4, vector()[0])
        clip = AnimClipIR('Vectors', transform_tracks=tracks, float_tracks=[scalar])
        original = deepcopy(clip)
        clean, report = sanitize_decompiler_sentinel_slopes(clip)
        self.assertEqual(report, DecompilerSlopeReport(constant_vector_sentinels=4, initial_key_sentinels=4,
                                                       affected_tracks=3))
        self.assertEqual(clip, original)
        self.assertEqual([k.in_slope for k in clean.float_tracks[0].keyframes], [0, 0])
        one, two = clean.transform_tracks
        for channels in (one.position, one.scale, two.euler):
            self.assertEqual([key.in_slope for key in channels[0]], [0, 0])
            self.assertEqual(channels[1:], vector()[1:])

    def test_nonzero_outgoing_holds_and_mixed_counts(self):
        rotation = forearm()
        rotation[0][0].out_slope = .1
        hold = [Keyframe(0, 2, out_slope=.5), Keyframe(1, 2, inf)]
        clip = AnimClipIR('Mixed', transform_tracks=[TransformTrack('Hold', rotation=rotation, scale=(hold, [], [])),
                          TransformTrack('Repair', rotation=forearm())], float_tracks=[
            FloatTrack('A', 'weight', 4, hold), FloatTrack('B', 'weight', 4, [Keyframe(0, 1, inf)]),
        ])
        clean, report = sanitize_decompiler_sentinel_slopes(clip)
        self.assertEqual((report.affected_tracks, report.affected_rotation_tracks), (2, 1))
        self.assertIs(clean.transform_tracks[0], clip.transform_tracks[0])
        self.assertIs(clean.float_tracks[0], clip.float_tracks[0])
        self.assertIsNot(clean.float_tracks[1], clip.float_tracks[1])

    def test_initial_only_is_not_a_hold(self):
        clip = AnimClipIR('Initial', transform_tracks=[TransformTrack('Bone', scale=([Keyframe(0, 1, inf)], [], []))])
        clean, report = sanitize_decompiler_sentinel_slopes(clip)
        self.assertEqual(report, DecompilerSlopeReport(initial_key_sentinels=1, affected_tracks=1))
        self.assertFalse(report.has_false_holds)
        self.assertEqual(clean.transform_tracks[0].scale[0][0].in_slope, 0)
