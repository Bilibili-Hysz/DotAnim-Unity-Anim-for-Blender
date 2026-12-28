# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression coverage for H37-B curve, wrap and codec counterexamples."""

import sys
import unittest
from itertools import pairwise
from math import inf, pi, sin
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from test_h24_time import Curve
from test_h25_level import IDENTITY, REST, human, sampling
from test_h34_wrap_crop import crop, service

from dotanim.core.codec import parse_anim_text, write_anim_text
from dotanim.core.evaluator import align_keys, evaluate_curve, evaluate_quaternion_channels
from dotanim.core.humanoid import calibrate_humanoid_rig
from dotanim.core.ir import AnimClipIR, ClipType, FloatTrack, Keyframe, TransformTrack
from dotanim.core.math_utils import (
    blender_bezier_to_unity_keyframes, float32, quat_dot, quat_normalize,
    unity_euler_to_quat, unity_keyframes_to_blender_bezier,
)


def load_pipeline():
    package = ModuleType('dotanim.pipeline')
    package.__path__ = [str(Path(__file__).resolve().parents[1] / 'dotanim' / 'pipeline')]
    stubs = {f'dotanim.{name}': MagicMock() for name in (
        'platform.rig_inspector', 'state', 'pipeline.visual_binding',
    )}
    stubs['dotanim.pipeline'] = package
    stubs['idprop.types'] = SimpleNamespace(IDPropertyGroup=dict, IDPropertyArray=list)
    with patch.dict(sys.modules, stubs, bpy=MagicMock(), mathutils=MagicMock()):
        from dotanim.pipeline import curve_import, track_codec
        return curve_import, track_codec


curves, codec = load_pipeline()


def binary():
    return [Keyframe(0, 0, out_slope=inf), Keyframe(.5, 1, inf, inf), Keyframe(1, 1)]


class CurveMath(unittest.TestCase):
    def test_quarter_probes_become_child_midpoints(self):
        calls = []

        def sample_group(time):
            calls.append(time)
            return {'location': (sin(2 * pi * time),)}

        # Symmetry fits the midpoint exactly. The quarter probes alone force the first split.
        knots = [(1, 0., 0., False), (25, 1., 1., False)]
        result = curves._sample_import_knots(knots, [], [], sample_group, 'XYZ', None, linear_samples=False)
        points, = result['location']
        self.assertEqual([point.frame for point in points], [1 + 1.5 * i for i in range(17)])
        self.assertEqual(calls.count(.25), 1)
        self.assertEqual(calls.count(.75), 1)
        self.assertLess(len(calls), 97)
        keys = blender_bezier_to_unity_keyframes(points, 24, 1)
        peak = max(abs(evaluate_curve(keys, i / 128) - sin(2 * pi * i / 128)) for i in range(129))
        self.assertAlmostEqual(peak, 1.2039690655663016e-5, delta=1e-12)  # Original 97-sample fit.

    def test_wrap_roundoff(self):
        self.assertEqual(evaluate_curve([Keyframe(-1, 0), Keyframe(.1, 1)], -2.1, 0, 0), 1)
        for time in (.3, .5, 1):
            self.assertEqual(evaluate_curve([Keyframe(0, 0), Keyframe(.1, 1)], time, 1, 1), 0)

    def test_synchronized_guards(self):
        for field in ('position', 'euler', 'scale'):
            moving = [Keyframe(0, 0, out_slope=1), Keyframe(1, 1, in_slope=1)]
            flat = [Keyframe(0, 1), Keyframe(1, 1)]
            track = TransformTrack('', pre_infinity=1, post_infinity=1, **{field: (moving, flat, flat)})
            clip = AnimClipIR('Vector', sample_rate=30, transform_tracks=[track])
            service._sample_crop_clip_range(clip, 0, 1.5, zero_origin=True)
            axes = getattr(track, field)
            self.assertEqual([len(keys) for keys in axes], [47] * 3)
            self.assertEqual(len({tuple(k.time for k in keys) for keys in axes}), 1)
            self.assertEqual(axes[0][30].out_slope, inf)
            self.assertEqual(axes[1][30].out_slope, 0)
            self.assertFalse(parse_anim_text(write_anim_text(clip)).overwrite_blockers)

    def test_float32_jump_precedence(self):
        for start in (0, 100):
            keys = [Keyframe(start, 0, out_slope=inf), Keyframe(start + .033333335, 1)]
            track = FloatTrack('Hat', 'm_IsActive', 1, keys)
            clip = AnimClipIR('Binary', sample_rate=30, float_tracks=[track])
            service._sample_crop_clip_range(clip, start, start + .1, zero_origin=True)
            self.assertEqual([k.value for k in track.keyframes], [0, 1, 1, 1])
            self.assertTrue(all(float32(a.time) < float32(b.time) for a, b in pairwise(track.keyframes)))
            self.assertFalse(parse_anim_text(write_anim_text(clip)).overwrite_blockers)

    def test_crop_right_limit(self):
        ramp = [Keyframe(0, 0, out_slope=1), Keyframe(1, 1, in_slope=1)]
        self.assertAlmostEqual(evaluate_curve(crop(ramp, 1, 1, 1, 1.5), 1.001), .001)
        self.assertEqual(evaluate_curve(crop(binary(), 0, 0, 1.5, 2), 1.51), 0)
        track = TransformTrack('', rotation=([], [], binary(), []), post_infinity=0)
        clip = AnimClipIR('Reflected', transform_tracks=[track])
        service._sample_crop_clip_range(clip, 1.5, 2, zero_origin=True)
        self.assertEqual(track.rotation[2][0].value, 0)

    def test_staggered_hemispheres(self):
        y = [Keyframe(0, .6), Keyframe(2, .6)]
        w = [Keyframe(0, .8), Keyframe(1, -.8)]
        for x in ([], [Keyframe(0, 0)]):
            channels = (x, y, [Keyframe(0, 0)], w)
            modes = [(2, 2), (0, 0), (2, 2), (2, 2)]
            expected, = evaluate_quaternion_channels([(k, *m) for k, m in zip(channels, modes, strict=True)], [.5])
            self.assertAlmostEqual(expected[3], 1)
            aligned = codec.align_rotation_keys(channels, modes)
            self.assertEqual(quat_normalize(tuple(evaluate_curve(k, .5) for k in aligned)), expected)
            tracks = {name: FloatTrack('', name, 95, keys, *mode)
                      for name, keys, mode in zip(human.ROOT_Q, channels, modes, strict=True) if keys}
            human._align_humanoid_rotations(tracks)
            self.assertAlmostEqual(evaluate_curve(tracks['RootQ.y'].keyframes, .5), 0)

    def test_direct_antipodal_quaternion(self):
        obj = SimpleNamespace(rotation_mode='QUATERNION', rotation_quaternion=IDENTITY, scale=(1,) * 3, parent=None)
        fcurves = {('rotation_quaternion', i): Curve([0, 1], lambda t, a=a, b=b: a + (b - a) * t)
                   for i, (a, b) in enumerate(zip(IDENTITY, (-.8, .6, 0, 0), strict=True))}
        result = codec.export_object_transform(obj, fcurves, 30, 0)
        actual, = evaluate_quaternion_channels([(k, 2, 2) for k in result.rotation], [1 / 60])
        self.assertGreater(abs(quat_dot(actual, (0.948683, 0, 0, 0.316228))), .99999)

    def test_multi_turn_euler_and_tangent_extrema(self):
        y = [Keyframe(0, 0, out_slope=1080), Keyframe(4, 4320, in_slope=1080)]
        axes = ([], y, [])
        self.assertTrue(curves._euler_knots(([Keyframe(0, 0, out_slope=800), Keyframe(1, 0, -800)],)))
        path = 'rotation_quaternion'
        with patch.object(curves, 'write_fcurve_bezier_bulk') as write:
            curves.write_transform(
                None, {path: (axes, (2, 2))}, 30, 0,
                lambda t: {path: unity_euler_to_quat(0, evaluate_curve(y, t), 0)},
                curves.TransformRotation(path, None), (0, 4), source_euler=axes, include_integer_ticks=False,
            )
        w = blender_bezier_to_unity_keyframes(write.call_args_list[0].args[3], 30, 0)
        self.assertAlmostEqual(evaluate_curve(w, 1 / 6), 0, places=5)

    def test_wrapped_step_import(self):
        for mode in (1, 0):
            keys = binary()
            times, jumps = curves.wrapped_knots((keys,), (mode, mode), 0, 2, 30)
            self.assertIn(1.5, jumps)
            with patch.object(curves, 'write_fcurve_bezier_bulk') as write:
                curves.write_pose(None, [keys], 30, 0, lambda t: {'x': (evaluate_curve(keys, t, mode, mode),)},
                                  euler_orders={}, extra_times=times, extra_jumps=jumps, include_integer_ticks=False)
            result = blender_bezier_to_unity_keyframes(write.call_args.args[3], 30, 0)
            for time in (1, 1.001, 1.499, 1.5, 1.501, 1.999):
                self.assertEqual(evaluate_curve(result, time), evaluate_curve(keys, time, mode, mode))

    def test_vertical_handles(self):
        keys = [Keyframe(0, 0, weighted_mode=2, out_weight=1), Keyframe(1, 1, weighted_mode=1, in_weight=1)]
        points = unity_keyframes_to_blender_bezier(keys, 30)
        for result in (align_keys(keys, [0, .5, 1], 2, 2), blender_bezier_to_unity_keyframes(points, 30)):
            for t in (.4375, .5, .5625):
                self.assertAlmostEqual(evaluate_curve(result, t), evaluate_curve(keys, t), delta=.001)

    def test_hq0_crop(self):
        keys = [Keyframe(0, 0, out_slope=60), Keyframe(1 / 30, 1, in_slope=-60)]
        track = FloatTrack('', 'Spine Front-Back', 95, keys)
        clip = AnimClipIR('Dense', ClipType.HUMANOID, 30, float_tracks=[track], use_high_quality_curve=False)
        clip.settings.stop_time = 1 / 30
        service._sample_crop_clip_range(clip, 1 / 60, 1 / 30, zero_origin=True)
        self.assertAlmostEqual(track.keyframes[0].value, .5)

    def test_explicit_zero_stop(self):
        track = FloatTrack('', 'RootT.x', 95, [Keyframe(0, 0), Keyframe(1 / 30, 1)])
        clip = AnimClipIR('Zero', ClipType.HUMANOID, 30, float_tracks=[track], use_high_quality_curve=False)
        self.assertEqual(human._humanoid_dense_rates(clip, {'RootT.x': track}), {'RootT.x': 30})
        clip.settings.explicit_zero_stop = True
        self.assertEqual(human._humanoid_dense_rates(clip, {'RootT.x': track}), {})

    def test_editor_mirror_span(self):
        keys = [Keyframe(0, 0, out_slope=100000), Keyframe(.0001, 0, in_slope=-100000)]
        track = TransformTrack('Rig', position=(keys,) * 3)
        runtime = write_anim_text(AnimClipIR('Mirror', transform_tracks=[track]))
        editor = ('m_EditorCurves:\n  - curve:\n      m_Curve:\n'
                  '      - {time: 0, value: 0, outSlope: 100000}\n'
                  '      - {time: 0.00018, value: 0, inSlope: -100000}\n'
                  '    path: Rig\n    attribute: m_LocalPosition.x\n    classID: 4')
        clip = parse_anim_text(runtime.replace('m_EditorCurves: []', editor))
        self.assertIn('m_EditorCurves', clip.overwrite_blockers)

    def test_ambiguous_runtime_order(self):
        for pairs in ([(0, 0), (2, 2), (1, 1)], [(0, 0), (.5, 2), (.5, 4), (1, 1)], [(.5, 2), (.50000001, 4)]):
            keys = [Keyframe(*pair) for pair in pairs]
            clip = AnimClipIR('Invalid', float_tracks=[FloatTrack('', 'weight', 114, keys)],
                              transform_tracks=[TransformTrack('', position=(keys,) * 3)])
            parsed = parse_anim_text(write_anim_text(clip))
            self.assertIn('m_FloatCurves', parsed.overwrite_blockers)
            self.assertIn('m_PositionCurves', parsed.overwrite_blockers)

    def test_mixed_keyed_cycles(self):
        repeat = Curve([1, 1.25, 2], lambda frame: frame)
        repeat.range = lambda: (1, 2)
        repeat.keyframe_points[0].interpolation = 'CONSTANT'
        mirror = Curve([1, 1.5, 3], lambda frame: frame)
        mirror.range = lambda: (1, 3)
        with patch.object(human, 'curve_infinity', side_effect=lambda c, **kw: (1, 1) if c is repeat else (0, 0)):
            schedule = human._keyed_schedule(1, (1, 5))
            (times, jumps), _ = schedule(frozenset([repeat, mirror]))
        self.assertTrue({2.25, 3.25, 4.25, 4.5}.issubset(times))
        self.assertTrue({2.25, 3.25, 4.25}.issubset(jumps))

    def test_keyed_hips_cycles(self):
        calibration = calibrate_humanoid_rig(REST, {'Hips': 'Hips'}, auto_tpose=False)
        rig = SimpleNamespace(pose=SimpleNamespace(bones={'Hips': None}))
        pose = human._HumanoidExportPose(calibration, set(), set(), {'Hips'}, {'Hips'}, False, False, False, True, None)
        curve = Curve([1, 2, 3, 4], lambda f: (f - 1) % 3 % 2 if f not in (4, 7) else 1)
        curve.range = lambda: (1, 4)
        curve.modifiers = [SimpleNamespace(type='CYCLES', name='DotAnim Cycles v2 1/1', is_valid=True, mute=False,
                                           use_restricted_range=False, use_influence=False, cycles_before=0,
                                           cycles_after=0, mode_before='REPEAT', mode_after='REPEAT')]
        motion = {'Hips': sampling.BoneMotion('rotation_quaternion', (None,) * 4, IDENTITY,
                                              (curve, None, None), (0, 0, 0))}
        for end in (4, 7):
            tracks, _ = human._sample_keyed_humanoid(rig, pose, motion, REST, {}, {}, 30, 1,
                                                      original_groups={}, use_tdof=False, frame_range=(1, end))
            root = next(t for t in tracks if t.attribute == 'RootT.x')
            self.assertEqual(root.post_infinity, 1 if end == 4 else 2)
            clip = AnimClipIR('Hips', ClipType.HUMANOID, 30, float_tracks=tracks)
            service._sample_crop_clip_range(clip, 0, .2, zero_origin=True)
            self.assertAlmostEqual(evaluate_curve(root.keyframes, 4 / 30), -1)
