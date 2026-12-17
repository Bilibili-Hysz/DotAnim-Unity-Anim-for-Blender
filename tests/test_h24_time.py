# SPDX-License-Identifier: GPL-3.0-or-later
"""Humanoid re-sampling at Unity's binary32 clip times."""

import sys
import unittest
from collections import namedtuple
from itertools import pairwise
from math import isinf
from pathlib import Path
from struct import pack, unpack
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from test_limb_projection import limb

from dotanim.core.math_utils import compose_trs


def load_pipeline():
    package = ModuleType('dotanim.pipeline')
    package.__path__ = [str(Path(__file__).resolve().parents[1] / 'dotanim' / 'pipeline')]
    stubs = {f'dotanim.{name}': MagicMock() for name in (
        'platform.action_io', 'platform.clip_properties', 'platform.rig_inspector', 'state',
        'pipeline.clip_metadata', 'pipeline.clip_switcher', 'pipeline.curve_import',
        'pipeline.generic_pipeline', 'pipeline.source_fidelity', 'pipeline.visual_binding',
    )}
    stubs.update(bpy=SimpleNamespace(types=SimpleNamespace(FCurve=object)), mathutils=MagicMock())
    stubs['dotanim.pipeline'] = package
    with patch.dict(sys.modules, stubs):
        from dotanim.pipeline import curve_export, humanoid_pipeline, humanoid_samples
        return curve_export, humanoid_pipeline, humanoid_samples


export, human, sampling = load_pipeline()
Point = namedtuple('Point', 'x y')
LEFT = 27.0
RIGHT = 27.000001907348633
VALUES = (-0.23291128873825073, -0.23291130363941193)


def binary32(value):
    return unpack('<f', pack('<f', value))[0]


class Curve:
    data_path = 'pose.bones["Hips"].location'
    modifiers = sampled_points = ()

    def __init__(self, frames, evaluate, interpolation='LINEAR'):
        self.evaluate = evaluate
        self.keyframe_points = [
            SimpleNamespace(co=Point(f, evaluate(f)), interpolation=interpolation) for f in frames
        ]


class HumanoidTimeTests(unittest.TestCase):
    def grid(self, frames, *, start=1, cubic=False, jumps=frozenset(), curves=None):
        if curves is None:
            curves = [Curve(frames, lambda f: .01 * f)]
        return export.ExportGrid.from_knots(
            frames, jumps, rate=24, start=start, cubic=cubic, humanoid_curves=curves,
        )

    def test_resolved_batch_uses_clean_grid_for_all_root_components(self):
        self.assertEqual(binary32((LEFT - 1) / 24), 1.0833333730697632)
        self.assertEqual(binary32((RIGHT - 1) / 24), 1.0833333730697632)
        calibration, _ = limb('Left', 'Arm', .5, .5)
        pose = SimpleNamespace(
            calibration=calibration, is_active=True, travel_root=False, extra=set(), names={'Hips'},
            include_ik_goals=False, review_limbs=False,
        )
        identity = (1., 0., 0., 0.)
        rest = {'Hips': compose_trs((0., 1., 0.), identity, (1., 1., 1.))}
        armature = SimpleNamespace(pose=SimpleNamespace(bones={'Hips': None}))

        def encode(frames, interpolation):
            def value(frame):
                if frame == RIGHT:
                    return VALUES[1]
                return VALUES[0] + .01 * (frame - LEFT) ** 2

            curve = Curve(frames, value, interpolation)
            motion = {'Hips': sampling.BoneMotion(
                'rotation_quaternion', (None,) * 4, identity, (curve, None, None), (0., 0., 0.),
            )}
            _, batches, _ = human._collect_keyed_batches(
                pose, motion, {'root_t': {'Hips'}}, {}, {}, human._keyed_schedule(1, None), use_tdof=False,
            )
            ((knots, jumps), batch), = batches.items()
            return list(human._encode_keyed_batch(armature, pose, motion, rest, batch, knots, jumps, 24, 1, {}))

        for interpolation in ('LINEAR', 'BEZIER'):
            with self.subTest(interpolation=interpolation):
                clean = encode([26., LEFT, 28.], interpolation)
                tracks = encode([26., LEFT, RIGHT, 28.], interpolation)
                self.assertEqual(tracks, clean)
                self.assertEqual([t.attribute for t in tracks], list(sampling.ROOT_T))
                for track in tracks:
                    self.assertEqual([k.time for k in track.keyframes], [25 / 24, 26 / 24, 27 / 24])
                    self.assertTrue(all(binary32(a.time) < binary32(b.time) for a, b in pairwise(track.keyframes)))

    def test_translated_origin_and_distinct_neighbor(self):
        for shift in (-30., 0., 8.):
            frames = [f + shift for f in (26., LEFT, RIGHT, 27.000003814697266, 28.)]
            grid = self.grid(frames, start=1 + shift)
            self.assertEqual(grid.frames, frames[:2] + frames[3:])

    def test_negative_seconds_and_three_way_collision(self):
        frames = [-2., -1., -.99999994, -.99999988, 0.]
        grid = export.ExportGrid.from_knots(
            frames, set(), cubic=False, rate=30, start=59, humanoid_curves=[Curve(frames, lambda f: f)],
        )
        self.assertEqual(grid.frames, [-2., -1., 0.])

    def test_baked_motion_and_snapshot_passthrough(self):
        frames = [26., LEFT, RIGHT, 28.]
        curve = Curve(frames, lambda f: .01 * f, 'SINE')
        fcurves = {('["unity_anim_MotionT"]', 0): curve}
        with patch.object(human, 'MOTION_CHANNELS', {'MotionT': 'xyz'}):
            tracks, _ = human._encode_motion_tracks(
                {}, fcurves, None, 24, 1, modifier_frame_range=(26., 28.), source_groups={},
            )
        self.assertEqual([k.time for k in tracks[0].keyframes], [25 / 24, 26 / 24, 27 / 24])
        raw = export.encode_scalar_fcurve(curve, 24, 1)
        source = human.FloatTrack('', 'RootT.x', 95, raw)
        record = {'tracks': [source], 'cal_digest': 'a', 'fc_digest': 'b'}
        pose = SimpleNamespace(calibration=None, travel_root=False)
        tracks, batches, _ = human._collect_keyed_batches(
            pose, {}, {'root_t': set()}, {'root_t': record}, {'root_t': ('a', 'b')}, None, use_tdof=False,
        )
        self.assertFalse(batches)
        self.assertIs(tracks[0], source)
        self.assertEqual([k.time for k in source.keyframes], [(f - 1) / 24 for f in frames])

    def test_full_precision_final_endpoint(self):
        for cubic in (False, True):
            grid = self.grid([26., LEFT, RIGHT], cubic=cubic)
            self.assertEqual(grid.frames, [26., RIGHT])
            keys = export.encode_scalar(grid, grid.probes, 24, 1)
            self.assertEqual(keys[-1].time, (RIGHT - 1) / 24)
            self.assertEqual(keys[-1].value, RIGHT)

    def test_distinct_times_and_non_humanoid_grid_are_unchanged(self):
        frames = [26., LEFT, RIGHT, 28.]
        self.assertLess(binary32(LEFT / 24), binary32(RIGHT / 24))
        for cubic in (False, True):
            original = export.ExportGrid.from_knots(frames, set(), rate=24, start=0, cubic=cubic)
            self.assertEqual(self.grid(frames, start=0, cubic=cubic), original)
            generic = export.ExportGrid.from_knots(frames, set(), rate=24, start=1, cubic=cubic)
            self.assertEqual(generic.frames, frames)

    def test_jump_guard_survives_earlier_collision(self):
        grid = self.grid([26., LEFT, RIGHT, 28.], jumps={28.})
        values = [float(f >= 28.) for f in grid.probes]
        keys = export.encode_scalar(grid, values, 24, 1)
        self.assertEqual(len(keys), 4)
        self.assertTrue(all(binary32(a.time) < binary32(b.time) for a, b in pairwise(keys)))
        self.assertTrue(isinf(keys[-2].out_slope) and isinf(keys[-1].in_slope))

    def test_unsafe_collisions_cancel(self):
        frames = [26., LEFT, RIGHT, 28.]
        for jumps in ({LEFT}, {RIGHT}, {LEFT, RIGHT}):
            with self.assertRaisesRegex(ValueError, 'step key.*Separate'):
                self.grid(frames, jumps=jumps)
        for snapped in (False, True):
            curve = Curve(frames, lambda f: float(snapped and f >= RIGHT))
            curve.evaluate = lambda f: float(not snapped and f >= RIGHT)
            with self.assertRaisesRegex(ValueError, 'different curve values.*Separate'):
                self.grid(frames, curves=[Curve(frames, lambda f: 0.), curve])
        with self.assertRaisesRegex(ValueError, 'visual sampling.*Separate'):
            export.humanoid_sample_frames(frames, 24, 1)
        with self.assertRaisesRegex(ValueError, 'time range'):
            self.grid([0., 1e40])

    def test_original_probe_budget_applies_before_coalescing(self):
        with patch.object(export, '_MAX_EXPORT_SAMPLES', 9):
            with self.assertRaisesRegex(ValueError, 'sampling limit'):
                self.grid([26., LEFT, RIGHT, 28.], cubic=True)

    def test_cubic_excursion_between_matching_endpoints_cancels(self):
        frames = [0., .25, 1.]
        curve = Curve(frames, lambda f: f * (.25 - f), 'BEZIER')
        with self.assertRaisesRegex(ValueError, 'different curve values.*Separate'):
            self.grid(frames, start=-24000000, curves=[curve], cubic=True)
