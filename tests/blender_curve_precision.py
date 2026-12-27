# SPDX-License-Identifier: GPL-3.0-or-later
"""Headless regression checks for float32 seams, authored knots and densely sampled curves."""

from math import inf
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bpy
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotanim.core.codec.yaml_bindings import crop_activation_track, make_activation_float_track
from dotanim.core.evaluator import sanitize_decompiler_sentinel_slopes
from dotanim.core.ir import AnimClipIR, FloatTrack, Keyframe
from dotanim.core.math_utils import BezierPoint, float32, snap_near_integer_frames
from dotanim.pipeline import curve_export, curve_import, export_planner, object_hierarchy
from dotanim.pipeline.options import ExportOptions
from dotanim.pipeline.visual_binding import slot_fcurves
from dotanim.platform import action_io


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.action = action_io.create_slotted_action('Precision')
        self.addCleanup(bpy.data.actions.remove, self.action)
        self.slot, self.bag = action_io.ensure_slot_channelbag(self.action, 'OBJECT', 'Rig')

    def test_normal_seam_and_repeated_zero(self):
        minimum = 2. ** -126
        for v in (0., -0., minimum / 2, -minimum / 2):
            self.assertEqual(curve_export._previous_float32(v), -minimum)
            self.assertEqual(curve_export._next_float32(v), minimum)
        self.assertEqual(curve_export._previous_float32(minimum), 0)
        self.assertEqual(curve_export._next_float32(-minimum), 0)
        self.assertIsNone(curve_export.jump_guard_time(-minimum, 0., 1))
        grid = curve_export.ExportGrid.from_knots([-1e-37, 0.], {0.}, cubic=True, rate=1, start=0)
        keys, = grid.keys_group([[float(f >= 0) for f in grid.probes]], 1, 0)
        self.assertEqual([k.time for k in keys], [-1e-37, -minimum, 0.])
        curve = action_io.set_fcurve_constant_keys(self.bag, 'location', 0, [(-2., 0.), (0., 1.)])
        for point in curve.keyframe_points:
            point.interpolation = 'LINEAR'
        curve.update()
        cycle = curve.modifiers.new('CYCLES')
        cycle.mode_before = cycle.mode_after = 'REPEAT'
        keys = curve_export.encode_scalar_fcurve(curve, 1, 0, frame_range=(-1, 1), bake_modifiers=True)
        seam = next(i for i, key in enumerate(keys) if key.time == 0)
        self.assertGreater(keys[seam - 1].value, .99)
        self.assertAlmostEqual(keys[seam].value, 0, places=5)
        self.assertAlmostEqual(keys[-1].value, .5, places=5)

    def test_long_knots_and_dense_scalar(self):
        times = {1016 / 60, 16.950005, 1018 / 60}
        for dense, integer in ((60, False), (None, True), (60, True)):
            knots = curve_import._import_frame_knots(times, set(), 60, 1, dense, integer)
            self.assertEqual([k[0] for k in knots], [1017, 1018, 1019])
            self.assertEqual(knots[1][1:3], (16.950005, 16.950005))
        keys = [Keyframe(t, i) for i, t in enumerate(sorted(times))]
        curve_import.write_scalar(self.bag, 'location', 0, keys, 60, 1, (2, 2), dense_rate=60)
        curve = slot_fcurves(self.action, self.slot)['location', 0]
        self.assertEqual([p.co.x for p in curve.keyframe_points], [1017, 1018, 1019])
        frames = [4095.999, 4096.00048828125]
        self.assertEqual(snap_near_integer_frames(frames, fps=60), [frames[0], 4096])
        knots = curve_import._import_frame_knots({(f - 1) / 60 for f in frames}, set(), 60, 1, 60, True)
        self.assertEqual([k[0] for k in knots], [float32(frames[0]), 4096])
        decimal = [1 + float(f'{i / 23.976:.7g}') * 23.976 for i in range(1000, 2501)]
        self.assertEqual(snap_near_integer_frames(decimal, fps=23.976), list(range(1001, 2502)))

    def test_large_guard_and_close_activation(self):
        for linear in (False, True):
            points = [BezierPoint(16384, 0, (16384, 0), (16384, 0))]
            if linear:
                curve_import._append_linear_pose({'x': [points]}, 16384, 16385, {'x': (2,)}, {'x': (1,)}, held=False)
            else:
                curve_import._append_import_segment(points, 16385, (.3, .7), 1, 2, False)
            self.assertEqual(len(points), 3)
            self.assertLess(points[1].frame, 16385)
            self.assertEqual(points[1].interpolation, 'CONSTANT')
        curve = action_io.set_fcurve_constant_keys(self.bag, 'scale', 0, [(1, 0), (1.005, 1), (2, 0)])
        self.assertEqual([p.co.y for p in curve.keyframe_points], [0, 1, 0])
        self.assertTrue(all(p.interpolation == 'CONSTANT' for p in curve.keyframe_points))
        track = make_activation_float_track('Child', [(0, 0), (100 + 1e-6, 1), (101, 0)])
        self.assertEqual([k.value for k in crop_activation_track(track, 100, 102).keyframes], [1, 0])

    def test_scalar_hold_and_singular_parent(self):
        channels = [[Keyframe(0, 1, out_slope=slope), Keyframe(1, 1, inf)] for slope in (0, .2)]
        tracks = [FloatTrack('Bone', attr, 4, keys) for attr, keys in zip('xy', channels, strict=True)]
        clean, report = sanitize_decompiler_sentinel_slopes(AnimClipIR('Hold', float_tracks=tracks))
        self.assertEqual((report.affected_tracks, report.affected_rotation_tracks), (1, 0))
        self.assertEqual([track.keyframes[1].in_slope for track in clean.float_tracks], [0, inf])
        self.assertEqual(channels[0][1].in_slope, inf)
        owner = SimpleNamespace(parent=True, parent_type='OBJECT', matrix_parent_inverse=Matrix.Scale(0, 4),
                                constraints=[True], matrix_local=Matrix.Identity(4))
        self.assertEqual(object_hierarchy._hierarchy_matrix(owner, True), owner.matrix_parent_inverse.inverted_safe())

    def test_constrained_bone_estimate(self):
        bone = SimpleNamespace(constraints=[SimpleNamespace(mute=False)])
        owner = SimpleNamespace(type='ARMATURE', pose=SimpleNamespace(bones=[bone]), constraints=[], animation_data=None)
        args = (self.action, owner, None, self.slot, {bpy.context.active_object: (self.action, self.slot)},
                ExportOptions(include_blendshapes=False), (1, 250000), bpy.context.scene, export_planner.ClipType.GENERIC)
        with patch.object(export_planner, 'visual_channels', return_value={}):
            self.assertIsNotNone(export_planner._dense_size_warning(*args, mode='VISUAL'))
            bone.constraints[0].mute = True
            self.assertIsNone(export_planner._dense_size_warning(*args, mode='VISUAL'))

    def test_dense_estimate(self):
        curve = SimpleNamespace(keyframe_points=range(700000), sampled_points=())
        args = (self.action, bpy.context.active_object, None, self.slot, None, ExportOptions(include_blendshapes=False),
                (1, 2), bpy.context.scene, export_planner.ClipType.GENERIC)
        with patch.object(export_planner, 'slot_fcurves', return_value={('location', 0): curve}):
            self.assertIsNotNone(export_planner._dense_size_warning(*args, mode='FCURVE'))
            curve.keyframe_points = range(2)
            self.assertIsNone(export_planner._dense_size_warning(*args, mode='FCURVE'))


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PrecisionTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
