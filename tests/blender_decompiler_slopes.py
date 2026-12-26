# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender regression tests for import policy, packed rotations and Quick Re-Export."""

from math import dist, inf, isfinite
from pathlib import Path
import sys
import unittest

import bpy
from mathutils import Quaternion

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_dotanim_e2e_test import ClipOperators, setUpModule  # noqa: E402, F401
from dotanim.core.codec import parse_anim_file, write_anim_text  # noqa: E402
from dotanim.core.ir import AnimClipIR, Keyframe, TransformTrack  # noqa: E402
from dotanim.pipeline.options import ExportOptions, ImportOptions  # noqa: E402
from dotanim.pipeline.service import import_anim_file, quick_reexport_action  # noqa: E402
from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves  # noqa: E402


class DecompilerImport(ClipOperators):
    def setUp(self):
        super().setUp()
        # Identity rest basis makes the expected local Z rotation directly observable.
        bpy.ops.object.mode_set(mode='EDIT')
        bone = self.arm.data.edit_bones['Hips']
        bone.name = 'Forearm'
        bone.tail = (0, 1, 0)
        bpy.ops.object.mode_set(mode='OBJECT')
        self.bone = self.arm.pose.bones['Forearm']
        self.source = self.directory / 'Arm.anim'

    def write_rotation(self, token):
        rotation = tuple(
            [Keyframe(0, a, inf), Keyframe(1, b, slope)]
            for a, b, slope in zip((0, 0, 0, 1), (0, 0, .6, .8), (inf, inf, 0, 0), strict=True)
        )
        clip = AnimClipIR('Arm', sample_rate=24, transform_tracks=[TransformTrack('Forearm', rotation=rotation)])
        clip.settings.stop_time = 1
        text = write_anim_text(clip).replace(': Infinity', ': ' + token)
        self.source.write_bytes(text.encode('utf-8'))

    def load(self, options=ImportOptions()):
        result = import_anim_file(self.source, self.arm, scene_fps=24, options=options)
        self.addCleanup(bpy.data.actions.remove, result.action)
        return result

    def check_motion(self, action, *, smooth):
        path = self.bone.path_from_id('rotation_quaternion')
        curves = [curve for curve in iter_slot_fcurves(action, active_action_slot(self.arm)) if curve.data_path == path]
        self.assertEqual(len(curves), 4)
        for curve in curves:
            self.assertEqual(curve.keyframe_points[0].interpolation, 'BEZIER' if smooth else 'CONSTANT')
        self.scene.frame_set(13)
        # Halfway through a zero-tangent Unity Hermite segment, then reflect Z into Blender bone space.
        expected = Quaternion((.9, 0, 0, -.3)).normalized() if smooth else Quaternion()
        self.assertLess(dist(self.bone.rotation_quaternion.normalized(), expected), 1e-4)

    def test_unicode_auto_then_off_preserves_cached_source(self):
        self.write_rotation('∞')
        repaired = self.load()
        self.assertIn('Repaired 1 decompiler sentinel ∞ rotation holds across 1 track', ' '.join(repaired.warnings))
        self.assertEqual(repaired.clip.transform_tracks[0].rotation[0][1].in_slope, 0)
        self.check_motion(repaired.action, smooth=True)
        raw = self.load(ImportOptions(repair_decompiler_slopes='OFF'))
        self.assertFalse(raw.warnings)
        self.assertEqual(raw.clip.transform_tracks[0].rotation[0][1].in_slope, inf)
        self.check_motion(raw.action, smooth=False)

    def test_ascii_auto_then_always(self):
        self.write_rotation('Infinity')
        raw = self.load()
        self.assertIn('Detected 1 constant-axis Infinity', ' '.join(raw.warnings))
        self.assertIn('Repair Decompiler Slopes to Always', ' '.join(raw.warnings))
        self.check_motion(raw.action, smooth=False)
        repaired = self.load(ImportOptions(repair_decompiler_slopes='ALWAYS'))
        self.assertIn('Repaired 1', ' '.join(repaired.warnings))
        self.check_motion(repaired.action, smooth=True)

    def test_unicode_drop_and_quick_reexport(self):
        self.write_rotation('∞')
        status = bpy.ops.dotanim.import_drop_dispatch(filepath=str(self.source))
        self.assertEqual(status, {'FINISHED'})
        self.check_reexport()

    def test_operator_and_quick_reexport(self):
        self.write_rotation('Infinity')
        status = bpy.ops.dotanim.import_clip(filepath=str(self.source), repair_decompiler_slopes='ALWAYS')
        self.assertEqual(status, {'FINISHED'})
        self.check_reexport()

    def check_reexport(self):
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        self.check_motion(action, smooth=True)
        quick_reexport_action(action, self.arm, options=ExportOptions(include_armature_prefix=False))
        exported, = parse_anim_file(self.source).transform_tracks
        self.assertEqual(exported.path, 'Forearm')
        for keys in exported.rotation:
            self.assertTrue(all(isfinite(key.in_slope) and isfinite(key.out_slope) for key in keys))
        for keys in exported.rotation[:2]:
            self.assertTrue(all(key.in_slope == key.out_slope == 0 for key in keys))

    def test_extreme_positive_bind_scale(self):
        for start, end, warns in (
            ((10.8, 3.7, 3.7), (10.8, 3.7, 3.7), True),
            ((.1, 1, 1), (.1, 1, 1), True),
            ((2, .5, .2), (2, .5, .2), False),
            ((10, 1, 1), (11, 1, 1), True),
            ((1, 1, 1), (3, 1, 1), False),
            ((.05, 1, 1), (.18, 1, 1), True),
        ):
            with self.subTest(start=start):
                scale = tuple([Keyframe(0, a), Keyframe(1, b)] for a, b in zip(start, end, strict=True))
                clip = AnimClipIR('Bind', transform_tracks=[TransformTrack('Forearm', scale=scale)])
                self.source.write_bytes(write_anim_text(clip).encode('utf-8'))
                self.assertEqual('large non-unit bind scale (1)' in ' '.join(self.load().warnings), warns)

    def test_invalid_mode(self):
        self.write_rotation('∞')
        with self.assertRaisesRegex(ValueError, 'Repair Decompiler Slopes'):
            self.load(ImportOptions(repair_decompiler_slopes='INVALID'))


if __name__ == '__main__':
    suite = unittest.TestSuite(DecompilerImport(name) for name in vars(DecompilerImport) if name.startswith('test_'))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
