# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with blender --background --factory-startup --python tests/blender_bind_scale.py."""

import json
from math import inf
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_dotanim_e2e_test import ClipOperators, RecordingLayout, setUpModule  # noqa: E402, F401
from test_bind_scale import BIND, MIRROR, MUSCLE, NEGATIVE, binary_fbx, prefab  # noqa: E402
from dotanim.core import AnimClipIR, Keyframe, TransformTrack  # noqa: E402
from dotanim.core.codec import parse_anim_file, write_anim_file  # noqa: E402
from dotanim.core.evaluator import evaluate_curve  # noqa: E402
from dotanim.pipeline import bind_scale_io, service  # noqa: E402
from dotanim.platform.action_io import active_action_slot, ensure_slot_channelbag  # noqa: E402
from dotanim.ui import ops_io, panels  # noqa: E402

START = (8.1285, 4.3839, 4.3839)
SCALES = {MUSCLE: BIND, MIRROR: NEGATIVE}


def clip(start):
    muscle = tuple([Keyframe(0, value, out_slope=2), Keyframe(1, value + 1, in_slope=-1)] for value in start)
    mirror = tuple([Keyframe(0, value), Keyframe(1, value)] for value in NEGATIVE)
    return AnimClipIR('Scale', sample_rate=24, transform_tracks=[
        TransformTrack(MUSCLE, scale=muscle), TransformTrack(f'{MUSCLE}/{MIRROR}', scale=mirror),
    ])


class BindScale(ClipOperators):
    def setUp(self):
        super().setUp()
        self.arm.data.bones['Hips'].name = MUSCLE
        self.arm.data.bones['Spine'].name = MIRROR

    def check_vector(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-5)

    def capture(self, extension):
        path = self.directory / ('source.' + extension)
        if extension == 'anim':
            write_anim_file(clip(BIND), path)
        elif extension == 'fbx':
            path.write_bytes(binary_fbx())
        elif extension == 'prefab':
            path.write_text(prefab(), encoding='utf8')
        else:
            path.write_text(json.dumps(SCALES), encoding='utf8')
        self.assertEqual(bpy.ops.dotanim.capture_bind_scale(filepath=str(path)), {'FINISHED'})
        self.assertEqual(bind_scale_io.cached_bind_scale_count(self.arm), 2)
        for name, scale in SCALES.items():
            self.check_vector(self.arm.data.bones[name]['unity_bind_scale'], scale)

    def test_capture_and_constant_time_draw(self):
        for ext in ('fbx', 'anim', 'prefab', 'json'):
            self.capture(ext)
            # A redraw may use session_uid only. No bone collection exists on this proxy.
            proxy = SimpleNamespace(data=SimpleNamespace(session_uid=self.arm.data.session_uid),
                                    is_property_set=lambda key: False, is_editable=True)
            panel = SimpleNamespace(layout=RecordingLayout())
            with (patch.object(panels, 'active_armature', return_value=proxy),
                  patch.object(Path, 'open', side_effect=AssertionError),
                  patch('builtins.open', side_effect=AssertionError),
                  patch.object(bind_scale_io, 'read_rig_bind_scales', side_effect=AssertionError)):
                panels.DOTANIM_PT_rig_setup.draw(panel, bpy.context)
            self.assertIn('dotanim.clear_bind_scale', panel.layout.operators)
            self.assertIn('dotanim.capture_bind_scale', panel.layout.operators)
            self.assertIn('dotanim.import_unity_fbx', panel.layout.operators)
            self.assertEqual(bpy.ops.dotanim.clear_bind_scale(), {'FINISHED'})
            self.assertEqual(bind_scale_io.cached_bind_scale_count(self.arm), 0)
            self.assertFalse(any('unity_bind_scale' in bone for bone in self.arm.data.bones))

    def test_edit_mode_capture_and_clear(self):
        path = self.directory / 'source.json'
        path.write_text(json.dumps(SCALES), encoding='utf8')
        for capture in (True, False):
            bpy.ops.object.mode_set(mode='EDIT')
            try:
                if capture:
                    self.assertEqual(bpy.ops.dotanim.capture_bind_scale(filepath=str(path)), {'FINISHED'})
                else:
                    self.assertEqual(bpy.ops.dotanim.clear_bind_scale(), {'FINISHED'})
            finally:
                bpy.ops.object.mode_set(mode='OBJECT')
            self.assertEqual(bind_scale_io.read_rig_bind_scales(self.arm), SCALES if capture else {})

    def exported(self, action, mode, suffix):
        path = self.directory / f'{mode}{suffix}.anim'
        options = service.ExportOptions(evaluation_mode=mode, include_armature_prefix=False)
        service.export_anim_file(action, self.arm, path, options=options, update_source_link=False)
        return {t.path.split('/')[-1]: t.scale for t in parse_anim_file(path).transform_tracks}

    def test_signed_round_trip_and_snapshot(self):
        self.capture('json')
        path = self.directory / 'input.anim'
        source = clip(START)
        write_anim_file(source, path)
        result = service.import_anim_file(path, self.arm, scene_fps=24, options=service.ImportOptions())
        action = result.action
        self.addCleanup(bpy.data.actions.remove, action)
        self.assertFalse(result.warnings)
        self.assertEqual(bind_scale_io.get_bind_scale_snapshot(action, active_action_slot(self.arm)), SCALES)
        for frame in (1, 13, 25):
            self.scene.frame_set(frame)
            expected = [evaluate_curve(keys, (frame - 1) / 24) / factor
                        for keys, factor in zip(source.transform_tracks[0].scale, BIND, strict=True)]
            self.check_vector(self.arm.pose.bones[MUSCLE].scale, expected)
            self.check_vector(self.arm.pose.bones[MIRROR].scale, (1, 1, 1))
        for state in ('original', 'changed', 'cleared'):
            if state == 'changed':
                self.arm.data.bones[MUSCLE]['unity_bind_scale'] = [7.0] * 3
            if state == 'cleared':
                self.assertEqual(bpy.ops.dotanim.clear_bind_scale(), {'FINISHED'})
            for mode in ('FCURVE', 'DEPSGRAPH'):
                with self.subTest(state=state, mode=mode):
                    tracks = self.exported(action, mode, state)
                    self.check_vector([keys[0].value for keys in tracks[MUSCLE]], START)
                    self.check_vector([keys[0].value for keys in tracks[MIRROR]], NEGATIVE)
                    for keys, original in zip(tracks[MUSCLE], source.transform_tracks[0].scale, strict=True):
                        self.assertAlmostEqual(evaluate_curve(keys, .5), evaluate_curve(original, .5), delta=1e-5)
                        self.assertAlmostEqual(keys[0].out_slope, 2, delta=.002)
                        self.assertAlmostEqual(keys[-1].in_slope, -1, delta=.002)

    def test_packed_rotation_and_repeated_import(self):
        self.capture('json')
        source = clip(START)
        source.transform_tracks[0].rotation = tuple(
            [Keyframe(0, a), Keyframe(1, b, in_slope=slope)]
            for a, b, slope in zip((0, 0, 0, 1), (0, 0, .6, .8), (-inf, inf, .25, -.125), strict=True)
        )
        path = self.directory / 'packed.anim'
        write_anim_file(source, path)
        original = parse_anim_file(path).transform_tracks[0]
        for index in range(2):
            options = service.ImportOptions(repair_decompiler_slopes='OFF')
            result = service.import_anim_file(path, self.arm, scene_fps=24, options=options)
            self.addCleanup(bpy.data.actions.remove, result.action)
            self.assertEqual(result.clip.transform_tracks[0].scale, original.scale)
            scales = self.exported(result.action, 'FCURVE', index)
            self.check_vector([axis[0].value for axis in scales[MUSCLE]], START)
            output = parse_anim_file(self.directory / f'FCURVE{index}.anim')
            track = next(t for t in output.transform_tracks if t.path == MUSCLE)
            self.assertEqual(track.rotation, original.rotation)

    def test_new_blender_action_and_slot_isolation(self):
        self.capture('fbx')
        self.arm.pose.bones[MUSCLE].keyframe_insert('scale', frame=1)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        for mode in ('FCURVE', 'DEPSGRAPH'):
            self.check_vector([axis[0].value for axis in self.exported(action, mode, 'new')[MUSCLE]], BIND)
        if hasattr(action, 'slots'):
            first = active_action_slot(self.arm)
            bind_scale_io.set_bind_scale_snapshot(action, SCALES, first)
            second, _ = ensure_slot_channelbag(action, 'OBJECT', 'Second')
            self.assertFalse(bind_scale_io.get_bind_scale_snapshot(action, second))
            bind_scale_io.set_bind_scale_snapshot(action, {MUSCLE: NEGATIVE}, second)
            self.assertEqual(bind_scale_io.get_bind_scale_snapshot(action, first), SCALES)
            self.assertEqual(bind_scale_io.get_bind_scale_snapshot(action, second), {MUSCLE: NEGATIVE})

    def test_real_fbx_import(self):
        path = self.directory / 'pose.fbx'
        self.arm.pose.bones[MUSCLE].scale = BIND
        bpy.context.view_layer.update()
        self.assertEqual(bpy.ops.export_scene.fbx(
            filepath=str(path), object_types={'ARMATURE'}, use_selection=True, add_leaf_bones=False, bake_anim=False,
        ), {'FINISHED'})
        self.assertEqual(bpy.ops.dotanim.import_unity_fbx(filepath=str(path)), {'FINISHED'})
        imported = bpy.context.active_object
        self.assertNotEqual(imported, self.arm)
        self.addCleanup(bpy.data.armatures.remove, imported.data)
        self.addCleanup(bpy.data.objects.remove, imported, do_unlink=True)
        self.check_vector(bind_scale_io.read_bone_bind_scale(imported, MUSCLE), BIND)
        self.assertFalse(bind_scale_io.read_rig_bind_scales(self.arm))

    def test_import_unity_fbx_operators(self):
        path = self.directory / 'model.fbx'
        path.write_bytes(binary_fbx())

        def import_model(**kwargs):
            data = self.arm.data.copy()
            self.addCleanup(bpy.data.armatures.remove, data)
            self.object('Imported', data)
            return {'FINISHED'}

        for standard in (True, False, None):
            if standard is None:
                path.write_bytes(b'invalid FBX metadata')
            importer = Mock(side_effect=import_model)
            importer.poll.return_value = standard
            if standard is None:
                importer.poll.side_effect = AttributeError('unregistered importer')
            fallback = Mock(side_effect=import_model)
            fallback.poll.return_value = True
            with patch.object(ops_io, 'bpy', Mock(wraps=bpy, path=bpy.path, app=bpy.app, data=bpy.data)) as api:
                api.ops.import_scene.fbx = importer
                api.ops.wm.fbx_import = fallback
                self.assertEqual(bpy.ops.dotanim.import_unity_fbx(filepath=str(path)), {'FINISHED'})
            if standard:
                importer.assert_called_once_with(filepath=str(path), ignore_leaf_bones=False,
                                                 automatic_bone_orientation=False, use_anim=False)
                fallback.assert_not_called()
            else:
                fallback.assert_called_once_with(filepath=str(path))
            rig = bpy.context.active_object
            self.assertNotEqual(rig, self.arm)
            self.assertTrue(rig.select_get())
            self.assertEqual(bind_scale_io.read_rig_bind_scales(rig), SCALES if standard is not None else {})
            self.assertFalse(bind_scale_io.read_rig_bind_scales(self.arm))


if __name__ == '__main__':
    suite = unittest.TestSuite(BindScale(name) for name in vars(BindScale) if name.startswith('test_'))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
