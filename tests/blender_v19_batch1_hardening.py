# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression coverage for packed rotations, pose sampling and operator defaults."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_dotanim_e2e_test as e2e
from blender_v18_hierarchy_camera import transform
import dotanim
from dotanim.core.codec import write_anim_file
from dotanim.core.evaluator import evaluate_curve
from dotanim.core.ir import AnimClipIR, Keyframe
from dotanim.pipeline import service, track_codec
from dotanim.pipeline.curve_import import write_pose
from dotanim.pipeline.export_planner import inspect_export_plan
from dotanim.pipeline.generic_pipeline import export_generic_clip, import_generic_clip
from dotanim.pipeline.options import ExportOptions
from dotanim.pipeline.visual_binding import slot_fcurves
from dotanim.platform.action_io import create_slotted_action, ensure_slot_channelbag, find_action_slot


def setUpModule():
    e2e.setUpModule()
    dotanim.register()
    unittest.addModuleCleanup(dotanim.unregister)


def packed_clip():
    track = transform('')
    track.rotation[0][0].out_slope = float('inf')
    track.rotation[1][0].out_slope = 2.25
    return AnimClipIR('Packed', sample_rate=24, transform_tracks=[track])


class Hardening(unittest.TestCase):
    object = e2e.ClipOperators.object
    import_clip = e2e.ClipOperators.import_clip

    def setUp(self):
        e2e.ClipOperators.setUp(self)
        self.addCleanup(track_codec.clear_rotation_cache)

    def test_history_handlers_release_packed_keys(self):
        handlers = (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post)
        for callbacks in handlers:
            import_generic_clip(packed_clip(), self.arm)
            callback, = [fn for fn in callbacks if fn.__module__ == dotanim.__name__]
            self.assertTrue(hasattr(callback, '_bpy_persistent'))
            self.assertEqual(track_codec._mixed_knot_count, 2)
            callback(self.scene)
            self.assertEqual(track_codec._mixed_knot_count, 0)
            self.assertFalse(track_codec._mixed_rotations)
        dotanim.unregister()
        try:
            for callbacks in handlers:
                self.assertFalse(any(fn.__module__ == dotanim.__name__ for fn in callbacks))
        finally:
            dotanim.register()

    def test_rotation_basis_tracks_import_delta_even_when_inactive(self):
        clip = packed_clip()
        for obj in (self.arm, self.object('Tree')):
            obj.rotation_mode = 'XYZ'
            obj.delta_rotation_euler.x = .35
            obj.keyframe_insert(data_path='delta_rotation_euler', index=0, frame=1)
            for active in (False, True):
                with self.subTest(target=obj.type, active=active):
                    action = import_generic_clip(clip, obj, assign=active)
                    slot = find_action_slot(action, obj, 'OBJECT')
                    curves = slot_fcurves(action, slot)
                    root = None if obj == self.arm else obj
                    def export():
                        return track_codec.export_object_transform(
                            obj, curves, 24, 1, is_active=active, hierarchy_root=root,
                        ).rotation
                    self.assertEqual(export(), clip.transform_tracks[0].rotation)
                    obj.delta_rotation_euler.x = .6
                    self.assertNotEqual(export(), clip.transform_tracks[0].rotation)
                    obj.delta_rotation_euler.x = .35

    def test_resampled_imports_skip_rotation_cache(self):
        for obj in (self.arm, self.object('Tree')):
            for options in ({'dense_rate': 12}, {'exact_source': False}, {'linear_samples': True}):
                with self.subTest(target=obj.type, options=options):
                    import_generic_clip(packed_clip(), obj, **options)
                    self.assertFalse(track_codec._mixed_rotations)
        action = create_slotted_action('Integer')
        _, bag = ensure_slot_channelbag(action, 'OBJECT', self.arm.name)
        track_codec.import_extra_transforms(packed_clip(), self.arm, None, bag, 24, 1,
                                           import_root_object=True, include_integer_ticks=True)
        self.assertFalse(track_codec._mixed_rotations)

    def test_dense_bone_tangents_require_unchanged_curves(self):
        clip = packed_clip()
        source = clip.transform_tracks[0]
        source.path = 'Hips'
        action = import_generic_clip(clip, self.arm, exact_source=False, dense_rate=48, rotation_mode='QUATERNION')
        self.assertFalse(track_codec._mixed_rotations)

        def export():
            result = export_generic_clip(action, self.arm, evaluation_mode='FCURVE')
            return result.transform_tracks[0].rotation

        self.assertEqual(export(), source.rotation)
        curves = slot_fcurves(action, find_action_slot(action, self.arm, 'OBJECT'))
        path = self.arm.pose.bones['Hips'].path_from_id('rotation_quaternion')
        curve = curves[path, 1]
        curve.keyframe_points[1].co.y += .125
        curve.update()
        self.assertNotEqual(export(), source.rotation)
        self.assertFalse(track_codec._mixed_rotations)

    def test_finite_change_at_merged_float_frame(self):
        for linear in (False, True):
            action = create_slotted_action('Merged')
            slot, bag = ensure_slot_channelbag(action, 'OBJECT', self.arm.name)
            keys = [Keyframe(0, 0), Keyframe(1, 0), Keyframe(1 + 1e-9, 10), Keyframe(2, 10)]
            write_pose(bag, [keys], 24, 1, lambda t: {'location': (evaluate_curve(keys, t),)},
                       euler_orders={}, include_integer_ticks=False, linear_samples=linear)
            curve = slot_fcurves(action, slot)['location', 0]
            self.assertEqual(curve.evaluate(25), 10)
            for frame in (1, 15, 24, 24.99, 24.999):
                self.assertAlmostEqual(curve.evaluate(frame), 0, places=5)
            for point in curve.keyframe_points:
                for handle in (point.handle_left, point.handle_right):
                    self.assertTrue(0 <= handle.y <= 10)

    def test_quick_and_batch_translation_override(self):
        self.import_clip(AnimClipIR('Rig', transform_tracks=[transform('')]))
        folder = self.directory / 'Batch'
        folder.mkdir()
        for enabled in (True, False):
            self.arm.dotanim_settings.has_translation_dof = enabled
            with patch.object(service, 'quick_reexport_action', wraps=service.quick_reexport_action) as quick:
                self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
                self.assertIs(quick.call_args.kwargs['options'].has_translation_dof, enabled)
            with patch.object(service, 'batch_export_actions', wraps=service.batch_export_actions) as batch:
                self.assertEqual(bpy.ops.dotanim.batch_export_clips(directory=str(folder)), {'FINISHED'})
                self.assertIs(batch.call_args.kwargs['options'].has_translation_dof, enabled)

    def test_drop_uses_activation_preference_and_explicit_override(self):
        source = self.directory / 'Drop.anim'
        write_anim_file(AnimClipIR('Drop', transform_tracks=[transform('')]), source)
        for enabled, override in ((False, {}), (True, {}), (True, {'include_activation_tracks': False})):
            self.arm.dotanim_settings.include_activation_tracks = enabled
            with patch.object(service, 'import_anim_file', wraps=service.import_anim_file) as load:
                self.assertEqual(bpy.ops.dotanim.import_drop_dispatch(filepath=str(source), **override), {'FINISHED'})
                self.assertIs(load.call_args.kwargs['options'].include_activation_tracks,
                              override.get('include_activation_tracks', enabled))

    def test_hierarchy_crop_preflights_unbound_transform(self):
        root = self.object('Tree')
        clip = AnimClipIR('Tree', sample_rate=24, transform_tracks=[transform(''), transform('Absent')])
        action = import_generic_clip(clip, root)
        full = ExportOptions(frame_range=(1, 25))
        crop = ExportOptions(frame_range=(2, 10))
        self.assertTrue(inspect_export_plan(action, root, options=full).can_overwrite)
        plan = inspect_export_plan(action, root, options=crop)
        self.assertFalse(plan.can_overwrite)
        self.assertIn('Absent/position', plan.all_blocked_sections)
        self.assertTrue(inspect_export_plan(action, root, options=full).can_overwrite)


class History(unittest.TestCase):
    def test_blender_history_dispatch(self):
        root = bpy.data.objects.new('HistoryRoot', None)
        bpy.context.scene.collection.objects.link(root)
        name = root.name
        self.addCleanup(lambda: bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True))
        bpy.ops.ed.undo_push(message='Before packed rotation')
        import_generic_clip(packed_clip(), root)
        bpy.ops.ed.undo_push(message='After packed rotation')
        self.assertTrue(track_codec._mixed_rotations)
        for operation in (bpy.ops.ed.undo, bpy.ops.ed.redo):
            with patch.object(track_codec, 'clear_rotation_cache', wraps=track_codec.clear_rotation_cache) as clear:
                self.assertEqual(operation(), {'FINISHED'})
                clear.assert_called_once_with()
            self.assertFalse(track_codec._mixed_rotations)
            self.assertEqual(track_codec._mixed_knot_count, 0)


if __name__ == '__main__':
    if not unittest.main(argv=[__file__], verbosity=2, exit=False).result.wasSuccessful():
        sys.exit(1)
