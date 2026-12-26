# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression coverage for packed rotations, pose sampling and operator defaults."""

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import bpy
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_dotanim_e2e_test as e2e
from blender_v18_hierarchy_camera import transform
import dotanim
from dotanim.core.codec import parse_anim_file, write_anim_file
from dotanim.core.codec.yaml_bindings import float_clip_binding, make_activation_float_track
from dotanim.core.evaluator import evaluate_curve
from dotanim.core.ir import AnimClipIR, ClipType, FloatTrack, Keyframe, TransformTrack
from dotanim.pipeline import clip_inspector, clip_metadata, service, track_codec
from dotanim.pipeline.activation_tracks import ACTIVATION_DATA_PATH
from dotanim.pipeline.clip_metadata import protected_components
from dotanim.pipeline.curve_import import write_pose
from dotanim.pipeline.export_planner import inspect_export_plan
from dotanim.pipeline.generic_pipeline import export_generic_clip, import_generic_clip
from dotanim.pipeline.humanoid_pipeline import import_humanoid_clip
from dotanim.pipeline.options import ExportOptions
from dotanim.pipeline.visual_binding import slot_fcurves
from dotanim.platform import session_state
from dotanim.platform.action_io import active_action_slot, create_slotted_action, ensure_slot_channelbag, find_action_slot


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

    def test_sparse_root_quaternion_import(self):
        for end in (1, -1):
            with self.subTest(end=end):
                track = FloatTrack('', 'RootQ.w', 95, [Keyframe(0, 1), Keyframe(1, end)])
                clip = AnimClipIR('Sparse', ClipType.HUMANOID, 24, float_tracks=[track])
                action = import_humanoid_clip(clip, self.arm, auto_tpose=False)
                self.assertEqual(self.arm.animation_data.action, action)
                self.assertTrue(slot_fcurves(action, active_action_slot(self.arm)))
                self.assertEqual(clip.float_tracks, [track])

    def test_parent_inverse_preserves_signed_scale_without_rotation_keys(self):
        root, child = self.object('Parent'), self.object('Child')
        child.parent = root
        scale = tuple([Keyframe(0, 1), Keyframe(1, value)] for value in (1, 1, -1))
        track = TransformTrack(child.name, scale=scale)
        clip = AnimClipIR('Reflect', sample_rate=24, transform_tracks=[track])
        translation = Matrix.Translation((2, -3, 4))
        for matrix in (translation, translation @ Matrix.Rotation(.5, 4, 'Z')):
            for dense in (None, 24):
                with self.subTest(matrix=matrix, dense=dense):
                    child.matrix_parent_inverse = matrix
                    import_generic_clip(clip, root, dense_rate=dense)
                    for frame, sign in ((1, 1), (25, -1)):
                        self.scene.frame_set(frame)
                        for actual, expected in zip(child.scale, (1, sign, 1), strict=True):
                            self.assertAlmostEqual(actual, expected, places=5)
                        self.assertEqual(tuple(child.rotation_euler), (0, 0, 0))

    def test_protected_component_binding_overrides(self):
        track = FloatTrack('Child', 'speed', 114, [Keyframe(0, 1)])
        default = float_clip_binding(track)
        plain = AnimClipIR('Plain', float_tracks=[track])
        for changes in ({'is_serialize_reference_curve': True}, {'metadata': 42}, {'custom_type': 0},
                        {'is_int_curve': True}):
            with self.subTest(changes=changes):
                original = replace(plain, bindings=(replace(default, **changes),))
                self.assertEqual(protected_components(original, preserved_by=plain), ('speed',))
                self.assertEqual(protected_components(plain, preserved_by=original), ('speed',))
                self.assertEqual(protected_components(original, preserved_by=replace(original)), ())
        self.assertEqual(protected_components(plain, preserved_by=replace(plain, bindings=(default,))), ())

    def test_second_hierarchy_clip_keeps_activation_only_child(self):
        root, child = self.object('Prefab'), self.object('Toggle')
        child.parent = root
        previous = None
        for initial in (0, 1):
            activation = make_activation_float_track(child.name, [(0, initial), (1, 1 - initial)])
            clip = AnimClipIR('Toggle', transform_tracks=[transform('')], float_tracks=[activation])
            import_generic_clip(clip, root, include_activation_tracks=True, scene=self.scene)
            action = child.animation_data.action
            self.assertIsNotNone(action)
            self.assertNotEqual(action, previous)
            curve = slot_fcurves(action, active_action_slot(child))[ACTIVATION_DATA_PATH, 0]
            self.assertEqual(curve.evaluate(1), initial)
            previous = action

    def test_activation_cycles_rejected_unless_muted(self):
        root = self.object('Prefab')
        track = make_activation_float_track('', [(0, 0), (1, 1)])
        clip = AnimClipIR('Toggle', transform_tracks=[transform('')], float_tracks=[track])
        action = import_generic_clip(clip, root, include_activation_tracks=True, scene=self.scene)
        curve = slot_fcurves(action, active_action_slot(root))[ACTIVATION_DATA_PATH, 0]
        modifier = curve.modifiers.new('CYCLES')
        path = self.directory / 'cycles.anim'
        options = ExportOptions(include_activation_tracks=True)
        with self.assertRaisesRegex(ValueError, 'F-Curve modifiers'):
            service.export_anim_file(action, root, path, options=options, scene=self.scene)
        self.assertFalse(path.exists())
        modifier.mute = True
        service.export_anim_file(action, root, path, options=options, scene=self.scene)
        self.assertEqual(parse_anim_file(path).float_tracks, [track])

    def test_cached_slot_count_avoids_iteration(self):
        slots = [SimpleNamespace(handle=i, target_id_type='KEY') for i in range(1000)]
        slots[0].target_id_type = 'OBJECT'
        action = SimpleNamespace(session_uid=-1, slots=slots)
        self.addCleanup(session_state.clear_dirty_actions)
        self.assertFalse(session_state.has_multiple_object_slots(action))
        action.slots = MagicMock()
        action.slots.__len__.return_value = len(slots)
        action.slots.__getitem__.side_effect = slots.__getitem__
        action.slots.__iter__.side_effect = AssertionError('Panel redraw scanned slots')
        self.assertFalse(session_state.has_multiple_object_slots(action, cached_only=True))
        slots[-1] = SimpleNamespace(handle=1001, target_id_type='OBJECT')
        self.assertTrue(session_state.has_multiple_object_slots(action, cached_only=True))
        self.assertLessEqual(action.slots.__getitem__.call_count, 2)

    def test_compressed_passthrough_idproperties(self):
        points = [Keyframe(i / 24, float(i)) for i in range(80)]
        track = FloatTrack('Missing', 'weight', 114, points)
        vector = TransformTrack('Absent', position=(points, points, points))
        clip = AnimClipIR('Stored', float_tracks=[track], transform_tracks=[vector])
        action = import_generic_clip(clip, self.arm)
        slot = active_action_slot(self.arm)
        for key in (clip_metadata.PASSTHROUGH_FLOATS, clip_metadata.PASSTHROUGH_TRANSFORMS):
            self.assertTrue(clip_metadata.get_clip_property(action, slot, key).startswith('z85:'))
        restored = AnimClipIR('Restored')
        clip_metadata.restore_clip_metadata(action, restored, slot=slot)
        self.assertEqual(restored.float_tracks, [track])
        self.assertEqual(restored.transform_tracks, [vector])

    def test_human_template_calibration(self):
        from dotanim.core.humanoid import write_human_template_file
        from dotanim.pipeline.humanoid_calibration import AVATAR_DESCRIPTION_KEY

        path = self.directory / 'Rig.ht'
        write_human_template_file({'Hips': 'Hips', 'Spine': 'Spine'}, path)
        settings = self.arm.dotanim_settings
        for before, after in (('AUTO_VIRTUAL', 'AUTO_VIRTUAL'), ('AUTO_REST', 'AUTO_REST'),
                              ('EXTERNAL_AVATAR', 'AUTO_VIRTUAL')):
            with self.subTest(before=before):
                settings.calibration_source = before
                self.arm[AVATAR_DESCRIPTION_KEY] = '{}'
                self.assertEqual(bpy.ops.dotanim.load_meta_mapping(filepath=str(path)), {'FINISHED'})
                self.assertEqual(settings.calibration_source, after)
                self.assertNotIn(AVATAR_DESCRIPTION_KEY, self.arm)
                self.assertEqual(settings.bone_mappings['Hips'].rig_bone, 'Hips')

    def test_inspector_history_without_packed_rotation(self):
        face, _ = e2e.ClipOperators.make_face(self)
        e2e.ClipOperators.key_location(self, self.spine)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        slot = active_action_slot(self.arm)
        session_state.mark_action_synced(action, slot)
        curve = next(iter(slot_fcurves(action, slot).values()))
        point = curve.keyframe_points[0]
        initial = point.co.y
        for handlers, value, status in ((bpy.app.handlers.undo_post, initial + 1, 'DIRTY'),
                                        (bpy.app.handlers.redo_post, initial, 'SYNCED')):
            clip_inspector.refresh_clip_list_cache(self.arm, scene=self.scene)
            clip_inspector.inspect_rig_clip(self.arm, action)
            self.assertEqual(clip_inspector.cached_rig_keys(self.arm, self.scene), ((face, face.data.shape_keys),))
            identities = (face.name, face.session_uid, face.data.shape_keys.session_uid)
            self.assertIn((identities,), clip_inspector._inspected_rig_keys.values())
            self.assertIn((identities,), [row[2] for row in clip_inspector._clip_visibility.values()])
            point.co.y = value
            revision = session_state.cache_revision()
            session_state._slot_counts[action.session_uid] = (99, 99, 99)
            callback, = [fn for fn in handlers if fn.__module__ == dotanim.__name__]
            callback(self.scene)
            self.assertFalse(clip_inspector._clip_visibility)
            self.assertFalse(clip_inspector._inspected_rig_keys)
            self.assertFalse(clip_inspector._cache)
            self.assertNotIn(action.session_uid, session_state._slot_counts)
            self.assertEqual(session_state.cache_revision(), revision + 1)
            self.assertEqual(session_state.action_sync_status(action, slot, cached_only=True), status)

    def test_history_handlers_release_packed_keys(self):
        handlers = (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post)
        for callbacks in handlers:
            import_generic_clip(packed_clip(), self.arm)
            callback, = [fn for fn in callbacks if fn.__module__ == dotanim.__name__]
            self.assertTrue(hasattr(callback, '_bpy_persistent'))
            service.clear_parsed_clip_cache()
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
            clip_inspector.refresh_clip_list_cache(bpy.data.objects[name], scene=bpy.context.scene)
            self.assertTrue(clip_inspector._clip_visibility)
            revision = session_state.cache_revision()
            with patch.object(track_codec, 'clear_rotation_cache', wraps=track_codec.clear_rotation_cache) as clear:
                self.assertEqual(operation(), {'FINISHED'})
                clear.assert_called_once_with()
            self.assertFalse(clip_inspector._clip_visibility)
            self.assertFalse(clip_inspector._inspected_rig_keys)
            self.assertEqual(session_state.cache_revision(), revision + 1)
            self.assertFalse(track_codec._mixed_rotations)
            self.assertEqual(track_codec._mixed_knot_count, 0)


if __name__ == '__main__':
    if not unittest.main(argv=[__file__], verbosity=2, exit=False).result.wasSuccessful():
        sys.exit(1)
