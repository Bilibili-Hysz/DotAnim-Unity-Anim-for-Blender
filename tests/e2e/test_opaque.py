# SPDX-License-Identifier: GPL-3.0-or-later
"""Real Action, browser and Quick Sync coverage for Unity-owned blocks."""

import bpy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import blender_dotanim_e2e_test as legacy
from dotanim.core.codec import parse_anim_file, parse_anim_text, write_anim_file
from dotanim.core.ir import AnimClipIR
from dotanim.pipeline import clip_metadata as meta, service
from dotanim.pipeline.clip_inspector import cached_rig_action_mask
from dotanim.pipeline.export_planner import inspect_export_plan
from dotanim.pipeline.options import ExportOptions, ImportOptions
from dotanim.platform.action_io import active_action_slot
from dotanim.platform.clip_properties import get_clip_property, set_clip_property
from dotanim.ui.ops_batch_io import DOTANIM_OT_batch_export_clips
from dotanim.ui.ops_export import DOTANIM_OT_export_anim
from opaque_fixture import mixed, reference_pptr

setUpModule = legacy.setUpModule


class OpaqueFixture(legacy.ClipFixture):
    def source_text(self):
        return mixed()

    def setUp(self):
        super().setUp()
        self.face, _ = self.make_face()
        self.source = self.directory / 'input.anim'
        self.source.write_bytes(self.source_text().encode())
        self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(self.source), use_clip_fps=True), {'FINISHED'})
        self.action = self.arm.animation_data.action
        self.slot = active_action_slot(self.arm)
        self.original = parse_anim_file(self.source)

    def confirmed_copy(self, options, sections):
        before = self.source.read_bytes()
        stamp = meta.get_sync_stamp(self.action, self.slot)
        plan = inspect_export_plan(self.action, self.arm, self.source, options=options)
        self.assertFalse(plan.can_overwrite)
        self.assertIn('OPAQUE_OMISSIONS', [b.code for b in plan.blockers])
        for section in sections:
            self.assertIn(section, plan.all_blocked_sections)
            self.assertIn(section, str(plan.warnings))
        with self.assertRaisesRegex(service.ExportBlockedError, sections[0]):
            service.export_anim_file(self.action, self.arm, self.source, options=options, allow_partial_copy=True)
        target = self.directory / 'Confirmed.anim'
        with self.assertRaises(service.PartialCopyConfirmationRequired):
            service.export_anim_file(self.action, self.arm, target, options=options)
        self.assertFalse(target.exists())
        result = service.export_anim_file(self.action, self.arm, target, options=options, allow_partial_copy=True)
        for section in sections:
            self.assertIn(section, str(result.warnings))
        copy = parse_anim_file(target)
        self.assertFalse(copy.overwrite_blockers)
        self.assertIsNone(copy.opaque_sections)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(meta.get_sync_stamp(self.action, self.slot), stamp)
        self.assertEqual(meta.get_source_path(self.action, self.slot), self.source.resolve())
        return copy


class ZeroStopSync(OpaqueFixture):
    def source_text(self):
        return mixed().replace('m_StopTime: 1', 'm_StopTime: 0')

    def test_explicit_zero(self):
        self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
        saved = parse_anim_file(self.source)
        self.assertFalse(saved.overwrite_blockers)
        self.assertTrue(saved.settings.explicit_zero_stop)
        self.assertEqual(saved.settings.stop_time, 0.0)
        self.assertEqual(saved.opaque_sections, self.original.opaque_sections)


class ReferenceSync(OpaqueFixture):
    def source_text(self):
        return reference_pptr()

    def test_pptr_reference_downgrade(self):
        self.assertTrue(self.original.opaque_sections.has_serialize_reference_curve)
        self.assertFalse(self.original.opaque_sections.has_int_curves)
        self.assertTrue(inspect_export_plan(self.action, self.arm, self.source).can_overwrite)
        copy = self.confirmed_copy(ExportOptions(yaml_version=6), ('m_PPtrCurves',))
        self.assertEqual(copy.yaml_version, 6)


class OpaqueSync(OpaqueFixture):
    def import_clean_sibling(self):
        source = self.directory / 'Clean.anim'
        write_anim_file(AnimClipIR('Clean', transform_tracks=self.original.transform_tracks), source)
        clean = service.import_anim_file(source, self.arm, scene_fps=24, options=ImportOptions()).action
        self.addCleanup(bpy.data.actions.remove, clean)
        return clean

    def test_batch_consent_is_per_clip(self):
        clean = self.import_clean_sibling()
        actions = [self.action, clean]
        before = self.source.read_bytes()
        stamp = meta.get_sync_stamp(self.action, self.slot)
        for name, options in (('scene', ExportOptions(frame_range_mode='SCENE')), ('v6', ExportOptions(yaml_version=6))):
            with self.subTest(mode=name):
                folder = self.directory / name
                folder.mkdir()
                count, sections = service.batch_export_limitations(actions, self.arm, options, scene=self.scene)
                self.assertEqual(count, 1)
                self.assertIn('m_IntCurves', sections)
                self.assertIn('m_PPtrCurves', sections)
                self.assertEqual(list(folder.iterdir()), [])
                result = service.batch_export_actions(actions, self.arm, folder, options=options, allow_partial_copy=False)
                self.assertEqual(result.failed, ((self.action.name, 'Confirm the partial copy before saving'),))
                self.assertEqual(list(folder.iterdir()), [folder / f'{clean.name}.anim'])
                self.assertTrue(parse_anim_file(result.exported[0]).transform_tracks)
                result = service.batch_export_actions([self.action], self.arm, folder, options=options,
                                                      allow_partial_copy=True)
                self.assertFalse(result.failed)
                self.assertIsNone(parse_anim_file(result.exported[0]).opaque_sections)
                self.assertEqual(self.source.read_bytes(), before)
                self.assertEqual(meta.get_source_path(self.action, self.slot), self.source.resolve())
                self.assertEqual(meta.get_sync_stamp(self.action, self.slot), stamp)

    def test_batch_picker_approval_covers_only_disclosed_omissions(self):
        clean = self.import_clean_sibling()
        self.action.name = 'Scoped Mixed'
        clean.name = 'Scoped Sibling'
        cached_rig_action_mask(self.arm, bpy.data.actions[:], query='Scoped ', scene=self.scene, area=bpy.context.area)
        skipped = ('m_CompressedRotationCurves',)
        meta.set_skipped_sections(self.action, skipped, self.slot)
        before = self.source.read_bytes()
        stamp = meta.get_sync_stamp(self.action, self.slot)
        settings = self.arm.dotanim_settings
        operator = DOTANIM_OT_batch_export_clips
        execute = operator.execute
        export_batch = service.batch_export_actions

        def record_failures(*args, **kwargs):
            result = export_batch(*args, **kwargs)
            failures.extend(result.failed)
            return result

        def pick_folder(owner, context):
            picker = SimpleNamespace(active_object=self.arm, scene=self.scene, area=context.area, window_manager=Mock())
            self.assertEqual(owner.invoke(picker, None), {'RUNNING_MODAL'})
            self.assertEqual(owner._limited_count, 1)
            self.assertEqual(owner._limited_sections, skipped)
            owner.directory = str(folder)
            owner.allow_partial_copy = True
            settings.export_yaml_version = version
            return execute(owner, context)

        for version in ('V6', 'AUTO'):
            with self.subTest(version=version):
                settings.export_yaml_version = 'AUTO'
                folder = self.directory / version
                folder.mkdir()
                failures = []
                with (
                    patch.object(operator, 'execute', pick_folder),
                    patch.object(service, 'batch_export_actions', record_failures),
                ):
                    self.assertEqual(bpy.ops.dotanim.batch_export_clips(), {'FINISHED'})
                sibling = folder / f'{clean.name}.anim'
                self.assertTrue(parse_anim_file(sibling).transform_tracks)
                if version == 'V6':
                    self.assertEqual(list(folder.iterdir()), [sibling])
                    self.assertEqual(failures, [(self.action.name, 'Confirm the partial copy before saving')])
                else:
                    self.assertFalse(failures)
                    copy = folder / f'{self.action.name}.anim'
                    self.assertCountEqual(folder.iterdir(), [sibling, copy])
                    self.assertEqual(parse_anim_file(copy).opaque_sections, self.original.opaque_sections)
                self.assertEqual(self.source.read_bytes(), before)
                self.assertEqual(meta.get_source_path(self.action, self.slot), self.source.resolve())
                self.assertEqual(meta.get_sync_stamp(self.action, self.slot), stamp)

    def test_batch_picker_and_skipped_sections(self):
        self.action.name = 'Batch Consent'
        cached_rig_action_mask(self.arm, bpy.data.actions[:], query=self.action.name, scene=self.scene,
                               area=bpy.context.area)
        self.arm.dotanim_settings.export_yaml_version = 'V6'
        before = self.source.read_bytes()

        def inspect(owner, context):
            picker = SimpleNamespace(active_object=self.arm, scene=self.scene, area=context.area,
                                     window_manager=Mock(), region=SimpleNamespace(width=600))
            self.assertEqual(owner.invoke(picker, None), {'RUNNING_MODAL'})
            self.assertFalse(owner.allow_partial_copy)
            self.assertEqual(owner._limited_count, 1)
            layout = legacy.RecordingLayout()
            with legacy.draw_with_layout(DOTANIM_OT_batch_export_clips, layout):
                owner.draw(picker)
            self.assertIn('m_IntCurves', ' '.join(layout.labels))
            self.assertIn('m_PPtrCurves', ' '.join(layout.labels))
            self.assertIn(('allow_partial_copy', {}), layout.properties)
            return {'FINISHED'}

        with patch.object(DOTANIM_OT_batch_export_clips, 'execute', inspect):
            self.assertEqual(bpy.ops.dotanim.batch_export_clips(), {'FINISHED'})
        folder = self.directory / 'batch'
        folder.mkdir()
        export = bpy.ops.dotanim.batch_export_clips
        self.assertEqual(export(directory=str(folder)), {'CANCELLED'})
        self.assertEqual(list(folder.iterdir()), [])
        self.assertEqual(export(directory=str(folder), allow_partial_copy=True), {'FINISHED'})
        self.assertIsNone(parse_anim_file(next(folder.iterdir())).opaque_sections)
        self.arm.dotanim_settings.export_yaml_version = 'AUTO'
        meta.set_skipped_sections(self.action, ('m_CompressedRotationCurves',), self.slot)
        self.assertEqual(service.batch_export_limitations([self.action], self.arm, ExportOptions()),
                         (1, ('m_CompressedRotationCurves',)))
        target = self.directory / 'skipped'
        target.mkdir()
        self.assertEqual(export(directory=str(target)), {'CANCELLED'})
        self.assertEqual(list(target.iterdir()), [])
        self.assertEqual(export(directory=str(target), allow_partial_copy=True), {'FINISHED'})
        self.assertEqual(parse_anim_file(next(target.iterdir())).opaque_sections, self.original.opaque_sections)
        self.assertEqual(self.source.read_bytes(), before)

    def test_quick_sync_other_unity_versions(self):
        for version in (6, 8):
            with self.subTest(version=version):
                path = self.directory / f'Unity{version}.anim'
                path.write_bytes(mixed(version).encode())
                original = parse_anim_file(path)
                self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(path), use_clip_fps=True), {'FINISHED'})
                self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
                saved = parse_anim_file(path)
                self.assertFalse(saved.overwrite_blockers)
                self.assertEqual(saved.yaml_version, version)
                self.assertEqual(saved.settings.stop_time, 1.0)
                self.assertEqual(saved.opaque_sections, original.opaque_sections)

    def test_new_key_extends_playback(self):
        bone = self.arm.pose.bones['Hips']
        bone.location.x = 2
        self.assertTrue(bone.keyframe_insert(data_path='location', index=0, frame=97))
        copy = self.confirmed_copy(ExportOptions(), ('m_PPtrCurves', 'm_IntCurves'))
        self.assertAlmostEqual(copy.settings.stop_time, 4.0)

    def test_conflicting_shape_key(self):
        shape = self.face.shape_key_add(name='m_Materials.Array.data[0]')
        shape.value = .75
        self.assertTrue(shape.keyframe_insert(data_path='value', frame=3))
        self.scene.frame_set(3)
        before = self.source.read_bytes()
        with self.assertRaisesRegex(RuntimeError, 'm_ClipBindingConstant.*m_PPtrCurves'):
            bpy.ops.dotanim.quick_reexport()
        self.assertEqual(self.source.read_bytes(), before)
        copy = self.confirmed_copy(ExportOptions(), ('m_ClipBindingConstant', 'm_PPtrCurves', 'm_IntCurves'))
        self.assertIn('blendShape.' + shape.name, [t.attribute for t in copy.float_tracks])

    def test_quick_and_partial(self):
        self.key_location(self.arm.pose.bones['Hips'], 1, 2)
        plan = inspect_export_plan(self.action, self.arm, self.source)
        self.assertTrue(plan.can_overwrite, plan.blockers)
        self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
        saved = parse_anim_file(self.source)
        self.assertFalse(saved.overwrite_blockers)
        self.assertEqual(saved.settings.stop_time, 1.0)
        self.assertEqual(saved.opaque_sections, self.original.opaque_sections)
        self.assertTrue(any(t.attribute == 'blendShape.Smile' for t in saved.float_tracks))
        self.assertAlmostEqual(abs(saved.transform_tracks[0].position[0][0].value), 1)
        self.assertEqual(meta.get_source_path(self.action, self.slot), self.source.resolve())
        before = self.source.read_bytes()
        stamp = meta.get_sync_stamp(self.action, self.slot)
        for index, options in enumerate((ExportOptions(frame_range_mode='SCENE', zero_origin=False),
                                         ExportOptions(frame_range=(3, 8)), ExportOptions(yaml_version=6))):
            plan = inspect_export_plan(self.action, self.arm, self.source, options=options)
            for section in saved.opaque_sections.section_names:
                self.assertIn(section, plan.all_blocked_sections)
                self.assertIn(section, str(plan.warnings))
            with self.assertRaisesRegex(ValueError, 'm_IntCurves'):
                service.export_anim_file(self.action, self.arm, self.source, options=options, allow_partial_copy=True)
            target = self.directory / f'Partial{index}.anim'
            with self.assertRaises(service.PartialCopyConfirmationRequired):
                service.export_anim_file(self.action, self.arm, target, options=options)
            self.assertFalse(target.exists())
            result = service.export_anim_file(self.action, self.arm, target, options=options, allow_partial_copy=True)
            for section in saved.opaque_sections.section_names:
                self.assertIn(section, str(result.warnings))
            copy = parse_anim_file(target)
            self.assertIsNone(copy.opaque_sections)
            self.assertFalse(copy.overwrite_blockers)
            self.assertEqual(self.source.read_bytes(), before)
            self.assertEqual(meta.get_sync_stamp(self.action, self.slot), stamp)
            self.assertEqual(meta.get_source_path(self.action, self.slot), self.source.resolve())

    def test_browser(self):
        def inspect(owner, context):
            picker = SimpleNamespace(active_object=self.arm, scene=self.scene, window_manager=Mock())
            self.assertEqual(owner.invoke(picker, None), {'RUNNING_MODAL'})
            owner.yaml_version = 'V6'
            self.assertTrue(owner.check(context))
            self.assertIn('m_IntCurves', str(owner._copy_warnings))
            self.assertIn('m_PPtrCurves', str(owner._copy_warnings))
            return {'FINISHED'}

        with patch.object(DOTANIM_OT_export_anim, 'execute', inspect):
            self.assertEqual(bpy.ops.dotanim.export_clip(yaml_version='V7'), {'FINISHED'})

    def test_damage_and_timebase(self):
        for key, invalid in ((meta.CLIP_FRAME_START_KEY, 4.0), (meta.CLIP_SAMPLE_RATE_KEY, 72.0),
                             (meta.PASSTHROUGH_OPAQUE, 'z64:broken')):
            original = get_clip_property(self.action, self.slot, key)
            set_clip_property(self.action, self.slot, key, invalid)
            self.assertFalse(inspect_export_plan(self.action, self.arm, self.source).can_overwrite)
            with self.assertRaisesRegex(ValueError, 'm_PPtrCurves'):
                service.export_anim_file(self.action, self.arm, self.source, options=ExportOptions())
            if key == meta.PASSTHROUGH_OPAQUE:
                self.check_damaged_copy('Corrupt')
            set_clip_property(self.action, self.slot, key, original)
        with patch.object(meta.passthrough_codec, '_MAX_COMPRESSED_BYTES', 1), self.assertWarns(UserWarning):
            meta.store_clip_metadata(self.action, self.original, slot=self.slot)
        with self.assertRaisesRegex(ValueError, 'm_IntCurves'):
            service.export_anim_file(self.action, self.arm, self.source, options=ExportOptions())
        self.check_damaged_copy('Oversize')

    def check_damaged_copy(self, name):
        target = self.directory / f'{name}.anim'
        with self.assertRaises(service.PartialCopyConfirmationRequired):
            service.export_anim_file(self.action, self.arm, target, options=ExportOptions())
        self.assertFalse(target.exists())
        service.export_anim_file(self.action, self.arm, target, options=ExportOptions(), allow_partial_copy=True)
        self.assertIsNone(parse_anim_file(target).opaque_sections)
        self.assertEqual(meta.get_source_path(self.action, self.slot), self.source.resolve())

    def test_slots(self):
        if not hasattr(self.action, 'slots'):
            self.skipTest('Flat Actions')
        second = self.action.slots.new(id_type='OBJECT', name='Second')
        edited = parse_anim_text(mixed().replace('time: 3.25', 'time: 5'))
        meta.store_clip_metadata(self.action, edited, slot=second)
        for slot, expected in ((self.slot, self.original), (second, edited)):
            restored = parse_anim_text('AnimationClip:\n')
            meta.restore_clip_metadata(self.action, restored, slot=slot)
            self.assertEqual(restored.opaque_sections, expected.opaque_sections)
