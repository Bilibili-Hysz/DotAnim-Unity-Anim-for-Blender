# SPDX-License-Identifier: GPL-3.0-or-later
"""Real Action, browser and Quick Sync coverage for Unity-owned blocks."""

import bpy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import blender_dotanim_e2e_test as legacy
from dotanim.core.codec import parse_anim_file, parse_anim_text
from dotanim.pipeline import clip_metadata as meta, service
from dotanim.pipeline.export_planner import inspect_export_plan
from dotanim.pipeline.options import ExportOptions
from dotanim.platform.action_io import active_action_slot
from dotanim.platform.clip_properties import get_clip_property, set_clip_property
from dotanim.ui.ops_export import DOTANIM_OT_export_anim
from opaque_fixture import mixed

setUpModule = legacy.setUpModule


class OpaqueSync(legacy.ClipFixture):
    def setUp(self):
        super().setUp()
        self.make_face()
        self.source = self.directory / 'input.anim'
        self.source.write_bytes(mixed().encode())
        self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(self.source), use_clip_fps=True), {'FINISHED'})
        self.action = self.arm.animation_data.action
        self.slot = active_action_slot(self.arm)
        self.original = parse_anim_file(self.source)

    def test_quick_and_partial(self):
        self.key_location(self.arm.pose.bones['Hips'], 1, 2)
        plan = inspect_export_plan(self.action, self.arm, self.source)
        self.assertTrue(plan.can_overwrite, plan.blockers)
        self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
        saved = parse_anim_file(self.source)
        self.assertFalse(saved.overwrite_blockers)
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
