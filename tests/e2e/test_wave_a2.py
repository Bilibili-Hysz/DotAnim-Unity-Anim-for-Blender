# SPDX-License-Identifier: GPL-3.0-or-later
"""Free sync-back and plan parity through Blender Actions."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import blender_dotanim_e2e_test as legacy
from .helpers import context
from dotanim.core.codec import parse_anim_file, write_anim_file
from dotanim.core.codec.yaml_bindings import make_activation_float_track
from dotanim.core.ir import AnimClipIR, AnimEvent, FloatTrack, Keyframe
from dotanim.pipeline import clip_metadata as meta, service
from dotanim.pipeline.activation_tracks import ACTIVATION_DATA_PATH
from dotanim.pipeline.export_planner import inspect_export_plan
from dotanim.pipeline.options import ExportOptions, ImportOptions
from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves
from dotanim.platform.clip_properties import BINDING_METADATA, get_clip_property, set_clip_property
from dotanim.platform.session_state import bump_cache_revision
from dotanim.state.rig_profile import set_stored_bone_map
from dotanim.ui import common, ops_export, panels

setUpModule = legacy.setUpModule


class SyncBack(legacy.ClipFixture):
    def linked(self, clip):
        self.import_clip(clip)
        self.action = self.arm.animation_data.action
        self.slot = active_action_slot(self.arm)
        self.source = self.directory / 'input.anim'

    def check_limited(self, reason, options=ExportOptions()):
        original = self.source.read_bytes()
        binding = get_clip_property(self.action, self.slot, BINDING_METADATA)
        stamp = meta.get_sync_stamp(self.action, self.slot)
        plan = inspect_export_plan(self.action, self.arm, self.source, options=options)
        self.assertFalse(plan.can_overwrite)
        self.assertIn(reason, str(plan.all_blocked_sections))
        with self.assertRaisesRegex(ValueError, reason):
            service.export_anim_file(self.action, self.arm, self.source, options=options)
        copy = self.directory / 'copy.anim'
        result = service.export_anim_file(self.action, self.arm, copy, options=options)
        self.assertIn(reason, str(result.warnings))
        self.assertTrue(copy.exists())
        self.assertEqual(meta.get_source_path(self.action, self.slot), self.source)
        self.assertEqual(meta.get_sync_stamp(self.action, self.slot), stamp)
        self.assertEqual(get_clip_property(self.action, self.slot, BINDING_METADATA), binding)
        self.assertEqual(self.source.read_bytes(), original)

    def test_integer_copy_preserves_quick_reexport(self):
        track = FloatTrack('Item', 'state', 114, [Keyframe(0, 1)], is_int_curve=True)
        self.linked(AnimClipIR('Integer', yaml_version=7, float_tracks=[track], events=[AnimEvent()]))
        self.check_limited('isIntCurve', ExportOptions(yaml_version=6))
        self.assertEqual(meta.read_clip_yaml_version(self.action, self.slot), 7)
        service.quick_reexport_action(self.action, self.arm, options=ExportOptions())
        self.assertTrue(parse_anim_file(self.source).float_tracks[0].is_int_curve)

    def test_orphan_binding(self):
        self.linked(AnimClipIR('Orphan', events=[AnimEvent()]))
        rows = [dict(path=123, attribute=456, class_id=114, metadata=42)]
        set_clip_property(self.action, self.slot, BINDING_METADATA, json.dumps(rows))
        self.check_limited('m_ClipBindingConstant')

    def test_detached_shape(self):
        face, _ = self.make_face()
        track = FloatTrack('Face', 'blendShape.Smile', 137, [Keyframe(0, 10)])
        self.linked(AnimClipIR('Detached', float_tracks=[track], events=[AnimEvent()]))
        face.parent = None
        context.view_layer.update()
        self.check_limited('ShapeKey')

    def test_restore_deleted_through_dialog(self):
        self.linked(AnimClipIR('Restore', events=[AnimEvent(function_name='Ping')]))
        original = self.source.read_bytes()
        self.key_location(self.spine)
        service.quick_reexport_action(self.action, self.arm, options=ExportOptions())
        self.source.unlink()
        operator = ops_export.DOTANIM_OT_restore_previous_export
        instance = SimpleNamespace(report=Mock())
        view = SimpleNamespace(active_object=self.arm, scene=self.scene, window_manager=Mock())
        view.window_manager.invoke_props_dialog.return_value = {'RUNNING_MODAL'}
        self.assertEqual(operator.invoke(instance, view, None), {'RUNNING_MODAL'})
        self.assertIsNone(instance._reviewed_stamp)
        self.assertEqual(operator.execute(instance, view), {'FINISHED'})
        self.assertEqual(self.source.read_bytes(), original)

    def test_activation_extends_playback(self):
        face, _ = self.make_face()
        path = self.directory / 'Active.anim'
        track = make_activation_float_track('Face', [(0, 0), (1, 1)])
        clip = AnimClipIR('Active', sample_rate=24, float_tracks=[track])
        clip.settings.stop_time = 1
        write_anim_file(clip, path)
        result = service.import_anim_file(path, self.arm, scene_fps=24, options=ImportOptions(include_activation_tracks=True))
        curves = iter_slot_fcurves(face.animation_data.action, active_action_slot(face))
        curve = next(c for c in curves if c.data_path == ACTIVATION_DATA_PATH)
        curve.keyframe_points[-1].co.x = 49
        curve.update()
        service.quick_reexport_action(result.action, self.arm, options=ExportOptions(include_activation_tracks=True))
        self.assertAlmostEqual(parse_anim_file(path).settings.stop_time, 2)

    def test_cold_and_warm_filter_avoid_validation(self):
        set_stored_bone_map(self.arm, {'Hips': 'Hips', 'Spine': 'Spine'})
        settings = self.arm.dotanim_settings
        widget = SimpleNamespace(filter_name='', bitflag_filter_item=1 << 30)
        common.clear_mapping_cache()
        with (patch.object(common, '_mapped_bone_parents', side_effect=AssertionError),
              patch.object(common, 'validate_bone_map', side_effect=AssertionError)):
            for _ in range(2):
                for _ in range(2):
                    flags, _ = panels.DOTANIM_UL_humanoid_bones.filter_items(widget, context, settings, 'bone_mappings')
                    self.assertEqual(len(flags), 55)
                bump_cache_revision()
            settings.bone_mappings['Spine'].rig_bone = 'Hips'
            states, _ = common.mapping_status_cached(self.arm, settings.bone_mappings)
            self.assertEqual(states['Spine'], 'INVALID')
