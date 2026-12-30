# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise read-only export planning on both flat and slotted Actions."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_dotanim_e2e_test as e2e
from blender_v18_hierarchy_camera import properties, transform
import dotanim
from dotanim.core.codec import write_anim_file, write_anim_text
from dotanim.core.humanoid import HUMAN_BONE_PARENTS
from dotanim.core.ir import AnimClipIR, AnimEvent, ClipType, FloatTrack, Keyframe
from dotanim.pipeline import clip_metadata
from dotanim.pipeline.export_planner import ExportBlockedError, inspect_export_plan
from dotanim.pipeline.humanoid_import import HumanoidImportRequest, import_humanoid_clip
from dotanim.pipeline.options import ExportOptions, ImportOptions
from dotanim.pipeline.service import export_anim_file, import_anim_file
from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves
from dotanim.platform.clip_properties import CLIP_FRAME_START_KEY, set_clip_property
from dotanim.state.rig_profile import set_stored_bone_map
from dotanim.state.session_notice import clear_notice, get_notice
from dotanim.ui import ops_export, panels


def setUpModule():
    e2e.setUpModule()
    dotanim.register()
    unittest.addModuleCleanup(dotanim.unregister)


class Planner(unittest.TestCase):
    object = e2e.ClipOperators.object
    import_clip = e2e.ClipOperators.import_clip

    def setUp(self):
        e2e.ClipOperators.setUp(self)
        self.source = self.directory / 'input.anim'
        self.addCleanup(clear_notice)

    def humanoid(self, extra_attributes=()):
        bpy.ops.object.mode_set(mode='EDIT')
        bones = self.arm.data.edit_bones
        for name, parent in HUMAN_BONE_PARENTS.items():
            if name in bones:
                continue
            bone = bones.new(name)
            bone.parent = bones[parent]
            x, y, z = bone.head = bone.parent.tail
            side = int(name.startswith('Left')) - int(name.startswith('Right'))
            if name.endswith(('Leg', 'Foot', 'Toes')):
                bone.tail = (x + .05 * side, y - .02, z - .3)
            else:
                bone.tail = (x + .15 * side, y - .01, z + (.01 if side else .2))
        bpy.ops.object.mode_set(mode='OBJECT')
        set_stored_bone_map(self.arm, {name: name for name in HUMAN_BONE_PARENTS})
        self.arm.dotanim_settings.auto_tpose = False
        self.arm.pose.bones['LeftUpperArm'].rotation_mode = 'ZXY'
        attributes = ('Left Arm Twist In-Out', 'Left Forearm Stretch', 'LeftHand.Index.1 Stretched',
                      'Spine Front-Back', 'Left Upper Leg Front-Back', 'MotionT.z', 'MotionQ.w', 'RootT.y')
        tracks = [FloatTrack('', name, 95, [Keyframe(0, .2), Keyframe(1, .35)])
                  for name in attributes + extra_attributes]
        self.import_clip(AnimClipIR('Source', ClipType.HUMANOID, 24, float_tracks=tracks))
        return self.arm.animation_data.action

    def test_group_decisions(self):
        action = self.humanoid()
        slot = active_action_slot(self.arm)
        def state():
            obj = {key: value.to_list() if hasattr(value, 'to_list') else value
                   for key, value in properties(self.arm).items()}
            return properties(action), obj, self.source.read_bytes(), self.scene.frame_current

        before = state()
        plan = inspect_export_plan(action, self.arm, self.source)
        self.assertEqual(before, state())
        self.assertTrue(plan.can_overwrite and plan.overwriting_source)
        self.assertTrue(plan.groups)
        self.assertEqual(plan.groups, plan.reused_groups)
        self.assertIn('motion_q', {entry.group for entry in plan.reused_groups})
        bone = self.arm.pose.bones['LeftUpperArm']
        curve = next(c for c in iter_slot_fcurves(action, slot)
                     if c.data_path == bone.path_from_id('rotation_euler') and c.array_index == 1)
        curve.keyframe_points[0].co.y += .42
        curve.update()
        plan = inspect_export_plan(action, self.arm, self.source)
        self.assertLessEqual({'bone:LeftUpperArm', 'bone:LeftLowerArm', 'root_t'},
                             {entry.group for entry in plan.resolved_groups})
        self.assertLessEqual({'bone:LeftUpperLeg', 'bone:Spine', 'bone:LeftIndexProximal', 'motion_q'},
                             {entry.group for entry in plan.reused_groups})
        motion = next(c for c in iter_slot_fcurves(action, slot) if c.data_path == '["unity_anim_MotionQ"]')
        motion.keyframe_points[0].co.y += .05
        motion.update()
        plan = inspect_export_plan(action, self.arm)
        self.assertIn('motion_q', {entry.group for entry in plan.resolved_groups})
        preview = SimpleNamespace(layout=e2e.RecordingLayout(), _plan=plan)
        ops_export.DOTANIM_OT_inspect_export_plan.draw(preview, bpy.context)
        self.assertIn('Re-solved (Curves)', preview.layout.labels)
        self.assertIn('bone:LeftUpperArm', ' '.join(preview.layout.labels))
        constraint = bone.constraints.new('LIMIT_ROTATION')
        plan = inspect_export_plan(action, self.arm)
        self.assertEqual(plan.evaluation_mode, 'VISUAL')
        self.assertEqual(plan.visual_bypass_groups, plan.groups)
        bone.constraints.remove(constraint)
        set_clip_property(action, slot, CLIP_FRAME_START_KEY, 12.)
        plan = inspect_export_plan(action, self.arm)
        self.assertEqual(plan.resolved_groups, plan.groups)
        self.assertIn('start frame', ' '.join(plan.warnings))

    def test_removed_mapping_and_recovery(self):
        action = self.humanoid()
        set_stored_bone_map(self.arm, {name: name for name in HUMAN_BONE_PARENTS if name != 'LeftIndexProximal'})
        plan = inspect_export_plan(action, self.arm, self.source)
        self.assertEqual(plan.blockers[0].code, 'REMOVED_HUMANOID_MAPPINGS')
        self.assertEqual(plan.suggested_actions, ('CLEAR_SNAPSHOT', 'SAVE_AS_COPY'))
        original = self.source.read_bytes()
        with self.assertRaisesRegex(ExportBlockedError, 'removed Humanoid bone mappings') as caught:
            export_anim_file(action, self.arm, self.source, options=ExportOptions())
        self.assertEqual(caught.exception.blockers, plan.blockers)
        op = SimpleNamespace(report=Mock())
        self.assertEqual(ops_export.DOTANIM_OT_quick_reexport.invoke(op, bpy.context, None), {'CANCELLED'})
        self.assertEqual(get_notice().actions, plan.suggested_actions)
        self.assertEqual(self.source.read_bytes(), original)
        self.check_panels()
        self.assertEqual(bpy.ops.dotanim.clear_source_snapshot(), {'FINISHED'})
        self.assertIsNone(get_notice())
        self.assertTrue(inspect_export_plan(action, self.arm, self.source).can_overwrite)

    def check_panels(self):
        layout = e2e.RecordingLayout()
        with (patch('dotanim.pipeline.source_fidelity._load_snapshot', side_effect=AssertionError),
              patch('dotanim.platform.action_io.iter_slot_channelbags', side_effect=AssertionError),
              patch.object(Path, 'stat', side_effect=AssertionError)):
            for panel in (panels.DOTANIM_PT_main, panels.DOTANIM_PT_clip_inspector):
                panel.draw(SimpleNamespace(layout=layout), bpy.context)
        self.assertIn('dotanim.inspect_export_plan', layout.operators)
        self.assertIn('Save as Copy…', [options.get('text') for _, options in layout.operator_options])

    def test_dense_export_size_warning(self):
        e2e.ClipOperators.key_location(self, self.spine)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        for mode, end, expected in (('DEPSGRAPH', 1_000_000, True), ('DEPSGRAPH', 100, False),
                                    ('FCURVE', 1_000_000, False)):
            with self.subTest(mode=mode, end=end):
                options = ExportOptions(evaluation_mode=mode, frame_range=(1, end))
                plan = inspect_export_plan(action, self.arm, options=options)
                self.assertEqual(any('256 MiB' in text for text in plan.warnings), expected)
                self.assertTrue(plan.can_overwrite)

    def test_skipped_and_preview(self):
        yaml = write_anim_text(AnimClipIR('Skipped', events=[AnimEvent()]))
        self.source.write_text(yaml.replace('m_PPtrCurves: []', 'm_PPtrCurves: [unsupported]'), encoding='utf-8')
        self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(self.source)), {'FINISHED'})
        action = self.arm.animation_data.action
        plan = inspect_export_plan(action, self.arm, self.source)
        self.assertEqual(plan.blockers[0].code, 'SKIPPED_SECTIONS')
        self.assertEqual(plan.suggested_actions, ('SAVE_AS_COPY',))
        self.assertEqual(bpy.ops.dotanim.inspect_export_plan(), {'FINISHED'})
        preview = SimpleNamespace(layout=e2e.RecordingLayout(), _plan=plan)
        ops_export.DOTANIM_OT_inspect_export_plan.draw(preview, bpy.context)
        self.assertIn('m_PPtrCurves', preview.layout.labels)
        quick = SimpleNamespace(report=Mock())
        self.assertEqual(ops_export.DOTANIM_OT_quick_reexport.invoke(quick, bpy.context, None), {'CANCELLED'})
        self.assertEqual(get_notice().actions, plan.suggested_actions)
        self.check_panels()
        wm = Mock()
        ctx = SimpleNamespace(active_object=self.arm, scene=self.scene, window_manager=wm)
        picker = SimpleNamespace(properties=Mock(), suggest_copy=True)
        picker.properties.is_property_set.return_value = False
        self.assertEqual(ops_export.DOTANIM_OT_export_anim.invoke(picker, ctx, None), {'RUNNING_MODAL'})
        wm.fileselect_add.assert_called_once_with(picker)
        self.assertEqual(Path(picker.filepath), self.directory / 'input_copy.anim')
        self.assertFalse(Path(picker.filepath).exists())
        other = self.object('Other')
        with bpy.context.temp_override(active_object=other):
            layout = e2e.RecordingLayout()
            panels._draw_notice(layout, bpy.context)
            self.assertFalse(layout.operators)
        slot = active_action_slot(self.arm)
        stamp = clip_metadata.get_sync_stamp(action, slot)
        self.assertIsNotNone(stamp)
        original = self.source.read_bytes()
        self.assertEqual(bpy.ops.dotanim.export_clip(
            filepath=picker.filepath, suggest_copy=True, allow_partial_copy=True,
        ), {'FINISHED'})
        self.assertTrue(Path(picker.filepath).is_file())
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(clip_metadata.get_source_path(action, slot), self.source)
        self.assertEqual(clip_metadata.get_sync_stamp(action, slot), stamp)
        self.assertEqual(clip_metadata.get_skipped_sections(action, slot), ('m_PPtrCurves',))

    def test_hierarchy_and_protected_target(self):
        root = self.object('Root')
        child = self.object('Child')
        child.parent = root
        write_anim_file(AnimClipIR('Tree', transform_tracks=[transform(''), transform(child.name)]), self.source)
        action = import_anim_file(self.source, root, scene_fps=24, options=ImportOptions()).action
        self.assertTrue(inspect_export_plan(action, root, self.source).can_overwrite)
        child.parent = None
        plan = inspect_export_plan(action, root, self.source)
        self.assertEqual(plan.blockers[0].code, 'MISSING_HIERARCHY_OBJECTS')
        child.parent = root
        target = self.directory / 'Camera.anim'
        track = FloatTrack('', 'field of view', 20, [Keyframe(0, 55)])
        write_anim_file(AnimClipIR('Camera', float_tracks=[track]), target)
        plan = inspect_export_plan(action, root, target)
        self.assertEqual(plan.blockers[0].code, 'PROTECTED_COMPONENTS')
        with self.assertRaises(ExportBlockedError) as caught:
            export_anim_file(action, root, target, options=ExportOptions())
        self.assertEqual(caught.exception.blockers, plan.blockers)

    def test_preserved_component_and_crop(self):
        track = FloatTrack('Hat', 'm_IsActive', 1, [Keyframe(0, 1), Keyframe(1, 0)])
        self.import_clip(AnimClipIR('Opaque', sample_rate=24, float_tracks=[track]))
        action = self.arm.animation_data.action
        self.assertTrue(inspect_export_plan(action, self.arm, self.source).can_overwrite)
        options = ExportOptions(frame_range=(2, 10))
        plan = inspect_export_plan(action, self.arm, self.source, options=options)
        self.assertFalse(plan.can_overwrite)
        with self.assertRaisesRegex(ExportBlockedError, 'Cannot losslessly crop') as caught:
            export_anim_file(action, self.arm, self.source, options=options)
        self.assertEqual(caught.exception.blockers, plan.blockers)

    def test_request(self):
        request = HumanoidImportRequest(action_name='Requested', auto_tpose=False, exact_source=False)
        track = FloatTrack('', 'RootT.x', 95, [Keyframe(0, .1)])
        clip = AnimClipIR('Input', ClipType.HUMANOID, float_tracks=[track])
        action = import_humanoid_clip(clip, self.arm, request=request)
        self.assertEqual(action.name, request.action_name)
        self.assertFalse(inspect_export_plan(action, self.arm).groups)


if __name__ == '__main__':
    if not unittest.main(argv=[__file__], verbosity=2, exit=False).result.wasSuccessful():
        sys.exit(1)
