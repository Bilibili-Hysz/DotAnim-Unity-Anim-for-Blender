# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise Exact Source decisions on flat and slotted Blender Actions."""

import base64
import json
from pathlib import Path
import sys
import unittest
import zlib

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_v19_m2_planner as planner
from dotanim.core.codec import parse_anim_file
from dotanim.core.humanoid import HUMAN_BONE_PARENTS
from dotanim.pipeline.export_planner import ExportBlockedError, inspect_export_plan
from dotanim.pipeline.humanoid_calibration import calibrate_rig
from dotanim.pipeline.options import ExportOptions
from dotanim.pipeline.service import export_anim_file
from dotanim.pipeline.source_fidelity import (
    SOURCE_FIDELITY_KEY, calibration_group_digest, encode_source_snapshot, inspect_source_fidelity,
    load_humanoid_source_fidelity,
)
from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves, slot_binding_key
from dotanim.platform.clip_properties import CLIP_FRAME_START_KEY, CLIP_SAMPLE_RATE_KEY, set_clip_property
from dotanim.platform.rig_inspector import inspect_anim_target
from dotanim.state.rig_profile import set_stored_bone_map

setUpModule = planner.setUpModule


class InvalidationMatrix(unittest.TestCase):
    object = planner.Planner.object
    import_clip = planner.Planner.import_clip

    def setUp(self):
        planner.Planner.setUp(self)
        self.action = planner.Planner.humanoid(self, ('Head Nod Down-Up', 'Right Lower Leg Stretch'))
        self.slot = active_action_slot(self.arm)
        self.snapshot = load_humanoid_source_fidelity(self.action, self.slot)
        self.assertTrue(self.snapshot['groups'])
        plan = self.plan()
        self.assertEqual(plan.groups, plan.reused_groups)

    def plan(self):
        return inspect_export_plan(self.action, self.arm, self.source)

    def curve(self, name):
        bone = self.arm.pose.bones[name]
        path = bone.path_from_id('rotation_euler' if bone.rotation_mode == 'ZXY' else 'rotation_quaternion')
        return next(c for c in iter_slot_fcurves(self.action, self.slot) if c.data_path == path and c.array_index == 1)

    def export(self):
        path = self.directory / 'output.anim'
        export_anim_file(self.action, self.arm, path, options=ExportOptions(include_ik_goals=False))
        tracks = parse_anim_file(path).float_tracks
        self.assertTrue(tracks)
        return tracks

    def assert_visual(self):
        plan = self.plan()
        self.assertEqual(plan.evaluation_mode, 'VISUAL')
        self.assertEqual({entry.group for entry in plan.visual_bypass_groups}, self.snapshot['groups'].keys())

    def assert_head_resolved(self):
        self.assertIn('bone:Head', {entry.group for entry in self.plan().resolved_groups})

    def assert_resolved_export(self):
        head = next(t for t in self.export() if t.attribute == 'Head Nod Down-Up')
        original = next(t for t in parse_anim_file(self.source).float_tracks if t.attribute == head.attribute)
        self.assertNotEqual(head.keyframes, original.keyframes)

    def test_01_unmodified_exact_source_reuses_all_groups(self):
        self.assertEqual({entry.group for entry in self.plan().reused_groups}, self.snapshot['groups'].keys())
        self.assertCountEqual(self.export(), parse_anim_file(self.source).float_tracks)

    def test_02_direct_fcurve_keyframe_edit_invalidates_only_dependent_closure(self):
        curve = self.curve('LeftUpperArm')
        curve.keyframe_points[0].co.y += 0.42
        curve.update()
        plan = self.plan()
        self.assertLessEqual({'bone:LeftUpperArm', 'bone:LeftLowerArm', 'root_q', 'root_t'},
                             {entry.group for entry in plan.resolved_groups})
        self.assertLessEqual({'bone:RightLowerLeg', 'bone:Head'}, {entry.group for entry in plan.reused_groups})

    def test_03_fcurve_handle_or_interpolation_edit_invalidates_group(self):
        curve = self.curve('Head')
        key = curve.keyframe_points[0]
        before = tuple(key.co)
        key.interpolation = 'CONSTANT' if key.interpolation != 'CONSTANT' else 'LINEAR'
        curve.update()
        self.assertEqual(tuple(curve.keyframe_points[0].co), before)
        self.assert_head_resolved()

    def test_04_fcurve_mute_and_modifier_invalidate_group(self):
        curve = self.curve('Head')
        curve.mute = True
        self.assert_head_resolved()
        curve.mute = False
        self.assertIn('bone:Head', {entry.group for entry in self.plan().reused_groups})
        curve.modifiers.new('NOISE')
        self.assert_head_resolved()

    def test_05_active_bone_constraint_triggers_visual_bypass(self):
        constraint = self.arm.pose.bones['LeftUpperArm'].constraints.new('COPY_ROTATION')
        constraint.target = self.object('Target')
        self.assert_visual()

    def test_06_active_driver_triggers_visual_bypass(self):
        self.arm.pose.bones['Head'].driver_add('rotation_quaternion', 1).driver.expression = '0.2'
        self.assert_visual()

    def test_07_nla_strips_isolated_and_explicit_depsgraph_forces_visual_bypass(self):
        track = self.arm.animation_data.nla_tracks.new()
        strip = track.strips.new('Combined', 1, self.action)
        strip.blend_type = 'COMBINE'
        if hasattr(strip, 'action_slot'):
            strip.action_slot = self.slot
        self.arm.animation_data.action_blend_type = 'COMBINE'
        plan = self.plan()
        self.assertEqual(plan.evaluation_mode, 'FCURVE')
        self.assertEqual({entry.group for entry in plan.reused_groups}, self.snapshot['groups'].keys())

        options = ExportOptions(evaluation_mode='DEPSGRAPH', include_ik_goals=False)
        plan = inspect_export_plan(self.action, self.arm, self.source, options=options)
        self.assertEqual(plan.evaluation_mode, 'VISUAL')
        self.assertEqual({entry.group for entry in plan.visual_bypass_groups}, self.snapshot['groups'].keys())
        path = self.directory / 'nla_depsgraph_output.anim'
        export_anim_file(self.action, self.arm, path, options=options)
        self.assertTrue(parse_anim_file(path).float_tracks)

        strip.mute = True
        self.assertEqual(self.plan().evaluation_mode, 'FCURVE')

    def test_08_armature_object_transform_motion_triggers_visual_bypass(self):
        for frame, value in ((1, 0.0), (10, 0.5)):
            self.arm.location.x = value
            self.arm.keyframe_insert(data_path='location', index=0, frame=frame)
        self.assert_visual()

    def test_09_rest_pose_edit_invalidates_calibration_digest(self):
        before = self.snapshot['groups']['bone:Head']['cal_digest']
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            self.arm.data.edit_bones['Head'].roll += 0.3
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        rig = inspect_anim_target(self.arm, scene=self.scene)
        cal, _ = calibrate_rig(rig, self.arm, None, None, None, hydrate_profile=False)
        self.assertNotEqual(before, calibration_group_digest(frozenset({'Head'}), cal))
        self.assert_head_resolved()

    def test_10_removed_bone_mapping_blocks_overwrite_with_clear_snapshot_fix(self):
        set_stored_bone_map(self.arm, {name: name for name in HUMAN_BONE_PARENTS if name != 'LeftIndexProximal'})
        plan = self.plan()
        self.assertFalse(plan.can_overwrite)
        self.assertEqual(plan.blockers[0].code, 'REMOVED_HUMANOID_MAPPINGS')
        self.assertEqual(plan.suggested_actions, ('CLEAR_SNAPSHOT', 'SAVE_AS_COPY'))

    def test_11_non_unit_pose_bone_scale_triggers_visual_bypass(self):
        self.arm.pose.bones['Head'].scale = (1.2, 1.2, 1.2)
        self.assert_visual()

    def test_12_sample_rate_or_frame_start_mismatch_resolves_curves(self):
        set_clip_property(self.action, self.slot, CLIP_FRAME_START_KEY, 12.0)
        plan = self.plan()
        self.assertEqual(plan.evaluation_mode, 'FCURVE')
        self.assertEqual({entry.group for entry in plan.resolved_groups}, self.snapshot['groups'].keys())
        self.assertIn('start frame', ' '.join(plan.warnings))
        self.assert_resolved_export()

    def test_13_digest_version_backward_compat_and_fail_closed_rejection(self):
        handle = slot_binding_key(self.action, self.slot)
        owner = self.action[SOURCE_FIDELITY_KEY] if handle else self.action
        key = handle or SOURCE_FIDELITY_KEY
        data = json.loads(zlib.decompress(base64.b85decode(owner[key])))
        del data['sha256']
        self.assertEqual(data['version'], 1)
        self.assertEqual(data.pop('digest_version'), 1)

        def store():
            raw = json.dumps(data, separators=(',', ':')).encode('ascii')
            owner[key] = encode_source_snapshot(raw).decode('ascii')

        store()
        legacy = load_humanoid_source_fidelity(self.action, self.slot)
        self.assertEqual(legacy['groups'], self.snapshot['groups'])
        self.assertEqual({entry.group for entry in self.plan().reused_groups}, legacy['groups'].keys())
        for version in (True, 1.0, '1', None, 99):
            with self.subTest(version=version):
                data['digest_version'] = version
                store()
                self.assertIsNone(load_humanoid_source_fidelity(self.action, self.slot))
                self.assertEqual(inspect_source_fidelity(self.action, self.slot).state, 'INVALID')
                self.assertFalse(self.plan().reused_groups)
        self.assert_resolved_export()

    def test_14_connected_travel_after_recalibration(self):
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            bones = self.arm.data.edit_bones
            parent = bones.new('Carrier')
            parent.head, parent.tail = (0, 0, -1), bones['Hips'].head
            bones['Hips'].parent = parent
            bones['Hips'].use_connect = True
            bones['Spine'].roll += .1
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        original = self.source.read_bytes()
        options = ExportOptions(include_ik_goals=False)
        timings = ((1, 24), (12, 24), (1, 60), (12, 60))
        reference = None
        for start, rate in timings:
            with self.subTest(start=start, rate=rate, edited=False):
                set_clip_property(self.action, self.slot, CLIP_FRAME_START_KEY, float(start))
                set_clip_property(self.action, self.slot, CLIP_SAMPLE_RATE_KEY, float(rate))
                plan = self.plan()
                self.assertIn('root_t', {entry.group for entry in plan.resolved_groups})
                self.assertTrue(plan.can_overwrite)
                output = self.directory / f'travel-{start}-{rate}.anim'
                export_anim_file(self.action, self.arm, output, options=options, update_source_link=False)
                clip = parse_anim_file(output)
                self.assertEqual(clip.sample_rate, rate)
                keys = next(t.keyframes for t in clip.float_tracks if t.attribute == 'RootT.y')
                self.assertAlmostEqual(keys[0].time, (1 - start) / rate, places=6)
                self.assertAlmostEqual(keys[-1].time, (25 - start) / rate, places=6)
                if reference is None:
                    # Recalibration slightly shifts the imported displacement.
                    reference = keys[0].value, keys[-1].value
                    self.assertAlmostEqual(reference[1] - reference[0], .15, delta=.001)
                self.assertAlmostEqual(keys[0].value, reference[0], places=6)
                self.assertAlmostEqual(keys[-1].value, reference[1], places=6)

        path = self.arm.pose.bones['Hips'].path_from_id('location')
        curve = next(c for c in iter_slot_fcurves(self.action, self.slot) if c.data_path == path)
        curve.keyframe_points[0].co.y += .3
        curve.update()
        for start, rate in timings:
            with self.subTest(start=start, rate=rate, edited=True):
                set_clip_property(self.action, self.slot, CLIP_FRAME_START_KEY, float(start))
                set_clip_property(self.action, self.slot, CLIP_SAMPLE_RATE_KEY, float(rate))
                plan = self.plan()
                self.assertFalse(plan.can_overwrite)
                self.assertIn('connected Hips travel', ' '.join(plan.all_blocked_sections))
                with self.assertRaisesRegex(ExportBlockedError, 'connected Hips travel'):
                    export_anim_file(self.action, self.arm, self.source, options=options)
                self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(load_humanoid_source_fidelity(self.action, self.slot), self.snapshot)


if __name__ == '__main__':
    if not unittest.main(argv=[__file__], verbosity=2, exit=False).result.wasSuccessful():
        sys.exit(1)
