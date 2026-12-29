# SPDX-License-Identifier: GPL-3.0-or-later
"""Connected Hips travel must survive visual evaluation of a serial twist."""

from .helpers import bpy
from . import test_free_precision_wave2 as precision
import blender_dotanim_e2e_test as legacy
from dotanim.core.codec import parse_anim_file
from dotanim.core.ir import AnimClipIR, ClipType, FloatTrack, Keyframe, TransformTrack
from dotanim.pipeline.export_planner import ExportBlockedError, inspect_export_plan
from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip
from dotanim.pipeline.options import ExportOptions
from dotanim.pipeline.service import export_anim_file
from dotanim.pipeline.source_fidelity import clear_source_fidelity
from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves
from dotanim.platform.clip_properties import CLIP_FRAME_START_KEY, set_clip_property
from dotanim.state.rig_profile import set_stored_bone_map


class ConnectedFixture:
    bound_parent = False

    def setUp(self):
        super().setUp()
        precision.Precision.make_rig(self, serial=True)
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            bones = self.arm.data.edit_bones
            parent = bones.new('Carrier')
            parent.head, parent.tail = (0, 0, -1), bones['Hips'].head
            bones['Hips'].parent = parent
            bones['Hips'].use_connect = True
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        set_stored_bone_map(self.arm, self.mapping)
        tracks = [FloatTrack('', 'RootT.' + axis, 95, [Keyframe(0, 0), Keyframe(1, value)])
                  for axis, value in zip('xyz', (.5, 0., 0.), strict=True)]
        clip = AnimClipIR('Travel', ClipType.HUMANOID, 24, float_tracks=tracks)
        if self.bound_parent:
            position = tuple([Keyframe(0, 0), Keyframe(1, end)] for end in (0, 0, .125))
            clip.transform_tracks.append(TransformTrack('Rig/Carrier', position=position))
            tracks.append(FloatTrack('', 'Spine Front-Back', 95, [Keyframe(0, 0), Keyframe(1, 0)]))
        self.import_clip(clip)
        self.action = self.arm.animation_data.action
        self.slot = active_action_slot(self.arm)
        self.source = self.directory / 'input.anim'
        self.original = self.source.read_bytes()
        precision.Precision.animate_helper(self, 60)

    def export_copy(self, mode, **kwargs):
        options = ExportOptions(evaluation_mode=mode, include_ik_goals=False, **kwargs)
        plan = inspect_export_plan(self.action, self.arm, self.source, options=options)
        self.assertEqual(plan.evaluation_mode, 'VISUAL')
        self.assertTrue(plan.can_overwrite, plan.all_blocked_sections)
        output = self.directory / f'{mode}.anim'
        result = export_anim_file(self.action, self.arm, output, options=options, update_source_link=False)
        self.assertNotIn('connected Hips travel', str(result.warnings))
        return parse_anim_file(output)

    def check_travel(self, clip, start, end, duration):
        precision.Precision.check_roll(self, clip, 60)
        roots = [t for t in clip.float_tracks if t.attribute.startswith('RootT.')]
        self.assertCountEqual([t.attribute for t in roots], ['RootT.x', 'RootT.y', 'RootT.z'])
        for track in roots:
            first, last = track.keyframes[0], track.keyframes[-1]
            self.assertAlmostEqual(first.time, 0, places=6)
            self.assertAlmostEqual(last.time, duration, places=6)
            self.assertAlmostEqual(first.value, start if track.attribute == 'RootT.x' else 0, places=6)
            self.assertAlmostEqual(last.value, end if track.attribute == 'RootT.x' else 0, places=6)

    def assert_blocked(self, mode):
        options = ExportOptions(evaluation_mode=mode, include_ik_goals=False)
        plan = inspect_export_plan(self.action, self.arm, self.source, options=options)
        self.assertFalse(plan.can_overwrite)
        self.assertIn('connected Hips travel', str(plan.all_blocked_sections))
        clip = export_humanoid_clip(self.action, self.arm, auto_tpose=None, evaluation_mode=mode)
        self.assertIn('connected Hips travel', str(clip.unsupported_sections))
        with self.assertRaisesRegex(ExportBlockedError, 'connected Hips travel'):
            export_anim_file(self.action, self.arm, self.source, options=options)
        self.assertEqual(self.source.read_bytes(), self.original)

    def edit_hips(self):
        path = self.arm.pose.bones['Hips'].path_from_id('location')
        curve = next(c for c in iter_slot_fcurves(self.action, self.slot) if c.data_path == path)
        curve.keyframe_points[0].co.y += .3
        curve.update()

    def test_edited_location_blocks_overwrite(self):
        self.edit_hips()
        for mode in ('AUTO', 'DEPSGRAPH', 'FCURVE'):
            with self.subTest(mode=mode):
                self.assert_blocked(mode)

    def test_missing_snapshot(self):
        self.assertTrue(clear_source_fidelity(self.action, self.slot))
        for mode in ('AUTO', 'DEPSGRAPH', 'FCURVE'):
            self.assert_blocked(mode)

    def test_changed_source_timing(self):
        set_clip_property(self.action, self.slot, CLIP_FRAME_START_KEY, 12.)
        for mode in ('AUTO', 'DEPSGRAPH'):
            self.assert_blocked(mode)

    def test_changed_calibration(self):
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            self.arm.data.edit_bones['Spine'].roll += .1
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        for mode in ('AUTO', 'DEPSGRAPH'):
            self.assert_blocked(mode)


class ConnectedVisualTravel(ConnectedFixture, legacy.ClipFixture):
    def test_preserve_imported_travel(self):
        for mode in ('AUTO', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                self.check_travel(self.export_copy(mode), 0, .5, 1)

    def test_rate_override_keeps_source_seconds(self):
        for mode in ('AUTO', 'DEPSGRAPH'):
            clip = export_humanoid_clip(self.action, self.arm, auto_tpose=None, evaluation_mode=mode, sample_rate=60)
            self.assertEqual(clip.sample_rate, 60)
            self.assertFalse(clip.unsupported_sections)
            self.check_travel(clip, 0, .5, 1)

    def test_cropped_travel(self):
        # Zero-tangent cubic at t=.25 and .75, rebased to a half-second clip.
        for mode in ('AUTO', 'DEPSGRAPH'):
            self.check_travel(self.export_copy(mode, frame_range=(7, 19)), .078125, .421875, .5)

    def check_carrier(self, owner):
        scale = precision.Precision.calibrate(self).human_scale
        self.key_location(owner, end=-.25 * scale)
        for mode in ('AUTO', 'DEPSGRAPH'):
            clip = self.export_copy(mode)
            precision.Precision.check_roll(self, clip, 60)
            self.assertFalse(any(t.path.split('/')[-1] == 'Carrier' for t in clip.transform_tracks))
            keys, = [t.keyframes for t in clip.float_tracks if t.attribute == 'RootT.x']
            self.assertAlmostEqual(keys[-1].value - keys[0].value, .25, places=5)

    def test_parent_bone_precedence(self):
        self.check_carrier(self.arm.pose.bones['Carrier'])

    def test_armature_precedence(self):
        self.check_carrier(self.arm)

    def test_stationary_parent_keys_do_not_mask_edits(self):
        self.key_location(self.arm.pose.bones['Carrier'], end=0)
        self.check_travel(self.export_copy('AUTO'), 0, .5, 1)
        self.edit_hips()
        self.assert_blocked('AUTO')

    def test_carrier_supersedes_hidden_edits(self):
        self.edit_hips()
        self.check_carrier(self.arm.pose.bones['Carrier'])

    def test_constrained_parent_is_stationary(self):
        parent = self.arm.pose.bones['Carrier']
        self.key_location(parent, end=.25)
        limit = parent.constraints.new('LIMIT_LOCATION')
        limit.owner_space = 'LOCAL'
        limit.use_max_x = True
        limit.max_x = 0
        for mode in ('AUTO', 'DEPSGRAPH'):
            self.check_travel(self.export_copy(mode), 0, .5, 1)
        self.edit_hips()
        self.assert_blocked('AUTO')


class BoundParentTravel(ConnectedFixture, legacy.ClipFixture):
    bound_parent = True

    def check_parent(self, clip):
        parent, = [t for t in clip.transform_tracks if t.path == 'Rig/Carrier']
        for keys, end in zip(parent.position, (0, 0, .125), strict=True):
            self.assertAlmostEqual(keys[0].value, 0, places=6)
            self.assertAlmostEqual(keys[-1].value, end, places=6)

    def check_independent_travel(self, mode):
        options = ExportOptions(evaluation_mode=mode, include_ik_goals=False)
        plan = inspect_export_plan(self.action, self.arm, self.source, options=options)
        self.assertEqual(plan.evaluation_mode, 'VISUAL')
        self.assertTrue(plan.can_overwrite, plan.all_blocked_sections)
        self.assertIn('root_t', {entry.group for entry in plan.reused_groups})
        export_anim_file(self.action, self.arm, self.source, options=options)
        clip = parse_anim_file(self.source)
        self.check_parent(clip)
        self.check_travel(clip, 0, .5, 1)

    def test_auto_keeps_both_tracks(self):
        self.check_independent_travel('AUTO')

    def test_depsgraph_keeps_both_tracks(self):
        self.check_independent_travel('DEPSGRAPH')

    def check_external_carrier(self, owner):
        self.key_location(owner, end=-.25 * precision.Precision.calibrate(self).human_scale)
        for mode in ('AUTO', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                clip = self.export_copy(mode)
                self.check_parent(clip)
                self.assertFalse(any(t.path.split('/')[-1] == 'Mover' for t in clip.transform_tracks))
                precision.Precision.check_roll(self, clip, 60)
                for axis, amount in zip('xyz', (.25, 0, 0), strict=True):
                    keys, = [t.keyframes for t in clip.float_tracks if t.attribute == 'RootT.' + axis]
                    self.assertAlmostEqual(keys[-1].value - keys[0].value, amount, places=5)

    def test_armature_alone_supplies_travel(self):
        self.check_external_carrier(self.arm)

    def test_armature_supersedes_hidden_edits(self):
        self.edit_hips()
        self.check_external_carrier(self.arm)

    def test_unbound_ancestor_supplies_travel(self):
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            bones = self.arm.data.edit_bones
            mover = bones.new('Mover')
            # Identity rest frame keeps the imported Carrier axes and origin.
            mover.head, mover.tail = (0, 0, 0), (0, 1, 0)
            bones['Carrier'].parent = mover
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        self.check_external_carrier(self.arm.pose.bones['Mover'])
