# SPDX-License-Identifier: GPL-3.0-or-later
"""Connected Hips travel must survive visual evaluation of a serial twist."""

import json
import os
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from .helpers import bpy
from . import test_free_precision_wave2 as precision
import blender_dotanim_e2e_test as legacy
from dotanim.core.codec import parse_anim_file
from dotanim.core.ir import AnimClipIR, ClipType, FloatTrack, Keyframe, TransformTrack
from dotanim.pipeline.clip_metadata import get_source_path, get_sync_stamp
from dotanim.pipeline.export_planner import ExportBlockedError, inspect_export_plan
from dotanim.pipeline.humanoid_pipeline import _is_native_origin, export_humanoid_clip
from dotanim.pipeline.options import ExportOptions
from dotanim.pipeline.service import export_anim_file
from dotanim.pipeline.source_fidelity import clear_source_fidelity, inspect_source_fidelity
from dotanim.platform.action_io import active_action_slot, assign_action_slot, ensure_slot_channelbag, iter_slot_fcurves
from dotanim.platform.blend_schema import SOURCE_PATH_KEY, SYNC_STAMP_KEY, UNBOUND_HIPS_PARENT
from dotanim.platform.clip_properties import (
    BINDING_METADATA, CLIP_FRAME_START_KEY, CLIP_TYPE_KEY, CONFLICTING_BONE_PATHS, IMPORTED_TRANSFORM_BONES,
    NATIVE_ORIGIN, get_clip_property, set_clip_property,
)
from dotanim.state.rig_profile import set_stored_bone_map

setUpModule = legacy.setUpModule


def native_record(target):
    path = os.path.normcase(str(target.resolve())).encode('utf-8', errors='surrogatepass')
    return {'origin': 'native', 'path_sha256': sha256(path).hexdigest()}


class ConnectedRig:
    spacers = ()

    def setUp(self):
        super().setUp()
        precision.Precision.make_rig(self, serial=True)
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            bones = self.arm.data.edit_bones
            parent = bones.new('Carrier')
            parent.head, parent.tail = (0, 0, -1), bones['Hips'].head
            for name in self.spacers:
                spacer = bones.new(name)
                spacer.head, spacer.tail = (0, 0, -.5), bones['Hips'].head
                spacer.parent = parent
                parent = spacer
            bones['Hips'].parent = parent
            bones['Hips'].use_connect = True
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        set_stored_bone_map(self.arm, self.mapping)

    def add_control(self):
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            control = self.arm.data.edit_bones.new('Control')
            control.head, control.tail = (0, 0, 0), (0, 1, 0)
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')

    def reload_rig(self, directory):
        name = self.arm.name
        blend = str(Path(directory) / 'travel.blend')
        self.assertEqual(bpy.ops.wm.save_as_mainfile(filepath=blend, copy=True), {'FINISHED'})
        # Release the fixture's Blender IDs before opening the new file invalidates them.
        self.doCleanups()
        self.assertEqual(bpy.ops.wm.open_mainfile(filepath=blend), {'FINISHED'})
        self.arm = bpy.data.objects[name]
        self.addCleanup(bpy.data.armatures.remove, self.arm.data)
        self.addCleanup(bpy.data.objects.remove, self.arm, do_unlink=True)
        self.action = self.arm.animation_data.action
        self.slot = active_action_slot(self.arm)


class NativeLinkedTravel(ConnectedRig, legacy.ClipFixture):
    spacers = ('Spacer',)

    def setUp(self):
        super().setUp()
        self.add_control()

    def author_action(self, delta, control):
        self.arm.animation_data_clear()
        precision.Precision.animate_helper(self, 60)
        self.action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, self.action)
        self.slot = active_action_slot(self.arm)
        self.assertIsNone(get_source_path(self.action, self.slot))
        self.assertIsNone(get_clip_property(self.action, self.slot, NATIVE_ORIGIN))
        self.key_location(self.arm.pose.bones['Carrier'], end=-delta * precision.Precision.calibrate(self).human_scale)
        if control:
            self.key_location(self.arm.pose.bones['Control'], end=.1)

    def check_linked_export(self, mode, extras, control, delta):
        options = ExportOptions(clip_type='HUMANOID', evaluation_mode=mode, include_ik_goals=False,
                                include_extra_transforms=extras)
        plan = inspect_export_plan(self.action, self.arm, self.source, options=options)
        self.assertEqual(plan.evaluation_mode, 'VISUAL')
        self.assertTrue(plan.can_overwrite, plan.all_blocked_sections)
        result = export_anim_file(self.action, self.arm, self.source, options=options, update_source_link=True)
        self.assertNotIn('connected Hips travel', str(result.warnings))
        self.assertEqual(get_source_path(self.action, self.slot), self.source.resolve())
        self.assertEqual(json.loads(get_clip_property(self.action, self.slot, NATIVE_ORIGIN)), native_record(self.source))
        clip = parse_anim_file(self.source)
        precision.Precision.check_roll(self, clip, 60)
        bones = {track.path.split('/')[-1] for track in clip.transform_tracks}
        self.assertEqual('Control' in bones, control and extras)
        roots = [track.keyframes for track in clip.float_tracks if track.attribute == 'RootT.x']
        if delta or roots:
            keys, = roots
            self.assertAlmostEqual(keys[-1].value - keys[0].value, delta, places=5)
        return [track for track in clip.float_tracks if track.attribute.startswith('RootT.')]

    def check_consecutive_exports(self, delta):
        sequences = ((True, True), (False, False), (True, False, True))
        for mode, control, sequence in product(('AUTO', 'DEPSGRAPH'), (False, True), sequences):
            with self.subTest(mode=mode, control=control, sequence=sequence):
                self.author_action(delta, control)
                self.source = self.directory / f'{self.action.name}.anim'
                for extras in sequence:
                    self.check_linked_export(mode, extras, control, delta)

    def test_moving_carrier(self):
        self.check_consecutive_exports(.25)

    def test_idle(self):
        self.check_consecutive_exports(0.)

    def test_relink_native_action(self):
        for delta in (0., .25):
            with self.subTest(delta=delta):
                self.author_action(delta, True)
                self.source = self.directory / f'path_a_{delta}.anim'
                roots = self.check_linked_export('AUTO', True, True, delta)
                self.source = self.directory / f'path_b_{delta}.anim'
                self.assertEqual(self.check_linked_export('AUTO', True, True, delta), roots)
                self.assertEqual(self.check_linked_export('AUTO', True, True, delta), roots)

    def test_reload_native_link(self):
        with TemporaryDirectory() as directory:
            self.source = Path(directory) / 'linked.anim'
            self.author_action(.25, True)
            self.check_linked_export('AUTO', True, True, .25)
            self.reload_rig(directory)
            self.assertEqual(json.loads(get_clip_property(self.action, self.slot, NATIVE_ORIGIN)),
                             native_record(self.source))
            self.assertEqual(get_source_path(self.action, self.slot), self.source.resolve())
            self.check_linked_export('AUTO', True, True, .25)


class ConnectedFixture(ConnectedRig):
    bound_parent = False
    bound_spacer = False

    def setUp(self):
        super().setUp()
        tracks = [FloatTrack('', 'RootT.' + axis, 95, [Keyframe(0, 0), Keyframe(1, value)])
                  for axis, value in zip('xyz', (.5, 0., 0.), strict=True)]
        clip = AnimClipIR('Travel', ClipType.HUMANOID, 24, float_tracks=tracks)
        if self.bound_parent:
            position = tuple([Keyframe(0, 0), Keyframe(1, end)] for end in (0, 0, .125))
            clip.transform_tracks.append(TransformTrack('Rig/Carrier', position=position))
            if self.bound_spacer:
                position = tuple([Keyframe(0, 0), Keyframe(1, end)] for end in (.0625, 0, 0))
                clip.transform_tracks.append(TransformTrack('Rig/Carrier/SpacerA/Lower', position=position))
            tracks.append(FloatTrack('', 'Spine Front-Back', 95, [Keyframe(0, 0), Keyframe(1, 0)]))
        self.import_clip(clip)
        self.action = self.arm.animation_data.action
        self.slot = active_action_slot(self.arm)
        self.source = self.directory / 'input.anim'
        self.original = self.source.read_bytes()
        precision.Precision.animate_helper(self, 60)

    def export_copy(self, mode, *, external_travel=None, **kwargs):
        options = ExportOptions(evaluation_mode=mode, include_ik_goals=False, **kwargs)
        plan = inspect_export_plan(self.action, self.arm, self.source, options=options)
        self.assertEqual(plan.evaluation_mode, 'VISUAL')
        self.assertTrue(plan.can_overwrite, plan.all_blocked_sections)
        if external_travel is not None:
            self.assertEqual('root_t' in {entry.group for entry in plan.reused_groups}, not external_travel)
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

    def assert_blocked(self, mode, **kwargs):
        options = ExportOptions(evaluation_mode=mode, include_ik_goals=False, **kwargs)
        plan = inspect_export_plan(self.action, self.arm, self.source, options=options)
        self.assertFalse(plan.can_overwrite)
        self.assertNotIn('root_t', {entry.group for entry in plan.reused_groups})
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

    def legacy_binding(self, name, path):
        set_clip_property(self.action, self.slot, IMPORTED_TRANSFORM_BONES, None)
        set_clip_property(self.action, self.slot, CONFLICTING_BONE_PATHS, json.dumps({name: path, path: path}))

    def check_unknown_motion_blocks(self):
        for edited in (False, True):
            if edited:
                self.edit_hips()
            for mode in ('AUTO', 'DEPSGRAPH', 'FCURVE'):
                for extras in (True, False):
                    with self.subTest(edited=edited, mode=mode, extras=extras):
                        self.assert_blocked(mode, include_extra_transforms=extras)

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
    def test_nonzero_decoded_level_blocks_connected_hips(self):
        from dotanim.pipeline.clip_metadata import store_clip_metadata

        store_clip_metadata(self.action, parse_anim_file(self.source), slot=self.slot, decoded_root_level=.25)
        plan = inspect_export_plan(self.action, self.arm, self.source)
        self.assertFalse(plan.can_overwrite)
        self.assertIn('disconnected Hips', str(plan.all_blocked_sections))
        with self.assertRaisesRegex(ValueError, 'disconnected Hips'):
            export_anim_file(self.action, self.arm, self.source, options=ExportOptions())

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
            clip = self.export_copy(mode, external_travel=True)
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


class UnboundSpacerTravel(ConnectedFixture, legacy.ClipFixture):
    spacers = ('Spacer',)

    def test_imports_never_marked_native(self):
        for legacy_import in (False, True):
            with self.subTest(legacy_import=legacy_import):
                if legacy_import:
                    self.use_legacy_control()
                export_anim_file(self.action, self.arm, self.source, options=ExportOptions(include_ik_goals=False))
                self.assertIsNone(get_clip_property(self.action, self.slot, NATIVE_ORIGIN))
                self.check_travel(parse_anim_file(self.source), 0, .5, 1)

    def test_native_slot_isolated_from_import(self):
        if not hasattr(self.action, 'slots'):
            self.skipTest('Requires Action slots')
        native, _ = ensure_slot_channelbag(self.action, 'OBJECT', 'Native')
        assign_action_slot(self.arm, self.action, native)
        precision.Precision.animate_helper(self, 60)
        target = self.directory / 'native.anim'
        options = ExportOptions(clip_type='HUMANOID', include_ik_goals=False)
        export_anim_file(self.action, self.arm, target, options=options)
        self.assertEqual(json.loads(get_clip_property(self.action, native, NATIVE_ORIGIN)), native_record(target))
        self.assertIsNone(get_clip_property(self.action, self.slot, NATIVE_ORIGIN))
        assign_action_slot(self.arm, self.action, self.slot)
        self.assertEqual(get_source_path(self.action, self.slot), self.source.resolve())
        self.edit_hips()
        self.assert_blocked('AUTO')

    def keep_only_path_and_stamp(self):
        stamp = get_sync_stamp(self.action, self.slot)
        self.assertIsNotNone(stamp)
        for key in list(self.action.keys()):
            if key not in (SOURCE_PATH_KEY, SYNC_STAMP_KEY):
                del self.action[key]
        self.assertEqual(get_source_path(self.action, self.slot), self.source.resolve())
        self.assertEqual(get_sync_stamp(self.action, self.slot), stamp)

    def check_copied_origin_relink(self, clip_type, end):
        target = self.directory / 'native.anim'
        self.arm.animation_data_clear()
        precision.Precision.animate_helper(self, 60)
        native = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, native)
        slot = active_action_slot(self.arm)
        options = ExportOptions(clip_type=clip_type, include_ik_goals=False)
        export_anim_file(native, self.arm, target, options=options)
        marker = get_clip_property(native, slot, NATIVE_ORIGIN)
        self.assertEqual(json.loads(marker), native_record(target))
        if clip_type == 'HUMANOID':
            # A limited copy requires a fresh destination at the same path.
            target.unlink()

        assign_action_slot(self.arm, self.action, self.slot)
        self.key_location(self.arm.pose.bones['Carrier'], end=end)
        self.keep_only_path_and_stamp()
        set_clip_property(self.action, self.slot, NATIVE_ORIGIN, marker, mirror=True)
        self.assertFalse(_is_native_origin(self.action, self.slot))
        result = export_anim_file(self.action, self.arm, target, options=options, update_source_link=True)
        if clip_type == 'HUMANOID':
            self.assertIn('connected Hips travel', str(result.warnings))
            self.assertEqual(get_clip_property(self.action, self.slot, NATIVE_ORIGIN), marker)
            self.assertEqual(get_source_path(self.action, self.slot), self.source.resolve())
            self.assertEqual(self.source.read_bytes(), self.original)
            self.assert_blocked('AUTO', clip_type='HUMANOID')
            return
        self.assertIsNone(get_clip_property(self.action, self.slot, NATIVE_ORIGIN))
        self.assertNotIn(NATIVE_ORIGIN, self.action)
        self.assertFalse(_is_native_origin(self.action, self.slot))
        self.assertEqual(get_source_path(self.action, self.slot), target.resolve())
        self.assertEqual(self.source.read_bytes(), self.original)
        self.source = target
        self.original = target.read_bytes()
        self.assert_blocked('AUTO', clip_type='HUMANOID')

    def test_generic_relink_moving_carrier(self):
        self.check_copied_origin_relink('GENERIC', -.25)

    def test_generic_relink_stationary_carrier(self):
        self.check_copied_origin_relink('GENERIC', 0.)

    def test_limited_copy_relink_moving_carrier(self):
        self.check_copied_origin_relink('HUMANOID', -.25)

    def test_limited_copy_relink_stationary_carrier(self):
        self.check_copied_origin_relink('HUMANOID', 0.)

    def test_forged_native_marker_with_path_only(self):
        self.keep_only_path_and_stamp()
        markers = ('native', '{"origin":"native"}', '{"origin":"native","path_sha256":"0000"}',
                   json.dumps(native_record(self.directory / 'other.anim')))
        for end in (0., -.25):
            self.key_location(self.arm.pose.bones['Carrier'], end=end)
            for marker in markers:
                with self.subTest(end=end, marker=marker):
                    self.action[NATIVE_ORIGIN] = marker
                    self.assertEqual(get_clip_property(self.action, self.slot, NATIVE_ORIGIN), marker)
                    self.assert_blocked('AUTO', clip_type='HUMANOID')

    def test_forged_native_marker_with_missing_snapshot(self):
        self.assertTrue(clear_source_fidelity(self.action, self.slot))
        set_clip_property(self.action, self.slot, NATIVE_ORIGIN, json.dumps(native_record(self.source)))
        for key in (BINDING_METADATA, UNBOUND_HIPS_PARENT, CLIP_TYPE_KEY, IMPORTED_TRANSFORM_BONES):
            set_clip_property(self.action, self.slot, key, None)
        for key, value in ((CLIP_TYPE_KEY, 'HUMANOID'), (IMPORTED_TRANSFORM_BONES, '[]'),
                           (BINDING_METADATA, '[]'), (UNBOUND_HIPS_PARENT, 'Spacer')):
            with self.subTest(evidence=key):
                set_clip_property(self.action, self.slot, key, value)
                self.assert_blocked('AUTO', clip_type='HUMANOID')
            set_clip_property(self.action, self.slot, key, None)

    def test_forged_native_marker_with_snapshot_only(self):
        self.use_legacy_control()
        for key in (BINDING_METADATA, UNBOUND_HIPS_PARENT, CLIP_TYPE_KEY):
            set_clip_property(self.action, self.slot, key, None)
        self.assertNotEqual(inspect_source_fidelity(self.action, self.slot).state, 'NONE')
        set_clip_property(self.action, self.slot, NATIVE_ORIGIN, json.dumps(native_record(self.source)))
        self.key_location(self.arm.pose.bones['Carrier'], end=-.25)
        self.assert_blocked('AUTO', clip_type='HUMANOID')

    def use_legacy_control(self):
        self.add_control()
        self.legacy_binding('Control', 'Rig/Control')

    def test_legacy_control_only_moving_carrier(self):
        self.use_legacy_control()
        self.key_location(self.arm.pose.bones['Carrier'], end=-.25)
        self.check_unknown_motion_blocks()

    def test_legacy_control_only_static_chain(self):
        self.use_legacy_control()
        for mode in ('AUTO', 'DEPSGRAPH'):
            self.check_travel(self.export_copy(mode, external_travel=False), 0, .5, 1)
        self.edit_hips()
        self.assert_blocked('AUTO')
        self.check_external_travel(self.arm)

    def test_explicit_empty_owners_allow_external_carrier(self):
        self.assertEqual(get_clip_property(self.action, self.slot, IMPORTED_TRANSFORM_BONES), '[]')
        self.edit_hips()
        self.check_external_travel(self.arm.pose.bones['Carrier'])

    def check_external_travel(self, owner):
        self.key_location(owner, end=-.25 * precision.Precision.calibrate(self).human_scale)
        for mode in ('AUTO', 'DEPSGRAPH'):
            clip = self.export_copy(mode, external_travel=True)
            keys, = [t.keyframes for t in clip.float_tracks if t.attribute == 'RootT.x']
            self.assertAlmostEqual(keys[-1].value - keys[0].value, .25, places=5)


class LegacyLowerTravel(ConnectedFixture, legacy.ClipFixture):
    spacers = ('SpacerA', 'Lower')
    bound_parent = True
    bound_spacer = True

    def test_legacy_lower_only_moving_carrier(self):
        self.legacy_binding('Lower', 'Rig/Carrier/SpacerA/Lower')
        self.check_unknown_motion_blocks()


class BoundParentTravel(ConnectedFixture, legacy.ClipFixture):
    bound_parent = True

    def check_parent(self, clip):
        if self.bound_spacer:
            lower, = [t for t in clip.transform_tracks if t.path == 'Rig/Carrier/SpacerA/Lower']
            self.assertAlmostEqual(lower.position[0][-1].value, .0625, places=6)
        parent, = [t for t in clip.transform_tracks if t.path == 'Rig/Carrier']
        for keys, end in zip(parent.position, (0, 0, .125), strict=True):
            self.assertAlmostEqual(keys[0].value, 0, places=6)
            self.assertAlmostEqual(keys[-1].value, end, places=6)

    def check_independent_travel(self, mode, *, extras=True):
        options = ExportOptions(evaluation_mode=mode, include_ik_goals=False, include_extra_transforms=extras)
        plan = inspect_export_plan(self.action, self.arm, self.source, options=options)
        self.assertEqual(plan.evaluation_mode, 'VISUAL')
        self.assertTrue(plan.can_overwrite, plan.all_blocked_sections)
        self.assertIn('root_t', {entry.group for entry in plan.reused_groups})
        export_anim_file(self.action, self.arm, self.source, options=options)
        clip = parse_anim_file(self.source)
        self.check_travel(clip, 0, .5, 1)
        if extras:
            self.check_parent(clip)
        else:
            self.assertFalse(clip.transform_tracks)
            paths = json.loads(get_clip_property(self.action, self.slot, CONFLICTING_BONE_PATHS))
            self.assertEqual(paths['Carrier'], 'Rig/Carrier')

    def test_imported_owners_survive_manual_path_removal(self):
        self.check_independent_travel('AUTO', extras=False)
        set_clip_property(self.action, self.slot, CONFLICTING_BONE_PATHS, None)
        self.check_independent_travel('AUTO')

    def test_consecutive_exports_with_extras(self):
        self.check_independent_travel('AUTO')
        self.check_independent_travel('AUTO')

    def test_consecutive_exports_without_extras(self):
        self.check_independent_travel('AUTO', extras=False)
        self.check_independent_travel('AUTO', extras=False)

    def test_toggle_extras_between_exports(self):
        self.check_independent_travel('AUTO')
        self.check_independent_travel('AUTO', extras=False)
        self.check_independent_travel('AUTO')

    def test_edited_hips_after_omitting_extras(self):
        self.check_independent_travel('AUTO', extras=False)
        self.original = self.source.read_bytes()
        self.edit_hips()
        self.assert_blocked('AUTO', include_extra_transforms=False)

    def test_auto_keeps_both_tracks(self):
        self.check_independent_travel('AUTO')

    def test_depsgraph_keeps_both_tracks(self):
        self.check_independent_travel('DEPSGRAPH')

    def check_external_carrier(self, owner):
        self.key_location(owner, end=-.25 * precision.Precision.calibrate(self).human_scale)
        for mode in ('AUTO', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                clip = self.export_copy(mode, external_travel=True)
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

    def add_root(self, name):
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            bones = self.arm.data.edit_bones
            mover = bones.new(name)
            # Identity rest frame keeps the imported Carrier axes and origin.
            mover.head, mover.tail = (0, 0, 0), (0, 1, 0)
            bones['Carrier'].parent = mover
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        return self.arm.pose.bones[name]

    def test_unbound_ancestor_supplies_travel(self):
        self.check_external_carrier(self.add_root('Mover'))


class SingleSpacerTravel(BoundParentTravel):
    spacers = ('Spacer',)

    def test_legacy_static_root_preserves_travel(self):
        self.add_root('ArmatureRoot')
        self.legacy_binding('Carrier', 'Rig/Carrier')
        for mode in ('AUTO', 'DEPSGRAPH'):
            clip = self.export_copy(mode, external_travel=False)
            self.check_travel(clip, 0, .5, 1)
            self.check_parent(clip)
        self.edit_hips()
        self.assert_blocked('AUTO')

    def test_legacy_moving_root_blocks_overwrite(self):
        root = self.add_root('ArmatureRoot')
        self.legacy_binding('Carrier', 'Rig/Carrier')
        self.key_location(root, end=-.25)
        self.check_unknown_motion_blocks()

    def test_imported_owners_are_scoped_to_the_rig(self):
        if hasattr(self.action, 'slots'):
            other, _ = ensure_slot_channelbag(self.action, 'OBJECT', 'Other')
            self.assertIsNone(get_clip_property(self.action, other, IMPORTED_TRANSFORM_BONES))
            set_clip_property(self.action, other, IMPORTED_TRANSFORM_BONES, '[]')
        owners = get_clip_property(self.action, self.slot, IMPORTED_TRANSFORM_BONES)
        self.assertEqual(json.loads(owners), ['Carrier'])

    def test_legacy_unknown_ancestor_blocks_overwrite(self):
        set_clip_property(self.action, self.slot, IMPORTED_TRANSFORM_BONES, None)
        set_clip_property(self.action, self.slot, CONFLICTING_BONE_PATHS, None)
        for mode in ('AUTO', 'DEPSGRAPH', 'FCURVE'):
            self.assert_blocked(mode)

    def test_reload_after_omitting_extras(self):
        with TemporaryDirectory() as directory:
            self.source = Path(directory) / 'linked.anim'
            self.check_independent_travel('AUTO', extras=False)
            owners = get_clip_property(self.action, self.slot, IMPORTED_TRANSFORM_BONES)
            self.assertEqual(json.loads(owners), ['Carrier'])
            self.reload_rig(directory)
            self.assertEqual(get_clip_property(self.action, self.slot, IMPORTED_TRANSFORM_BONES), owners)
            self.check_independent_travel('AUTO', extras=False)

    def test_stationary_keys_allow_reuse(self):
        self.key_location(self.arm.pose.bones['Spacer'], end=0)
        self.check_independent_travel('AUTO')

    def test_moving_spacer_blocks_even_with_armature_travel(self):
        self.key_location(self.arm.pose.bones['Spacer'], end=.1)
        for mode in ('AUTO', 'DEPSGRAPH', 'FCURVE'):
            self.assert_blocked(mode)
        self.key_location(self.arm, end=-.25)
        for mode in ('AUTO', 'DEPSGRAPH'):
            self.assert_blocked(mode)

    def test_between_key_motion_blocks_overwrite(self):
        spacer = self.arm.pose.bones['Spacer']
        self.key_location(spacer, end=0)
        path = spacer.path_from_id('location')
        curve = next(c for c in iter_slot_fcurves(self.action, self.slot) if c.data_path == path)
        key = curve.keyframe_points[0]
        key.interpolation = 'BEZIER'
        key.handle_right_type = 'FREE'
        key.handle_right.y = .25
        curve.update()
        self.assertGreater(curve.evaluate(2), .01)
        for mode in ('AUTO', 'DEPSGRAPH'):
            self.assert_blocked(mode)

    def test_rest_offset_blocks_overwrite(self):
        self.arm.pose.bones['Spacer'].location.x = .1
        bpy.context.view_layer.update()
        for mode in ('AUTO', 'DEPSGRAPH'):
            self.assert_blocked(mode)

    def test_nested_mover_above_source(self):
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            bones = self.arm.data.edit_bones
            child = bones['Carrier']
            for name in ('UpperSpacer', 'Mover', 'Top'):
                parent = bones.new(name)
                parent.head, parent.tail = (0, 0, 0), (0, 1, 0)
                child.parent = parent
                child = parent
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        self.edit_hips()
        self.check_external_carrier(self.arm.pose.bones['Mover'])

    def test_constrained_spacer_blocks_overwrite(self):
        target = self.object('Target', None)
        self.key_location(target, end=.1)
        constraint = self.arm.pose.bones['Spacer'].constraints.new('COPY_LOCATION')
        constraint.target = target
        for mode in ('AUTO', 'DEPSGRAPH'):
            self.assert_blocked(mode)

    def test_driven_spacer_blocks_overwrite(self):
        self.arm.pose.bones['Spacer'].driver_add('location', 2).driver.expression = 'frame * .01'
        for mode in ('AUTO', 'DEPSGRAPH'):
            self.assert_blocked(mode)

    def test_ambiguous_owners_block_overwrite(self):
        set_clip_property(self.action, self.slot, CONFLICTING_BONE_PATHS, '{"Carrier":"Missing"}')
        for mode in ('AUTO', 'DEPSGRAPH', 'FCURVE'):
            self.assert_blocked(mode)


class StackedSpacerTravel(BoundParentTravel):
    spacers = ('SpacerA', 'SpacerB')

    def test_upper_spacer_motion_blocks_overwrite(self):
        self.key_location(self.arm.pose.bones['SpacerA'], end=.1)
        for mode in ('AUTO', 'DEPSGRAPH'):
            self.assert_blocked(mode)


class MultipleSourceTravel(StackedSpacerTravel):
    spacers = ('SpacerA', 'Lower', 'SpacerB')
    bound_spacer = True
