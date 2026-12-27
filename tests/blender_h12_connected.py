# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare sampled Humanoid RootT with evaluated connected-bone travel."""

import json
from math import pi
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bpy
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dotanim
from dotanim.core.codec import parse_anim_file
from dotanim.core.evaluator import evaluate_curve
from dotanim.core.ir import ClipType
from dotanim.pipeline.humanoid_calibration import calibrate_rig
from dotanim.pipeline.humanoid_pipeline import import_humanoid_clip
from dotanim.pipeline.options import ExportOptions
from dotanim.pipeline.service import export_anim_file
from dotanim.pipeline.source_fidelity import clear_source_fidelity
from dotanim.platform import action_io
from dotanim.platform.clip_properties import CLIP_TYPE_KEY, CONFLICTING_BONE_PATHS, set_clip_property
from dotanim.platform.rig_inspector import inspect_armature
from dotanim.state.rig_profile import set_stored_bone_map


class ConnectedTravel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        storage = cls.enterClassContext(TemporaryDirectory())
        cls.enterClassContext(patch.object(bpy.utils, 'extension_path_user', return_value=storage))
        dotanim.register()
        cls.addClassCleanup(dotanim.unregister)

    def make_rig(self, *, connected=True, rotation=(0, 0, 0), scale=0.01, branch=False):
        self.scene = bpy.context.scene
        self.addCleanup(self.scene.frame_set, self.scene.frame_current, subframe=self.scene.frame_subframe)
        data = bpy.data.armatures.new('Travel')
        self.addCleanup(bpy.data.armatures.remove, data)
        arm = self.arm = bpy.data.objects.new(data.name, data)
        self.addCleanup(bpy.data.objects.remove, arm, do_unlink=True)
        self.scene.collection.objects.link(arm)
        bpy.context.view_layer.objects.active = arm
        arm.scale = (scale,) * 3
        arm.rotation_euler = rotation
        bpy.context.view_layer.update()
        inverse = arm.matrix_world.to_3x3().inverted()
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            def add(name, parent, head, tail):
                bone = data.edit_bones.new(name)
                bone.parent = parent
                bone.head = inverse @ Vector(head)
                bone.tail = inverse @ Vector(tail)
                return bone

            carrier = add('Carrier', None, (0.3, 0.1, 0.2), (0, 0, 1.25))
            pelvis = add('Pelvis', carrier, (0, 0, 1.25), (0, 0, 1.45))
            pelvis.use_connect = connected
            add('Torso', pelvis, (0, 0, 1.45), (0, 0, 1.65))
            add('Other', carrier if branch else None, (0, 0, 0), (0, 0, 1))
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        set_stored_bone_map(arm, {'Hips': 'Pelvis', 'Spine': 'Torso'})
        self.root, self.hips, self.spine, self.other = (
            arm.pose.bones[name] for name in ('Carrier', 'Pelvis', 'Torso', 'Other')
        )
        calibration, _ = calibrate_rig(inspect_armature(arm), arm, None, None, None, hydrate_profile=False)
        self.scale = calibration.human_scale
        self.assertAlmostEqual(self.scale, 1.25, places=5)
        self.action = self.bind('Walk')

    def bind(self, name):
        action = action_io.create_slotted_action(name)
        self.addCleanup(bpy.data.actions.remove, action)
        slot, _ = action_io.ensure_slot_channelbag(action, 'OBJECT', self.arm.name)
        action_io.assign_action_slot(self.arm, action, slot)
        return action

    def translate(self, bone, distance=2.0):
        inverse = (self.arm.matrix_world @ bone.bone.matrix_local).to_3x3().inverted()
        for frame, fraction in ((1, 0), (3, 0.3), (5, 1)):
            bone.location = inverse @ Vector((0, -distance * fraction, 0))
            bone.keyframe_insert('location', frame=frame)

    def rotate(self):
        for frame, angle in ((1, 0), (2, 0.3), (5, 0)):
            for bone in (self.hips, self.spine):
                bone.rotation_quaternion = Quaternion((1, 0, 0), angle)
                bone.keyframe_insert('rotation_quaternion', frame=frame)

    def evaluated_travel(self):
        positions = []
        for frame in (1, 5):
            self.scene.frame_set(frame)
            evaluated = self.arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
            positions.append(evaluated.matrix_world @ evaluated.pose.bones[self.hips.name].head)
        return positions[1] - positions[0]

    def export(self, **options):
        self.scene.frame_set(2, subframe=0.375)

        def state():
            return (self.arm.animation_data.action, action_io.active_action_slot(self.arm),
                    self.scene.frame_current, self.scene.frame_subframe,
                    [bone.matrix_basis.copy() for bone in self.arm.pose.bones],
                    action_io.action_channel_signature(self.action))

        before = state()
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'motion.anim'
            export_anim_file(self.action, self.arm, path, options=ExportOptions(clip_type=ClipType.HUMANOID, **options),
                             update_source_link=False)
            clip = self.clip = parse_anim_file(path)
        self.assertEqual(before, state())
        self.tracks = {track.attribute: track.keyframes for track in clip.float_tracks}
        self.extras = {track.path.split('/')[-1]: track for track in clip.transform_tracks}
        self.rate = clip.sample_rate

    def position(self, frame):
        components = []
        for axis in 'xyz':
            keys = self.tracks.get('RootT.' + axis)
            components.append(evaluate_curve(keys, (frame - 1) / self.rate) if keys else 0.0)
        return Vector(components) * self.scale

    def travel(self, frame=5):
        return self.position(frame) - self.position(1)

    def test_only_parent(self):
        self.make_rig()
        self.translate(self.root)
        self.assertLess((self.evaluated_travel() - Vector((0, -2, 0))).length, 1e-5)
        self.export()
        self.assertLess((self.travel() - Vector((0, 0, 2))).length, 1e-5)
        self.assertLess((self.travel(3) - Vector((0, 0, 0.6))).length, 1e-5)
        self.assertFalse(self.extras)
        self.assertEqual(set(self.tracks), {'RootT.x', 'RootT.y', 'RootT.z'})

    def test_static_parent_basis_noise(self):
        self.make_rig(rotation=(pi / 2, 0, 0))
        self.translate(self.root)
        self.root.rotation_quaternion = (1, 8.6e-12, 0, 0)
        self.assertAlmostEqual(self.root.matrix_basis[2][1], 1.72e-11, delta=1e-16)
        self.export()
        self.assertLess((self.travel() - Vector((0, 0, 2))).length, 1e-5)
        self.assertFalse(self.extras)

    def test_static_parent_rotation_or_scale_retains_extra(self):
        self.make_rig(rotation=(pi / 2, 0, 0))
        self.translate(self.root)
        for rotation, scale in (((1, 1e-6, 0, 0), 1), ((1, 0, 0, 0), 1.000002)):
            with self.subTest(rotation=rotation, scale=scale):
                self.root.rotation_quaternion = rotation
                self.root.scale = (scale,) * 3
                self.export()
                self.assertFalse(self.tracks)
                self.assertTrue(self.extras['Carrier'].position)

    def test_rotations_and_distinct_translation_knots(self):
        self.make_rig(scale=1.0)
        self.translate(self.root)
        self.rotate()
        self.export(evaluation_mode='DEPSGRAPH')
        reference = [self.position(frame) for frame in (1, 2, 3, 5)]
        self.export(include_extra_transforms=False)
        for frame, expected in zip((1, 2, 3, 5), reference, strict=True):
            self.assertLess((self.position(frame) - expected).length, 1e-5)

    def test_single_axis_inactive_parent(self):
        self.make_rig(rotation=(pi / 2, 0, 0))
        for frame, value in ((1, 0), (5, 200)):
            self.root.location.x = value
            self.root.keyframe_insert('location', index=0, frame=frame)
        delta = self.evaluated_travel()
        self.assertAlmostEqual(delta.length, 2, places=5)
        self.export()
        self.assertLess((self.travel() - Vector((-delta.x, delta.z, -delta.y))).length, 1e-5)
        initial = {name: keys[0].value for name, keys in self.tracks.items()}
        self.bind('Current')
        self.translate(self.root, 10)
        self.export()
        self.assertEqual({name: keys[0].value for name, keys in self.tracks.items()}, initial)
        self.assertLess((self.travel() - Vector((-delta.x, delta.z, -delta.y))).length, 1e-5)

    def test_inactive_with_rotations_and_hidden_location(self):
        self.make_rig()
        self.translate(self.root)
        self.translate(self.hips, 7)
        self.translate(self.other, 4)
        self.rotate()
        self.assertLess((self.evaluated_travel() - Vector((0, -2, 0))).length, 1e-5)
        if action_io.supports_slotted_actions():
            slot, _ = action_io.ensure_slot_channelbag(self.action, 'OBJECT', 'Different rig')
            action_io.assign_action_slot(self.arm, self.action, slot)
            self.translate(self.root, 12)
        self.bind('Current')
        self.translate(self.root, 9)
        self.export()
        self.assertLess((self.travel() - Vector((0, 0, 2))).length, 1e-5)
        self.assertEqual(set(self.extras), {'Other'})
        self.assertTrue(any(name.startswith('Spine ') for name in self.tracks))
        self.assertGreater(abs(evaluate_curve(self.tracks['RootQ.x'], 1 / self.rate)), 0.01)

    def test_connected_location_is_not_motion(self):
        self.make_rig()
        self.translate(self.hips)
        self.assertLess(self.evaluated_travel().length, 1e-5)
        self.export()
        self.assertLess(self.travel().length, 1e-5)
        self.assertFalse(self.tracks)
        self.rotate()
        self.export()
        self.assertIn('RootT.z', self.tracks)
        self.assertLess(self.travel().length, 1e-5)
        self.export(evaluation_mode='FCURVE')
        self.assertAlmostEqual(self.travel().z, 2, places=5)

    def test_unconnected_ordinary_location(self):
        self.make_rig(connected=False)
        self.translate(self.hips)
        self.export()
        self.assertLess((self.travel() - Vector((0, 0, 2))).length, 1e-5)
        self.translate(self.root, 6)
        self.export()
        self.assertAlmostEqual(self.travel().z, 2, places=5)
        self.assertEqual(set(self.extras), {'Carrier'})

    def test_sparse_unrelated_control(self):
        self.make_rig()
        self.root.location.x = 100
        self.translate(self.other)
        self.export()
        self.assertFalse(self.tracks)
        self.assertEqual(set(self.extras), {'Other'})

    def test_inverted_hidden_translation(self):
        self.make_rig(rotation=(-pi / 2, 0, 0))
        self.translate(self.hips)
        self.assertLess(self.evaluated_travel().length, 1e-5)
        self.export()
        self.assertFalse(self.tracks)

    def test_unsupported_frames_retain_extra(self):
        self.make_rig()
        self.translate(self.root)
        for rotation, scale in (
            ((-pi / 2, 0, 0), (1, 1, 1)),
            ((0, 0, 0.4), (1, 1, 1)),
            ((0.35, -0.48, 0.71), (1, 1, 1)),
            ((0, 0, 0), (1, 2, 1)),
            ((0, 0, 0), (-1, 1, 1)),
        ):
            with self.subTest(rotation=rotation, scale=scale):
                self.arm.rotation_euler = rotation
                self.arm.scale = Vector(scale) * 0.01
                self.export()
                self.assertFalse(self.tracks)
                self.assertTrue(self.extras['Carrier'].position)

    def test_branch_retains_parent(self):
        self.make_rig(branch=True)
        self.translate(self.root)
        self.export()
        self.assertFalse(self.tracks)
        self.assertTrue(self.extras['Carrier'].position)
        self.translate(self.other)
        self.export()
        self.assertFalse(self.tracks)
        self.assertEqual(set(self.extras), {'Carrier', 'Other'})

    def test_attached_object_retains_parent(self):
        self.make_rig()
        prop = bpy.data.objects.new('Prop', None)
        self.addCleanup(bpy.data.objects.remove, prop, do_unlink=True)
        self.scene.collection.objects.link(prop)
        prop.parent = self.arm
        prop.parent_type = 'BONE'
        prop.parent_bone = self.root.name
        self.translate(self.root)
        self.export()
        self.assertFalse(self.tracks)
        self.assertTrue(self.extras['Carrier'].position)

    def test_mixed_parent_retains_channels(self):
        self.make_rig()
        self.translate(self.root)
        for frame, angle in ((1, 0), (5, 0.4)):
            self.root.rotation_quaternion = Quaternion((1, 0, 0), angle)
            self.root.keyframe_insert('rotation_quaternion', frame=frame)
        self.export()
        self.assertFalse(self.tracks)
        self.assertTrue(self.extras['Carrier'].rotation)
        self.root.scale = (1.2,) * 3
        self.root.keyframe_insert('scale', frame=5)
        self.export()
        self.assertTrue(self.extras['Carrier'].scale)
        self.assertTrue(self.extras['Carrier'].position)

    def test_visual_already_selected(self):
        self.make_rig(rotation=(pi / 2, 0, 0))
        self.translate(self.root)
        self.translate(self.hips, 7)
        self.spine.constraints.new('LIMIT_ROTATION')
        self.bind('Current')
        self.translate(self.root, 0.1)
        self.export()
        self.assertAlmostEqual(self.travel().z, 2, places=5)
        self.assertFalse(self.extras)
        self.export(evaluation_mode='DEPSGRAPH')
        self.assertTrue(self.extras['Carrier'].position)

    def test_parent_constraint_retains_extra(self):
        self.make_rig()
        self.translate(self.root)
        limit = self.root.constraints.new('LIMIT_LOCATION')
        limit.use_min_y = True
        limit.min_y = -0.8
        evaluated = self.evaluated_travel()
        self.assertAlmostEqual(evaluated.y, -0.9, places=5)
        self.export()
        self.assertAlmostEqual(self.travel().z, -evaluated.y, places=5)
        self.assertTrue(self.extras['Carrier'].position)

    def test_exact_source_then_new_parent_keys(self):
        self.make_rig()
        self.translate(self.hips, 7)
        self.export(evaluation_mode='FCURVE')
        original = self.tracks
        self.action = import_humanoid_clip(self.clip, self.arm)
        self.addCleanup(bpy.data.actions.remove, self.action)
        self.export()
        self.assertEqual(self.tracks, original)
        self.translate(self.root)
        self.export()
        self.assertAlmostEqual(self.travel().z, 2, places=5)
        self.assertFalse(self.extras)

    def import_bound_parent(self, *, prefixed=True):
        self.make_rig()
        self.translate(self.hips, 7)
        self.translate(self.root)
        # Include a muscle curve so RootT plus Carrier identifies a Hybrid Humanoid clip.
        self.spine.keyframe_insert('rotation_quaternion', frame=1)
        self.export(evaluation_mode='FCURVE', include_armature_prefix=prefixed)
        self.assertIn('Spine Front-Back', self.tracks)
        self.source_tracks = self.tracks
        self.source_parent = self.extras['Carrier']
        self.assertEqual(self.source_parent.path, f'{self.arm.name}/Carrier' if prefixed else 'Carrier')
        for axis in 'xyz':
            self.assertEqual(len(self.source_tracks['RootT.' + axis]), 3)
        self.action = import_humanoid_clip(self.clip, self.arm)
        self.addCleanup(bpy.data.actions.remove, self.action)
        return action_io.active_action_slot(self.arm)

    def assert_bound_parent(self, *, prefixed=True):
        self.export(include_armature_prefix=prefixed)
        self.assertEqual(self.tracks, self.source_tracks)
        parent, = self.clip.transform_tracks
        self.assertEqual(parent.path, self.source_parent.path)
        for actual, expected in zip(parent.position, self.source_parent.position, strict=True):
            self.assertEqual([key.time for key in actual], [key.time for key in expected])
            for key, source in zip(actual, expected, strict=True):
                self.assertAlmostEqual(key.value, source.value, delta=1e-4)

    def test_bound_source_extra_is_not_consumed(self):
        self.import_bound_parent()
        self.assert_bound_parent()

    def test_nonconflicting_parent_without_path_map(self):
        for prefixed in (False, True):
            with self.subTest(prefixed=prefixed):
                slot = self.import_bound_parent(prefixed=prefixed)
                set_clip_property(self.action, slot, CONFLICTING_BONE_PATHS, None)
                self.assert_bound_parent(prefixed=prefixed)
                set_clip_property(self.action, slot, CLIP_TYPE_KEY, None)
                self.assert_bound_parent(prefixed=prefixed)

    def test_bound_parent_after_armature_rename(self):
        slot = self.import_bound_parent()
        source = self.source_parent.path
        self.arm.name = 'Renamed'
        set_clip_property(self.action, slot, CONFLICTING_BONE_PATHS, json.dumps({source: source}))
        self.assert_bound_parent()

    def test_parent_path_evidence_and_ambiguous_bindings(self):
        self.make_rig()
        self.translate(self.root)
        slot = action_io.active_action_slot(self.arm)
        for paths in (
            {'Old/Carrier': 'Carrier'}, {'Other': 'Old/Rig/Carrier'}, {'Other': None}, {'Other': 'Unknown'},
        ):
            with self.subTest(paths=paths):
                set_clip_property(self.action, slot, CONFLICTING_BONE_PATHS, json.dumps(paths))
                self.export()
                self.assertFalse(self.tracks)
                self.assertTrue(self.extras['Carrier'].position)
        set_clip_property(self.action, slot, CONFLICTING_BONE_PATHS, json.dumps({'Other': 'Old/Other'}))
        self.export()
        self.assertAlmostEqual(self.travel().z, 2, places=5)
        self.assertFalse(self.extras)

    def test_bound_parent_without_snapshot_preserves_hips(self):
        slot = self.import_bound_parent(prefixed=False)
        self.assertTrue(clear_source_fidelity(self.action, slot))
        self.export(evaluation_mode='FCURVE')
        reference = self.tracks
        self.assertAlmostEqual(self.travel().z, 7, places=5)
        self.export()
        self.assertEqual(self.tracks, reference)
        self.assertTrue(self.extras['Carrier'].position)


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ConnectedTravel)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise RuntimeError('Connected Hips regression failed')
