# SPDX-License-Identifier: GPL-3.0-or-later
from math import pi
import unittest

from .helpers import bpy, context
from mathutils import Quaternion, Vector
import dotanim
from dotanim.core.humanoid import HumanDescription, HumanLimit
from dotanim.pipeline.humanoid_calibration import FOOT_LENGTHS_KEY, calibrate_rig
from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip, import_humanoid_clip
from dotanim.platform.rig_inspector import inspect_armature, save_pose_matrices


MAPPING = {name: name for name in ('Hips', 'Spine', 'Chest', 'LeftFoot')}
FBX = (pi / 2, 0, 0)


class HumanoidBasis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dotanim.register()
        cls.addClassCleanup(dotanim.unregister)

    def setUp(self):
        self.addCleanup(context.scene.frame_set, context.scene.frame_current)
        context.scene.frame_set(1)

    def link(self, data):
        obj = bpy.data.objects.new(data.name, data)
        context.scene.collection.objects.link(obj)
        self.addCleanup(bpy.data.objects.remove, obj, do_unlink=True)
        return obj

    def make_rig(self, angles=(0, 0, 0), scale=1.0, *, helper=False):
        data = bpy.data.armatures.new('Basis')
        self.addCleanup(bpy.data.armatures.remove, data)
        arm = self.link(data)
        arm.location = (4, -5, 3)
        arm.rotation_euler = angles
        arm.scale = (scale,) * 3
        context.view_layer.objects.active = arm
        context.view_layer.update()
        inverse = arm.matrix_world.to_3x3().inverted()
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            def add(name, parent, head, tail):
                bone = data.edit_bones.new(name)
                bone.parent = parent
                bone.head = inverse @ Vector(head)
                bone.tail = inverse @ Vector(tail)
                bone.align_roll(inverse @ Vector((1, 0, 0)))
                return bone

            root = add('Base', None, (0, 0, 0.1), (0, 0, 0.5)) if helper else None
            hips = add('Hips', root, (0, 0, 1), (0, 0, 1.2))
            spine = add('Spine', hips, (0, 0, 1.2), (0, 0, 1.4))
            add('Chest', spine, (0, 0, 1.4), (0, 0, 1.6))
            add('LeftFoot', hips, (0.1, 0, 0.15), (0.1, -0.15, 0.08))
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        mesh = bpy.data.meshes.new('Ground')
        self.addCleanup(bpy.data.meshes.remove, mesh)
        mesh.from_pydata([inverse @ Vector(point) for point in [(0, 0, 0.02), (0, -0.4, 0.25)]], [], [])
        self.link(mesh).parent = arm
        context.view_layer.update()
        return arm

    def calibrate(self, arm, description=None):
        return calibrate_rig(inspect_armature(arm), arm, MAPPING, description, False, hydrate_profile=False)[0]

    def animate(self, arm):
        hips, spine, chest = (arm.pose.bones[name] for name in ('Hips', 'Spine', 'Chest'))
        inverse = (arm.matrix_world @ hips.bone.matrix_local).to_3x3().inverted()
        for frame, factor in ((1, 0), (3, 1)):
            hips.location = inverse @ Vector((0, -2 * factor, 0))
            hips.rotation_quaternion = Quaternion((0, 1, 0), factor * 0.32)
            spine.rotation_quaternion = Quaternion((1, 0, 0), factor * 0.21)
            chest.location.x = factor * 0.03 / arm.scale.x
            for bone in (hips, spine):
                bone.keyframe_insert('rotation_quaternion', frame=frame)
            for bone in (hips, chest):
                bone.keyframe_insert('location', frame=frame)
        self.addCleanup(bpy.data.actions.remove, arm.animation_data.action)
        context.scene.frame_set(2)

    def export(self, arm, mode):
        return export_humanoid_clip(
            arm.animation_data.action, arm, bone_map=MAPPING, evaluation_mode=mode, auto_tpose=False,
            has_translation_dof=True, include_blendshapes=False, include_extra_transforms=False,
        )

    def state(self, arm):
        return (arm.data, arm.matrix_world.copy(), arm.animation_data.action, context.scene.frame_current,
                [bone.matrix_local.copy() for bone in arm.data.bones],
                [bone.matrix_basis.copy() for bone in arm.pose.bones], arm.children[0].matrix_world.copy())

    def test_humanoid_basis_export(self):
        for helper in (False, True):
            neutral = self.make_rig(helper=helper)
            self.animate(neutral)
            for angles, scale in ((FBX, 0.01), ((0.35, -0.48, 0.71), 0.25)):
                arm = self.make_rig(angles, scale, helper=helper)
                self.animate(arm)
                before = self.state(arm)
                calibration = self.calibrate(arm)
                self.assertAlmostEqual(calibration.human_scale, 0.98, places=5)
                for mode in ('FCURVE', 'DEPSGRAPH'):
                    with self.subTest(mode=mode, angles=angles, helper=helper):
                        reference = {track.attribute: track.keyframes for track in self.export(neutral, mode).float_tracks}
                        actual = {track.attribute: track.keyframes for track in self.export(arm, mode).float_tracks}
                        self.assertEqual(self.state(arm), before)
                        self.assertEqual(actual.keys(), reference.keys())
                        self.assertIn('RootQ.w', actual)
                        self.assertIn('ChestTDOF.x', actual)
                        self.assertIn('LeftFootT.z', actual)
                        self.assertTrue(any(name.startswith('Spine ') for name in actual))
                        for axis, meters in zip('xyz', (0, 0, 2), strict=True):
                            keys = actual['RootT.' + axis]
                            distance = (keys[-1].value - keys[0].value) * calibration.human_scale
                            self.assertAlmostEqual(distance, meters, places=5)
                        for name, keys in reference.items():
                            for expected, observed in zip(keys, actual[name], strict=True):
                                self.assertAlmostEqual(observed.time, expected.time, places=6, msg=name)
                                self.assertAlmostEqual(observed.value, expected.value, places=5, msg=name)

    def test_humanoid_basis_object_motion(self):
        arm = self.make_rig(FBX, 0.01)
        arm.keyframe_insert('location', frame=1)
        arm.location.y -= 2
        arm.keyframe_insert('location', frame=3)
        self.addCleanup(bpy.data.actions.remove, arm.animation_data.action)
        context.scene.frame_set(2)
        before = self.state(arm)
        tracks = {track.attribute: track.keyframes for track in self.export(arm, 'DEPSGRAPH').float_tracks}
        self.assertEqual(self.state(arm), before)
        for axis, meters in zip('xyz', (0, 0, 2), strict=True):
            keys = tracks['RootT.' + axis]
            self.assertAlmostEqual((keys[-1].value - keys[0].value) * 0.98, meters, places=5)

    def test_humanoid_basis_inverse_and_source(self):
        neutral = self.make_rig()
        self.animate(neutral)
        clip = self.export(neutral, 'FCURVE')
        arm = self.make_rig(FBX, 0.01, helper=True)
        action = import_humanoid_clip(clip, arm, bone_map=MAPPING, auto_tpose=False, has_translation_dof=True)
        self.addCleanup(bpy.data.actions.remove, action)
        for frame in (1, 2, 3):
            context.scene.frame_set(frame)
            for name in ('Hips', 'Spine', 'Chest'):
                expected = neutral.matrix_world @ neutral.pose.bones[name].matrix
                observed = arm.matrix_world @ arm.pose.bones[name].matrix
                self.assertLess((observed.translation - expected.translation).length, 1e-5, name)
                self.assertAlmostEqual(abs(observed.to_quaternion().dot(expected.to_quaternion())), 1, places=5)
        restored = self.export(arm, 'FCURVE')
        original = {track.attribute: track.keyframes for track in clip.float_tracks}
        self.assertEqual({track.attribute: track.keyframes for track in restored.float_tracks}, original)

    def test_humanoid_basis_snapshot_and_explicit_lengths(self):
        arm = self.make_rig(FBX, 0.01)
        settings = arm.dotanim_settings
        save_pose_matrices(settings.tpose_snapshot, arm.pose.bones, 'matrix')
        settings.calibration_source = 'MANUAL_SNAPSHOT'
        arm[FOOT_LENGTHS_KEY] = {'LeftFoot': 0.1}
        self.assertAlmostEqual(self.calibrate(arm).human_scale, 0.95, places=5)
        description = HumanDescription(limits={'LeftFoot': HumanLimit(length=0.12)})
        calibration = self.calibrate(arm, description)
        self.assertAlmostEqual(calibration.human_scale, 0.97, places=5)
        self.assertAlmostEqual(calibration.bones['LeftFoot'].axis_length, 0.12)
        self.assertEqual(arm[FOOT_LENGTHS_KEY]['LeftFoot'], 0.1)

    def test_humanoid_basis_unsupported_transforms_keep_local_space(self):
        arm = self.make_rig()
        for scale in ((1, 2, 1), (-1, 1, 1), (1, 0, 1)):
            arm.scale = scale
            arm.rotation_euler = FBX
            context.view_layer.update()
            self.assertIsNone(inspect_armature(arm).humanoid_basis)
            self.assertEqual(self.calibrate(arm).hips_rest_pos_unity, (0, 1, 0))
