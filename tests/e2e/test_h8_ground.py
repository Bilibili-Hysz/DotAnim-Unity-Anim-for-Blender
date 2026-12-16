# SPDX-License-Identifier: GPL-3.0-or-later
import unittest

from .helpers import bpy, context
from dotanim.core.humanoid import HumanDescription, HumanLimit
from dotanim.pipeline.humanoid_calibration import FOOT_LENGTHS_KEY, calibrate_rig
from dotanim.platform.rig_inspector import inspect_armature


class HumanoidGround(unittest.TestCase):
    def make_rig(self, height=1.0):
        data = bpy.data.armatures.new('GroundRig')
        self.addCleanup(bpy.data.armatures.remove, data)
        armature = bpy.data.objects.new('GroundRig', data)
        context.scene.collection.objects.link(armature)
        self.addCleanup(bpy.data.objects.remove, armature, do_unlink=True)
        context.view_layer.objects.active = armature
        bpy.ops.object.mode_set(mode='EDIT')
        parent = None
        for name, fraction in [('Pelvis', 1.0), ('Ankle', 0.125), ('Toes', 0.03125)]:
            bone = data.edit_bones.new(name)
            bone.parent = parent
            bone.head = (0, 0, height * fraction)
            bone.tail = (0, 0, height * (fraction + 0.1))
            parent = bone
        bpy.ops.object.mode_set(mode='OBJECT')
        return armature

    def add_mesh(self, armature, ground):
        mesh = bpy.data.meshes.new('Sole')
        self.addCleanup(bpy.data.meshes.remove, mesh)
        mesh.from_pydata([(0, 0, ground)], [], [])
        sole = bpy.data.objects.new('Sole', mesh)
        context.scene.collection.objects.link(sole)
        self.addCleanup(bpy.data.objects.remove, sole, do_unlink=True)
        sole.parent = armature
        context.view_layer.update()
        return mesh

    def calibrate(self, armature, description=None):
        mapping = {'Hips': 'Pelvis', 'LeftFoot': 'Ankle', 'LeftToes': 'Toes'}
        calibration, _ = calibrate_rig(
            inspect_armature(armature), armature, mapping, description, False, hydrate_profile=False
        )
        return calibration

    def test_humanoid_mesh_ground_relative_to_rest_hips(self):
        cases = [(0.001165, 0), (-0.0049, 0), (0.0049, 0), (-0.0051, -0.0051), (0.0051, 0.0051), (0.1, 0.1)]
        for height in (0.25, 1.0, 10.0):
            armature = self.make_rig(height)
            armature.pose.bones['Pelvis'].location.y = height
            mesh = self.add_mesh(armature, 0.0)
            for fraction, expected in cases:
                with self.subTest(height=height, fraction=fraction):
                    mesh.vertices[0].co.z = height * fraction
                    calibration = self.calibrate(armature)
                    self.assertAlmostEqual(calibration.body_rest_pos[1], height)
                    self.assertAlmostEqual(calibration.human_scale, height * (1 - expected))

    def test_humanoid_explicit_foot_height_overrides_mesh(self):
        armature = self.make_rig()
        self.add_mesh(armature, 0.001)
        armature[FOOT_LENGTHS_KEY] = {'LeftFoot': 0.123}
        self.assertAlmostEqual(self.calibrate(armature).human_scale, 0.998)
        description = HumanDescription(limits={'LeftFoot': HumanLimit(length=0.128)})
        self.assertAlmostEqual(self.calibrate(armature, description).human_scale, 1.003)

    def test_humanoid_missing_mesh_uses_toes(self):
        self.assertAlmostEqual(self.calibrate(self.make_rig()).human_scale, 1.0 - 0.03125)
