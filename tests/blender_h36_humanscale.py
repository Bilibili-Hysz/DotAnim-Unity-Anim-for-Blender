# SPDX-License-Identifier: GPL-3.0-or-later
"""Foot-weighted ground in upright and horizontal Humanoid rest frames."""

from math import pi
from pathlib import Path
import sys
import unittest

import bpy

sys.dont_write_bytecode = True
directory = Path(__file__).resolve().parent
sys.path[:0] = [str(directory.parent), str(directory)]

import dotanim  # noqa: E402
from dotanim.core.humanoid import HUMAN_BONE_PARENTS  # noqa: E402
from dotanim.pipeline.humanoid_calibration import calibrate_rig  # noqa: E402
from dotanim.platform.rig_inspector import estimate_rig_ground_y_unity, inspect_armature  # noqa: E402
from test_h11_reference_scale import skeleton  # noqa: E402


class FootWeightedGround(unittest.TestCase):
    def link(self, data):
        obj = bpy.data.objects.new(data.name, data)
        bpy.context.scene.collection.objects.link(obj)
        self.addCleanup(bpy.data.objects.remove, obj, do_unlink=True)
        return obj

    def skin(self, name, vertices):
        mesh = bpy.data.meshes.new(name)
        self.addCleanup(bpy.data.meshes.remove, mesh)
        mesh.from_pydata(vertices, [], [])
        obj = self.link(mesh)
        obj.parent = self.arm
        obj.modifiers.new("Skin", "ARMATURE").object = self.arm
        return obj

    def setUp(self):
        rest, self.mapping, _ = skeleton((0, 0), units=0.9)
        data = bpy.data.armatures.new("Humanoid")
        self.addCleanup(bpy.data.armatures.remove, data)
        self.arm = self.link(data)
        bpy.context.view_layer.objects.active = self.arm
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            for human, name in self.mapping.items():
                x, height, depth = (row[3] for row in rest[name][:3])
                if human.endswith("Foot"):
                    height = 0.08
                bone = data.edit_bones.new(name)
                bone.head = (-x, -depth, height)
                bone.tail = (-x, -depth, height + 0.05)
            for human, name in self.mapping.items():
                if parent := HUMAN_BONE_PARENTS[human]:
                    data.edit_bones[name].parent = data.edit_bones[self.mapping[parent]]
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")

        self.shoes = self.skin("Shoes", [(0.09, 0.1, 0.01), (-0.09, 0.1, 0.0)])
        prop = self.skin("Effect", [(0, 0, -9.5), (0, 0, 1)])
        prop.vertex_groups.new(name=self.mapping["Hips"]).add([0, 1], 1.0, "REPLACE")
        prop.vertex_groups.new(name=self.mapping["LeftFoot"]).add([0], 0.0, "REPLACE")

    def check_ground(self, joint, up):
        names = [self.mapping[side + joint] for side in ("Left", "Right")]
        for index, name in enumerate(names):
            self.shoes.vertex_groups.new(name=name).add([index], 1.0, "REPLACE")
        bpy.context.view_layer.update()
        rig = inspect_armature(self.arm)
        unfiltered = estimate_rig_ground_y_unity(rig, self.arm, up_axis_blender=up)
        self.assertAlmostEqual(unfiltered, -9.5, places=6)
        ground = estimate_rig_ground_y_unity(rig, self.arm, up_axis_blender=up, foot_bones=names)
        self.assertAlmostEqual(ground, 0.0, places=6)
        fit, _ = calibrate_rig(rig, self.arm, self.mapping, None, None)
        self.assertAlmostEqual(fit.bones["LeftFoot"].axis_length, 0.08, places=6)
        self.assertAlmostEqual(fit.human_scale, fit.body_rest_pos[1], places=6)
        self.assertTrue(0.85 <= fit.human_scale <= 1.0, fit.human_scale)

    def test_foot_weights_exclude_effect(self):
        self.check_ground("Foot", (0, 0, 1))

    def test_toe_weights_on_horizontal_rest(self):
        self.arm.rotation_euler.x = -pi / 2
        self.check_ground("Toes", (0, 1, 0))

    def test_no_positive_foot_weights_uses_all_meshes(self):
        self.shoes.vertex_groups.new(name=self.mapping["Hips"]).add([0, 1], 1.0, "REPLACE")
        bpy.context.view_layer.update()
        rig = inspect_armature(self.arm)
        names = (self.mapping["LeftFoot"], self.mapping["RightFoot"])
        self.assertAlmostEqual(estimate_rig_ground_y_unity(rig, self.arm, foot_bones=names), -9.5)


if __name__ == "__main__":
    dotanim.register()
    try:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(FootWeightedGround)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise AssertionError("Foot-weighted ground tests failed")
    finally:
        dotanim.unregister()
