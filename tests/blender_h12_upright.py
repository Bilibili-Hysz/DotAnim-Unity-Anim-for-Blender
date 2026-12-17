# SPDX-License-Identifier: GPL-3.0-or-later
"""Static Z-up skin frames corroborate virtual scale, not sole height or pose."""

from dataclasses import replace
from math import pi
from pathlib import Path
import sys
import unittest

import bpy
from mathutils import Matrix

sys.dont_write_bytecode = True
directory = Path(__file__).resolve().parent
sys.path[:0] = [str(directory.parent), str(directory)]

import dotanim  # noqa: E402
from blender_h11_origin import MeshOrigin  # noqa: E402
from dotanim.platform.rig_inspector import estimate_mesh_origin_y_unity, inspect_armature  # noqa: E402
from test_h11_reference_scale import reference_height  # noqa: E402


class UprightSkins(unittest.TestCase):
    link = MeshOrigin.link
    fit = MeshOrigin.fit

    def make_upright(self, *, toes=False):
        MeshOrigin.make_rig(self, toes=toes)
        for mesh in self.meshes:
            mesh.rotation_euler.zero()
            vertex = mesh.data.vertices[0]
            vertex.co = (0, 0, vertex.co.y)

    def origin(self):
        bpy.context.view_layer.update()
        return estimate_mesh_origin_y_unity(inspect_armature(self.arm), self.arm, 0.72)

    def test_identity_and_fbx_roundoff_only_change_virtual_scale(self):
        self.make_upright()
        self.assertEqual(self.origin(), 0.0)
        self.assertIsNone(inspect_armature(self.arm).humanoid_basis)
        self.assertTrue(all(mesh.matrix_world.is_identity for mesh in self.meshes))
        wrapper = self.link(None)
        self.arm.parent = wrapper
        for angle in (0.0, 2e-6):
            for mesh in self.meshes:
                mesh.rotation_euler = (angle, -angle, angle)
            for units in (1.0, 0.01, 100.0):
                self.arm.scale = (units,) * 3
                for translation in ((0, 0, 0), (4, -5, 3)):
                    wrapper.location = translation
                    for minimum in (-0.4, 0.5):
                        with self.subTest(angle=angle, units=units, translation=translation, minimum=minimum):
                            self.meshes[0].data.vertices[0].co.z = minimum
                            baseline = self.fit(False)
                            fit = self.fit(True)
                            expected = reference_height((-1, 1), toes=False)
                            self.assertAlmostEqual(fit.human_scale / units, expected, delta=2e-5)
                            self.assertNotAlmostEqual(fit.human_scale, baseline.human_scale)
                            self.assertEqual(replace(fit, human_scale=baseline.human_scale), baseline)

    def test_high_rest_ankles_disable_only_z_up_evidence(self):
        self.make_upright()
        self.arm.location = (4, -5, 3)
        self.arm.scale = (0.5,) * 3
        for heights in ((0.16, 0.12), (0.12, 0.16), (0.16, 0.16)):
            with self.subTest(heights=heights):
                bpy.ops.object.mode_set(mode="EDIT")
                try:
                    for foot, height in zip(("LeftFoot", "RightFoot"), heights):
                        bone = self.arm.data.edit_bones[self.mapping[foot]]
                        bone.head.z = bone.tail.z = height
                finally:
                    bpy.ops.object.mode_set(mode="OBJECT")
                baseline = self.fit(False)
                self.assertEqual(self.fit(True), baseline)
                self.assertEqual(self.origin(), 0.0)

        for mesh in self.meshes:
            mesh.rotation_euler.x = pi / 2
            vertex = mesh.data.vertices[0]
            vertex.co = (0, vertex.co.z, 0)
        baseline = self.fit(False)
        fit = self.fit(True)
        self.assertNotAlmostEqual(fit.human_scale, baseline.human_scale)
        self.assertEqual(replace(fit, human_scale=baseline.human_scale), baseline)

    def test_positive_sole_and_animated_rig(self):
        self.make_upright(toes=True)
        self.meshes[0].data.vertices[0].co.z = 0.02
        hips = self.arm.pose.bones[self.mapping["Hips"]]
        hips.location.z = 0.35
        hips.keyframe_insert("location", frame=1)
        self.addCleanup(bpy.data.actions.remove, self.arm.animation_data.action)
        baseline = self.fit(False)
        fit = self.fit(True)
        self.assertAlmostEqual(fit.human_scale, reference_height((-1, 1)), places=6)
        self.assertNotAlmostEqual(fit.human_scale, baseline.human_scale)
        for foot in ("LeftFoot", "RightFoot"):
            self.assertAlmostEqual(fit.bones[foot].axis_length, 0.10, places=6)
            self.assertEqual(fit.bones[foot], baseline.bones[foot])

    def test_no_mixed_frames_or_arbitrary_heading(self):
        self.make_upright()
        for mesh in self.meshes:
            mesh.rotation_euler.x = pi / 2
            self.assertIsNone(self.origin())
            mesh.rotation_euler.zero()
        for rotation in ((0, 0, 0.0001), (0, 0, pi), (pi, 0, 0), (0.1, 0.1, 0)):
            with self.subTest(rotation=rotation):
                for mesh in self.meshes:
                    mesh.rotation_euler = rotation
                self.assertIsNone(self.origin())
        for mesh in self.meshes:
            mesh.rotation_euler.zero()
        self.meshes[-1].rotation_euler.z = 0.3
        self.assertIsNone(self.origin())
        self.assertEqual(self.fit(False), self.fit(True))

    def test_offsets_and_invalid_transforms(self):
        self.make_upright()
        first, second, third = self.meshes
        first.location.z = 0.00005
        self.assertEqual(self.origin(), 0.0)
        second.location.z = -0.00005
        self.assertIsNone(self.origin())
        for offset in ((0.01, 0, 0), (0, 0, -0.00753), (0, 0, 0.00753)):
            for mesh in self.meshes:
                mesh.location = offset
            self.assertIsNone(self.origin())
            self.assertEqual(self.fit(False), self.fit(True))
        for mesh in self.meshes:
            mesh.location.zero()
        for scale in ((1, 2, 1), (-1, 1, 1), (0, 0, 0)):
            third.scale = scale
            self.assertIsNone(self.origin())
        third.scale = (1, 1, 1)
        for shear in (5e-6, float("nan"), float("inf")):
            inverse = Matrix.Identity(4)
            inverse[0][1] = shear
            third.matrix_parent_inverse = inverse
            self.assertIsNone(self.origin())
        third.matrix_parent_inverse.identity()
        self.assertEqual(self.origin(), 0.0)
        wrapper = self.link(None)
        third.parent = wrapper
        wrapper.rotation_euler.z = 0.3
        third.rotation_euler.z = -0.3
        self.assertIsNone(self.origin())

    def test_require_independent_active_weighted_skins(self):
        self.make_upright()
        first, second, third = self.meshes
        third.modifiers[0].show_viewport = False
        self.assertEqual(self.origin(), 0.0)
        original = second.data
        second.data = first.data
        self.assertIsNone(self.origin())
        second.data = original
        second.vertex_groups[0].remove([0])
        self.assertIsNone(self.origin())
        second.vertex_groups[0].add([0], 1, "REPLACE")
        self.assertEqual(self.origin(), 0.0)
        second.modifiers[0].use_vertex_groups = False
        self.assertIsNone(self.origin())
        second.modifiers.clear()
        self.assertIsNone(self.origin())

    def test_static_mesh_and_wrappers_only(self):
        self.make_upright()
        mesh = self.meshes[-1]
        parent = self.link(None)
        wrapper = self.link(None)
        mesh.parent = parent
        parent.parent = self.arm
        self.arm.parent = wrapper
        for obj in (mesh, parent, wrapper):
            with self.subTest(obj=obj.name):
                self.assertEqual(self.origin(), 0.0)
                constraint = obj.constraints.new("LIMIT_LOCATION")
                self.assertIsNone(self.origin())
                obj.constraints.remove(constraint)
                obj.driver_add("location", 0).driver.expression = "0.0"
                self.assertIsNone(self.origin())
                obj.driver_remove("location", 0)
                obj.keyframe_insert("location", frame=1)
                self.assertIsNone(self.origin())
                self.assertEqual(self.fit(False), self.fit(True))
                animation = obj.animation_data
                action = animation.action
                self.addCleanup(bpy.data.actions.remove, action)
                animation.action = None
                animation.nla_tracks.new().strips.new("Motion", 1, action)
                self.assertIsNone(self.origin())
                obj.animation_data_clear()
        self.assertEqual(self.origin(), 0.0)
        constraint = self.arm.constraints.new("LIMIT_LOCATION")
        self.assertIsNone(self.origin())
        self.arm.constraints.remove(constraint)
        self.arm.driver_add("location", 0).driver.expression = "0.0"
        self.assertIsNone(self.origin())
        self.arm.driver_remove("location", 0)
        mesh.constraints.new("LIMIT_LOCATION")
        for skin in self.meshes:
            skin.rotation_euler.x = pi / 2
        self.assertEqual(self.origin(), 0.0)


if __name__ == "__main__":
    dotanim.register()
    try:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(UprightSkins)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise AssertionError("Upright skin tests failed")
    finally:
        dotanim.unregister()
