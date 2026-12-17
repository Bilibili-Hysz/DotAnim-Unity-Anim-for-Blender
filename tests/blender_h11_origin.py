# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic Blender FBX frames and virtual HumanScale fallback checks."""

from dataclasses import replace
from math import pi
from pathlib import Path
import sys
import unittest

import bpy

sys.dont_write_bytecode = True
directory = Path(__file__).resolve().parent
sys.path[:0] = [str(directory.parent), str(directory)]

import dotanim  # noqa: E402
from dotanim.core.humanoid import HUMAN_BONE_PARENTS, HumanDescription, HumanLimit  # noqa: E402
from dotanim.core.math_utils import compose_trs  # noqa: E402
from dotanim.pipeline.humanoid_calibration import calibrate_rig  # noqa: E402
from dotanim.platform.namespace import rig_options  # noqa: E402
from dotanim.platform.rig_inspector import estimate_mesh_origin_y_unity, inspect_armature  # noqa: E402
from test_h11_reference_scale import IDENTITY, calibrate, reference_height, skeleton  # noqa: E402


class MeshOrigin(unittest.TestCase):
    def link(self, data):
        obj = bpy.data.objects.new("Synthetic", data)
        bpy.context.scene.collection.objects.link(obj)
        self.addCleanup(bpy.data.objects.remove, obj, do_unlink=True)
        return obj

    def make_rig(self, *, toes=True):
        rest, self.mapping, _ = skeleton(toes=toes)
        data = bpy.data.armatures.new("Y-up")
        self.addCleanup(bpy.data.armatures.remove, data)
        self.arm = self.link(data)
        bpy.context.view_layer.objects.active = self.arm
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            for name in self.mapping.values():
                bone = data.edit_bones.new(name)
                lateral, height, depth = (row[3] for row in rest[name][:3])
                bone.head = (-lateral, -depth, height)
                bone.tail = bone.head
                bone.tail.y += 0.1
            for human, name in self.mapping.items():
                if parent := HUMAN_BONE_PARENTS[human]:
                    data.edit_bones[name].parent = data.edit_bones[self.mapping[parent]]
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        self.meshes = []
        for height in (-0.4, 0.6, 1.2):
            mesh = bpy.data.meshes.new("Skin")
            self.addCleanup(bpy.data.meshes.remove, mesh)
            mesh.from_pydata([(0, height, 0)], [], [])
            obj = self.link(mesh)
            obj.parent = self.arm
            obj.rotation_euler.x = pi / 2
            obj.vertex_groups.new(name=self.mapping["Hips"]).add([0], 1, "REPLACE")
            obj.modifiers.new("Skin", "ARMATURE").object = self.arm
            self.meshes.append(obj)

    def fit(self, active, **options):
        for mesh in self.meshes:
            mesh.modifiers[0].show_viewport = active
        bpy.context.view_layer.update()
        return calibrate_rig(inspect_armature(self.arm), self.arm, self.mapping, None, None, **options)[0]

    def test_only_scale_changes_with_coincident_frames_and_misleading_vertices(self):
        self.make_rig(toes=False)
        for units in (0.01, 1.0, 100.0):
            self.arm.scale = (units,) * 3
            for translation in ((0, 0, 0), (4, -5, 3)):
                self.arm.location = translation
                for minimum in (-0.4, 0.5):
                    with self.subTest(units=units, translation=translation, minimum=minimum):
                        self.meshes[0].data.vertices[0].co.y = minimum
                        baseline = self.fit(False)
                        fit = self.fit(True)
                        self.assertAlmostEqual(fit.human_scale / units, reference_height((-1, 1), toes=False), delta=2e-5)
                        self.assertNotAlmostEqual(fit.human_scale, baseline.human_scale)
                        self.assertEqual(replace(fit, human_scale=baseline.human_scale), baseline)

    def test_zero_frame_and_profile_precedence(self):
        self.make_rig()
        self.meshes[0].data.vertices[0].co.y = 0.02
        self.assertAlmostEqual(self.fit(True, hydrate_profile=False).human_scale, reference_height((-1, 1)), places=6)
        for mode in ("AUTO_REST", "MANUAL_SNAPSHOT", "EXTERNAL_AVATAR"):
            rig_options(self.arm).calibration_source = mode
            self.assertEqual(self.fit(True), self.fit(False))

    def test_relative_translation_is_not_a_floor_but_joint_translation_is_invariant(self):
        self.make_rig(toes=False)
        self.meshes[0].data.vertices[0].co.y = 0.02
        expected = self.fit(True)
        self.assertNotAlmostEqual(expected.human_scale, self.fit(False).human_scale)
        wrapper = self.link(None)
        self.arm.parent = wrapper
        wrapper.location = (3, -4, 2)
        self.arm.location = (-1, 2, 3)
        self.assertEqual(self.fit(True).human_scale, expected.human_scale)
        for offset in ((0, 0, 0.00753), (0, 0, -0.00753), (0.01, 0, 0), (0, 0, 0.25)):
            with self.subTest(offset=offset):
                for mesh in self.meshes:
                    mesh.location = offset
                fit = self.fit(True)
                self.assertEqual(fit, self.fit(False))
                self.assertNotAlmostEqual(fit.human_scale, expected.human_scale)

    def test_partial_mesh_takes_priority_over_frame_evidence(self):
        self.make_rig(toes=False)
        self.meshes[0].data.vertices[0].co.y = 0.7
        fit = self.fit(True)
        self.assertEqual(fit, self.fit(False))
        for foot in ("LeftFoot", "RightFoot"):
            self.assertAlmostEqual(fit.bones[foot].axis_length, 0.12)

    def test_low_toes_still_support_zero_before_frame_checks(self):
        self.make_rig()
        for mesh in self.meshes:
            mesh.location.z = 0.25
        self.meshes[0].data.vertices[0].co.y = 0.02
        fit = self.fit(True)
        self.assertEqual(fit, self.fit(False))
        self.assertAlmostEqual(fit.human_scale, reference_height((-1, 1)), places=6)
        self.assertAlmostEqual(fit.bones["LeftFoot"].axis_length, 0.12)

    def test_require_agreeing_upright_skins(self):
        self.make_rig()

        def origin():
            bpy.context.view_layer.update()
            return estimate_mesh_origin_y_unity(inspect_armature(self.arm), self.arm, 0.72)

        first, second, third = self.meshes
        third.location.y += 0.00001
        self.assertEqual(origin(), 0.0)
        third.location.y += 0.01
        self.assertIsNone(origin())
        third.location.y = 0.0
        for scale in ((1, 2, 1), (-1, 1, 1)):
            third.scale = scale
            self.assertIsNone(origin())
        third.scale = (1, 1, 1)
        for rotation in ((pi, 0, 0), (0, pi, 0), (pi / 2, 0, 0.1)):
            third.rotation_euler = rotation
            self.assertIsNone(origin())
        third.rotation_euler = (pi / 2, 0, 0)
        self.assertEqual(origin(), 0.0)
        wrapper = self.link(None)
        self.arm.parent = wrapper
        wrapper.rotation_euler.z = 0.3
        self.arm.rotation_euler.z = -0.3
        self.assertIsNone(origin())
        self.arm.parent = None
        self.arm.rotation_euler.z = 0.3
        self.assertIsNone(origin())
        self.arm.rotation_euler.z = 1e-7
        self.assertEqual(origin(), 0.0)
        self.arm.rotation_euler.z = 0.0
        self.arm.scale.x = 1.5
        self.assertIsNone(origin())
        self.arm.scale.x = 1.0
        third.modifiers.clear()
        self.assertEqual(origin(), 0.0)
        original = second.data
        second.data = first.data
        self.assertIsNone(origin())
        second.data = original
        self.assertEqual(origin(), 0.0)
        second.vertex_groups[0].remove([0])
        self.assertIsNone(origin())
        second.vertex_groups[0].add([0], 1, "REPLACE")
        second.modifiers[0].use_vertex_groups = False
        self.assertIsNone(origin())
        second.modifiers.clear()
        self.assertIsNone(origin())
        first.modifiers.clear()
        self.assertIsNone(origin())
        for mesh in self.meshes:
            mesh.parent = None
        self.assertIsNone(origin())

    def test_unsupported_anatomy_and_explicit_inputs(self):
        def unchanged(rig, **options):
            baseline = calibrate(rig, 0.02, **options)
            self.assertEqual(calibrate(rig, 0.02, mesh_origin_y_unity=0.0, **options), baseline)

        rig = skeleton()
        unchanged(rig, ground_y_unity=-0.1)
        unchanged(rig, human_description=HumanDescription(limits={"LeftFoot": HumanLimit(length=0.2)}))
        unchanged(rig, tpose_world_mats_unity=rig[0])
        unchanged(rig, auto_tpose=False)
        for origin in (-0.3, 0.15, 0.00753, -0.00753, float("nan")):
            self.assertEqual(calibrate(rig, 0.02, mesh_origin_y_unity=origin), calibrate(rig, 0.02))
        del rig[1]["Neck"]
        unchanged(rig)
        rig = skeleton()
        rig[2][rig[1]["RightShoulder"]] = rig[1]["Spine"]
        unchanged(rig)
        for joint, height in (("Head", 1.05), ("Hips", 0.1), ("LeftFoot", 0.35), ("RightToes", 0.11)):
            rig = skeleton()
            rig[0][rig[1][joint]] = compose_trs((0.1, height, 0), IDENTITY, (1, 1, 1))
            unchanged(rig)


if __name__ == "__main__":
    dotanim.register()
    try:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(MeshOrigin)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise AssertionError("Mesh origin tests failed")
    finally:
        dotanim.unregister()
