# SPDX-License-Identifier: GPL-3.0-or-later
"""FBX-style horizontal Edit rest with upright and flat Hips animation."""

from math import dist, pi
from pathlib import Path
import sys
import unittest

import bpy
from mathutils import Quaternion, Vector

sys.dont_write_bytecode = True
directory = Path(__file__).resolve().parent
sys.path[:0] = [str(directory.parent), str(directory)]

import dotanim  # noqa: E402
from dotanim.core.humanoid import HUMAN_BONE_PARENTS  # noqa: E402
from dotanim.core.math_utils import quat_dot  # noqa: E402
from dotanim.pipeline.humanoid_calibration import calibrate_rig  # noqa: E402
from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip, import_humanoid_clip  # noqa: E402
from dotanim.platform.namespace import rig_options  # noqa: E402
from dotanim.platform.rig_inspector import (  # noqa: E402
    estimate_rig_ground_y_unity,
    inspect_armature,
    save_pose_matrices,
)
from test_h11_reference_scale import IDENTITY, reference_height, skeleton  # noqa: E402


class HorizontalRest(unittest.TestCase):
    def link(self, name, data):
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        self.addCleanup(bpy.data.objects.remove, obj, do_unlink=True)
        return obj

    def make_rig(self, directions=(0, 0)):
        scene = bpy.context.scene
        self.addCleanup(scene.frame_set, scene.frame_current)
        scene.frame_set(1)
        wrapper = self.link("Avatar_Root", None)
        wrapper.rotation_euler.x = pi / 2
        wrapper.scale = (0.01,) * 3
        data = bpy.data.armatures.new("Armature")
        self.addCleanup(bpy.data.armatures.remove, data)
        self.arm = self.link("Armature", data)
        self.arm.parent = wrapper
        self.arm.rotation_euler.x = -pi / 2
        rest, self.mapping, _ = skeleton(directions, units=100.0)
        bpy.context.view_layer.objects.active = self.arm
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            for name in self.mapping.values():
                x, y, z = (row[3] for row in rest[name][:3])
                bone = data.edit_bones.new(name)
                bone.head = (-x, y, z)
                bone.tail = (-x, y + 5, z)
            for human, name in self.mapping.items():
                if parent := HUMAN_BONE_PARENTS[human]:
                    data.edit_bones[name].parent = data.edit_bones[self.mapping[parent]]
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        mesh = bpy.data.meshes.new("Shoes")
        self.addCleanup(bpy.data.meshes.remove, mesh)
        mesh.from_pydata([(-10, 0, -10), (10, 0, -10), (10, 0, 10), (-10, 0, 10)], [], [(0, 1, 2, 3)])
        self.shoes = self.link("Shoes", mesh)
        self.shoes.parent = self.arm
        bpy.context.view_layer.update()
        self.assertAlmostEqual(inspect_armature(self.arm).humanoid_unit_scale, 0.01, places=7)

    def fit(self):
        bpy.context.view_layer.update()
        return calibrate_rig(inspect_armature(self.arm), self.arm, self.mapping, None, None)[0]

    def geometry(self):
        return (
            {bone.name: bone.matrix_local.copy() for bone in self.arm.data.bones},
            self.arm.matrix_world.copy(), self.shoes.matrix_world.copy(), self.shoes.data,
            [tuple(vertex.co) for vertex in self.shoes.data.vertices],
        )

    def test_ground_and_upright_fit(self):
        self.make_rig()
        before = self.geometry()
        rig = inspect_armature(self.arm)
        self.assertAlmostEqual(estimate_rig_ground_y_unity(rig, self.arm), -0.1, places=6)
        ground = estimate_rig_ground_y_unity(rig, self.arm, up_axis_blender=(0, 1, 0))
        self.assertAlmostEqual(ground, 0.0, places=6)
        fit = self.fit()
        self.assertAlmostEqual(fit.human_scale, reference_height((0, 0)), places=6)
        self.assertAlmostEqual(abs(fit.body_rest_q[0]), 1.0, places=6)
        self.assertAlmostEqual(fit.bones["LeftFoot"].axis_length, 0.12, places=6)
        leg = fit.bones["LeftUpperLeg"]
        self.assertAlmostEqual(abs(quat_dot(leg.tpose_local_q, leg.rest_local_q)), 1.0, places=6)
        self.assertEqual(self.geometry(), before)
        # A two-millimetre sole offset is within the snap fraction of the upright hip height.
        self.shoes.location.y = 0.2
        self.assertAlmostEqual(self.fit().bones["LeftFoot"].axis_length, 0.12, places=6)

    def test_snapshot_and_auto_rest(self):
        self.make_rig((-1, -1))
        before = self.geometry()
        settings = rig_options(self.arm)
        virtual = self.fit().bones["LeftUpperArm"]
        self.assertLess(abs(quat_dot(virtual.rest_local_q, virtual.tpose_local_q)), 0.999)
        settings.calibration_source = "AUTO_REST"
        fit = self.fit()
        self.assertAlmostEqual(abs(fit.body_rest_q[0]), 1.0, places=6)
        self.assertAlmostEqual(fit.bones["LeftFoot"].axis_length, 0.12, places=6)
        arm = fit.bones["LeftUpperArm"]
        self.assertAlmostEqual(abs(quat_dot(arm.rest_local_q, arm.tpose_local_q)), 1.0, places=6)
        save_pose_matrices(settings.tpose_snapshot, self.arm.pose.bones, "matrix")
        settings.calibration_source = "MANUAL_SNAPSHOT"
        manual = self.fit()
        flat = Quaternion((1, 0, 0), -pi / 2)
        self.assertAlmostEqual(abs(quat_dot(manual.body_rest_q, flat)), 1.0, places=6)
        self.assertAlmostEqual(abs(quat_dot(manual.hips_tpose_q, manual.hips_rest_rot_unity)), 1.0, places=6)
        self.assertEqual(self.geometry(), before)

    def world_pose(self, frame):
        bpy.context.scene.frame_set(frame)
        return {bone.name: self.arm.matrix_world @ bone.matrix for bone in self.arm.pose.bones}

    def roundtrip(self, standing):
        self.make_rig()
        before = self.geometry()
        hips = self.arm.pose.bones[self.mapping["Hips"]]
        hips.rotation_mode = "QUATERNION"
        turn = Quaternion((1, 0, 0), pi / 2 if standing else 0.0)
        origin = hips.bone.head_local.copy()
        for frame, travel in ((1, 0), (2, 100), (3, 200)):
            hips.rotation_quaternion = turn
            hips.location = turn @ origin - origin + Vector((0, -travel, 0))
            hips.keyframe_insert("rotation_quaternion", frame=frame)
            hips.keyframe_insert("location", frame=frame)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        expected = {frame: self.world_pose(frame) for frame in (1, 2, 3)}
        clips = {}
        for mode in ("FCURVE", "DEPSGRAPH"):
            clips[mode] = export_humanoid_clip(
                action, self.arm, bone_map=self.mapping, evaluation_mode=mode,
                include_extra_transforms=False, include_blendshapes=False,
            )
            self.assertEqual(self.geometry(), before)
        for mode, clip in clips.items():
            with self.subTest(mode=mode):
                tracks = {track.attribute: track.keyframes for track in clip.float_tracks}
                root_q = tuple(tracks["RootQ." + axis][0].value for axis in "wxyz")
                expected_q = IDENTITY if standing else Quaternion((1, 0, 0), -pi / 2)
                self.assertAlmostEqual(abs(quat_dot(root_q, expected_q)), 1.0, places=6)
                if standing:
                    self.assertAlmostEqual(tracks["RootT.y"][0].value, 1.0, places=5)
                keys = tracks["RootT.z"]
                self.assertAlmostEqual((keys[-1].value - keys[0].value) * reference_height((0, 0)), 2.0, places=5)
                imported = import_humanoid_clip(clip, self.arm, bone_map=self.mapping)
                self.addCleanup(bpy.data.actions.remove, imported)
                self.assertEqual(self.arm.animation_data.action, imported)
                for frame, pose in expected.items():
                    actual = self.world_pose(frame)
                    for name, matrix in pose.items():
                        self.assertLess(dist(actual[name].translation, matrix.translation), 1e-5, (frame, name))
                        for axis, reference in zip(actual[name].to_3x3().normalized().col,
                                                   matrix.to_3x3().normalized().col, strict=True):
                            self.assertLess(dist(axis, reference), 1e-5, (frame, name))
                self.assertEqual(self.geometry(), before)

    def test_standing_roundtrip(self):
        self.roundtrip(True)

    def test_flat_roundtrip(self):
        self.roundtrip(False)


if __name__ == "__main__":
    dotanim.register()
    try:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(HorizontalRest)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise AssertionError("Horizontal rest tests failed")
    finally:
        dotanim.unregister()
