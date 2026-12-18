# SPDX-License-Identifier: GPL-3.0-or-later
"""Shoulder-only Humanoid playback and source fidelity without a clavicle."""

from pathlib import Path
import sys
import unittest

import bpy
from mathutils import Quaternion

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blender_dotanim_e2e_test import ClipOperators, setUpModule  # noqa: E402, F401
from dotanim.core.codec import parse_anim_file, write_anim_file  # noqa: E402
from dotanim.core.evaluator import evaluate_curve  # noqa: E402
from dotanim.core.humanoid.muscle_solver import muscle_quat_to_dof_angles  # noqa: E402
from dotanim.core.ir import AnimClipIR, ClipSettings, ClipType, FloatTrack, Keyframe  # noqa: E402
from dotanim.core.math_utils import blender_quat_to_unity  # noqa: E402
from dotanim.pipeline.humanoid_calibration import calibrate_rig  # noqa: E402
from dotanim.pipeline.options import ExportOptions, ImportOptions  # noqa: E402
from dotanim.pipeline.service import export_anim_file, import_anim_file  # noqa: E402
from dotanim.pipeline.source_fidelity import clear_source_fidelity, load_humanoid_source_fidelity  # noqa: E402
from dotanim.platform.action_io import active_action_slot  # noqa: E402
from dotanim.platform.rig_inspector import inspect_armature  # noqa: E402
from dotanim.state.rig_profile import set_stored_bone_map  # noqa: E402


class ShoulderPlayback(ClipOperators):
    def setUp(self):
        super().setUp()
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            bones = self.arm.data.edit_bones
            arm = bones.new("LeftUpperArm")
            arm.parent = bones["Spine"]
            arm.head, arm.tail = (0.2, 0, 1.8), (0.5, 0, 1.8)
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        set_stored_bone_map(self.arm, {name: name for name in ("Hips", "Spine", "LeftUpperArm")})
        self.arm.dotanim_settings.auto_tpose = False
        bpy.context.view_layer.update()
        self.upper = self.arm.pose.bones["LeftUpperArm"]

        # Separate knots exercise the union of both shoulder channels on the arm.
        tracks = [
            FloatTrack("", "Left Shoulder Down-Up", 95, [Keyframe(0.25, 0), Keyframe(0.5, 1), Keyframe(1, -1)]),
            FloatTrack("", "Left Shoulder Front-Back", 95, [Keyframe(0, 0), Keyframe(0.25, 1), Keyframe(0.5, 0)]),
        ]
        clip = AnimClipIR("Shoulder", ClipType.HUMANOID, 24, float_tracks=tracks, settings=ClipSettings(stop_time=1))
        self.source = self.directory / "Shoulder.anim"
        write_anim_file(clip, self.source)
        result = import_anim_file(self.source, self.arm, scene_fps=24, options=ImportOptions(use_clip_fps=True))
        self.action = result.action
        self.addCleanup(bpy.data.actions.remove, self.action)
        self.slot = active_action_slot(self.arm)

    def test_angles_and_passthrough(self):
        fit, _ = calibrate_rig(inspect_armature(self.arm), self.arm, None, None, False)
        post = Quaternion(fit.bones["LeftUpperArm"].post_q)
        self.scene.frame_set(1)
        neutral = self.upper.rotation_quaternion.copy()
        for frame, front_back, down_up in ((7, 28.125, 0), (13, 0, 15), (25, 0, -9)):
            with self.subTest(frame=frame):
                self.scene.frame_set(frame)
                delta = neutral.rotation_difference(self.upper.rotation_quaternion)
                swing = post.inverted() @ Quaternion(blender_quat_to_unity(delta)) @ post
                twist, y, z = muscle_quat_to_dof_angles(tuple(swing))
                self.assertAlmostEqual(twist, 0, places=4)
                self.assertAlmostEqual(-y, front_back, places=4)  # Left front-back has sign -1.
                self.assertAlmostEqual(z, down_up, places=4)

        snapshot = load_humanoid_source_fidelity(self.action, self.slot)
        tracks = snapshot["groups"]["bone:LeftUpperArm"]["tracks"]
        self.assertEqual({t.attribute for t in tracks}, {"Left Shoulder Down-Up", "Left Shoulder Front-Back"})
        target = self.directory / "unchanged.anim"
        export_anim_file(self.action, self.arm, target, options=ExportOptions())
        self.assertEqual(target.read_bytes(), self.source.read_bytes())

    def check_resolved_arm(self, expected_down_up):
        target = self.directory / "resolved.anim"
        export_anim_file(self.action, self.arm, target, options=ExportOptions())
        tracks = {t.attribute: t.keyframes for t in parse_anim_file(target).float_tracks}
        self.assertFalse(any(name.startswith("Left Shoulder ") for name in tracks))
        self.assertAlmostEqual(evaluate_curve(tracks["Left Arm Front-Back"], 0.25), 0.28125, places=5)
        self.assertAlmostEqual(evaluate_curve(tracks["Left Arm Down-Up"], 0.5), expected_down_up, places=5)
        self.assertAlmostEqual(evaluate_curve(tracks["Left Arm Down-Up"], 1), -0.15, places=5)

    def test_arm_edit_invalidates_shoulder_tracks(self):
        self.scene.frame_set(25)
        lowered = self.upper.rotation_quaternion.copy()
        self.scene.frame_set(13)
        self.upper.rotation_quaternion = lowered
        self.assertTrue(self.upper.keyframe_insert(data_path="rotation_quaternion", frame=13))
        self.check_resolved_arm(-0.15)

    def test_cleared_snapshot_recovers_arm_muscles(self):
        self.assertTrue(clear_source_fidelity(self.action, self.slot))
        self.check_resolved_arm(0.15)


if __name__ == "__main__":
    suite = unittest.TestSuite([
        ShoulderPlayback("test_angles_and_passthrough"),
        ShoulderPlayback("test_arm_edit_invalidates_shoulder_tracks"),
        ShoulderPlayback("test_cleared_snapshot_recovers_arm_muscles"),
    ])
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise AssertionError("Shoulder folding tests failed")
