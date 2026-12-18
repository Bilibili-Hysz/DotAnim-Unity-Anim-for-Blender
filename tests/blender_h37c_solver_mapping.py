# SPDX-License-Identifier: GPL-3.0-or-later
"""Live H37-C Humanoid import, calibration, mapping and skin eligibility."""

from math import radians
from pathlib import Path
import sys
import unittest

import bpy

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blender_dotanim_e2e_test import ClipOperators, setUpModule  # noqa: E402, F401
from dotanim.core.codec import parse_anim_file, write_anim_file  # noqa: E402
from dotanim.core.evaluator import evaluate_curve  # noqa: E402
from dotanim.core.humanoid import HUMAN_BONE_PARENTS  # noqa: E402
from dotanim.core.humanoid.bone_mapper import auto_map_humanoid_bones  # noqa: E402
from dotanim.core.ir import AnimClipIR, ClipSettings, ClipType, FloatTrack, Keyframe  # noqa: E402
from dotanim.pipeline.humanoid_calibration import calibrate_rig  # noqa: E402
from dotanim.pipeline.options import ExportOptions, ImportOptions  # noqa: E402
from dotanim.pipeline.service import export_anim_file, import_anim_file  # noqa: E402
from dotanim.pipeline.source_fidelity import clear_source_fidelity, load_humanoid_source_fidelity  # noqa: E402
from dotanim.platform.action_io import active_action_slot  # noqa: E402
from dotanim.platform.rig_inspector import estimate_rig_ground_y_unity, inspect_armature  # noqa: E402
from dotanim.state.rig_profile import set_stored_bone_map  # noqa: E402
from test_h11_reference_scale import skeleton  # noqa: E402
from test_h37c_solver_mapping import error_deg  # noqa: E402


class SolverMapping(ClipOperators):
    def setUp(self):
        super().setUp()
        rest, names, _ = skeleton((0, 0))
        self.mapping = {name: name for name in names}
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            bones = self.arm.data.edit_bones
            for name, rig in names.items():
                x, y, z = (row[3] for row in rest[rig][:3])
                bone = bones.get(name) or bones.new(name)
                bone.head, bone.tail = (-x, -z, y), (-x, -z, y + 0.05)
            for name in names:
                if parent := HUMAN_BONE_PARENTS[name]:
                    bones[name].parent = bones[parent]
            parent = bones["LeftHand"]
            for index in range(1, 4):
                bone = bones.new(f"Spring{index}")
                bone.parent = parent
                bone.head, bone.tail = parent.tail, (0.7, 0, 1.55 + index * 0.05)
                parent = bone
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()

    def test_upright_yaw(self):
        for yaw in (0, 90, 180, 270):
            self.arm.rotation_euler.z = radians(yaw)
            bpy.context.view_layer.update()
            fit, _ = calibrate_rig(inspect_armature(self.arm), self.arm, self.mapping, None, True)
            for name in ("LeftShoulder", "LeftUpperArm"):
                bone = fit.bones[name]
                self.assertLess(error_deg(bone.tpose_local_q, bone.rest_local_q), 1e-6, (yaw, name))

    def test_spring_chain(self):
        rig = inspect_armature(self.arm)
        parents = {name: bone.parent_name for name, bone in rig.bones.items()}
        self.assertEqual(parents["Spring3"], "Spring2")
        mapping = auto_map_humanoid_bones(rig.bones, parent_map=parents)
        self.assertEqual(mapping["LeftHand"], "LeftHand")
        self.assertFalse(any(name.startswith("LeftRing") for name in mapping))

    def sole(self, height, target):
        mesh = bpy.data.meshes.new("Sole")
        self.addCleanup(bpy.data.meshes.remove, mesh)
        mesh.from_pydata([(0, 0, height)], [], [])
        obj = self.object("Sole", mesh)
        obj.parent = self.arm
        if target:
            obj.modifiers.new("Skin", "ARMATURE").object = target
        obj.vertex_groups.new(name="LeftFoot").add([0], 1.0, "REPLACE")
        return obj

    def test_ground_eligibility(self):
        mapping = {name: name for name in ("Hips", "LeftFoot")}
        other = self.object("Foreign", self.arm.data)
        self.sole(0, self.arm)
        for case in ("hidden_disabled", "hidden", "disabled", "foreign", "no_groups", "parent_only"):
            with self.subTest(case=case):
                target = other if case == "foreign" else self.arm
                mesh = self.sole(-0.4, None if case == "parent_only" else target)
                if "disabled" in case:
                    mesh.modifiers[0].show_viewport = False
                if "hidden" in case:
                    mesh.hide_viewport = True
                if case == "no_groups":
                    mesh.modifiers[0].use_vertex_groups = False
                bpy.context.view_layer.update()
                rig = inspect_armature(self.arm)
                ground = estimate_rig_ground_y_unity(rig, self.arm, foot_bones=["LeftFoot"])
                self.assertEqual(ground, 0.0)
                fit, _ = calibrate_rig(rig, self.arm, mapping, None, None)
                self.assertEqual(fit.human_scale, 1.0)

    def test_spine_import_export(self):
        for name in ("Chest", "UpperChest"):
            del self.mapping[name]
        set_stored_bone_map(self.arm, self.mapping)
        self.arm.dotanim_settings.auto_tpose = False
        tracks = [
            FloatTrack("", "Spine Front-Back", 95, [Keyframe(0.5, 0), Keyframe(1, 1)]),
            FloatTrack("", "Chest Front-Back", 95, [Keyframe(0, 0), Keyframe(0.25, 1), Keyframe(0.5, 0), Keyframe(1, 1)]),
            FloatTrack("", "UpperChest Front-Back", 95, [Keyframe(0.25, 0), Keyframe(0.5, 1), Keyframe(1, 1)]),
        ]
        clip = AnimClipIR("Torso", ClipType.HUMANOID, 24, float_tracks=tracks, settings=ClipSettings(stop_time=1))
        source = self.directory / "Torso.anim"
        write_anim_file(clip, source)
        action = import_anim_file(source, self.arm, scene_fps=24, options=ImportOptions(use_clip_fps=True)).action
        self.addCleanup(bpy.data.actions.remove, action)
        self.scene.frame_set(1)
        spine = self.arm.pose.bones["Spine"]
        neutral = spine.rotation_quaternion.copy()
        for frame, angle in ((7, 40), (13, 20), (25, 100)):
            self.scene.frame_set(frame)
            self.assertAlmostEqual(error_deg(neutral, spine.rotation_quaternion), angle, places=4)
        slot = active_action_slot(self.arm)
        snapshot = load_humanoid_source_fidelity(action, slot)
        saved = snapshot["groups"]["bone:Spine"]["tracks"]
        self.assertEqual({t.attribute for t in saved}, {t.attribute for t in tracks})
        target = self.directory / "unchanged.anim"
        export_anim_file(action, self.arm, target, options=ExportOptions())
        self.assertEqual(target.read_bytes(), source.read_bytes())
        self.assertTrue(clear_source_fidelity(action, slot))
        resolved = self.directory / "resolved.anim"
        export_anim_file(action, self.arm, resolved, options=ExportOptions())
        curves = {t.attribute: t.keyframes for t in parse_anim_file(resolved).float_tracks}
        for time, value in ((0.25, 1), (0.5, 0.5), (1, 2.5)):
            self.assertAlmostEqual(evaluate_curve(curves["Spine Front-Back"], time), value, places=5)


if __name__ == "__main__":
    suite = unittest.TestSuite(SolverMapping("test_" + name) for name in (
        "upright_yaw", "spring_chain", "ground_eligibility", "spine_import_export",
    ))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise AssertionError("H37-C solver and mapping tests failed")
