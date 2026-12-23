# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end Blender integration tests for opt-in Unity Activation Tracks (Blender 4.2–5.3+)."""

import math
from pathlib import Path
import sys
import tomllib
import unittest

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_dotanim_e2e_test as e2e
import dotanim
from dotanim.core.codec import parse_anim_file, write_anim_file
from dotanim.core.codec.yaml_bindings import ACTIVATION_BINDING_HASH, make_activation_float_track
from dotanim.core.ir import AnimClipIR, ClipType, FloatTrack, Keyframe, TransformTrack
from dotanim.pipeline.activation_tracks import ACTIVATION_DATA_PATH, ACTIVATION_PROP
from dotanim.pipeline.clip_inspector import inspect_rig_clip
from dotanim.pipeline.clip_switcher import delete_rig_action, switch_rig_action
from dotanim.pipeline.export_planner import ExportBlockedError, inspect_export_plan
from dotanim.pipeline.options import ExportOptions, ImportOptions
from dotanim.pipeline.service import export_anim_file, import_anim_file, quick_reexport_action
from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves, set_fcurve_constant_keys, slot_channelbag
from dotanim.platform.blend_schema import ACTIVATION_PATHS
from dotanim.platform.clip_properties import get_clip_property


def setUpModule():
    e2e.setUpModule()
    dotanim.register()
    unittest.addModuleCleanup(dotanim.unregister)


def _make_mesh(test_case, name, *, parent=None, armature=None, shapekeys=()):
    mesh_data = bpy.data.meshes.new(name)
    mesh_data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    obj = test_case.object(name, mesh_data)
    if parent is not None:
        obj.parent = parent
    if armature is not None:
        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = armature
    if shapekeys:
        obj.shape_key_add(name="Basis")
        for key_name in shapekeys:
            obj.shape_key_add(name=key_name)
    return obj


def _find_activation_fcurve(obj):
    action = obj.animation_data.action if obj.animation_data else None
    slot = active_action_slot(obj)
    if action is None:
        return None
    for curve in iter_slot_fcurves(action, slot):
        if curve.data_path == ACTIVATION_DATA_PATH and curve.array_index == 0:
            return curve
    return None


class ActivationTracksBlenderTests(unittest.TestCase):
    object = e2e.ClipOperators.object

    def setUp(self):
        e2e.ClipOperators.setUp(self)
        self.avatar_root = self.object("ManukaRoot", None)
        self.arm.parent = self.avatar_root
        self.bun = _make_mesh(
            self, "Manuka_hair_bun", parent=self.avatar_root, armature=self.arm, shapekeys=("Default hair",)
        )
        self.ribbon = _make_mesh(
            self, "Manuka_hair_ribbon", parent=self.avatar_root, armature=self.arm
        )

    def _write_clip(self, name, clip):
        path = self.directory / name
        write_anim_file(clip, path)
        return path

    def test_default_off_preserves_v180_behavior(self):
        clip = AnimClipIR(
            "HairRibbon",
            ClipType.GENERIC,
            60.0,
            float_tracks=[make_activation_float_track("Manuka_hair_ribbon", ((0.0, 0.0), (0.5, 1.0)))],
        )
        path = self._write_clip("ribbon_default.anim", clip)
        result = import_anim_file(path, self.arm, scene_fps=60.0, options=ImportOptions())
        slot = active_action_slot(self.arm)
        self.assertNotIn(ACTIVATION_PROP, self.ribbon)
        self.assertIsNone(get_clip_property(result.action, slot, ACTIVATION_PATHS))
        self.assertIsNone(_find_activation_fcurve(self.ribbon))
        # Exporting with default OFF still preserves opaque m_IsActive untouched.
        out = self.directory / "ribbon_default_out.anim"
        export_anim_file(result.action, self.arm, out, options=ExportOptions(), scene=self.scene)
        parsed = parse_anim_file(out)
        self.assertEqual(len(parsed.float_tracks), 1)
        self.assertEqual(parsed.float_tracks[0].attribute, "m_IsActive")

    def test_armature_activation_round_trip_switching_and_deletion(self):
        # 1. Activation + BlendShape clip (Bun.anim pattern)
        bun_clip = AnimClipIR(
            "Bun",
            ClipType.GENERIC,
            60.0,
            float_tracks=[
                make_activation_float_track("Manuka_hair_bun", ((0.0, 1.0), (0.5, 0.0))),
                FloatTrack("Manuka_hair_bun", "blendShape.Default hair", 137, [Keyframe(0.0, 100.0), Keyframe(0.5, 0.0)]),
            ],
        )
        bun_path = self._write_clip("Bun.anim", bun_clip)
        res_bun = import_anim_file(
            bun_path, self.arm, scene_fps=60.0, options=ImportOptions(include_activation_tracks=True), scene=self.scene
        )
        # Strict timeline-only contract: no hide_viewport/hide_render mutation, no drivers.
        self.assertIn(ACTIVATION_PROP, self.bun)
        self.assertEqual(self.bun[ACTIVATION_PROP], 1)
        self.assertFalse(self.bun.hide_viewport)
        self.assertFalse(self.bun.hide_render)
        self.assertFalse(self.bun.animation_data and self.bun.animation_data.drivers)
        curve = _find_activation_fcurve(self.bun)
        self.assertIsNotNone(curve)
        self.assertEqual(len(curve.keyframe_points), 2)
        self.assertTrue(all(kp.interpolation == "CONSTANT" for kp in curve.keyframe_points))

        # Edit binary state and keyframe timing (0 at f1, 1 at f16, 0 at f46)
        bag = slot_channelbag(self.bun.animation_data.action, active_action_slot(self.bun))
        set_fcurve_constant_keys(bag, ACTIVATION_DATA_PATH, 0, [(1.0, 0.0), (16.0, 1.0), (46.0, 0.0)])

        # Export Plan allows overwrite when include_activation_tracks=True
        plan = inspect_export_plan(
            res_bun.action, self.arm, bun_path, options=ExportOptions(include_activation_tracks=True), scene=self.scene
        )
        self.assertTrue(plan.can_overwrite, plan.blockers)

        # Quick Re-Export overwrites linked source cleanly!
        quick_reexport_action(
            res_bun.action,
            self.arm,
            options=ExportOptions(include_activation_tracks=True),
            scene=self.scene,
            allow_overwrite_conflict=True,
        )
        exported_text = bun_path.read_text(encoding="utf-8")
        self.assertIn(f"attribute: {ACTIVATION_BINDING_HASH}", exported_text)
        reparsed = parse_anim_file(bun_path)
        by_attr = {t.attribute: t for t in reparsed.float_tracks}
        self.assertIn("m_IsActive", by_attr)
        self.assertIn("blendShape.Default hair", by_attr)
        act_keys = by_attr["m_IsActive"].keyframes
        self.assertEqual([(round(k.time, 4), k.value) for k in act_keys], [(0.0, 0.0), (0.25, 1.0), (0.75, 0.0)])
        self.assertTrue(all(math.isinf(k.in_slope) and math.isinf(k.out_slope) and k.tangent_mode == 103 for k in act_keys))

        # 2. Activation-ONLY clip (Hair ribbon.anim pattern)
        ribbon_clip = AnimClipIR(
            "HairRibbon",
            ClipType.GENERIC,
            60.0,
            float_tracks=[make_activation_float_track("Manuka_hair_ribbon", ((0.0, 0.0), (1.0, 1.0)))],
        )
        ribbon_path = self._write_clip("HairRibbon.anim", ribbon_clip)
        res_ribbon = import_anim_file(
            ribbon_path, self.arm, scene_fps=60.0, options=ImportOptions(include_activation_tracks=True), scene=self.scene
        )
        self.assertIsNotNone(_find_activation_fcurve(self.ribbon))
        # Previous clip's activation child (bun) was detached on import switch!
        self.assertIsNone(_find_activation_fcurve(self.bun))

        # Clip Inspector summarizes activations cleanly
        summary = inspect_rig_clip(self.arm, res_ribbon.action, scene_fps=60.0, force=True)
        self.assertEqual(len(summary.activations), 1)
        self.assertEqual(summary.activations[0].path, "Manuka_hair_ribbon")
        self.assertEqual(summary.activations[0].object_name, "Manuka_hair_ribbon")
        self.assertEqual(summary.activations[0].keyframe_count, 2)

        # Clip Switcher resets pose AND switches child activation bindings cleanly!
        pose_bone = self.arm.pose.bones[0]
        pose_bone.location = (0.5, 0.2, -0.1)
        switch_rig_action(self.arm, res_bun.action, scene=self.scene)
        self.assertAlmostEqual(pose_bone.location.length, 0.0, places=5)
        self.assertIsNotNone(_find_activation_fcurve(self.bun))
        self.assertIsNone(_find_activation_fcurve(self.ribbon))

        # Clip deletion detaches child activation bindings and deletes cleanly with no false other users!
        removed = delete_rig_action(self.arm, res_bun.action, scene=self.scene)
        self.assertTrue(removed)
        self.assertIsNone(_find_activation_fcurve(self.bun))

    def test_prefab_hierarchy_activation_and_same_path_component_isolation(self):
        root = self.object("PrefabRoot", None)
        child = _make_mesh(self, "PropMesh", parent=root)

        # Case A: Hierarchy transform + m_IsActive only -> clean import, edit, plan, overwrite!
        t_track = TransformTrack("PropMesh", position=([Keyframe(0.0, 0.0), Keyframe(1.0, 2.0)], [Keyframe(0.0, 0.0), Keyframe(1.0, 0.0)], [Keyframe(0.0, 0.0), Keyframe(1.0, 0.0)]))
        a_track = make_activation_float_track("PropMesh", ((0.0, 0.0), (1.0, 1.0)))
        clip_a = AnimClipIR("PrefabToggle", ClipType.GENERIC, 60.0, transform_tracks=[t_track], float_tracks=[a_track])
        path_a = self._write_clip("prefab_toggle.anim", clip_a)
        res_a = import_anim_file(
            path_a, root, scene_fps=60.0, options=ImportOptions(include_activation_tracks=True), scene=self.scene
        )
        bag = slot_channelbag(child.animation_data.action, active_action_slot(child))
        set_fcurve_constant_keys(bag, ACTIVATION_DATA_PATH, 0, [(1.0, 1.0), (31.0, 0.0)])
        plan_a = inspect_export_plan(
            res_a.action, root, path_a, options=ExportOptions(include_activation_tracks=True), scene=self.scene
        )
        self.assertTrue(plan_a.can_overwrite, plan_a.blockers)
        quick_reexport_action(
            res_a.action, root, options=ExportOptions(include_activation_tracks=True), scene=self.scene, allow_overwrite_conflict=True
        )
        reparsed_a = parse_anim_file(path_a)
        self.assertEqual(len(reparsed_a.transform_tracks), 1)
        self.assertEqual([(round(k.time, 4), k.value) for k in reparsed_a.float_tracks[0].keyframes], [(0.0, 1.0), (0.5, 0.0)])

        # Case B: Same child path ALSO has m_Enabled -> m_Enabled NEVER leaked and overwrite STILL blocked!
        clip_b = AnimClipIR(
            "PrefabWithEnabled",
            ClipType.GENERIC,
            60.0,
            transform_tracks=[t_track],
            float_tracks=[a_track, FloatTrack("PropMesh", "m_Enabled", 23, [Keyframe(0.0, 1.0), Keyframe(1.0, 0.0)])],
        )
        path_b = self._write_clip("prefab_enabled.anim", clip_b)
        res_b = import_anim_file(
            path_b, root, scene_fps=60.0, options=ImportOptions(include_activation_tracks=True), scene=self.scene
        )
        plan_b = inspect_export_plan(
            res_b.action, root, path_b, options=ExportOptions(include_activation_tracks=True), scene=self.scene
        )
        self.assertFalse(plan_b.can_overwrite)
        self.assertIn("m_Enabled", plan_b.all_blocked_sections)
        copy_b = self.directory / "prefab_enabled_copy.anim"
        export_anim_file(
            res_b.action, root, copy_b, options=ExportOptions(include_activation_tracks=True), scene=self.scene
        )
        parsed_copy = parse_anim_file(copy_b)
        self.assertEqual([t.attribute for t in parsed_copy.float_tracks], ["m_IsActive"])

    def test_frame_range_crop_preserves_sparse_binary_steps(self):
        clip = AnimClipIR(
            "CropAct",
            ClipType.GENERIC,
            60.0,
            float_tracks=[make_activation_float_track("Manuka_hair_bun", ((0.0, 0.0), (0.5, 1.0), (1.0, 0.0), (1.5, 1.0)))],
        )
        path = self._write_clip("crop_act.anim", clip)
        res = import_anim_file(
            path, self.arm, scene_fps=60.0, options=ImportOptions(include_activation_tracks=True), scene=self.scene
        )
        self.scene.frame_start = 16  # t = 0.25s
        self.scene.frame_end = 76    # t = 1.25s
        out = self.directory / "crop_act_out.anim"
        export_anim_file(
            res.action,
            self.arm,
            out,
            options=ExportOptions(frame_range_mode="SCENE", zero_origin=True, include_activation_tracks=True),
            scene=self.scene,
        )
        parsed = parse_anim_file(out)
        keys = parsed.float_tracks[0].keyframes
        self.assertEqual([(round(k.time, 4), k.value) for k in keys], [(0.0, 0.0), (0.25, 1.0), (0.75, 0.0)])
        self.assertTrue(all(math.isinf(k.in_slope) and math.isinf(k.out_slope) and k.tangent_mode == 103 for k in keys))

    def test_fail_closed_guards_sourceless_nonbinary_linear_driver_modifier_and_disabled(self):
        # 1. Sourceless creation blocked: manually animating _dotanim_unity_active emits ZERO m_IsActive tracks!
        fresh = bpy.data.actions.new("FreshNoSource")
        self.arm.animation_data_create().action = fresh
        self.arm[ACTIVATION_PROP] = 1
        bag = slot_channelbag(fresh, active_action_slot(self.arm))
        if bag is None:
            from dotanim.platform.action_io import ensure_slot_channelbag
            slot, bag = ensure_slot_channelbag(fresh, "OBJECT", self.arm.name)
            if hasattr(self.arm.animation_data, "action_slot"):
                self.arm.animation_data.action_slot = slot
        set_fcurve_constant_keys(bag, ACTIVATION_DATA_PATH, 0, [(1.0, 1.0), (31.0, 0.0)])
        out_fresh = self.directory / "fresh.anim"
        export_anim_file(fresh, self.arm, out_fresh, options=ExportOptions(include_activation_tracks=True), scene=self.scene)
        self.assertEqual(parse_anim_file(out_fresh).float_tracks, [])

        # Import a real activation clip to test validation guards on edits.
        clip = AnimClipIR(
            "Guarded",
            ClipType.GENERIC,
            60.0,
            float_tracks=[
                make_activation_float_track("Manuka_hair_bun", ((0.0, 0.0), (0.5, 1.0))),
                FloatTrack("Manuka_hair_bun", "material._Color.a", 137, [Keyframe(0.0, 1.0)]),
            ],
        )
        path = self._write_clip("guarded.anim", clip)
        res = import_anim_file(
            path, self.arm, scene_fps=60.0, options=ImportOptions(include_activation_tracks=True), scene=self.scene
        )
        curve = _find_activation_fcurve(self.bun)
        self.assertIsNotNone(curve)

        # 2. Exporting bridged clip with include_activation_tracks=False blocks source overwrite & warns in Plan!
        plan_off = inspect_export_plan(
            res.action, self.arm, path, options=ExportOptions(include_activation_tracks=False), scene=self.scene
        )
        self.assertFalse(plan_off.can_overwrite)
        self.assertTrue(any("Unity Activation Tracks" in w for w in plan_off.warnings))
        with self.assertRaises(ExportBlockedError):
            export_anim_file(
                res.action, self.arm, path, options=ExportOptions(include_activation_tracks=False), scene=self.scene
            )

        # 3. Non-binary value (0.5) raises ValueError
        curve.keyframe_points[1].co.y = 0.5
        curve.update()
        with self.assertRaisesRegex(ValueError, "binary 0/1"):
            export_anim_file(
                res.action, self.arm, self.directory / "bad_val.anim",
                options=ExportOptions(include_activation_tracks=True), scene=self.scene,
            )

        # 4. LINEAR transition between 0 and 1 raises ValueError
        curve.keyframe_points[1].co.y = 1.0
        curve.keyframe_points[0].interpolation = "LINEAR"
        curve.update()
        with self.assertRaisesRegex(ValueError, "CONSTANT"):
            export_anim_file(
                res.action, self.arm, self.directory / "bad_interp.anim",
                options=ExportOptions(include_activation_tracks=True), scene=self.scene,
            )
        curve.keyframe_points[0].interpolation = "CONSTANT"
        curve.update()

        # 5. F-Curve modifier rejected
        mod = curve.modifiers.new("NOISE")
        with self.assertRaisesRegex(ValueError, "F-Curve modifiers"):
            export_anim_file(
                res.action, self.arm, self.directory / "bad_mod.anim",
                options=ExportOptions(include_activation_tracks=True), scene=self.scene,
            )
        curve.modifiers.remove(mod)

        # 6. Driver rejected
        drv = self.bun.driver_add(ACTIVATION_DATA_PATH)
        drv.driver.expression = "1"
        with self.assertRaisesRegex(ValueError, "drivers"):
            export_anim_file(
                res.action, self.arm, self.directory / "bad_drv.anim",
                options=ExportOptions(include_activation_tracks=True), scene=self.scene,
            )
        self.bun.driver_remove(ACTIVATION_DATA_PATH)

        # 7. Manifest has Game Engine tag
        manifest_path = Path(__file__).resolve().parents[1] / "dotanim" / "blender_manifest.toml"
        with manifest_path.open("rb") as handle:
            self.assertIn("Game Engine", tomllib.load(handle)["tags"])


if __name__ == "__main__":
    result = unittest.main(argv=[__file__], verbosity=2, exit=False)
    sys.exit(0 if result.result.wasSuccessful() else 1)
