# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with Blender --background --factory-startup --python-exit-code 1 --python."""

from math import pi
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import bpy
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import blender_v18_hierarchy_camera as hierarchy
from dotanim.core.codec import parse_anim_file, write_anim_file
from dotanim.core.evaluator import LOOP, PING_PONG
from dotanim.core.humanoid.bone_mapper import auto_map_humanoid_bones, validate_bone_map
from dotanim.core.ir import AnimClipIR, FloatTrack, Keyframe, TransformTrack
from dotanim.pipeline import humanoid_pipeline as human
from dotanim.pipeline.clip_inspector import visible_rig_action_mask
from dotanim.pipeline.curve_infinity import CLAMPED, apply_curve_infinity
from dotanim.pipeline.generic_pipeline import export_generic_clip, import_generic_clip
from dotanim.pipeline.options import ExportOptions
from dotanim.pipeline.service import export_anim_file, quick_reexport_action
from dotanim.platform import action_io

setUpModule = hierarchy.setUpModule


def position(path, value):
    return TransformTrack(path, position=hierarchy.channels((value, 0, 0), (value, 1, 0)))


def positions(clip):
    return {t.path: t.position[0][0].value for t in clip.transform_tracks}


class BlindFixes(unittest.TestCase):
    setUp = hierarchy.Hierarchy.setUp
    obj = hierarchy.Hierarchy.obj
    load = hierarchy.Hierarchy.load

    def quick(self, action, root, mode="AUTO"):
        quick_reexport_action(action, root, options=ExportOptions(evaluation_mode=mode))
        return parse_anim_file(self.source)

    def test_exact_before_leaf_across_vector_and_scalar_tracks(self):
        root = self.obj("Root")
        lens = self.obj("Lens", parent=self.obj("B", parent=root))
        for scalar in (False, True):
            self.source = self.directory / f"Exact{scalar}.anim"
            clip = AnimClipIR("Exact", transform_tracks=[position("A/Lens", 10)])
            if scalar:
                clip.float_tracks.append(FloatTrack("B/Lens", "m_LocalPosition.x", 4, [Keyframe(0, 20)]))
            else:
                clip.transform_tracks.append(position("B/Lens", 20))
            action = self.load(root, clip)
            self.scene.frame_set(1)
            self.assertAlmostEqual(lens.location.x, -20)
            self.assertEqual(positions(self.quick(action, root)), {"A/Lens": 10, "B/Lens": 20})

    def test_leaf_path_survives_direct_visual_and_repeated_sync(self):
        root = self.obj("Root")
        self.obj("Lens", parent=self.obj("B", parent=root))
        action = self.load(root, AnimClipIR("Alias", transform_tracks=[position("A/Lens", 10)]))
        self.assertEqual(positions(export_generic_clip(action, root)), {"B/Lens": 10})
        for mode in ("FCURVE", "DEPSGRAPH"):
            self.assertEqual(positions(self.quick(action, root, mode)), {"A/Lens": 10})

    def test_shared_shapes_preserve_both_bindings_in_either_order(self):
        root = self.obj("Root")
        data = bpy.data.meshes.new("Shared")
        data.from_pydata([(0, 0, 0)], [], [])
        first = self.obj("A", data, root)
        self.obj("Z", data, root)
        first.shape_key_add(name="Basis")
        first.shape_key_add(name="Smile")
        tracks = [FloatTrack(path, "blendShape.Smile", 137, [Keyframe(0, v)]) for path, v in (("Z", 40), ("A", 20))]
        for ordered in (tracks, tracks[::-1]):
            self.source = self.directory / f"Smile{ordered[0].path}.anim"
            action = self.load(root, AnimClipIR("Smile", float_tracks=ordered))
            for sampled in (False, True):
                if sampled:
                    keys = data.shape_keys
                    (curve,) = action_io.iter_slot_fcurves(
                        keys.animation_data.action, action_io.active_action_slot(keys)
                    )
                    modifier = curve.modifiers.new("GENERATOR")
                    modifier.use_additive = True
                    modifier.coefficients = (0, 0)
                output = self.quick(action, root)
                self.assertEqual(len(output.float_tracks), 2)
                self.assertEqual({t.path: round(t.keyframes[0].value) for t in output.float_tracks}, {"Z": 40, "A": 20})

    def test_armature_protects_camera_and_allows_opaque_round_trip(self):
        rig = self.obj("Rig", bpy.data.armatures.new("Rig"))
        opaque = FloatTrack("Hat", "m_IsActive", 1, [Keyframe(0, 1)])
        action = self.load(rig, AnimClipIR("Opaque", transform_tracks=[position("", 2)], float_tracks=[opaque]))
        self.assertEqual(self.quick(action, rig).float_tracks, [opaque])
        for path, attribute, class_id in (
            ("", "field of view", 20),
            ("Other", "m_IsActive", 1),
            ("Hat", "m_IsActive", 1),
        ):
            target = self.directory / "Protected.anim"
            write_anim_file(
                AnimClipIR("Camera", float_tracks=[FloatTrack(path, attribute, class_id, [Keyframe(0, 55)])]), target
            )
            original = target.read_bytes()
            with self.assertRaisesRegex(ValueError, attribute):
                export_anim_file(action, rig, target, options=ExportOptions())
            self.assertEqual(target.read_bytes(), original)

    def test_published_live_child_cannot_disappear(self):
        root = self.obj("Root")
        action = self.load(root, AnimClipIR("New", transform_tracks=[position("", 2)]))
        child = self.obj("Live", parent=root)
        child.location.x = 3
        child.keyframe_insert("location", frame=1)
        self.assertEqual(positions(self.quick(action, root))["Live"], -3)
        original = self.source.read_bytes()
        child.parent = None
        with self.assertRaisesRegex(ValueError, "Missing object: Live"):
            self.quick(action, root)
        child.parent = root
        action_io.clear_action_binding(child)
        with self.assertRaisesRegex(ValueError, "Missing object: Live"):
            self.quick(action, root)
        self.assertEqual(self.source.read_bytes(), original)

    def test_dual_rotation_blocks_overwrite_and_discloses_copy(self):
        root = self.obj("Root")
        track = hierarchy.transform("")
        track.euler = hierarchy.channels((0, 0, 0), (360, 0, 0))
        action = self.load(root, AnimClipIR("Dual", transform_tracks=[track]))
        original = self.source.read_bytes()
        self.assertIn("dual rotation/euler curves", parse_anim_file(self.source).overwrite_blockers)
        with self.assertRaisesRegex(ValueError, "dual rotation/euler"):
            self.quick(action, root)
        self.assertEqual(self.source.read_bytes(), original)
        result = export_anim_file(action, root, self.directory / "Copy.anim", options=ExportOptions())
        self.assertIn("dual rotation/euler", " ".join(result.warnings))

    def test_equal_knots_distinct_muscle_infinity(self):
        rig = self.obj("Torso", bpy.data.armatures.new("Torso"))
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="EDIT")
        parent = None
        names = ("Hips", "Spine", "Head")
        for i, name in enumerate(names):
            bone = rig.data.edit_bones.new(name)
            bone.head, bone.tail = (0, 0, i), (0, 0, i + 1)
            bone.parent = parent
            parent = bone
        bpy.ops.object.mode_set(mode="OBJECT")
        for name in names[1:]:
            bone = rig.pose.bones[name]
            bone.rotation_mode = "XYZ"
            for frame in (1, 25):
                bone.rotation_euler.x = frame / 100
                bone.keyframe_insert("rotation_euler", index=0, frame=frame)
        action = rig.animation_data.action
        for curve in action_io.iter_slot_fcurves(action, action_io.active_action_slot(rig)):
            if "Spine" in curve.data_path:
                apply_curve_infinity(curve, (LOOP, LOOP))
        output = human.export_humanoid_clip(
            action,
            rig,
            bone_map={name: name for name in names},
            evaluation_mode="FCURVE",
            auto_tpose=False,
        )
        for name, expected in (("Spine", (LOOP, LOOP)), ("Head", CLAMPED)):
            modes = {(t.pre_infinity, t.post_infinity) for t in output.float_tracks if t.attribute.startswith(name)}
            self.assertEqual(modes, {expected})

    def test_mmd_sibling_and_serial_torsos(self):
        for center in ("センター", "腰", "Center"):
            parents = {center: None, "下半身": center, "上半身": center, "左足": "下半身", "右足": "下半身"}
            self.assertEqual(auto_map_humanoid_bones(parents)["Hips"], "下半身")
            mapping = auto_map_humanoid_bones(parents, parent_map=parents)
            self.assertEqual(mapping["Hips"], center)
            self.assertFalse(validate_bone_map(mapping, parents, parent_map=parents)[1])
            parents["上半身"] = "下半身"
            self.assertEqual(auto_map_humanoid_bones(parents, parent_map=parents)["Hips"], "下半身")

    def test_unrelated_constraints_and_visual_cycles(self):
        root = self.obj("Root")
        camera = self.obj("Lens", bpy.data.cameras.new("Lens"), root)
        sibling = self.obj("Other", parent=root)
        track = position("Lens", 1)
        track.section_meta["position"] = (LOOP, PING_PONG, 4)
        action = self.load(root, AnimClipIR("Cycle", transform_tracks=[track]))
        camera.constraints.new("COPY_LOCATION").mute = True
        sibling.constraints.new("COPY_LOCATION").target = root
        direct = export_generic_clip(action, root, evaluation_mode="FCURVE").transform_tracks[0]
        for mode in ("AUTO", "DEPSGRAPH"):
            output = export_generic_clip(action, root, evaluation_mode=mode)
            lens = next(t for t in output.transform_tracks if t.path == "Lens")
            self.assertEqual(lens.curve_meta("position")[:2], (LOOP, PING_PONG))
            if mode == "AUTO":
                self.assertEqual(lens, direct)

    def test_visual_signed_scale_and_residual_rotation(self):
        root = self.obj("Root")
        camera = self.obj("Lens", bpy.data.cameras.new("Scale"), root)
        camera.rotation_euler = (0.1, 0.2, 0.3)
        camera.scale = (-1, 2, 3)
        camera.keyframe_insert("scale", frame=1)
        root.keyframe_insert("location", frame=1)
        action = root.animation_data.action

        def sample():
            clip = export_generic_clip(action, root, evaluation_mode="DEPSGRAPH")
            return next(t for t in clip.transform_tracks if t.path == "Lens")

        track = sample()
        self.assertIsNone(track.rotation)
        for axis, expected in zip(track.scale, (-1, 2, 3), strict=True):
            self.assertAlmostEqual(axis[0].value, expected, places=5)
        camera.matrix_parent_inverse = Matrix.Rotation(0.4, 4, "Y")
        self.assertIsNotNone(sample().rotation)

    def test_twelve_continuous_camera_turns(self):
        camera = self.obj("Lens", bpy.data.cameras.new("Spin"))
        camera.rotation_mode = "XYZ"
        spin = [Keyframe(0, 0, out_slope=360), Keyframe(12, 4320, in_slope=360)]
        zero = [Keyframe(0, 0), Keyframe(12, 0)]
        track = TransformTrack("", euler=(zero, spin, zero))
        import_generic_clip(AnimClipIR("Spin", transform_tracks=[track]), camera, fps=24)
        angles = []
        for frame in range(1, 290, 3):
            self.scene.frame_set(frame)
            angles.append(camera.rotation_euler.z)
        self.assertAlmostEqual(abs(angles[-1] - angles[0]), 24 * pi, places=4)
        for first, last in zip(angles, angles[1:]):
            self.assertAlmostEqual(abs(last - first), pi / 4, places=4)

    def test_unbound_hierarchy_is_not_a_rig_clip(self):
        camera = self.obj("Lens", bpy.data.cameras.new("Lens"))
        rig = self.obj("Rig", bpy.data.armatures.new("Rig"))
        action = import_generic_clip(AnimClipIR("Pan", transform_tracks=[position("", 1)]), camera, assign=False)
        self.assertIsNone(action_io.find_action_slot(action, rig, "OBJECT"))
        self.assertEqual(visible_rig_action_mask(rig, [action]), [False])
        ordinary = bpy.data.actions.new("Root motion")
        _, bag = action_io.ensure_slot_channelbag(ordinary, "OBJECT", "Unassigned")
        action_io.write_fcurve_bezier_bulk(bag, "location", 0, [])
        self.assertIsNotNone(action_io.find_action_slot(ordinary, rig, "OBJECT"))
        pose = bpy.data.actions.new("Bone motion")
        _, bag = action_io.ensure_slot_channelbag(pose, "OBJECT", camera.name)
        action_io.write_fcurve_bezier_bulk(bag, 'pose.bones["Hips"].location', 0, [])
        self.assertIsNone(action_io.find_action_slot(pose, camera, "OBJECT"))

    def test_bounded_inspector_details(self):
        rig = self.obj("Rig", bpy.data.armatures.new("Rig"))
        settings = rig.dotanim_settings
        settings.show_armature_detail = settings.show_blendshape_detail = True
        rows = tuple(
            SimpleNamespace(name=str(i), mesh_name="Face", key_name=str(i), min_value=0, max_value=1, muted=False)
            for i in range(100)
        )
        summary = SimpleNamespace(
            has_root_transform=False,
            bones=rows,
            unmatched_transforms=(),
            blendshapes=rows,
            unmatched_blendshapes=(),
            muted_meshes=set(),
        )
        layout = hierarchy.RecordingLayout()
        hierarchy.panels._draw_armature(layout, settings, summary)
        hierarchy.panels._draw_blendshapes(layout, settings, summary)
        self.assertEqual(layout.operators.count("dotanim.focus_animated_bone"), 64)
        self.assertEqual(layout.operators.count("dotanim.focus_shapekey"), 64)
        self.assertEqual(layout.labels.count("… +36"), 2)

    def test_inactive_camera_ignores_and_restores_live_action(self):
        camera = self.obj("Lens", bpy.data.cameras.new("Inactive"))
        camera.location.x = 2
        camera.keyframe_insert("location", index=0, frame=1)
        inactive = camera.animation_data.action
        action_io.clear_action_binding(camera)
        camera.location.y = 9
        camera.keyframe_insert("location", index=1, frame=1)
        camera.delta_location.z = 8
        camera.keyframe_insert("delta_location", index=2, frame=1)
        active = camera.animation_data.action
        self.scene.frame_set(1)
        before = tuple(camera.location)
        for mode in ("AUTO", "FCURVE", "DEPSGRAPH"):
            (track,) = export_generic_clip(inactive, camera, evaluation_mode=mode).transform_tracks
            self.assertEqual(tuple(axis[0].value for axis in track.position), (-2, 0, 0))
            self.assertEqual(camera.animation_data.action, active)
            self.assertEqual(tuple(camera.location), before)
            self.assertEqual(camera.delta_location.z, 8)


if __name__ == "__main__":
    if not unittest.main(argv=[__file__], verbosity=2, exit=False).result.wasSuccessful():
        sys.exit(1)
