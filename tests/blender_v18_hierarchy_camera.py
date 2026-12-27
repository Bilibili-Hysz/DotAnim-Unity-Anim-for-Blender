# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with Blender --background --factory-startup --python-exit-code 1 --python."""

from math import pi
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bpy
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "dotanim").is_dir())))
sys.path.insert(0, str(Path(sys.path[0]) / "tests"))
from blender_dotanim_e2e_test import RecordingLayout
import dotanim
from dotanim.core.codec import parse_anim_file, write_anim_file
from dotanim.core.evaluator import evaluate_curve
from dotanim.core.ir import AnimClipIR, AnimEvent, ClipType, FloatTrack, Keyframe, TransformTrack
from dotanim.core.math_utils import CAMERA_LOCAL_OFFSET_MAT4, compose_trs, unity_euler_to_quat
from dotanim.pipeline.clip_switcher import delete_rig_action, switch_rig_action
from dotanim.pipeline.generic_pipeline import export_generic_clip, import_generic_clip
from dotanim.pipeline.options import ExportBuildContext, ExportOptions, ImportOptions
from dotanim.pipeline.service import export_anim_file, import_anim_file, quick_reexport_action
from dotanim.platform.action_io import active_action_slot, companion_actions, supports_slotted_actions
from dotanim.ui import common, panels

BASIS = Matrix(((-1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))


def setUpModule():
    dotanim.register()
    unittest.addModuleCleanup(dotanim.unregister)
    temp = unittest.enterModuleContext(TemporaryDirectory())
    unittest.enterModuleContext(patch.object(bpy.utils, "extension_path_user", return_value=temp))


def properties(obj):
    return {key: value.to_dict() if hasattr(value, "to_dict") else value for key, value in obj.items()}


def channels(start, end):
    return tuple([Keyframe(0, a), Keyframe(1, b)] for a, b in zip(start, end, strict=True))


def transform(path, i=0):
    a = unity_euler_to_quat(0, i * 10, 0)
    b = unity_euler_to_quat(i * 4, 90 - i * 11, i * 5)
    return TransformTrack(
        path,
        position=channels((1, i, 0), (i, -1, 2)),
        rotation=channels((*a[1:], a[0]), (*b[1:], b[0])),
        scale=channels((1, 1, 1), (1.2, 0.9, 1.4)),
    )


def matrix(track, time):
    pos, quat, scale = [
        tuple(evaluate_curve(axis, time) for axis in group) for group in (track.position, track.rotation, track.scale)
    ]
    return Matrix(compose_trs(pos, (quat[3], *quat[:3]), scale))


class Hierarchy(unittest.TestCase):
    def setUp(self):
        self.scene = bpy.context.scene
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.directory / "Unity.anim"

    def obj(self, name, data=None, parent=None):
        obj = bpy.data.objects.new(name, data)
        self.scene.collection.objects.link(obj)
        obj.parent = parent
        self.addCleanup(bpy.data.objects.remove, obj, do_unlink=True)
        return obj

    def load(self, root, clip):
        write_anim_file(clip, self.source)
        return import_anim_file(self.source, root, scene_fps=24, options=ImportOptions()).action

    def assertMatrix(self, a, b):
        self.assertLess(max(abs(a[i][j] - b[i][j]) for i in range(4) for j in range(4)), 1e-4)

    def verify(self, clip, original):
        tracks = {t.path: t for t in clip.transform_tracks}
        self.assertEqual(set(tracks), {t.path for t in original.transform_tracks})
        for track in original.transform_tracks:
            for time in (0, 0.5, 1):
                self.assertMatrix(matrix(tracks[track.path], time), matrix(track, time))

    def test_camera_and_protected_component(self):
        camera = self.obj("Solo", bpy.data.cameras.new("Solo"))
        lens = camera.data.lens
        clip = AnimClipIR(
            "Pan",
            transform_tracks=[transform("")],
            float_tracks=[
                FloatTrack("", "field of view", 20, [Keyframe(0, 55), Keyframe(1, 40)]),
            ],
        )
        action = self.load(camera, clip)
        original = self.source.read_bytes()
        for frame, forward, right in [(1, (0, -1, 0), (-1, 0, 0)), (25, (-1, 0, 0), (0, 1, 0))]:
            self.scene.frame_set(frame)
            rotation = camera.matrix_world.to_quaternion()
            for axis, ref in [((0, 0, -1), forward), ((0, 1, 0), (0, 0, 1)), ((1, 0, 0), right)]:
                self.assertLess((rotation @ Vector(axis) - Vector(ref)).length, 1e-4)
            self.assertEqual(camera.data.lens, lens)
            self.assertIsNone(camera.data.animation_data)
        with self.assertRaisesRegex(ValueError, "field of view"):
            quick_reexport_action(action, camera, options=ExportOptions())
        copy = self.directory / "Copy.anim"
        result = export_anim_file(action, camera, copy, options=ExportOptions())
        self.assertIn("field of view", " ".join(result.warnings))
        self.assertFalse(parse_anim_file(copy).float_tracks)
        self.verify(parse_anim_file(copy), clip)
        with self.assertRaisesRegex(ValueError, "field of view"):
            export_anim_file(action, camera, self.source, options=ExportOptions())
        self.assertEqual(self.source.read_bytes(), original)

    def test_prefab_switch_and_round_trip(self):
        root = self.obj("RootEmpty")
        mid = self.obj("MidEmpty", parent=root)
        data = bpy.data.meshes.new("ChildMesh")
        data.from_pydata([(0, 0, 0)], [], [])
        mesh = self.obj("ChildMesh", data, mid)
        mesh.shape_key_add(name="Basis")
        smile = mesh.shape_key_add(name="Smile")
        camera = self.obj("ChildCamera", bpy.data.cameras.new("Lens"), mid)
        camera.rotation_mode = "QUATERNION"
        mesh.delta_location = (0.25, 0, 0)
        mid.matrix_parent_inverse = Matrix.Translation((1, 2, 3)) @ Matrix.Rotation(0.28, 4, "Z")
        paths = {"": root, mid.name: mid, "MidEmpty/ChildMesh": mesh, "MidEmpty/ChildCamera": camera}
        clip = AnimClipIR(
            "Prefab",
            ClipType.LEGACY,
            transform_tracks=[transform(p, i) for i, p in enumerate(paths)],
            float_tracks=[
                FloatTrack("MidEmpty/ChildMesh", "blendShape.Smile", 137, [Keyframe(0, 15), Keyframe(1, 90)])
            ],
            events=[AnimEvent(0.5, "Marker")],
        )
        action = self.load(root, clip)
        self.assertEqual(len(companion_actions(action)), 0 if supports_slotted_actions() else 4)
        for obj in (*paths.values(), data.shape_keys):
            self.assertIsNotNone(active_action_slot(obj))
            if supports_slotted_actions():
                self.assertEqual(obj.animation_data.action, action)
        for time in (0, 1):
            self.scene.frame_set(1 + 24 * time)
            worlds = {}
            for track in clip.transform_tracks:
                obj = paths[track.path]
                worlds[obj] = worlds.get(obj.parent, Matrix.Identity(4)) @ matrix(track, time)
                expected = BASIS @ worlds[obj] @ BASIS.transposed()
                if obj == camera:
                    expected @= Matrix(CAMERA_LOCAL_OFFSET_MAT4)
                self.assertMatrix(obj.matrix_world, expected)
            self.assertAlmostEqual(smile.value, (0.15, 0.90)[time], places=5)
        for mode in ("AUTO", "DEPSGRAPH"):
            copy = self.directory / f"{mode}.anim"
            export_anim_file(action, root, copy, options=ExportOptions(evaluation_mode=mode), update_source_link=False)
            output = parse_anim_file(copy)
            self.assertEqual(output.clip_type, ClipType.LEGACY)
            self.verify(output, clip)
            self.assertEqual(output.events[0].function_name, "Marker")
            (shape,) = output.float_tracks
            self.assertEqual((shape.path, shape.attribute), ("MidEmpty/ChildMesh", "blendShape.Smile"))
            for i, expected in enumerate((15, 90)):
                self.assertAlmostEqual(evaluate_curve(shape.keyframes, i), expected, delta=1e-4)
        self.assertTrue(quick_reexport_action(action, root, options=ExportOptions()).backup_saved)
        other = import_generic_clip(AnimClipIR("Static", transform_tracks=[transform("")]), root)
        self.assertIsNone(mid.animation_data.action)
        switch_rig_action(root, action, scene=self.scene)
        self.assertIsNotNone(active_action_slot(mid))
        self.assertIsNotNone(active_action_slot(data.shape_keys))
        self.assertTrue(delete_rig_action(root, action, scene=self.scene))
        self.assertIsNone(mid.animation_data.action)
        self.assertIn(other.name, bpy.data.actions)

    def test_scalar_camera_parent_and_independent_action(self):
        root = self.obj("ParentCamera", bpy.data.cameras.new("ParentLens"))
        child = self.obj("Prop", parent=root)
        other = self.obj("Independent", parent=root)
        other.location.x = 2
        other.keyframe_insert(data_path="location", frame=1)
        clip = AnimClipIR(
            "Scalar",
            float_tracks=[
                FloatTrack("Foreign/Prop", "m_LocalPosition.z", 4, [Keyframe(0, 3)]),
                FloatTrack("Foreign/Prop", "m_LocalScale.y", 4, [Keyframe(0, 2)]),
            ],
        )
        action = import_generic_clip(clip, root)
        self.scene.frame_set(1)
        self.assertAlmostEqual(child.location.z, -3)
        tracks = {t.path: t for t in export_generic_clip(action, root).transform_tracks}
        self.assertAlmostEqual(tracks["Prop"].position[2][0].value, 3)
        self.assertAlmostEqual(tracks["Prop"].scale[1][0].value, 2)
        self.assertAlmostEqual(tracks["Independent"].position[0][0].value, 2)

    def test_unassigned_action_and_passthrough(self):
        root = self.obj("Unassigned")
        camera = self.obj("Orbit", bpy.data.cameras.new("Orbit"), root)
        clip = AnimClipIR(
            "Unassigned",
            transform_tracks=[transform("Orbit"), transform("Absent/Light")],
            float_tracks=[FloatTrack("Missing", "blendShape.Smile", 137, [Keyframe(0, 20)])],
        )
        action = import_generic_clip(clip, root, assign=False)
        for obj in (root, camera):
            self.assertIsNone(obj.animation_data)
        for mode in ("FCURVE", "DEPSGRAPH"):
            ctx = ExportBuildContext()
            exported = export_generic_clip(action, root, evaluation_mode=mode, context=ctx)
            self.verify(exported, clip)
            self.assertEqual(exported.float_tracks, clip.float_tracks)
            self.assertEqual(len(ctx.passthrough_sections), 4)
            for obj in (root, camera):
                self.assertIsNone(obj.animation_data)

    def test_euler_scalar_and_delta(self):
        root = self.obj("Euler", bpy.data.cameras.new("Euler"))
        root.delta_rotation_euler.x = 0.25
        root.delta_scale = (2, 3, 1)
        clip = AnimClipIR(
            "Euler",
            float_tracks=[
                FloatTrack("", "localEulerAnglesRaw." + axis, 4, [Keyframe(0, 0), Keyframe(1, value)])
                for axis, value in zip("xyz", (28, -42, 7), strict=True)
            ],
        )
        clip.float_tracks.append(FloatTrack("", "m_LocalScale.y", 4, [Keyframe(0, 4), Keyframe(1, 6)]))
        action = import_generic_clip(clip, root)
        self.assertEqual(root.rotation_mode, "XYZ")
        self.scene.frame_set(61)
        self.assertAlmostEqual(root.scale.y, 2, delta=1e-4)
        for mode in ("FCURVE", "DEPSGRAPH"):
            (result,) = export_generic_clip(action, root, evaluation_mode=mode).transform_tracks
            quat = tuple(keys[-1].value for keys in result.rotation)
            expected = unity_euler_to_quat(28, -42, 7)
            self.assertAlmostEqual(
                abs(sum(a * b for a, b in zip((quat[3], *quat[:3]), expected, strict=True))), 1, places=5
            )
            self.assertAlmostEqual(result.scale[1][-1].value, 6, delta=1e-4)

    def test_scale_only_with_delta_rotations_and_parent_inverses(self):
        root = self.obj("ScaleRoot", parent=self.obj("Outside"))
        root.matrix_parent_inverse = Matrix.Rotation(.7, 4, "Y") @ Matrix.Diagonal((2, 3, 1, 1))
        root.rotation_euler = (.3, -.2, .1)
        root.delta_rotation_euler = (-.1, .25, .4)
        child = self.obj("ScaleCamera", bpy.data.cameras.new("ScaleLens"), root)
        child.matrix_parent_inverse = Matrix.Translation((1, 2, 3))
        child.rotation_mode = "QUATERNION"
        child.rotation_quaternion = Quaternion((1, 0, 0), .3)
        child.delta_rotation_quaternion = Quaternion((0, 1, 0), -.5)
        child.delta_scale = (1, -2, .5)
        for obj in (root, child):
            for frame, scale in ((1, (1, -2, 3)), (3, (1, 2, -3))):
                obj.scale = scale
                obj.keyframe_insert("scale", frame=frame)
        action = root.animation_data.action
        for mode in ("FCURVE", "DEPSGRAPH"):
            clip = export_generic_clip(action, root, evaluation_mode=mode)
            tracks = {t.path: t for t in clip.transform_tracks}
            self.assertEqual(set(tracks), {"", child.name})
            for path, expected in (("", (1, 3, -2)), (child.name, (1, 4, 1.5))):
                track = tracks[path]
                self.assertIsNone(track.rotation, (mode, path))
                for tick, factor in enumerate((1, 0, -1)):
                    values = [evaluate_curve(axis, tick / clip.sample_rate) for axis in track.scale]
                    target = (1, expected[1] * factor, expected[2] * factor)
                    self.assertLess((Vector(values) - Vector(target)).length, 1e-5, (mode, path, tick))

    def test_keyed_rotation_keeps_mirrored_camera_scale(self):
        root = self.obj("MirroredCamera", bpy.data.cameras.new("MirrorLens"))
        track = transform("")
        track.scale = channels((1, -2, 3), (1, -2, -3))
        clip = AnimClipIR("Mirror", sample_rate=24, transform_tracks=[track])
        action = import_generic_clip(clip, root, rotation_mode="QUATERNION")
        for mode in ("FCURVE", "DEPSGRAPH"):
            output = export_generic_clip(action, root, evaluation_mode=mode)
            self.verify(output, clip)
            (result,) = output.transform_tracks
            for time in (0, .5, 1):
                for source, exported in zip(track.scale, result.scale, strict=True):
                    self.assertAlmostEqual(evaluate_curve(source, time), evaluate_curve(exported, time), places=5)

    def test_rotated_child_inverse_keeps_unkeyed_rotation_and_scale_signs(self):
        root = self.obj("Parent")
        root.keyframe_insert("location", frame=1)
        child = self.obj("MirroredChild", parent=root)
        child.rotation_mode = "QUATERNION"
        child.rotation_quaternion = Quaternion((1, 0, 0), .3)
        child.delta_rotation_quaternion = Quaternion((0, 0, 1), -.5)
        child.delta_scale = (1, -1, 2)
        child.scale = (1, 2, -1.5)
        child.keyframe_insert("scale", frame=1)
        base = (child.delta_rotation_quaternion @ child.rotation_quaternion).to_matrix().to_4x4()
        # A half turn around a local axis also looks diagonal in the unkeyed frame.
        half_turn = base @ Matrix.Rotation(pi, 4, "X") @ base.transposed()
        for inverse in (Matrix.Rotation(.6, 4, "Y"), half_turn):
            child.matrix_parent_inverse = inverse
            expected = BASIS.transposed() @ inverse @ base @ BASIS
            for mode in ("FCURVE", "DEPSGRAPH"):
                clip = export_generic_clip(root.animation_data.action, root, evaluation_mode=mode)
                track = next(t for t in clip.transform_tracks if t.path == child.name)
                self.assertIsNotNone(track.rotation)
                x, y, z, w = (axis[0].value for axis in track.rotation)
                self.assertMatrix(Quaternion((w, x, y, z)).to_matrix().to_4x4(), expected)
                scale = Vector([axis[0].value for axis in track.scale])
                self.assertLess((scale - Vector((1, -3, -2))).length, 1e-5, mode)

    def test_child_shear_uses_polar_rotation_and_signed_diagonal(self):
        root = self.obj("ShearRoot")
        child = self.obj("Sheared", parent=root)
        root.keyframe_insert("location", frame=1)
        rotation = Matrix.Rotation(.4, 4, "Y")
        # Symmetric positive-definite stretch has identity polar rotation.
        stretch = Matrix(((2, .5, 0, 0), (.5, 3, 0, 0), (0, 0, 4, 0), (0, 0, 0, 1)))
        child.matrix_parent_inverse = rotation @ stretch
        child.scale = (1, -1, 1)
        child.keyframe_insert("scale", frame=1)
        action = root.animation_data.action
        for mode in ("FCURVE", "DEPSGRAPH"):
            clip = export_generic_clip(action, root, evaluation_mode=mode)
            track = next(t for t in clip.transform_tracks if t.path == child.name)
            self.assertIsNotNone(track.rotation)
            scale = Vector([axis[0].value for axis in track.scale])
            self.assertLess((scale - Vector((2, 4, -3))).length, 1e-5, mode)
            x, y, z, w = (axis[0].value for axis in track.rotation)
            self.assertMatrix(Quaternion((w, x, y, z)).to_matrix().to_4x4(), BASIS.transposed() @ rotation @ BASIS)

    def test_constrained_child_and_deleted_binding(self):
        root = self.obj("ConstraintRoot")
        child = self.obj("Constrained", parent=root)
        target = self.obj("Follow")
        clip = AnimClipIR("Follow", transform_tracks=[transform("Constrained")])
        action = self.load(root, clip)
        target.location = (5, 4, 3)
        constraint = child.constraints.new("COPY_LOCATION")
        constraint.target = target
        self.scene.frame_set(6, subframe=0.25)
        visual = export_generic_clip(action, root)
        (track,) = visual.transform_tracks
        self.assertEqual(track.path, child.name)
        for axis, expected in zip(track.position, (-5, 3, -4), strict=True):
            self.assertAlmostEqual(axis[0].value, expected, delta=1e-4)
        self.assertAlmostEqual(self.scene.frame_current_final, 6.25)
        self.scene.collection.objects.unlink(child)
        original = self.source.read_bytes()
        with self.assertRaisesRegex(ValueError, "Constrained"):
            quick_reexport_action(action, root, options=ExportOptions())
        self.assertEqual(self.source.read_bytes(), original)

    def test_standalone_mesh_operators(self):
        data = bpy.data.meshes.new("Face")
        data.from_pydata([(0, 0, 0)], [], [])
        mesh = self.obj("Face", data)
        mesh.shape_key_add(name="Basis")
        smile = mesh.shape_key_add(name="Smile")
        bpy.context.view_layer.objects.active = mesh
        clip = AnimClipIR("Face", float_tracks=[FloatTrack("", "blendShape.Smile", 137, [Keyframe(0, 75)])])
        write_anim_file(clip, self.source)
        self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(self.source)), {"FINISHED"})
        self.scene.frame_set(1)
        self.assertAlmostEqual(smile.value, 0.75)
        dest = self.directory / "Face.anim"
        self.assertEqual(bpy.ops.dotanim.export_clip(filepath=str(dest), object_clip_type="LEGACY"), {"FINISHED"})
        output = parse_anim_file(dest)
        self.assertEqual(output.clip_type, ClipType.LEGACY)
        (shape,) = output.float_tracks
        self.assertEqual(shape.path, "")
        self.assertAlmostEqual(shape.keyframes[0].value, 75)
        self.assertEqual(bpy.ops.dotanim.quick_reexport(), {"FINISHED"})

    def test_humanoid_rejected(self):
        clip = AnimClipIR("Human", ClipType.HUMANOID, float_tracks=[FloatTrack("", "RootT.x", 95, [Keyframe(0, 1)])])
        for obj in (self.obj("Rigless"), self.obj("View", bpy.data.cameras.new("Test"))):
            with self.assertRaisesRegex(ValueError, "Humanoid clips require an Armature object"):
                self.load(obj, clip)
            action = import_generic_clip(AnimClipIR("Valid", transform_tracks=[transform("")]), obj)
            with self.assertRaisesRegex(ValueError, "Humanoid clips require an Armature object"):
                export_anim_file(
                    action, obj, self.directory / "Human.anim", options=ExportOptions(clip_type="HUMANOID")
                )

    def test_ui_draw_and_poll(self):
        context = bpy.context
        for data in (
            None,
            bpy.data.cameras.new("Cam"),
            bpy.data.meshes.new("Mesh"),
            bpy.data.lights.new("Lamp", "POINT"),
            bpy.data.armatures.new("Rig"),
        ):
            obj = self.obj("Target", data)
            context.view_layer.objects.active = obj
            self.assertEqual(common.active_anim_target(context), obj)
            self.assertTrue(bpy.ops.dotanim.import_clip.poll())
            self.assertTrue(bpy.ops.dotanim.switch_clip.poll())
            self.assertEqual(panels.DOTANIM_PT_rig_setup.poll(context), obj.type == "ARMATURE")
            self.assertEqual(bpy.ops.dotanim.toggle_hud.poll(), obj.type == "ARMATURE")
            self.assertTrue(panels.DOTANIM_PT_clip_inspector.poll(context))
            for initialized in (False, True):
                if initialized:
                    self.load(obj, AnimClipIR("UI", transform_tracks=[transform("")]))
                    self.assertTrue(bpy.ops.dotanim.export_clip.poll())
                    self.assertTrue(bpy.ops.dotanim.quick_reexport.poll())
                    self.assertEqual(bpy.ops.dotanim.initialize_rig(), {"FINISHED"})
                before = properties(obj)
                layout = RecordingLayout()
                with (
                    patch("dotanim.pipeline.clip_inspector.inspect_anim_target", side_effect=AssertionError),
                    patch("dotanim.platform.action_io.iter_slot_channelbags", side_effect=AssertionError),
                ):
                    for panel in (panels.DOTANIM_PT_main, panels.DOTANIM_PT_clip_inspector):
                        panel.draw(SimpleNamespace(layout=layout), context)
                self.assertEqual(properties(obj), before)
                if initialized and obj.type != "ARMATURE":
                    self.assertIn("object_clip_type", [name for name, _ in layout.properties])
        handlers = []
        for name in dir(bpy.app.handlers):
            group = getattr(bpy.app.handlers, name)
            if isinstance(group, list):
                count = sum(getattr(fn, "__module__", "").startswith("dotanim") for fn in group)
                if count:
                    handlers.append((name, count))
        self.assertEqual(handlers, [("load_post", 1), ("redo_post", 1), ("undo_post", 1)])


if __name__ == "__main__":
    if not unittest.main(argv=[__file__], verbosity=2, exit=False).result.wasSuccessful():
        sys.exit(1)
