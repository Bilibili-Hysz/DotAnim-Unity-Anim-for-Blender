# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise overwrite protection through Blender's flat and slotted Actions."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dotanim
from dotanim.core.codec import parse_anim_file, write_anim_text
from dotanim.core.ir import AnimClipIR, FloatTrack, Keyframe, TransformTrack
from dotanim.pipeline.options import ExportOptions, ImportOptions
from dotanim.pipeline.service import export_anim_file, import_anim_file
from dotanim.pipeline.track_codec import import_extra_transforms
from dotanim.platform import action_io


class BlenderOverwriteSafety(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(bpy.utils, "extension_path_user", return_value=str(self.directory / "storage")))
        self.rig = self.make_rig("Rig")

    def make_object(self, name, data):
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        self.addCleanup(bpy.data.objects.remove, obj, do_unlink=True)
        return obj

    def make_rig(self, name):
        data = bpy.data.armatures.new(name)
        self.addCleanup(bpy.data.armatures.remove, data)
        return self.make_object(name, data)

    def make_face(self, rig, action=None):
        mesh = bpy.data.meshes.new("Face")
        self.addCleanup(bpy.data.meshes.remove, mesh)
        mesh.from_pydata([(0, 0, 0)], [], [])
        face = self.make_object("Face", mesh)
        face.parent = rig
        face.shape_key_add(name="Basis")
        if action is not None:
            if action_io.supports_slotted_actions():
                slot, _ = action_io.ensure_slot_channelbag(action, "KEY", mesh.shape_keys.name)
                action_io.assign_action_slot(mesh.shape_keys, action, slot)
            else:
                mesh.shape_keys.animation_data_create().action = action
        for name, value in (("Smile", 0.4), ("Blink", 0.8)):
            block = face.shape_key_add(name=name)
            block.value = value
            block.keyframe_insert("value", frame=1)
        if action is None:
            action = mesh.shape_keys.animation_data.action
            self.addCleanup(bpy.data.actions.remove, action)
        self.assertEqual(mesh.shape_keys.animation_data.action, action)
        return face, action

    def export(self, action, rig, filename, *, link=True):
        return export_anim_file(
            action, rig, self.directory / filename, options=ExportOptions(), update_source_link=link,
        )

    def test_removed_key_blocks_overwrite_and_warns_on_copy(self):
        face, action = self.make_face(self.rig)
        source = self.directory / "Face.anim"
        valid = self.export(action, self.rig, source.name)
        self.assertEqual(valid.warnings, ())
        self.assertCountEqual([t.attribute for t in valid.clip.float_tracks], ["blendShape.Smile", "blendShape.Blink"])
        original = source.read_bytes()
        face.shape_key_remove(face.data.shape_keys.key_blocks["Blink"])
        with self.assertRaisesRegex(ValueError, "Detached.*Blink"):
            self.export(action, self.rig, source.name)
        self.assertEqual(source.read_bytes(), original)
        copy = self.export(action, self.rig, "Copy.anim", link=False)
        self.assertRegex(" ".join(copy.warnings), "Detached.*Blink")
        self.assertEqual([t.attribute for t in copy.clip.float_tracks], ["blendShape.Smile"])

    def test_shared_key_action_checks_only_exporting_rig(self):
        _, action = self.make_face(self.rig)
        other = self.make_rig("Other")
        face, _ = self.make_face(other, action)
        self.assertEqual(self.export(action, other, "Other.anim").warnings, ())
        face.shape_key_remove(face.data.shape_keys.key_blocks["Blink"])
        result = self.export(action, self.rig, "Rig.anim", link=False)
        self.assertEqual(result.warnings, ())
        self.assertEqual(len(result.clip.float_tracks), 2)
        with self.assertRaisesRegex(ValueError, "Detached.*Blink"):
            self.export(action, other, "Other.anim")

    def test_sparse_vector_and_scalar_aliases_consume_only_free_axes(self):
        action = action_io.create_slotted_action("Sparse")
        self.addCleanup(bpy.data.actions.remove, action)
        _, bag = action_io.ensure_slot_channelbag(action, "OBJECT", self.rig.name)
        floats = [
            FloatTrack("", "m_LocalPosition.x", 4, [Keyframe(0, 9)]),
            FloatTrack("", "m_LocalPosition.y", 4, [Keyframe(0, 3)]),
            FloatTrack("", "localEulerAnglesRaw.x", 4, [Keyframe(0, 30)]),
            FloatTrack("", "localEulerAnglesBaked.x", 4, [Keyframe(0, 60)]),
        ]
        clip = AnimClipIR(
            "Sparse", float_tracks=floats,
            transform_tracks=[TransformTrack("", position=([Keyframe(0, 2)], [], []))],
        )
        consumed = set()
        import_extra_transforms(clip, self.rig, None, bag, 30, 0, import_root_object=True, consumed_floats=consumed)
        self.assertEqual(consumed, {id(floats[1]), id(floats[2])})
        values = [abs(curve.evaluate(0)) for curve in bag.fcurves if curve.data_path == "location"]
        self.assertIn(2, values)
        self.assertIn(3, values)

    def test_vector_wins_and_conflicting_scalar_survives_copy(self):
        clip = AnimClipIR(
            "Collision",
            transform_tracks=[TransformTrack("", position=tuple([Keyframe(0, v)] for v in (2, 3, 4)))],
            float_tracks=[FloatTrack("", "m_LocalPosition.x", 4, [Keyframe(0, 9)])],
        )
        source = self.directory / "Collision.anim"
        original = write_anim_text(clip).encode("utf-8")
        source.write_bytes(original)
        imported = import_anim_file(source, self.rig, scene_fps=30, options=ImportOptions())
        self.addCleanup(bpy.data.actions.remove, imported.action)
        self.assertIn("m_FloatCurves", imported.clip.overwrite_blockers)
        with self.assertRaisesRegex(ValueError, "m_FloatCurves"):
            self.export(imported.action, self.rig, source.name)
        self.assertEqual(source.read_bytes(), original)
        copy = self.export(imported.action, self.rig, "Copy.anim", link=False)
        self.assertIn("m_FloatCurves", " ".join(copy.warnings))
        parsed = parse_anim_file(self.directory / "Copy.anim")
        self.assertAlmostEqual(parsed.transform_tracks[0].position[0][0].value, 2)
        self.assertEqual(parsed.float_tracks[0].keyframes[0].value, 9)
        self.assertIn("m_FloatCurves", parsed.overwrite_blockers)


if __name__ == "__main__":
    dotanim.register()
    try:
        result = unittest.main(argv=[sys.argv[0]], exit=False, verbosity=2).result
        if not result.wasSuccessful():
            raise RuntimeError("Blender overwrite safety regressions failed")
    finally:
        dotanim.unregister()
