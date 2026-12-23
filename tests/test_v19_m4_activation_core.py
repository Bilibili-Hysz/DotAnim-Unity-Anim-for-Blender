# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Pure-Python regression tests for opt-in Unity Activation Tracks and binary .anim diagnostics."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest

import _core_import  # noqa: F401
from dotanim.core.codec.yaml_bindings import (
    ACTIVATION_ATTRIBUTE,
    ACTIVATION_BINDING_HASH,
    binding_hash,
    crop_activation_track,
    has_standard_activation_binding,
    is_activation_float_track,
    is_valid_binary_activation_track,
    make_activation_float_track,
)
from dotanim.core.codec.yaml_parser import inspect_anim_preview, parse_anim_bytes, parse_anim_file, parse_anim_text
from dotanim.core.codec.yaml_writer import write_anim_text
from dotanim.core.ir import AnimClipIR, ClipBinding, FloatTrack, Keyframe, ObjectRef

MANIFEST = Path(__file__).resolve().parents[1] / "dotanim" / "blender_manifest.toml"


def _activation_track(points=((0.0, 0.0), (1.0, 1.0)), *, path="Prop", attribute=ACTIVATION_ATTRIBUTE, class_id=1):
    track = make_activation_float_track(path, points)
    track.attribute = attribute
    track.class_id = class_id
    return track


def _activation_binding(path="Prop", **changes):
    values = dict(path=binding_hash(path), attribute=ACTIVATION_BINDING_HASH, class_id=1)
    values.update(changes)
    return ClipBinding(**values)


class ActivationCoreTests(unittest.TestCase):
    def test_accepts_standard_binary_stepped_and_constant_tracks(self):
        cases = (
            ((0.0, 0.0), (1.0, 1.0)),
            ((0.0, 1.0), (0.5, 0.0), (1.0, 1.0)),
            ((0.0, 0.0),),
            ((0.0, 1.0),),
            ((0.0, 0.0), (1.0, 0.0)),
            ((0.0, 1.0), (1.0, 1.0)),
        )
        for points in cases:
            track = _activation_track(points)
            self.assertTrue(is_activation_float_track(track))
            self.assertTrue(has_standard_activation_binding(track, (_activation_binding(),)))
            self.assertTrue(is_valid_binary_activation_track(track, (_activation_binding(),)))
        # Flat constant curves with zero slopes are valid binary constants too.
        flat_constant = FloatTrack("Prop", "m_IsActive", 1, [Keyframe(0.0, 1.0, 0.0, 0.0), Keyframe(1.0, 1.0, 0.0, 0.0)])
        self.assertTrue(is_valid_binary_activation_track(flat_constant))

    def test_rejects_nonbinary_nonstepped_nonstandard_and_other_components(self):
        for bad in (0.5, -0.1, 2.0, math.nan, math.inf):
            track = _activation_track()
            track.keyframes[-1].value = bad
            self.assertFalse(is_valid_binary_activation_track(track))
        # Non-stepped transition (finite slopes on value change) rejected.
        ramp = _activation_track()
        ramp.keyframes[0].out_slope = ramp.keyframes[1].in_slope = 1.0
        self.assertFalse(is_valid_binary_activation_track(ramp))
        # Non-m_IsActive attributes & non-GameObject classIDs rejected.
        self.assertFalse(is_valid_binary_activation_track(_activation_track(attribute="m_Enabled")))
        self.assertFalse(is_valid_binary_activation_track(_activation_track(attribute="material._Color.a", class_id=137)))
        self.assertFalse(is_valid_binary_activation_track(_activation_track(class_id=4)))
        # Non-null script / isIntCurve / non-clamped infinity rejected.
        with_script = _activation_track()
        with_script.script = ObjectRef(file_id=11500000, guid="a" * 32, type=3)
        self.assertFalse(is_valid_binary_activation_track(with_script))
        int_track = _activation_track()
        int_track.is_int_curve = True
        self.assertFalse(is_valid_binary_activation_track(int_track))
        cyclic = _activation_track()
        cyclic.post_infinity = 0
        self.assertFalse(is_valid_binary_activation_track(cyclic))
        # Non-standard m_ClipBindingConstant overrides rejected.
        for bad_binding in (
            {"custom_type": 1},
            {"metadata": 1},
            {"is_int_curve": True},
            {"is_serialize_reference_curve": True},
        ):
            self.assertFalse(has_standard_activation_binding(_activation_track(), (_activation_binding(**bad_binding),)))

    def test_yaml_round_trip_wire_format_and_binding(self):
        text = write_anim_text(AnimClipIR("Activation", float_tracks=[_activation_track(path="Hair/Ribbon")]))
        for expected in (
            "attribute: m_IsActive",
            "path: Hair/Ribbon",
            "classID: 1",
            "inSlope: Infinity",
            "outSlope: Infinity",
            "tangentMode: 103",
            f"attribute: {ACTIVATION_BINDING_HASH}",
            "typeID: 1",
            "customType: 0",
            "isPPtrCurve: 0",
            "isIntCurve: 0",
        ):
            self.assertIn(expected, text)
        parsed = parse_anim_text(text)
        self.assertEqual(len(parsed.float_tracks), 1)
        self.assertTrue(is_valid_binary_activation_track(parsed.float_tracks[0], parsed.bindings))

    def test_crop_preserves_sparse_step_keys_and_start_state(self):
        track = _activation_track(((0.0, 0.0), (1.0, 1.0), (2.0, 0.0), (3.0, 1.0)))
        cropped = crop_activation_track(track, 0.5, 2.5, offset=0.5)
        self.assertEqual([(k.time, k.value) for k in cropped.keyframes], [(0.0, 0.0), (0.5, 1.0), (1.5, 0.0)])
        self.assertTrue(all(math.isinf(k.in_slope) and math.isinf(k.out_slope) and k.tangent_mode == 103 for k in cropped.keyframes))
        # Cropping before the first key holds the initial value.
        early = crop_activation_track(_activation_track(((1.0, 1.0), (2.0, 0.0))), 0.0, 1.5, offset=0.0)
        self.assertEqual([(k.time, k.value) for k in early.keyframes], [(0.0, 1.0), (1.0, 1.0)])

    def test_binary_and_non_yaml_errors_and_large_utf8_preview(self):
        for raw in (b"AnimationClip:\n\x00binary", b"\xff\xfe\x00\x00", b"\x80\x81\x82"):
            with self.assertRaisesRegex(ValueError, r"Force Text.*Ctrl\+D"):
                parse_anim_bytes(raw)
        with self.assertRaisesRegex(ValueError, r"No AnimationClip mapping.*Force Text.*Ctrl\+D"):
            parse_anim_text("SomeOtherObject: {}\n")
        # Large (>512 KB) UTF-8 YAML with multi-byte CJK crossing 512 KB boundary must NOT falsely fail as binary!
        with TemporaryDirectory() as tmp:
            large_path = Path(tmp) / "large_utf8.anim"
            header = (
                "%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n--- !u!74 &7400000\n"
                "AnimationClip:\n  m_Name: LargeUtf8\n  serializedVersion: 7\n  m_Legacy: 0\n"
                "  m_SampleRate: 60\n  m_FloatCurves:\n"
            )
            entry = (
                "  - serializedVersion: 2\n    curve:\n      serializedVersion: 2\n      m_Curve:\n"
                "      - serializedVersion: 3\n        time: 0\n        value: 1\n"
                "        inSlope: Infinity\n        outSlope: Infinity\n        tangentMode: 103\n"
                "        weightedMode: 0\n        inWeight: 0\n        outWeight: 0\n"
                "      m_PreInfinity: 2\n      m_PostInfinity: 2\n      m_RotationOrder: 4\n"
                "    attribute: blendShape.表情テスト_{idx}\n    path: Body\n    classID: 137\n    script: {{fileID: 0}}\n"
            )
            body = "".join(entry.format(idx=i) for i in range(1500))
            tail = "  m_AnimationClipSettings:\n    m_StartTime: 0\n    m_StopTime: 1\n    m_LoopTime: 1\n"
            large_path.write_text(header + body + tail, encoding="utf-8")
            self.assertGreater(large_path.stat().st_size, 520 * 1024)
            preview = inspect_anim_preview(large_path)
            self.assertEqual(preview.name, "LargeUtf8")
            self.assertTrue(preview.has_blendshapes)
            # Also verify parse_anim_file rejects binary file cleanly.
            bin_path = Path(tmp) / "binary.anim"
            bin_path.write_bytes(b"UnityFS\x00\x00\x00\xff\xfe")
            with self.assertRaisesRegex(ValueError, r"Force Text.*Ctrl\+D"):
                parse_anim_file(bin_path)
            with self.assertRaisesRegex(ValueError, r"Force Text.*Ctrl\+D"):
                inspect_anim_preview(bin_path)

    def test_manifest_includes_game_engine_tag(self):
        with MANIFEST.open("rb") as handle:
            manifest = tomllib.load(handle)
        self.assertIn("Game Engine", manifest["tags"])


if __name__ == "__main__":
    unittest.main()
