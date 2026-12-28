# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Unity keyframe fast paths and transitions to the general YAML reader."""

from hashlib import sha256
from io import StringIO
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import _core_import  # noqa: F401

from dotanim.core import AnimClipIR, FloatTrack, Keyframe, TransformTrack
from dotanim.core.codec import parse_anim_bytes, parse_anim_text, write_anim_text, yaml_parser, yaml_writer
from dotanim.core.yaml_lexer import Lines, format_float, format_scalar


def curve(axes, count=3):
    def channel(offset):
        keys = []
        for i in range(count):
            if i % 2:
                keys.append(Keyframe(i / 60, -1.25, offset + 0.5, -offset - 0.75, 34, 3,
                                     0.125 + offset / 16, 0.875 - offset / 16))
            else:
                keys.append(Keyframe(i / 60, offset + i / 7, -0.0, 0.25))
        return keys

    clip = AnimClipIR("Test")
    channels = tuple(channel(i) for i in range(len(axes) or 1))
    if axes == "xyz":
        clip.transform_tracks.append(TransformTrack("Root", position=channels))
    elif axes == "xyzw":
        clip.transform_tracks.append(TransformTrack("Root", rotation=channels))
    else:
        clip.float_tracks.append(FloatTrack("", "RootT.x", 95, channels[0]))
    return clip, channels


HEADER = "      - serializedVersion: 3\n"


class FilePublication(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name, 'clip.anim')
        self.clip = AnimClipIR('Export')

    def test_create_and_overwrite(self):
        for clip in (AnimClipIR('Initial'), self.clip):
            yaml_writer.write_anim_file(clip, self.path)
            self.assertEqual(self.path.read_bytes(), write_anim_text(clip).encode('utf-8'))
            self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def assert_concurrent_write_preserved(self, external, error):
        serialize = yaml_writer.write_anim_stream

        def concurrent_write(*args, **kwargs):
            serialize(*args, **kwargs)
            incoming = self.path.with_suffix('.incoming')
            incoming.write_bytes(external)
            incoming.replace(self.path)

        with patch.object(yaml_writer, 'write_anim_stream', concurrent_write), self.assertRaises(error):
            yaml_writer.write_anim_file(self.clip, self.path)
        self.assertEqual(self.path.read_bytes(), external)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_create_race(self):
        external = write_anim_text(self.clip).replace('m_PPtrCurves: []', 'm_PPtrCurves: [{}]')
        self.assert_concurrent_write_preserved(external.encode(), FileExistsError)
        self.path.unlink()
        with patch.object(os, 'link', side_effect=OSError):
            self.assert_concurrent_write_preserved(external.encode(), FileExistsError)

    def test_overwrite_race(self):
        original = write_anim_text(AnimClipIR('Initial'))
        self.path.write_bytes(original.encode())
        external = original.replace('m_PPtrCurves: []', 'm_PPtrCurves: [{}]')
        self.assert_concurrent_write_preserved(external.encode(), ValueError)

    def test_changed_content_with_same_size_and_mtime(self):
        original = write_anim_text(AnimClipIR('Initial')).encode()
        self.path.write_bytes(original)
        before = self.path.stat()
        external = original.replace(b'Initial', b'Updated')
        serialize = yaml_writer.write_anim_stream

        def concurrent_edit(*args, **kwargs):
            serialize(*args, **kwargs)
            self.path.write_bytes(external)
            os.utime(self.path, ns=(before.st_atime_ns, before.st_mtime_ns))

        with patch.object(yaml_writer, 'write_anim_stream', concurrent_edit), self.assertRaises(ValueError):
            yaml_writer.write_anim_file(self.clip, self.path)
        self.assertEqual(self.path.read_bytes(), external)

    def test_exclusive_copy_cleans_up_failed_write(self):
        def fail_copy(source, target):
            target.write(b'partial')
            raise OSError('copy failed')

        with (
            patch.object(os, 'link', side_effect=OSError),
            patch.object(yaml_writer, 'copyfileobj', fail_copy),
            self.assertRaisesRegex(OSError, 'copy failed'),
        ):
            yaml_writer.write_anim_file(self.clip, self.path)
        self.assertFalse(list(self.path.parent.iterdir()))


class CurveCodec(unittest.TestCase):
    def assert_equivalent(self, text):
        with patch.object(Lines, "match_rows", return_value=()):
            expected = parse_anim_text(text)
        actual = parse_anim_text(text)
        self.assertEqual(actual, expected)
        self.assertEqual(repr(actual), repr(expected))  # Include the sign of zero.
        canonical = write_anim_text(actual)
        self.assertEqual(write_anim_text(parse_anim_text(canonical)), canonical)
        return actual

    def test_standard_scalar_and_vector_rows(self):
        for axes in ("", "xyz", "xyzw"):
            with self.subTest(axes=axes):
                text = write_anim_text(curve(axes)[0])
                with (
                    patch.object(yaml_parser, "_scalar_key", side_effect=AssertionError),
                    patch.object(yaml_parser, "_vector_key", side_effect=AssertionError),
                ):
                    self.assertEqual(write_anim_text(parse_anim_text(text)), text)
                self.assert_equivalent(text)
                signed = text.replace("inSlope: 0\n", "inSlope: -0.0\n").replace("inSlope: {x: 0,", "inSlope: {x: -0.0,")
                self.assertIn("-0.0", repr(self.assert_equivalent(signed)))
                stepped = signed.replace("inSlope: -0.0", "inSlope: Infinity").replace(
                    "inSlope: {x: -0.0,", "inSlope: {x: -Infinity,"
                )
                self.assertIn("Infinity", write_anim_text(self.assert_equivalent(stepped)))

    def test_stream_bytes_across_buffer_boundary(self):
        # UTF-8 digests from the unbuffered writer at 079f041, including the final partial chunk.
        for axes, digest in (
            ("", "e37a3399c5a1f2a7df66006383cf3fafe4bb64cdfdbbc0f48ae4186fb4407a95"),
            ("xyz", "079c456f01fe80ddc00fd105d3635487227f4e6e4179460d88f31cc5459eebcc"),
            ("xyzw", "8a0d34faacc00e8ff905b2e7d8424441530140c062f4e0eb89ecacdd6215a3f8"),
        ):
            with self.subTest(axes=axes):
                clip, channels = curve(axes, 257)
                channels[-1][0].out_slope = math.inf
                channels[-1][1].in_slope = -math.inf
                channels[-1][2].in_weight = 0.125
                target = StringIO()
                yaml_writer.write_anim_stream(clip, target)
                self.assertEqual(sha256(target.getvalue().encode()).hexdigest(), digest)

    def test_signed_step_tokens_use_standard_rows(self):
        for axes in ("", "xyz", "xyzw"):
            clip, channels = curve(axes)
            for keys in channels:
                keys[0].out_slope = math.inf
                keys[1].in_slope = -math.inf
                keys[2].in_slope = math.inf
            text = write_anim_text(clip).replace("Infinity", "+Infinity", 1)
            with self.subTest(axes=axes):
                expected = self.assert_equivalent(text)
                with (
                    patch.object(yaml_parser, "_scalar_key", side_effect=AssertionError),
                    patch.object(yaml_parser, "_vector_key", side_effect=AssertionError),
                ):
                    self.assertEqual(parse_anim_text(text), expected)
                self.assertFalse(expected.has_unicode_infinity)
                self.assertTrue(self.assert_equivalent(text.replace("Infinity", "∞")).has_unicode_infinity)

    def test_unusual_middle_row_and_following_row(self):
        before, first, middle, last = write_anim_text(curve("")[0]).split(HEADER)
        for item, expected in (
            (HEADER + middle.replace("value: -1.25", "value: -1.25 # comment"), -1.25),
            (HEADER + middle.replace("value:", "'value':"), -1.25),
            (HEADER + middle.replace("inSlope: 0.5", "inSlope: −∞"), -1.25),
            (HEADER + middle + "        unknown: 4\n", -1.25),
            (HEADER + middle + "        value: 5\n", 5.0),
            (HEADER + middle + "\n        # later field wins\n        value: 6\n", 6.0),
            ("      - {time: 0.02, value: 7}\n", 7.0),
            ("      -\n          time: 0.02\n          value: 8\n", 8.0),
        ):
            with self.subTest(item=item):
                actual = self.assert_equivalent(before + HEADER + first + item + HEADER + last)
                keys = actual.float_tracks[0].keyframes
                self.assertEqual([key.value for key in keys], [0.0, expected, 2 / 7])
                if "Weight:" not in item:
                    self.assertEqual((keys[1].in_weight, keys[1].out_weight), (1 / 3, 1 / 3))

    def test_multiline_vector_and_special_slopes(self):
        text = write_anim_text(curve("xyz")[0])
        text = text.replace("inSlope: {x: 0.5, y: 1.5,", "inSlope: {x: .inf, # step\n          y: -∞,")
        actual = self.assert_equivalent(text)
        slopes = [keys[1].in_slope for keys in actual.transform_tracks[0].position]
        self.assertEqual(slopes, [math.inf, -math.inf, 2.5])

    def test_missing_malformed_and_overflowing_fields(self):
        for axes in ("", "xyz", "xyzw"):
            text = write_anim_text(curve(axes)[0])
            for field in ("time", "value", "inSlope", "outSlope", "inWeight", "outWeight"):
                prefix = f"        {field}: "
                start = text.index(prefix) + len(prefix)
                end = text.index("\n", start)
                original = text[start:end]
                for value in ("1e400", "1e39", "NaN", "invalid"):
                    if original.startswith("{"):
                        value = "{x: " + value + original[original.index(","):]
                    with self.subTest(axes=axes, field=field, value=value), self.assertRaises(ValueError):
                        parse_anim_text(text[:start] + value + text[end:])
                if field in ("time", "value"):
                    with self.assertRaisesRegex(ValueError, "require time and value"):
                        parse_anim_text(text.replace(prefix, "        ignored: ", 1))

    def test_budget_counts_channels_across_fallback(self):
        for axes in ("", "xyz", "xyzw"):
            text = write_anim_text(curve(axes)[0])
            for source in (text, text.replace("value: ", "'value': ", 1)):
                count = 3 * (len(axes) or 1)
                with patch.object(yaml_parser, "MAX_KEYFRAMES", count):
                    self.assert_equivalent(source)
                with patch.object(yaml_parser, "MAX_KEYFRAMES", count - 1):
                    with self.assertRaisesRegex(ValueError, "decoded keyframes"):
                        parse_anim_text(source)

    def test_stream_chunk_boundaries_and_newlines(self):
        text = write_anim_text(curve("xyzw", 600)[0])
        for newline in ("\n", "\r\n", "\r"):
            encoded = "\ufeff" + text.replace("\n", newline)
            self.assertEqual(write_anim_text(parse_anim_bytes(encoded.encode())), text)
            self.assertEqual(write_anim_text(parse_anim_text(encoded)), text)

    def test_editor_duplicate_fields_and_shared_budget(self):
        text = write_anim_text(curve("")[0])
        runtime = text.split("  m_FloatCurves:\n")[1].split("  m_PPtrCurves:")[0]
        source = text.replace("  m_EditorCurves: []\n", "  m_EditorCurves:\n" + runtime)
        self.assertNotIn("m_EditorCurves", self.assert_equivalent(source).unsupported_sections)
        duplicate = runtime.replace(HEADER, HEADER + "        time: 0\n", 1)
        malformed = text.replace("  m_EditorCurves: []\n", "  m_EditorCurves:\n" + duplicate)
        self.assertIn("m_EditorCurves", self.assert_equivalent(malformed).unsupported_sections)
        with patch.object(yaml_parser, "MAX_KEYFRAMES", 5), self.assertRaisesRegex(ValueError, "decoded keyframes"):
            parse_anim_text(source)

    def test_writer_checks_every_component(self):
        for axes in ("xyz", "xyzw"):
            for field in ("time", "tangent_mode", "weighted_mode", "in_weight", "value", "out_slope"):
                clip, channels = curve(axes)
                setattr(channels[-1][1], field, 4 if field in ("time", "tangent_mode", "weighted_mode") else math.nan)
                with self.subTest(axes=axes, field=field), self.assertRaises(ValueError):
                    write_anim_text(clip)

    def test_float_spelling(self):
        for value, expected in ((0.0, "0"), (-0.0, "0"), (math.inf, "Infinity"), (-math.inf, "-Infinity"),
                                (math.nan, "NaN"), (1 / 3, "0.3333333333333333"), (2.0, "2"), (1e-20, "1e-20")):
            self.assertEqual(format_float(value), expected)
            self.assertEqual(format_scalar(value), expected)
