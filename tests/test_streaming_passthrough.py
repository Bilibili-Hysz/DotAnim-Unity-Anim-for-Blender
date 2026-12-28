# SPDX-License-Identifier: GPL-3.0-or-later
"""Order-independent editor mirrors and backward-compatible Action track storage."""

import base64
import json
from math import inf, nan
import tracemalloc
import unittest
from unittest.mock import patch
import zlib

from test_h25_safety import Action, metadata
from dotanim.core.codec import parse_anim_text, write_anim_text, yaml_parser
from dotanim.core.ir import AnimClipIR, FloatTrack, Keyframe, TransformTrack
from dotanim.core.math_utils import unity_euler_to_quat

codec = metadata.passthrough_codec


def scalar_entry(value=1):
    return (
        '  - curve:\n      m_Curve:\n'
        f'      - time: 0\n        value: {value}\n        outSlope: Infinity\n'
        '      - time: 1\n        value: 2\n        inSlope: -Infinity\n'
        '    path: Rig\n    attribute: speed\n    classID: 114\n'
    )


class StreamingEditorTests(unittest.TestCase):
    header = 'AnimationClip:\n  serializedVersion: 7\n'
    runtime = '  m_FloatCurves:\n' + scalar_entry()
    editor = '  m_EditorCurves:\n' + scalar_entry()

    def test_deferred_and_repeated_sections_with_steps(self):
        first = self.header + self.editor + self.runtime + self.editor
        self.assertEqual(parse_anim_text(first).overwrite_blockers, ('missing m_SampleRate',))
        for section in (self.editor, self.editor.replace('-Infinity', 'Infinity')):
            text = first + section + '  m_SampleRate: 48\n'
            clip = parse_anim_text(text)
            self.assertEqual(clip.overwrite_blockers, () if section == self.editor else ('m_EditorCurves',))
            self.assertEqual(clip.sample_rate, 48)
        truncated = self.header + self.runtime + self.editor + '  m_EditorCurves:\n  - curve:'
        self.assertEqual(parse_anim_text(truncated).overwrite_blockers, ('m_EditorCurves', 'missing m_SampleRate'))

    def test_mismatch_drains_remaining_entries_and_charges_vector_axes(self):
        vector = ('  m_PositionCurves:\n  - curve:\n      m_Curve:\n'
                  '      - time: 0\n        value: {x: 1, y: 2, z: 3}\n    path: Rig\n')
        text = (self.header + vector + self.runtime + '  m_EditorCurves:\n' + scalar_entry(9) + scalar_entry()
                + '  m_PPtrCurves: [unsupported]\n  m_SampleRate: 48\n')
        with patch.object(yaml_parser, 'MAX_TRACKS', 4), patch.object(yaml_parser, 'MAX_KEYFRAMES', 9):
            clip = parse_anim_text(text)
            self.assertEqual(clip.sample_rate, 48)
            self.assertEqual(clip.overwrite_blockers, ('m_EditorCurves', 'm_PPtrCurves'))
        for field, limit in (('MAX_TRACKS', 3), ('MAX_KEYFRAMES', 8)):
            with patch.object(yaml_parser, field, limit), self.assertRaisesRegex(ValueError, 'decoded') as error:
                parse_anim_text(text)
            self.assertEqual(type(error.exception).__name__, '_DecodedLimitError')

    def test_later_runtime_duplicate_can_also_back_an_editor_binding(self):
        conflicting = '  m_FloatCurves:\n' + scalar_entry(9)
        for text in (conflicting + self.editor + self.runtime, self.runtime + self.editor + conflicting):
            clip = parse_anim_text(self.header + text)
            self.assertEqual(clip.overwrite_blockers, ('m_FloatCurves', 'missing m_SampleRate'))
        text = self.runtime + self.editor + '  m_PPtrCurves: [unsupported]\n' + self.editor.replace('value: 1', 'value: 9')
        self.assertEqual(parse_anim_text(self.header + text).unsupported_sections, ('m_EditorCurves', 'm_PPtrCurves'))

    def test_bad_entry_does_not_hide_later_budget_errors(self):
        text = self.header + '  m_EditorCurves:\n  - unknown: bad\n' + scalar_entry() + '  m_SampleRate: 30\n'
        self.assertEqual(parse_anim_text(text).overwrite_blockers, ('m_EditorCurves',))
        for field in ('MAX_TRACKS', 'MAX_KEYFRAMES'):
            with patch.object(yaml_parser, field, 1), self.assertRaisesRegex(ValueError, 'decoded'):
                parse_anim_text(text)

    def test_weighted_interior_differs_at_equal_knots(self):
        entry = scalar_entry().replace('Infinity', '3').replace('outSlope: 3',
            'outSlope: 3\n        weightedMode: 2\n        outWeight: 0.25')
        runtime = self.header + '  m_FloatCurves:\n' + entry + '  m_EditorCurves:\n'
        self.assertFalse(parse_anim_text(runtime + entry).unsupported_sections)
        changed = entry.replace('outWeight: 0.25', 'outWeight: 0.75')
        self.assertEqual(parse_anim_text(runtime + changed).unsupported_sections, ('m_EditorCurves',))

    def test_joint_euler_across_sections_and_empty_placeholder(self):
        angles = (27, 46, 73)
        quat = unity_euler_to_quat(*angles)
        rotation = tuple([Keyframe(0, quat[i])] for i in (1, 2, 3, 0))
        runtime = write_anim_text(AnimClipIR('Turn', transform_tracks=[TransformTrack('Rig', rotation=rotation)]))
        axes = [
            f'  m_EulerEditorCurves:\n  - curve: {{m_Curve: [{{time: 0, value: {value}}}]}}\n'
            f'    attribute: localEulerAngles.{axis}\n    classID: 4\n    path: Rig\n'
            for axis, value in zip('xyz', angles, strict=True)
        ]
        text = runtime.replace('  m_RotationCurves:', axes[0] + '  m_RotationCurves:') + ''.join(axes[1:])
        self.assertFalse(parse_anim_text(text).overwrite_blockers)
        self.assertEqual(parse_anim_text(text + axes[0]).overwrite_blockers, ('m_EulerEditorCurves',))
        split = text.replace('m_EulerEditorCurves:', 'm_EditorCurves:', 1)
        self.assertEqual(parse_anim_text(split).overwrite_blockers, ('m_EditorCurves', 'm_EulerEditorCurves'))
        euler = tuple([Keyframe(0, value)] for value in angles)
        runtime = write_anim_text(AnimClipIR('Turn', transform_tracks=[TransformTrack('Rig', euler=euler)]))
        empty = axes[0].replace('localEulerAngles', 'm_LocalEulerAngles').replace('[{time: 0, value: 27}]', '[]')
        self.assertFalse(parse_anim_text(runtime.replace('  m_EulerCurves:', empty + '  m_EulerCurves:')).overwrite_blockers)

    def test_peak_allocations_follow_runtime_not_mirror_count(self):
        points = [Keyframe(i, i / 10) for i in range(128)]
        tracks = [FloatTrack(str(i), 'speed', 114, points) for i in range(32)]
        runtime = write_anim_text(AnimClipIR('Peak', float_tracks=tracks))
        mirrors = runtime.split('  m_FloatCurves:\n')[1].split('  m_PPtrCurves:')[0]
        text = runtime.replace('  m_EditorCurves: []\n', '  m_EditorCurves:\n' + mirrors)
        tracemalloc.start()
        try:
            clip = parse_anim_text(text)
            retained, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertFalse(clip.overwrite_blockers)
        self.assertEqual(clip.float_tracks, tracks)
        self.assertLess(peak, retained * 1.5)


def z64(compressed):
    return 'z64:' + base64.b64encode(compressed).decode('ascii')


class PassthroughCodecTests(unittest.TestCase):
    def setUp(self):
        codec.clear_passthrough_cache()
        self.addCleanup(codec.clear_passthrough_cache)
        self.key = Keyframe(0.5, 2, inf, -inf, 17, 3, 0.2, 0.4)
        self.track = FloatTrack('Rig', 'speed', 114, [self.key], script='{fileID: 1}', is_int_curve=True)
        self.transform = TransformTrack('Prop', position=([self.key], [], []), section_meta={'position': (1, 3, 4)})

    def test_compact_round_trip_and_isolation_through_action(self):
        action = Action()
        metadata.store_clip_metadata(action, AnimClipIR('Test', float_tracks=[self.track]),
                                     passthrough_transforms=[self.transform])
        for name, track in ((metadata.PASSTHROUGH_FLOATS, self.track), (metadata.PASSTHROUGH_TRANSFORMS, self.transform)):
            self.assertTrue(action[name].startswith('['))
            action[name] = codec.encode_passthrough([track], compact=True)
            self.assertTrue(action[name].startswith('z64:'))
        rows = metadata.stored_passthrough_floats(action)
        self.assertEqual(rows[0]['keyframes'][0], [0.5, 2, inf, -inf, 17, 3, 0.2, 0.4])
        rows[0]['keyframes'].clear()
        self.assertTrue(metadata.stored_passthrough_floats(action)[0]['keyframes'])
        for _ in range(3):
            restored = AnimClipIR('Restored')
            metadata.restore_clip_metadata(action, restored)
            self.assertFalse(restored.overwrite_blockers)
            self.assertEqual(restored.float_tracks, [self.track])
            self.assertEqual(restored.transform_tracks, [self.transform])
            restored.float_tracks[0].keyframes[0].value = 9
            restored.transform_tracks[0].path = 'Changed'
            restored.transform_tracks[0].position[0].clear()
            restored.transform_tracks[0].section_meta.clear()
        self.assertEqual(len(codec._CACHE), 2)

    def test_legacy_writes_and_kind_isolation(self):
        self.track.keyframes *= 64
        payload = codec.encode_passthrough([self.track])
        self.assertTrue(payload.startswith('z85:'))
        row = json.loads(zlib.decompress(base64.b85decode(payload[4:])))[0]
        self.assertIsInstance(row['keyframes'][0], dict)
        self.assertEqual(codec.decode_passthrough(payload, transform=False), ([self.track], False))
        self.assertEqual(codec.decode_passthrough(payload, transform=True), ([], True))
        row['keyframes'] = [{'time': 0, 'value': 3}]
        tracks, malformed = codec.decode_passthrough(json.dumps([row]), transform=False)
        self.assertFalse(malformed)
        self.assertEqual(tracks[0].keyframes, [Keyframe(0, 3)])

    def test_invalid_keyframes_preserve_siblings_and_repeat_blockers(self):
        row = codec.read_rows(codec.encode_passthrough([self.track], compact=True))[0]
        key = row['keyframes'][0]
        invalid = [key[:-1], key + [0], {'time': 0, 'value': 2, 'extra': 0}]
        for index, value in enumerate((inf, nan, nan, [], True, False, {}, inf)):
            invalid.append(key[:index] + [value] + key[index + 1:])
        for bad in invalid:
            raw = json.dumps([row, row | {'keyframes': [bad]}]).encode()
            payload = z64(zlib.compress(raw))
            with self.subTest(bad=bad):
                self.assertEqual(codec.decode_passthrough(payload, transform=False), ([self.track], True))
                self.assertFalse(codec._CACHE)
        overflow = json.dumps([row]).replace('Infinity', '1e400')
        self.assertEqual(codec.decode_passthrough(overflow, transform=False), ([], True))
        action = Action()
        metadata.store_clip_metadata(action, AnimClipIR('Test', float_tracks=[self.track]))
        action[metadata.PASSTHROUGH_FLOATS] = payload
        for _ in range(2):
            clip = AnimClipIR('Restored')
            with self.assertLogs(metadata.__name__, level='WARNING'):
                metadata.restore_clip_metadata(action, clip)
            self.assertEqual(clip.float_tracks, [self.track])
            self.assertEqual(clip.overwrite_blockers, (metadata.PASSTHROUGH_FLOATS,))

    def test_strict_base64_compression_and_expansion_limits(self):
        compressed = zlib.compress(b'[]')
        for payload in (z64(compressed) + '!', z64(compressed[:-1]), z64(compressed + b'x'),
                        z64(compressed * 2), z64(b'bad'), 'z64:!@#$'):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                codec.decode_passthrough(payload, transform=False)
        with patch.object(codec, '_MAX_COMPRESSED_BYTES', len(compressed) - 1), self.assertRaises(ValueError):
            codec.decode_passthrough(z64(compressed), transform=False)
        with patch.object(codec, 'DEFAULT_MAX_ANIM_BYTES', 32), self.assertRaises(ValueError):
            codec.decode_passthrough(z64(zlib.compress(b' ' * 8192 + b'[]')), transform=False)
        self.assertFalse(codec._CACHE)

    def test_lru_order_and_both_size_bounds(self):
        def decode(value):
            self.key.value = value
            payload = codec.encode_passthrough([self.track])
            tracks, malformed = codec.decode_passthrough(payload, transform=False)
            self.assertFalse(malformed)
            self.assertEqual(tracks[0].keyframes[0].value, value)

        with patch.object(codec, '_MAX_ENTRIES', 2):
            decode(1)
            first = next(iter(codec._CACHE))
            decode(2)
            decode(1)
            decode(3)
            self.assertEqual(len(codec._CACHE), 2)
            self.assertIn(first, codec._CACHE)
        cost = codec._CACHE[first][0]
        with patch.object(codec, '_MAX_TOTAL_BYTES', cost + 1):
            decode(4)
            self.assertEqual(len(codec._CACHE), 1)
        codec.clear_passthrough_cache()
        with patch.object(codec, '_MAX_ENTRY_BYTES', cost - 1):
            decode(5)
            self.assertFalse(codec._CACHE)
