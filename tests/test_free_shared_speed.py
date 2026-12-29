# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepared sampling, validated storage and bounded AnimationClip I/O."""

import json
import os
import tracemalloc
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from test_h25_safety import Action, metadata, snapshots
from dotanim.core import evaluator
from dotanim.core.codec import yaml_parser, yaml_writer, write_anim_file, write_anim_text
from dotanim.core.humanoid.sampling import prepare_human_track, sample_human_track
from dotanim.core.ir import AnimClipIR, FloatTrack, Keyframe


class Sampling(unittest.TestCase):
    def test_common_and_staggered_knots(self):
        channels = tuple([
            Keyframe(0., v), Keyframe(.5, 0.), Keyframe(1., -v, .5, -.1, 3, 3, .2, .7),
        ] for v in (.5, .25, 0., .75))
        modes = [(1, 0)] * 4
        with patch.object(evaluator, '_packed_rotation_knots', return_value=False):
            expected = evaluator.align_quaternion_keys(channels, modes)
        with patch.object(evaluator, 'prepare_curve_evaluator', side_effect=AssertionError):
            actual = evaluator.align_quaternion_keys(channels, modes)
        self.assertEqual(repr(actual), repr(expected))
        staggered = (channels[0][:1] + [Keyframe(.75, .2)], *channels[1:])
        with patch.object(evaluator, '_packed_rotation_knots', return_value=False):
            expected = evaluator.align_quaternion_keys(staggered, modes)
        self.assertEqual(repr(evaluator.align_quaternion_keys(staggered, modes)), repr(expected))
        for keys in channels:
            keys.insert(1, Keyframe(0., -keys[0].value))
        with patch.object(evaluator, '_packed_rotation_knots', return_value=False):
            expected = evaluator.align_quaternion_keys(channels, modes)
        self.assertEqual(repr(evaluator.align_quaternion_keys(channels, modes)), repr(expected))

    def test_prepared_weighted_step_and_packed_hold(self):
        keys = [Keyframe(0., 1., out_slope=3., weighted_mode=2, out_weight=.6),
                Keyframe(.5, -1., in_slope=2., weighted_mode=1, in_weight=.2), Keyframe(1., 2.)]
        stepped = [Keyframe(0., 0.), Keyframe(.5, 1., out_slope=float('inf')), Keyframe(1., 4.)]
        packed = evaluator.packed_rotation_samples((keys, stepped, keys, keys))
        self.assertEqual(evaluator.evaluate_curve(packed[0], .8), -1.)
        times = [i / 64 for i in range(-96, 160)] + [.5, .2, 1., 0., .75]
        for pre, post in ((2, 2), (1, 0), (4, 3)):
            for axis in (keys, *packed):
                sample = evaluator.prepare_curve_evaluator(axis, pre, post)
                track = FloatTrack('', 'RootT.x', 95, axis, pre, post)
                dense = prepare_human_track(track, 7.5)
                for time in times:
                    self.assertEqual(sample(time), evaluator.evaluate_curve(axis, time, pre, post))
                    self.assertEqual(dense(time), sample_human_track(track, time, 7.5))


class Storage(unittest.TestCase):
    def test_snapshot_cold_validation_live_digest_and_budget(self):
        self.addCleanup(snapshots.clear_snapshot_validation_cache)
        action = Action()
        row = dict(path='', attribute='RootQ.x', class_id=95, keyframes=[[0, 1, 0, 0, 0, 0, .3, .3]])
        group = dict(present=True, cal_digest='cal', fc_digest='fc', tracks=[row])
        data = dict(version=1, rate=60, frame_start=7, groups={'root_q': group})
        key = snapshots.SOURCE_FIDELITY_KEY
        action[key] = snapshots.encode_source_snapshot(json.dumps(data).encode()).decode()
        with patch.object(snapshots, 'Keyframe', side_effect=AssertionError):
            view = snapshots.humanoid_snapshot_metadata(action, None)
        self.assertEqual((view['rate'], view['frame_start']), (60, 7))
        self.assertNotIn('tracks', view['groups']['root_q'])
        with patch.object(snapshots, '_verified_payload', side_effect=AssertionError):
            self.assertIs(view, snapshots.humanoid_snapshot_metadata(action, None))
        snapshots.clear_snapshot_validation_cache()
        with patch.object(snapshots, '_MAX_SOURCE_FIDELITY_EXPANDED_BYTES', 100):
            self.assertIsNone(snapshots.humanoid_snapshot_metadata(action, None))
        group['present'] = False
        action[key] = snapshots.encode_source_snapshot(json.dumps(data).encode()).decode()
        self.assertEqual(snapshots.inspect_source_fidelity(action, None).state, 'INVALID')
        action[key] = 'corrupt'
        self.assertIsNone(snapshots.humanoid_snapshot_metadata(action, None))

    def test_metadata_is_slot_local_after_replacement(self):
        self.addCleanup(snapshots.clear_snapshot_validation_cache)
        action = Action()
        first, second = action.slots = [SimpleNamespace(handle=i, target_id_type='OBJECT') for i in (1, 2)]
        key = snapshots.SOURCE_FIDELITY_KEY
        action[key] = {}
        for slot, rate in ((first, 24), (second, 60)):
            data = dict(version=1, rate=rate, frame_start=1, groups={})
            action[key][str(slot.handle)] = snapshots.encode_source_snapshot(json.dumps(data).encode()).decode()
        self.assertEqual(snapshots.humanoid_snapshot_metadata(action, first)['rate'], 24)
        self.assertEqual(snapshots.humanoid_snapshot_metadata(action, second)['rate'], 60)
        action[key]['1'] = action[key]['2']
        self.assertEqual(snapshots.humanoid_snapshot_metadata(action, first)['rate'], 60)
        action[key]['2'] = 'corrupt'
        self.assertIsNone(snapshots.humanoid_snapshot_metadata(action, second))
        self.assertEqual(snapshots.humanoid_snapshot_metadata(action, first)['rate'], 60)

    def test_positional_rows_and_default_writes(self):
        codec = metadata.passthrough_codec
        keys = [Keyframe(i, .75, .3, -.7, 34, 3, .2, .6) for i in range(100)]
        track = FloatTrack('Other', 'value', 114, keys)
        self.assertTrue(codec.encode_passthrough([track]).startswith('z85:'))
        row, = codec.read_rows(codec.encode_passthrough([track], compact=True))
        self.assertEqual(codec.stored_track(row, transform=False), track)
        for index, invalid in ((0, True), (4, .5), (5, False), (6, '1')):
            bad = row['keyframes'][0].copy()
            bad[index] = invalid
            with self.assertRaises(ValueError):
                codec.stored_track(dict(row, keyframes=[bad]), transform=False)


class FileIO(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / 'Fallback.anim'
        self.clip = AnimClipIR('Export')

    def test_single_pass_and_fallback(self):
        raw = (b'AnimationClip:\n  serializedVersion: 7\n  m_FloatCurves:\n  - curve:\n      m_Curve:\n'
               b'      - {time: 0, value: 1}\n    attribute: RootT.x\n    classID: 95\n'
               b'  m_Events:\n  - time: 0\n  m_AnimationClipSettings:\n    m_LoopTime: 1\n')
        self.path.write_bytes(raw.ljust(512 * 1024, b' '))
        with patch.object(yaml_parser, '_preview_windows', side_effect=AssertionError):
            preview = yaml_parser.inspect_anim_preview(self.path)
        self.assertEqual((preview.name, preview.clip_type, preview.event_count), ('Fallback', 'Humanoid', 1))
        self.assertEqual((preview.sample_rate, preview.start_time, preview.loop_time), (None, None, True))
        self.path.write_bytes(raw.replace(b'value: 1', b'value: broken'))
        self.assertEqual(yaml_parser.inspect_anim_preview(self.path), preview)
        self.path.write_bytes(raw.ljust(512 * 1024 + 1, b' '))
        with patch.object(yaml_parser, '_parse_lines', side_effect=AssertionError):
            self.assertFalse(yaml_parser.inspect_anim_preview(self.path).complete)
        for suffix in (b'\x00', b'\xff'):
            self.path.write_bytes(raw + suffix)
            with self.assertRaises(ValueError):
                yaml_parser.inspect_anim_preview(self.path)

    def test_deferred_editor_and_opaque_overwrite(self):
        row = ('  - curve:\n      m_Curve:\n      - {time: 0, value: 1, outSlope: 2}\n'
               '      - {time: 1, value: 2}\n    path: Face\n    attribute: blendShape.A\n    classID: 137\n')
        head = 'AnimationClip:\n  m_EditorCurves:\n'
        runtime = '  m_FloatCurves:\n' + row.replace('Shape.A', 'Shape.B') + '  m_FloatCurves:\n' + row
        self.path.write_bytes((head + row + runtime).encode())
        write_anim_file(self.clip, self.path)
        for changed in (row.replace('outSlope: 2', 'outSlope: 5'), row.replace('value: 1', 'value: 7'),
                        row.replace('time: 1', 'time: 2'),
                        row.replace('outSlope: 2', 'outSlope: 2, weightedMode: 2, outWeight: .8'),
                        row.replace('    path:', '      m_PreInfinity: 1\n    path:'),
                        row + '  m_PPtrCurves: [{}]\n'):
            raw = (head + changed + runtime).encode()
            self.path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, 'skipped sections'):
                write_anim_file(self.clip, self.path)
            self.assertEqual(self.path.read_bytes(), raw)

    def test_overwrite_review_limits_and_euler_mirror(self):
        from dotanim.core.ir import TransformTrack
        from dotanim.core.math_utils import unity_euler_to_quat

        angles = (27, 46, 73)
        quat = unity_euler_to_quat(*angles)
        rotation = tuple([Keyframe(0, quat[i])] for i in (1, 2, 3, 0))
        text = write_anim_text(AnimClipIR('Turn', transform_tracks=[TransformTrack('Rig', rotation=rotation)]))
        editor = ''.join(
            f'  - curve: {{m_Curve: [{{time: 0, value: {value}}}]}}\n'
            f'    attribute: localEulerAngles.{axis}\n    classID: 4\n    path: Rig\n'
            for axis, value in zip('xyz', angles, strict=True)
        )
        raw = text.replace('  m_EulerEditorCurves: []\n', '  m_EulerEditorCurves:\n' + editor).encode()
        self.path.write_bytes(raw)
        with patch.object(yaml_parser, 'MAX_KEYFRAMES', 6), self.assertRaisesRegex(ValueError, 'decoded'):
            write_anim_file(self.clip, self.path)
        with self.assertRaisesRegex(ValueError, 'size limit'):
            write_anim_file(self.clip, self.path, max_bytes=len(raw) - 1)
        self.assertEqual(self.path.read_bytes(), raw)
        write_anim_file(self.clip, self.path)
        self.path.write_bytes(raw.replace(b'value: 27}', b'value: 47}'))
        with self.assertRaisesRegex(ValueError, 'm_EulerEditorCurves'):
            write_anim_file(self.clip, self.path)

    def test_trailing_document_digest_and_error_order(self):
        raw = b'AnimationClip:\n  m_Name: One\n---\nOther:\n' + b'# extra\n' * 20000
        self.path.write_bytes(raw)
        _, digest, error = yaml_parser.review_anim_destination(self.path, max_bytes=None, digest_only=False)
        self.assertEqual(digest, sha256(raw).digest())
        self.assertIn('multiple_yaml_documents', str(error))
        self.path.write_bytes(b'not yaml')
        with patch.object(yaml_writer, 'write_anim_stream', side_effect=ValueError('serialize first')):
            with self.assertRaisesRegex(ValueError, 'serialize first'):
                write_anim_file(self.clip, self.path)

    def test_stream_memory_and_pre_replace_digest(self):
        self.path.write_bytes(write_anim_text(self.clip).encode() + b'# comment line\n' * 150000)
        size = self.path.stat().st_size
        tracemalloc.start()
        try:
            write_anim_file(self.clip, self.path)
            self.assertLess(tracemalloc.get_traced_memory()[1], size)
        finally:
            tracemalloc.stop()
        stat = self.path.stat()
        changed = self.path.read_bytes().replace(b'Export', b'Edited')
        serialize = yaml_writer.write_anim_stream

        def edit(*args, **kwargs):
            serialize(*args, **kwargs)
            self.path.write_bytes(changed)
            os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

        with patch.object(yaml_writer, 'write_anim_stream', edit), self.assertRaisesRegex(ValueError, 'changed'):
            write_anim_file(self.clip, self.path)
        self.assertEqual(self.path.read_bytes(), changed)
