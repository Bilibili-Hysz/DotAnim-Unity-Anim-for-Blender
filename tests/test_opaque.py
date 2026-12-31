# SPDX-License-Identifier: GPL-3.0-or-later
"""Opaque Unity sections and overwrite safety."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_h25_safety import Action, metadata
from dotanim.core.codec import inspect_anim_preview, parse_anim_text, write_anim_file, write_anim_text, yaml_parser
from dotanim.core.ir import AnimClipIR
from opaque_fixture import INTEGER, MAPPING, PPTR, REF, binding, mixed


class OpaqueTests(unittest.TestCase):
    def test_unity_versions(self):
        path = Path(self.enterContext(TemporaryDirectory())) / 'Mixed.anim'
        for version in (6, 7, 8):
            with self.subTest(version=version):
                text = mixed(version)
                path.write_bytes(text.replace('\n', '\r\n').encode())
                self.assertFalse(inspect_anim_preview(path).unsupported_sections)
                clip = parse_anim_text(path.read_bytes().decode())
                self.assertFalse(clip.overwrite_blockers)
                opaque = clip.opaque_sections
                self.assertEqual(opaque.pptr_mapping_yaml, MAPPING)
                self.assertEqual(opaque.pptr_curves_yaml, PPTR)
                self.assertEqual(opaque.int_curves_yaml, INTEGER if version >= 7 else '')
                self.assertEqual(opaque.has_v8_metadata, version == 8)
                self.assertEqual(opaque.source_yaml_version, version)
                self.assertEqual(opaque.max_time, 3.25)
                self.assertEqual(opaque.min_time, 0)
                self.assertEqual(opaque.curves[0].key_count, 2)
                self.assertEqual([c.binding_index for c in opaque.curves], [1, 0] if version >= 7 else [0])
                self.assertEqual(len(clip.float_tracks), 2 if version >= 7 else 1)
                if version >= 7:
                    self.assertTrue(clip.float_tracks[1].is_int_curve)
                clip.transform_tracks[0].position[0][0].value = 9
                result = parse_anim_text(write_anim_text(clip))
                self.assertFalse(result.overwrite_blockers)
                self.assertEqual(result.opaque_sections, opaque)
                self.assertEqual(result.settings.stop_time, 3.25)
                self.assertEqual(result.transform_tracks, clip.transform_tracks)
                self.assertEqual(result.float_tracks, clip.float_tracks)
                write_anim_file(result, path)
                before = path.read_bytes()
                with self.assertRaises(ValueError):
                    write_anim_file(AnimClipIR('Empty'), path)
                self.assertEqual(path.read_bytes(), before)

    def test_int_without_table_and_reordered_sections(self):
        source = 'AnimationClip:\n  m_IntCurves:\n' + INTEGER
        clip = parse_anim_text(source)
        self.assertFalse(clip.overwrite_blockers)
        self.assertEqual(parse_anim_text(write_anim_text(clip)).opaque_sections, clip.opaque_sections)
        clip.transform_tracks = parse_anim_text(mixed()).transform_tracks
        result = parse_anim_text(write_anim_text(clip))
        self.assertFalse(result.overwrite_blockers)
        self.assertEqual(result.opaque_sections, clip.opaque_sections)
        block = '  m_PPtrCurves:\n' + PPTR
        clip = parse_anim_text(mixed().replace(block, '') + block)
        self.assertFalse(clip.overwrite_blockers)
        self.assertEqual(clip.opaque_sections.pptr_curves_yaml, PPTR)

    def test_invalid_sections(self):
        for old, new, section in (
            ('m_CompressedRotationCurves: []', 'm_CompressedRotationCurves: [1]', 'm_CompressedRotationCurves'),
            ('isPPtrCurve: 1', 'isPPtrCurve: 0', 'm_PPtrCurves'),
            (binding(7, True), binding(7, True).replace('typeID: 137', 'typeID: 1'), 'm_PPtrCurves'),
            (binding(7, True), binding(7, True).replace('fileID: 0', 'fileID: 1'), 'm_PPtrCurves'),
            (binding(7, False), '', 'm_IntCurves'),
            (binding(7, True), binding(7, True) * 2, 'm_ClipBindingConstant'),
            (binding(7, True), binding(7, True) + '      extra: 2\n', 'm_ClipBindingConstant'),
            (MAPPING, '    - {fileID: 0}\n', 'm_PPtrCurves'),
            (REF, '{fileID: 1, fileID: 1}', 'm_ClipBindingConstant'),
            (PPTR, '', 'm_ClipBindingConstant'),
            ('time: 3.25', 'time: NaN', 'm_PPtrCurves'),
            ('time: 3.25', 'time: 2\n      time: 4', 'm_PPtrCurves'),
            ('time: 3.25', 'time 2', 'm_PPtrCurves'),
            (INTEGER, INTEGER.replace('time: 0.5', 'time: inf'), 'm_IntCurves'),
            (INTEGER, INTEGER.replace('value: 4', 'value: 4\n        value: 2'), 'm_IntCurves'),
            (INTEGER, INTEGER.replace('inSlope: Infinity', 'inSlope: NaN'), 'm_IntCurves'),
            (INTEGER, INTEGER.replace('inWeight: 0.25', 'inWeight: 1e400'), 'm_IntCurves'),
        ):
            with self.subTest(change=new):
                result = parse_anim_text(mixed().replace(old, new))
                self.assertIn(section, result.overwrite_blockers)
                if section in ('m_PPtrCurves', 'm_IntCurves'):
                    self.assertNotIn(section, result.opaque_sections.section_names if result.opaque_sections else ())

    def test_malformed_blocks_are_protected(self):
        path = Path(self.enterContext(TemporaryDirectory())) / 'Malformed.anim'
        for section, body in (
            ('m_CompressedRotationCurves', '    data: bad'),
            ('m_ClipBindingConstant', '   genericBindings:\n   - serializedVersion: 2'),
            ('m_ClipBindingConstant', '   pptrCurveMapping:\n   - {fileID: 0}'),
        ):
            with self.subTest(body=body):
                source = f'AnimationClip:\n  {section}:\n{body}\n'
                self.assertIn(section, parse_anim_text(source).overwrite_blockers)
                path.write_bytes(source.encode())
                self.assertIn(section, inspect_anim_preview(path).unsupported_sections)
                with self.assertRaises(ValueError):
                    write_anim_file(AnimClipIR('Replacement'), path)
                self.assertEqual(path.read_bytes(), source.encode())

    def test_budgets_and_version(self):
        for field, limit in (('MAX_TRACKS', 4), ('MAX_KEYFRAMES', 11)):
            with patch.object(yaml_parser, field, limit), self.assertRaisesRegex(ValueError, 'decoded'):
                parse_anim_text(mixed())
        for source, target in ((7, 6), (8, 7), (8, 6)):
            with self.assertRaises(ValueError):
                write_anim_text(parse_anim_text(mixed(source)), yaml_version=target)

    def test_storage(self):
        action = Action()
        clip = parse_anim_text(mixed(8))
        metadata.store_clip_metadata(action, clip)
        restored = AnimClipIR('Restored')
        metadata.restore_clip_metadata(action, restored)
        self.assertEqual(restored.opaque_sections, clip.opaque_sections)
        self.assertFalse(restored.overwrite_blockers)
        self.assertFalse(metadata.protected_components(clip, preserved_by=restored))
        altered = parse_anim_text(mixed(8).replace('time: 3.25', 'time: 2'))
        self.assertIn('m_PPtrCurves', metadata.protected_components(clip, preserved_by=altered))
        for value in ('', 'z64:broken', '[]', None):
            restored = AnimClipIR('Restored')
            action[metadata.PASSTHROUGH_OPAQUE] = value
            self.assertEqual(metadata.get_skipped_sections(action), clip.opaque_sections.section_names)
            with self.assertLogs(metadata.__name__, level='WARNING'):
                metadata.restore_clip_metadata(action, restored)
            self.assertIsNone(restored.opaque_sections)
        with patch.object(metadata.passthrough_codec, '_MAX_COMPRESSED_BYTES', 1), self.assertWarns(UserWarning):
            metadata.store_clip_metadata(action, clip)
        self.assertNotIn(metadata.PASSTHROUGH_OPAQUE, action)
        self.assertEqual(metadata.get_skipped_sections(action), clip.opaque_sections.section_names)
