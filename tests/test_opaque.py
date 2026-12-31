# SPDX-License-Identifier: GPL-3.0-or-later
"""Opaque Unity sections and overwrite safety."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_h25_safety import Action, metadata, planner, service
from dotanim.core.codec import inspect_anim_preview, parse_anim_text, write_anim_file, write_anim_text, yaml_parser
from dotanim.core.codec.yaml_bindings import binding_hash, float_clip_binding, opaque_binding_conflicts
from dotanim.core.ir import AnimClipIR, ClipBinding, ClipType, FloatTrack, Keyframe
from opaque_fixture import INTEGER, MAPPING, PPTR, REF, binding, mixed, reference_pptr


def native_pptr(class_id, *entries, script_id=0):
    curves = []
    rows = []
    for attribute, attribute_id, custom_type in entries:
        curves.append(f'''  - serializedVersion: 2
    curve:
    - time: 0
      value: {REF}
    attribute: '{attribute}'
    path: Face
    classID: {class_id}
    script: {{fileID: {script_id}}}
    flags: 2
''')
        rows.append(f'''    - serializedVersion: 2
      path: {binding_hash('Face')}
      attribute: {attribute_id}
      script: {{fileID: {script_id}}}
      typeID: {class_id}
      customType: {custom_type}
      isPPtrCurve: 1
      isIntCurve: 0
      isSerializeReferenceCurve: 0
      metaData: 0
''')
    # Reverse the table so positional matching cannot pass the round-trip checks.
    return (
        'AnimationClip:\n  serializedVersion: 8\n  m_PPtrCurves:\n' + ''.join(curves)
        + '  m_ClipBindingConstant:\n    genericBindings:\n' + ''.join(reversed(rows))
        + '    pptrCurveMapping:\n' + f'    - {REF}\n' * len(entries)
    )


class OpaqueTests(unittest.TestCase):
    def test_native_renderer_pptr_round_trip(self):
        material = ('m_Materials.Array.data[0]', 0, 21)
        for class_id, second in (
            (137, ('m_Materials.Array.data[1]', 1, 21)),
            (23, ('m_Materials.Array.data[1]', 1, 21)),
            (212, ('m_Sprite', 0, 23)),
            (120, ('m_Materials.Array.data[4294967295]', 4294967295, 21)),
        ):
            with self.subTest(class_id=class_id):
                clip = parse_anim_text(native_pptr(class_id, material, second))
                self.assertEqual(clip.unsupported_sections, ())
                opaque = clip.opaque_sections
                self.assertEqual(opaque.section_names, ('m_PPtrCurves',))
                self.assertEqual([(c.attribute, c.binding_index) for c in opaque.curves],
                                 [(material[0], 1), (second[0], 0)])
                restored = parse_anim_text(write_anim_text(clip))
                self.assertEqual(restored.unsupported_sections, ())
                self.assertEqual(restored.opaque_sections, opaque)

    def test_native_pptr_rejects_invalid_identities(self):
        material = 'm_Materials.Array.data[0]'
        sprite = ('m_Sprite', 0, 23)
        single = native_pptr(212, sprite)
        curve = single.split('  m_PPtrCurves:\n')[1].split('  m_ClipBindingConstant:')[0]
        for source in (
            single.replace(curve, curve * 2),
            native_pptr(212, (material, 0, 23)),
            native_pptr(212, ('m_Sprite', 0, 21)),
            native_pptr(137, (material, 0, 0)),
            native_pptr(137, (material, 1, 21)),
            native_pptr(137, (material, binding_hash(material), 21)),
            native_pptr(137, ('0', 0, 21)),
            native_pptr(137, ('m_Materials.Array.data[00]', 0, 21)),
            native_pptr(137, ('m_Materials.Array.data[4294967296]', 0, 21)),
            native_pptr(137, (material, 0, 21), script_id=80),
            native_pptr(137, sprite),
            native_pptr(212, sprite, script_id=80),
            native_pptr(212, sprite, sprite),
            native_pptr(212, ('m_Sprite', 1, 23)),
        ):
            with self.subTest(source=source):
                clip = parse_anim_text(source)
                self.assertIn('m_ClipBindingConstant', clip.unsupported_sections)
                self.assertIn('m_PPtrCurves', clip.unsupported_sections)
                self.assertIsNone(clip.opaque_sections)

    def test_native_pptr_export_conflicts(self):
        for class_id, attribute, reserved in ((137, 'm_Materials.Array.data[0]', 21), (212, 'm_Sprite', 23)):
            with self.subTest(attribute=attribute):
                clip = parse_anim_text(native_pptr(class_id, (attribute, 0, reserved)))
                for custom_type in (0, 8, 20, 21, 23, 24):
                    clip.bindings = (ClipBinding(binding_hash('Face'), 0, class_id, custom_type),)
                    expected = ('m_PPtrCurves',) if custom_type == reserved else ()
                    self.assertEqual(opaque_binding_conflicts(clip), expected)
                clip.bindings = (ClipBinding(binding_hash('Face'), binding_hash(attribute), class_id),)
                self.assertEqual(opaque_binding_conflicts(clip), ('m_PPtrCurves',))

    def test_unity_versions(self):
        path = Path(self.enterContext(TemporaryDirectory())) / 'Mixed.anim'
        for version in (6, 7, 8):
            with self.subTest(version=version):
                text = mixed(version)
                self.assertTrue(text.startswith('%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n--- !u!74 &7400000\n'))
                for section in ('m_Bounds:', 'm_ClipBindingConstant:', 'm_AnimationClipSettings:', 'm_EditorCurves: []'):
                    self.assertIn(section, text)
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
                self.assertEqual(result.settings.stop_time, 1.0)
                self.assertEqual(result.transform_tracks, clip.transform_tracks)
                self.assertEqual(result.float_tracks, clip.float_tracks)
                write_anim_file(result, path)
                before = path.read_bytes()
                with self.assertRaises(ValueError):
                    write_anim_file(AnimClipIR('Empty'), path)
                self.assertEqual(path.read_bytes(), before)

    def test_trimmed_zero_and_inferred_stops(self):
        for field, explicit_zero, expected in (('    m_StopTime: 1.0\n', False, 1.0),
                                                ('    m_StopTime: 0\n', True, 0.0), ('', False, 3.25)):
            with self.subTest(field=field):
                clip = parse_anim_text(mixed().replace('    m_StopTime: 1\n', field))
                self.assertFalse(clip.overwrite_blockers)
                self.assertEqual(clip.settings.explicit_zero_stop, explicit_zero)
                self.assertEqual(clip.opaque_sections.max_time, 3.25)
                result = parse_anim_text(write_anim_text(clip))
                self.assertFalse(result.overwrite_blockers)
                self.assertEqual(result.settings.stop_time, expected)
                self.assertEqual(result.opaque_sections, clip.opaque_sections)

    def test_imported_bounds_are_independent_of_action_settings(self):
        action = Action()
        clip = parse_anim_text(mixed().replace('m_StopTime: 1', 'm_StopTime: 0'))
        metadata.store_clip_metadata(action, clip)
        settings = action[metadata.SETTINGS]
        for key, changed in (('start_time', .25), ('stop_time', 2.0), ('_preserve_zero_stop', False)):
            for value in (settings[key], changed):
                with self.subTest(key=key, value=value), patch.dict(settings, {key: value}):
                    restored = AnimClipIR('Restored', sample_rate=clip.sample_rate)
                    metadata.restore_clip_metadata(action, restored)
                    failures = planner.opaque_invariance_failures(action, None, restored, service.ExportOptions(), None)
                    self.assertEqual(failures, clip.opaque_sections.section_names if value == changed else ())

    def test_opaque_bindings_require_script(self):
        for pptr, section in ((True, 'm_PPtrCurves'), (False, 'm_IntCurves')):
            row = binding(7, pptr)
            without_script = ''.join(line for line in row.splitlines(keepends=True) if 'script:' not in line)
            result = parse_anim_text(mixed().replace(row, without_script))
            self.assertIn('m_ClipBindingConstant', result.overwrite_blockers)
            self.assertIn(section, result.overwrite_blockers)
            self.assertIsNone(result.opaque_sections)

    def test_pptr_serialize_reference_requires_v7(self):
        clip = parse_anim_text(reference_pptr())
        self.assertFalse(clip.overwrite_blockers)
        self.assertFalse(clip.opaque_sections.has_int_curves)
        self.assertTrue(clip.opaque_sections.has_serialize_reference_curve)
        self.assertFalse(clip.opaque_sections.supports_version(6))
        self.assertEqual(parse_anim_text(write_anim_text(clip)).opaque_sections, clip.opaque_sections)
        with self.assertRaisesRegex(ValueError, 'm_PPtrCurves'):
            write_anim_text(clip, yaml_version=6)
        ordinary = parse_anim_text(mixed(pptr_only=True))
        self.assertFalse(parse_anim_text(write_anim_text(ordinary, yaml_version=6)).overwrite_blockers)

    def test_export_binding_collision(self):
        clip = parse_anim_text(mixed())
        track = FloatTrack('Face', 'blendShape.m_Materials.Array.data[0]', 137, [Keyframe(0, 1)])
        self.assertFalse(opaque_binding_conflicts(clip))
        clip.float_tracks.append(track)
        self.assertEqual(opaque_binding_conflicts(clip), ('m_PPtrCurves',))
        with self.assertRaisesRegex(ValueError, 'm_ClipBindingConstant.*m_PPtrCurves'):
            write_anim_text(clip)
        clip.float_tracks.pop()
        clip.bindings = (float_clip_binding(track),)
        self.assertEqual(opaque_binding_conflicts(clip), ('m_PPtrCurves',))
        with self.assertRaisesRegex(ValueError, 'm_ClipBindingConstant'):
            write_anim_text(clip)

    def test_numeric_opaque_identity_conflicts_with_transform(self):
        source = 'AnimationClip:\n  m_IntCurves:\n' + INTEGER.replace('path: Face', 'path: Hips').replace(
            'attribute: mode', 'attribute: 1').replace('classID: 114', 'classID: 4').replace('fileID: 80', 'fileID: 0')
        clip = parse_anim_text(source)
        self.assertFalse(clip.overwrite_blockers)
        clip.transform_tracks = parse_anim_text(mixed()).transform_tracks
        self.assertEqual(opaque_binding_conflicts(clip), ('m_IntCurves',))
        with self.assertRaisesRegex(ValueError, 'm_ClipBindingConstant.*m_IntCurves'):
            write_anim_text(clip)

    def test_empty_flow_section_continuations(self):
        path = Path(self.enterContext(TemporaryDirectory())) / 'Flow.anim'
        head = 'AnimationClip:\n  m_Name: Flow\n'
        tail = '  m_EulerCurves: []\n  m_SampleRate: 48\n'
        padding = '#' + 'x' * 300_000 + '\n'
        for key in ('m_CompressedRotationCurves', 'm_PPtrCurves', 'm_IntCurves', 'genericBindings', 'pptrCurveMapping'):
            nested = key in ('genericBindings', 'pptrCurveMapping')
            section = 'm_ClipBindingConstant' if nested else key
            indent = '    ' if nested else '  '
            parent = '  m_ClipBindingConstant:\n' if nested else ''
            child = indent + '  '
            for value in (' []', f'\n{child}[]', f'\n{child}[\n{child}]'):
                for extra in ('', f'{child}- data: broken\n'):
                    with self.subTest(key=key, value=value, extra=extra):
                        body = f'{parent}{indent}{key}:{value} # empty\n\n{child}# comment\n{extra}'
                        source = head + body + tail
                        expected = (section,) if extra else ()
                        clip = parse_anim_text(source)
                        self.assertEqual(clip.overwrite_blockers, expected)
                        self.assertEqual(clip.sample_rate, 48)
                        path.write_bytes(source.encode())
                        self.assertEqual(inspect_anim_preview(path).unsupported_sections, expected)
                        if extra:
                            with self.assertRaises(ValueError):
                                write_anim_file(AnimClipIR('Replacement'), path)
                            self.assertEqual(path.read_bytes(), source.encode())
                        path.write_bytes((head + padding + body + tail + padding).encode())
                        preview = inspect_anim_preview(path)
                        self.assertFalse(preview.complete)
                        self.assertEqual(preview.unsupported_sections, expected)

    def test_int_without_table_and_reordered_sections(self):
        source = 'AnimationClip:\n  m_IntCurves:\n' + INTEGER
        clip = parse_anim_text(source)
        self.assertFalse(clip.overwrite_blockers)
        self.assertEqual(parse_anim_text(write_anim_text(clip)).opaque_sections, clip.opaque_sections)
        clip.clip_type = ClipType.LEGACY
        clip.transform_tracks = parse_anim_text(mixed()).transform_tracks
        result = parse_anim_text(write_anim_text(clip))
        self.assertFalse(result.overwrite_blockers)
        self.assertEqual(result.opaque_sections, clip.opaque_sections)
        block = '  m_PPtrCurves:\n' + PPTR
        clip = parse_anim_text(mixed().replace(block, '') + block)
        self.assertFalse(clip.overwrite_blockers)
        self.assertEqual(clip.opaque_sections.pptr_curves_yaml, PPTR)

    def test_unbound_int_curves_cannot_drop_derived_bindings(self):
        for clip_type in (ClipType.GENERIC, ClipType.HUMANOID):
            for field in ('transform_tracks', 'float_tracks'):
                with self.subTest(clip_type=clip_type, field=field):
                    clip = parse_anim_text('AnimationClip:\n  m_IntCurves:\n' + INTEGER)
                    clip.clip_type = clip_type
                    setattr(clip, field, getattr(parse_anim_text(mixed()), field)[:1])
                    self.assertFalse(clip.bindings)
                    self.assertFalse(any(track.is_int_curve for track in clip.float_tracks))
                    with self.assertRaisesRegex(ValueError, 'Cannot combine unbound m_IntCurves with explicit bindings'):
                        write_anim_text(clip)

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
