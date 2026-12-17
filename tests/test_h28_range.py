# SPDX-License-Identifier: GPL-3.0-or-later
"""Check Unity float32 key ranges through the codec and export service."""

import unittest
from math import inf, nextafter
from unittest.mock import patch

import test_h25_safety as safety
from dotanim.core.codec import parse_anim_text, write_anim_file, write_anim_text
from dotanim.core.ir import Keyframe, TransformTrack


def key_text(vector, **fields):
    section = 'm_RotationCurves' if vector else 'm_FloatCurves'
    row = {'time': '0', 'value': '1', **fields}
    lines = ['AnimationClip:', f'  {section}:', '  - curve:', '      m_Curve:', '      - serializedVersion: 3']
    for name, token in row.items():
        if vector and name != 'time':
            token = f'{{w: {token}, z: 0, y: 1, x: 0}}'
        lines.append(f'        {name}: {token}')
    return '\n'.join(lines) + '\n'


def keys(clip):
    if clip.transform_tracks:
        return [channel[0] for channel in clip.transform_tracks[0].rotation]
    return clip.float_tracks[0].keyframes


class KeyRangeTests(unittest.TestCase):
    def test_overflow_on_read_and_write(self):
        fields = {'time': 'time', 'value': 'value', 'inSlope': 'in_slope', 'outSlope': 'out_slope',
                  'inWeight': 'in_weight', 'outWeight': 'out_weight'}
        for vector in (False, True):
            for field, attribute in fields.items():
                for number in (1e39, -1e44, float.fromhex('0x1.ffffffp127')):
                    with self.subTest(vector=vector, field=field, number=number):
                        with self.assertRaises(ValueError):
                            parse_anim_text(key_text(vector, **{field: str(number)}))
                        clip = parse_anim_text(key_text(vector))
                        components = keys(clip)
                        for key in components if field == 'time' else components[-1:]:
                            setattr(key, attribute, number)
                        with self.assertRaises(ValueError):
                            write_anim_text(clip)

    def test_finite_boundary_and_unrestricted_weights_round_trip_without_narrowing(self):
        just_below_overflow = nextafter(float.fromhex('0x1.ffffffp127'), 0.0)
        for vector in (False, True):
            for number in (3.4028235e38, -3.4028235e38, just_below_overflow, -just_below_overflow, 1e-50):
                with self.subTest(vector=vector, number=number):
                    text = key_text(vector, time=number, value=-number, inSlope=number, outSlope=-number,
                                    inWeight=-number, outWeight=number)
                    expected = Keyframe(number, -number, number, -number, in_weight=-number, out_weight=number)
                    clip = parse_anim_text(text)
                    self.assertEqual(keys(clip)[-1], expected)
                    self.assertEqual(keys(parse_anim_text(write_anim_text(clip)))[-1], expected)

    def test_numeric_overflow_cannot_become_a_step(self):
        for field in ('inSlope', 'outSlope'):
            for token in ('1e400', '-1E+400', '+9.99e999'):
                for text in (key_text(False, **{field: token}),
                             key_text(True) + f'        {field}: {token} # Infinity\n',
                             key_text(True) + f'        {field}: {{z: -Infinity, w: {token}, x: .inf, y: 1}}\n',
                             key_text(True) + f'        {field}: {{x: 0, y: 1, z: 0, w: {token}, "w": .inf}}\n'):
                    with self.subTest(text=text), self.assertRaises(ValueError):
                        parse_anim_text(text)

    def test_signed_step_spellings_round_trip(self):
        for positive, negative in (('Infinity', '-Infinity'), ('+Inf', '-iNF'), ('.inf', '-.Inf'),
                                   ('+.INF', '-.inf'), ('1.#INF', '-1.#INF'), ('+1.#inf', '-1.#Inf'),
                                   ('∞', '−∞'), ('+∞', '-∞')):
            for vector in (False, True):
                with self.subTest(positive=positive, negative=negative, vector=vector):
                    text = key_text(vector, inSlope=negative) + f'        outSlope: {positive} # STEP\n'
                    clip = parse_anim_text(text)
                    self.assertEqual(keys(clip)[-1].in_slope, -inf)
                    self.assertTrue(all(key.out_slope == inf for key in keys(clip)))
                    self.assertEqual(keys(parse_anim_text(write_anim_text(clip))), keys(clip))

    def test_overflow_fails_before_publication(self):
        case = safety.ExportSafetyTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        scalar = case.clip.float_tracks[0].keyframes[0]
        vector = Keyframe(0, 1)
        case.clip.transform_tracks.append(TransformTrack('Bone', position=(
            [Keyframe(0, 0)], [Keyframe(0, 0)], [vector],
        )))
        for key, field, number in ((scalar, 'value', 1e39), (vector, 'in_slope', -1e44)):
            with self.subTest(field=field), patch.object(key, field, number):
                case.assert_blocked(case.quick, case.source)
                case.assert_blocked(case.export, case.source)
                case.assert_blocked(lambda: case.export(case.copy), case.copy)
                case.assert_blocked(lambda: write_anim_file(case.clip, case.source), case.source)
                case.assert_blocked(lambda: write_anim_file(case.clip, case.copy), case.copy)
                result = safety.service.batch_export_actions([case.action], case.rig, case.assets, options=case.options)
                self.assertEqual(result.exported, ())
                self.assertEqual(len(result.failed), 1)
                self.assertEqual(list(case.assets.iterdir()), [case.source])
                self.assertEqual(case.source.read_bytes(), case.original)
        self.assertTrue(case.quick().backup_saved)
        parse_anim_text(case.source.read_text(encoding='utf-8'))
