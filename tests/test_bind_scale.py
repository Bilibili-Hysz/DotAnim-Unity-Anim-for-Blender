# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Signed Unity bind scales, bounded FBX metadata and immutable curve conversion."""

import json
from math import inf
from pathlib import Path
from struct import Struct, pack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import _core_import  # noqa: F401
from dotanim.core import AnimClipIR, Keyframe, TransformTrack, bind_scale

MUSCLE = 'Muscle Strand'
MIRROR = 'GeoSphere002'
BIND = (11.4556, 3.1106, 3.1106)
NEGATIVE = (-1.133,) * 3
MODELS = [(1, 'Root', 0, None), (2, MUSCLE, 1, BIND), (3, MIRROR, 2, NEGATIVE),
          (4, 'Tip', 2, BIND), (5, 'Tip', 3, NEGATIVE)]


def binary_fbx(version=7500, precision='D'):
    header = Struct('<QQQB' if version >= 7500 else '<IIIB')
    data = bytearray(b'Kaydara FBX Binary  \x00\x1a\x00' + pack('<I', version))

    def prop(value):
        if isinstance(value, bytes):
            return b'S' + pack('<I', len(value)) + value
        if isinstance(value, int):
            return b'L' + pack('<q', value)
        return precision.encode() + pack('<' + precision.lower(), value)

    def node(tag, values=(), children=(), raw=b''):
        start = len(data)
        props = raw or b''.join(map(prop, values))
        data.extend(bytes(header.size) + tag + props)
        for child in children:
            node(*child)
        if children:
            data.extend(bytes(header.size))
        header.pack_into(data, start, len(data), len(values) or int(bool(raw)), len(props), len(tag))

    # This array declares zlib encoding but deliberately contains invalid compressed bytes.
    array = b'd' + pack('<III', 9000, 1, 3) + b'bad'
    models = [(b'Geometry', (), [(b'Vertices', (), (), array)])]
    links = []
    for uid, name, parent, scale in MODELS:
        fields = []
        if scale:
            fields.append((b'Properties70', (), [(b'P', [b'Lcl Scaling', b'Lcl Scaling', b'', b'A', *scale])]))
        models.append((b'Model', [uid, name.encode() + b'\x00\x01Model', b'LimbNode'], fields))
        links.append((b'C', [b'OO', uid, parent]))
    node(b'Objects', children=models)
    node(b'Connections', children=links)
    return bytes(data) + bytes(header.size)


def ascii_fbx():
    lines = ['; FBX', 'Objects: {']
    for uid, name, parent, scale in MODELS:
        lines.append(f'Model: {uid}, "Model::{name}", "LimbNode" {{')
        if scale:
            lines.extend(['Properties70: {', f'P: "Lcl Scaling", "Lcl Scaling", "", "A", {scale[0]}, {scale[1]}, {scale[2]}', '}'])
        lines.append('}')
    lines.extend(['}', 'Connections: {'])
    lines.extend(f'C: "OO", {uid}, {parent}' for uid, _, parent, _ in MODELS)
    return '\n'.join([*lines, '}']).encode()


def prefab():
    return ''.join(f'''--- !u!1 &{uid + 100}
GameObject:
  m_Name: "{name}"
--- !u!4 &{uid}
Transform:
  m_GameObject: {{fileID: {uid + 100}}}
  m_Father: {{fileID: {parent}}}
  m_LocalScale: {{x: {x}, y: {y}, z: {z}}}
''' for uid, name, parent, (x, y, z) in MODELS[1:])


class BindScaleTests(unittest.TestCase):
    def test_fbx(self):
        for data in (binary_fbx(7300), binary_fbx(7500, 'F'), ascii_fbx()):
            with self.subTest(header=data[:28]), patch('zlib.decompress', side_effect=AssertionError):
                table = bind_scale.parse_fbx_bind_scales(data)
                self.assertEqual(table.source_kind, 'fbx')
                self.assertEqual(len(table.by_path), 4)
                self.assertEqual(table.ambiguous_names, {'Tip'})
                self.assertIsNone(table.resolve('Other/Tip', 'Tip'))
                for path, expected in [(f'{MUSCLE}/Tip', BIND), (f'Root/{MUSCLE}/{MIRROR}/Tip', NEGATIVE),
                                       (f'Arm/Root/{MUSCLE}/Tip', BIND), (MIRROR, NEGATIVE)]:
                    v = table.resolve(path, path.rsplit('/', 1)[-1])
                    for a, b in zip(v, expected, strict=True):
                        self.assertAlmostEqual(a, b, places=5)

    def test_invalid_nodes_and_hierarchy(self):
        data = binary_fbx()
        for raw in (data[:22], data[:27], data[:-1], data[:27] + bytes([255]) * 8 + data[35:],
                    ascii_fbx().replace(b'"OO", 1, 0', b'"OO", 1, 3')):
            with self.assertRaises(ValueError):
                bind_scale.parse_fbx_bind_scales(raw)
        with patch.object(bind_scale, '_MAX_NODES', 1), self.assertRaises(ValueError):
            bind_scale.parse_fbx_bind_scales(data)

    def test_prefab_and_scene(self):
        with TemporaryDirectory() as tmp:
            for ext in ('.prefab', '.unity'):
                path = Path(tmp, 'model' + ext)
                path.write_text(prefab(), encoding='utf-8-sig')
                table = bind_scale.load_bind_scales_from_file(path)
                self.assertEqual(table.source_kind, 'prefab')
                self.assertEqual(table.by_path[f'{MUSCLE}/{MIRROR}'], NEGATIVE)
                self.assertNotIn('Tip', table.by_name)

    def test_anim_start_and_fallback(self):
        axes = tuple([Keyframe(1, a), Keyframe(3, a + 2)] for a in BIND)
        clip = AnimClipIR('Ref', transform_tracks=[TransformTrack(MUSCLE, scale=axes)])
        for time, delta in [(0, 0), (2, 1), (5, 0)]:
            clip.settings.start_time = time
            table = bind_scale.extract_anim_bind_scales(clip)
            self.assertEqual(table.source_kind, 'anim')
            self.assertEqual(table.by_name[MUSCLE], tuple(a + delta for a in BIND))

    def test_json(self):
        bones = {'a\\b': BIND, 'c/b': [1, 1, 1], MIRROR: NEGATIVE}
        for obj in (bones, {'schema_version': 1, 'bones': bones}):
            table = bind_scale.parse_bind_scale_json(json.dumps(obj))
            self.assertEqual(table.by_name, {MIRROR: NEGATIVE})
            self.assertEqual(table.by_path, {'a/b': BIND, MIRROR: NEGATIVE})
            self.assertIsNone(table.resolve('c/b', 'b'))
        for value in (inf, -inf, float('nan'), 0, 1e-9, True, '2', None):
            with self.assertRaises(ValueError):
                bind_scale.parse_bind_scale_json(json.dumps({'bad': [1, value, 1]}))
        for text in ('[]', '{"schema_version":2,"bones":{}}', '{"bad":[1,2]}'):
            with self.assertRaises(ValueError):
                bind_scale.parse_bind_scale_json(text)

    def test_bounds_and_resolution(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'model.FBX')
            path.write_bytes(binary_fbx())
            with patch.object(bind_scale, '_MAX_FBX_BYTES', 20), self.assertRaises(ValueError):
                bind_scale.load_bind_scales_from_file(path)
        table = bind_scale.parse_bind_scale_json(json.dumps({'Arm/Tip': BIND, 'Tip': [1, 1, 1]}))
        self.assertIsNone(table.resolve('Tip', 'Tip'))
        self.assertEqual(table.resolve('Arm/Tip', 'Tip'), BIND)
        self.assertFalse(bind_scale.is_non_unit_bind_scale((1.00001, 1, 1)))
        self.assertTrue(bind_scale.is_non_unit_bind_scale((-1, 1, 1)))

    def test_signed_channels_and_slopes(self):
        channels = tuple([Keyframe(1, 8, -4, 6, 7, 3, .1, .2), Keyframe(2, 1, inf, -inf)] for _ in range(3))
        factors = (2, -4, 8)
        pose = bind_scale.normalize_scale_channels(channels, factors)
        self.assertEqual(pose[1][0], Keyframe(1, -2, 1, -1.5, 7, 3, .1, .2))
        self.assertEqual(pose[1][1].in_slope, -inf)
        self.assertIsNot(pose[0][0], channels[0][0])
        self.assertEqual(bind_scale.denormalize_scale_channels(pose, factors), channels)
        self.assertEqual(bind_scale.denormalize_scale_sample((4, -2, 1), factors), (8, 8, 8))
