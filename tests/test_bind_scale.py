# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Signed Unity bind scales, bounded FBX metadata and immutable curve conversion."""

from dataclasses import FrozenInstanceError
from io import BytesIO
import json
from math import inf
from pathlib import Path
from struct import Struct, pack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import _core_import  # noqa: F401
from dotanim.core import AnimClipIR, FloatTrack, Keyframe, TransformTrack, bind_scale
from dotanim.core.codec import write_anim_file
from dotanim.core.math_utils import blender_bone_quat_to_unity, quat_mul, unity_euler_to_quat

MUSCLE = 'Muscle Strand'
MIRROR = 'GeoSphere002'
BIND = (11.4556, 3.1106, 3.1106)
NEGATIVE = (-1.133,) * 3
REST_ANGLES = (5.49524, -0.53993, 0.88016)
REST_QUAT = (0.99880809, 0.04797084, -0.00433802, 0.00789771)
MODELS = [(1, 'Root', 0, None), (2, MUSCLE, 1, BIND), (3, MIRROR, 2, NEGATIVE),
          (4, 'Tip', 2, BIND), (5, 'Tip', 3, NEGATIVE)]


def rotation_fields(name):
    if name == MIRROR:
        return {'Lcl Rotation': REST_ANGLES}
    return {'PreRotation': (10., -20., 30.), 'Lcl Rotation': (23., -31., 51.),
            'PostRotation': (12., 23., -34.), 'RotationOrder': (3,), 'RotationActive': (1,)}


def binary_fbx(version=7500, precision='D', *, geometry_bytes=0, extra_models=(), extra_links=()):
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
    array = b'd' + pack('<III', 9000, 1, 3 + geometry_bytes) + b'bad' + bytes(geometry_bytes)
    models = [(b'Geometry', (), [(b'Vertices', (), (), array)])]
    links = []
    for uid, name, parent, scale in MODELS:
        fields = []
        if scale:
            props = [(b'P', [key.encode(), b'enum' if len(values) == 1 else b'Vector3D', b'', b'', *values])
                     for key, values in rotation_fields(name).items()]
            props.append((b'P', [b'Lcl Scaling', b'Lcl Scaling', b'', b'A', *scale]))
            fields.append((b'Properties70', (), props))
        models.append((b'Model', [uid, name.encode() + b'\x00\x01Model', b'LimbNode'], fields))
        links.append((b'C', [b'OO', uid, parent]))
    models.extend(extra_models)
    links.extend(extra_links)
    node(b'Objects', children=models)
    node(b'Connections', children=links)
    return bytes(data) + bytes(header.size)


def ascii_fbx():
    lines = ['; FBX', 'Objects: {']
    for uid, name, parent, scale in MODELS:
        lines.append(f'Model: {uid}, "Model::{name}", "LimbNode" {{')
        if scale:
            lines.extend(['Properties70: {', f'P: "Lcl Scaling", "Lcl Scaling", "", "A", {scale[0]}, {scale[1]}, {scale[2]}'])
            for key, values in rotation_fields(name).items():
                kind = 'enum' if len(values) == 1 else 'Vector3D'
                lines.append(f'P: "{key}", "{kind}", "", "", ' + ', '.join(map(str, values)))
            lines.append('}')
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
  m_LocalRotation: {{x: 0, y: 0.6, z: 0, w: 0.8}}
  m_LocalScale: {{x: {x}, y: {y}, z: {z}}}
''' for uid, name, parent, (x, y, z) in MODELS[1:])


class BindScaleTests(unittest.TestCase):
    def test_bind_compensation(self):
        empty = bind_scale.BindCompensation()
        self.assertTrue(empty.empty)
        self.assertFalse(bind_scale.BindCompensation(scales={MUSCLE: BIND}).empty)
        self.assertFalse(bind_scale.BindCompensation(rot_offsets={MIRROR: REST_QUAT}).empty)
        self.assertIsNot(empty.scales, bind_scale.BindCompensation().scales)
        self.assertIsNot(empty.rot_offsets, bind_scale.BindCompensation().rot_offsets)
        with self.assertRaises(FrozenInstanceError):
            empty.scales = {}

    def test_binary_file_skips_geometry(self):
        class TrackingStream(BytesIO):
            bytes_read = 0
            skipped = 0

            def read(self, size=-1):
                chunk = super().read(size)
                self.bytes_read += len(chunk)
                return chunk

            def seek(self, offset, whence=0):
                start = self.tell()
                pos = super().seek(offset, whence)
                self.skipped = max(self.skipped, pos - start)
                return pos

        for version in (7300, 7500):
            with self.subTest(version=version), TemporaryDirectory() as tmp:
                data = binary_fbx(version, geometry_bytes=2 << 20)
                path = Path(tmp, 'large.fbx')
                path.write_bytes(data)
                stream = TrackingStream(data)
                with patch.object(Path, 'open', return_value=stream):
                    table = bind_scale.load_bind_scales_from_file(path)
                self.assertEqual(table, bind_scale.parse_fbx_bind_scales(binary_fbx(version)))
                self.assertLess(stream.bytes_read, 8192)
                self.assertGreaterEqual(stream.skipped, 2 << 20)

    def check_quat(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-6)

    def test_fbx_rotation_orders(self):
        # Reference WXYZ values from Blender Euler.to_quaternion().
        expected = (
            (.82936090, .28614143, -.15365463, .45461392),  # XYZ
            (.87523508, .06066255, -.15365463, .45461392),  # XZY
            (.82936090, .28614143, -.31907165, .35843667),  # YZX
            (.87523508, .28614143, -.15365463, .35843667),  # YXZ
            (.82936090, .06066255, -.31907165, .45461392),  # ZXY
            (.87523508, .06066255, -.31907165, .35843667),  # ZYX
        )
        for order, quat in enumerate(expected):
            self.check_quat(bind_scale._fbx_euler_to_quat(23, -31, 51, order), quat)
        self.check_quat(bind_scale._fbx_euler_to_quat(*REST_ANGLES), REST_QUAT)

    def test_rotation_offset_conversion(self):
        for value in (None, (), (0, 0, 0, 0), (0, 1e-7, 0, 0), (True, 0, 0, 0),
                      (0, inf, 0, 1), (1, 0, 0, '0'), (1, 0, 0, float('nan'))):
            self.assertFalse(bind_scale.is_valid_bind_rot_offset(value))
        self.assertTrue(bind_scale.is_valid_bind_rot_offset((0, 1e-6, 0, 0)))
        self.assertTrue(bind_scale.has_negative_bind_scale((1, -1, -1)))
        self.assertFalse(bind_scale.has_negative_bind_scale((0, -1, 1)))
        rest = bind_scale._fbx_euler_to_quat(*REST_ANGLES)
        self.assertIsNone(bind_scale.compute_bind_rot_offset(rest, rest))
        self.assertIsNone(bind_scale.compute_bind_rot_offset(rest, tuple(-v for v in rest)))
        drift = quat_mul(rest, unity_euler_to_quat(.05, 0, 0))
        self.assertIsNone(bind_scale.compute_bind_rot_offset(rest, drift))
        rotation = unity_euler_to_quat(19, -29, 22)
        for flip in ((0, 1, 0, 0), (0, 0, 0, 1), unity_euler_to_quat(74, 35, -22)):
            offset = bind_scale.compute_bind_rot_offset(rest, quat_mul(rest, flip))
            self.assertGreaterEqual(offset[0], 0)
            self.assertAlmostEqual(offset[0], flip[0])
            local = bind_scale.apply_bind_rot_offset(rotation, offset)
            self.check_quat(bind_scale.remove_bind_rot_offset(local, offset), rotation)
            sample = bind_scale.denormalize_rot_sample(blender_bone_quat_to_unity(local), offset)
            self.check_quat(sample, blender_bone_quat_to_unity(rotation))

    def test_model_links_and_nonbone_names(self):
        fields = [(b'Properties70', (), [
            (b'P', [b'Lcl Scaling', b'', b'', b'', -1., 2., 3.]),
            (b'P', [b'Lcl Scaling', b'', b'', b'']),
        ])]
        models = [(b'Model', [20, b'GeoSphere002', b'Mesh'], fields),
                  (b'Model', [21, b'Bad\xff', b'Camera'], fields),
                  (b'Model', [22, b'Child'], fields)]
        links = [(b'C', [b'OO', 3, 99]), (b'C', [b'OO', 22, 21])]
        binary = binary_fbx(extra_models=models, extra_links=links)
        ascii_data = ascii_fbx() + (
            b'\nC: "OO", 3, 99\nC: "OO", 22, 21\n'
            b'Model: 20, "Model::GeoSphere002", "Mesh" {P: "Lcl Scaling", "", "", "", -1,2,3}\n'
            b'Model: 21, "Model::Bad\xff", "Camera" {P: "Lcl Scaling", "", "", "", -1,2,3}\n'
            b'Model: 22, "Model::Child", "Limb" {P: "Lcl Scaling", "", "", "", -1,2,3}'
        )
        for data in (binary, ascii_data):
            table = bind_scale.parse_fbx_bind_scales(data)
            self.assertIn(f'Root/{MUSCLE}/{MIRROR}', table.by_path)
            self.assertNotIn(MIRROR, table.by_path)
            self.assertIn(MIRROR, table.by_name)
            self.assertNotIn(MIRROR, table.ambiguous_names)
            self.assertNotIn('Bad\ufffd', table.by_name)
            self.assertEqual(table.by_path['Bad\ufffd/Child'], (-1, 2, 3))

    def test_rotation_active_and_ascii_limits(self):
        for flag in (b'', b'P: "RotationActive", "bool", "", "", 0'):
            data = (b'; ignore {}\n"P:" {} Model: 1, "Model::Bone", "Null" {'
                    b'P: "Lcl Scaling", "", "", "", -1,2,3 P: "PreRotation", "", "", "", 45,0,0 '
                    b'P: "RotationOrder", "", "", "", 3 P: "Lcl Rotation", "", "", "", 10,20,30 ' + flag + b'}')
            with patch.object(bind_scale, '_MAX_NODES', 5 + bool(flag)):
                table = bind_scale.parse_fbx_bind_scales(data)
                self.check_quat(table.rotations_by_name['Bone'], unity_euler_to_quat(10, 20, 30, rotation_order=0))
                with self.assertRaisesRegex(ValueError, 'node limit'):
                    bind_scale.parse_fbx_bind_scales(data + b' P: "irrelevant"')
            with self.assertRaisesRegex(ValueError, 'Invalid FBX transform'):
                bind_scale.parse_fbx_bind_scales(data.replace(b'-1,2,3', b'1e999,2,3'))

    def test_scalar_scale_and_external_prefab_parent(self):
        clip = AnimClipIR('Scalar', float_tracks=[
            FloatTrack('A', 'm_LocalScale.' + axis, 4, [Keyframe(0, 1), Keyframe(1, value)])
            for axis, value in zip('xyz', NEGATIVE, strict=True)
        ] + [FloatTrack('A', 'm_LocalScale.x', 1, [Keyframe(0, 3)]),
             FloatTrack('B', 'm_LocalScale.z', 4, [Keyframe(0, 2)])])
        clip.settings.start_time = 1
        self.assertEqual(bind_scale.extract_anim_bind_scales(clip).by_name, {'A': NEGATIVE, 'B': (1, 1, 2)})
        data = prefab().replace('m_Father: {fileID: 2}', 'm_Father: {fileID: 2, guid: abcd, type: 3}')
        self.assertIn(MIRROR, bind_scale.parse_unity_prefab_bind_scales(data).by_path)

    def test_fbx(self):
        for data in (binary_fbx(7300), binary_fbx(7500, 'F'), ascii_fbx()):
            with self.subTest(header=data[:28]), patch('zlib.decompress', side_effect=AssertionError):
                table = bind_scale.parse_fbx_bind_scales(data)
                self.assertEqual(table.source_kind, 'fbx')
                self.assertEqual(len(table.by_path), 4)
                self.assertEqual(table.ambiguous_names, {'Tip'})
                self.assertIsNone(table.resolve('Other/Tip', 'Tip'))
                self.assertIsNone(table.resolve_rotation('Other/Tip', 'Tip'))
                self.assertIsNone(table.resolve_rotation(f'{MUSCLE}/Tip', 'Tip'))
                self.assertIsNone(table.resolve_rotation(MUSCLE, MUSCLE))
                self.check_quat(table.resolve_rotation(MIRROR, MIRROR), REST_QUAT)
                # XYZ pre * YXZ local * inverse(XYZ post), independently evaluated in Blender.
                for prefix in ('', 'Root/', 'Arm/Root/'):
                    path = f'{prefix}{MUSCLE}/{MIRROR}/Tip'
                    self.check_quat(table.resolve_rotation(path, 'Tip'), (.45919156, .26062745, -.53594875, .65876818))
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
                self.check_quat(table.resolve_rotation(MIRROR, MIRROR), (.8, 0, -.6, 0))
                self.assertNotIn(MUSCLE, table.rotations_by_name)

    def test_reference_anim_rotation_at_clip_start(self):
        def channels(values):
            return tuple([Keyframe(0, v), Keyframe(1, 0)] for v in values)

        scale = tuple([Keyframe(0, v), Keyframe(1, v)] for v in NEGATIVE)
        clip = AnimClipIR('Ref', transform_tracks=[
            TransformTrack('Quaternion', rotation=channels((0, .6, 0, .8)), scale=scale),
            TransformTrack('Euler', euler=channels((23, -31, 51)), scale=scale, rotation_order=3),
            TransformTrack('NoRotation', scale=scale),
        ])
        clip.settings.start_time = .5
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'reference.anim')
            write_anim_file(clip, path)
            table = bind_scale.load_bind_scales_from_file(path)
        self.check_quat(table.rotations_by_name['Quaternion'], (.8, 0, -.6, 0))
        self.check_quat(table.rotations_by_name['Euler'], (.96455257, .12643660, .10895477, -.20440395))
        self.assertNotIn('NoRotation', table.rotations_by_name)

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
