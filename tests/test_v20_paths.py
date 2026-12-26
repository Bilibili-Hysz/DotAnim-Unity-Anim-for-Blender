# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Phase 1 path resolution and FBX skinning bind data."""

import json
from struct import pack
import sys
import unittest
from unittest.mock import MagicMock, patch
import zlib

import _core_import  # noqa: F401
from dotanim.core.bind_scale import parse_bind_scale_json, parse_fbx_bind_scales
from dotanim.core.math_utils import IDENTITY_MAT4
from test_bind_scale import BIND, MIRROR, MUSCLE, NEGATIVE, REST_QUAT, binary_fbx

with patch.dict(sys.modules, bpy=MagicMock(), mathutils=MagicMock()):
    from dotanim.platform.rig_inspector import BoneInfo, RigInfo, exact_bone_name, resolve_bone_name


class Paths(unittest.TestCase):
    def test_ancestor_reservations_and_contradictory_parent(self):
        bones = {}
        for name, parent in [('Bip001', None), ('Spine', 'Bip001'), ('Hair_L', 'Spine'), ('Hair_R', 'Spine'),
                             ('Tip', 'Hair_L'), ('Tip.001', 'Hair_R')]:
            path = f'{bones[parent].path}/{name}' if parent else name
            bones[name] = BoneInfo(name, parent, path, IDENTITY_MAT4)
        rig = RigInfo('Root_G', bones, {bone.path: bone.name for bone in bones.values()}, {},
                      ancestor_names=('CharRoot', 'Model', 'Root_G'))
        for prefix in ('CharRoot/Model/Root_G/', 'Model/Root_G/', 'Root_G/', 'Armature/', ''):
            self.assertEqual(exact_bone_name(rig, prefix + 'Bip001/Spine'), 'Spine')
        self.assertEqual(resolve_bone_name(rig, r'/CharRoot//Model\Root_G/Bip001/Spine//'), 'Spine')
        self.assertEqual(resolve_bone_name(rig, 'Root/Root.001/Bip001'), 'Bip001')
        self.assertEqual(resolve_bone_name(rig, 'Root/Root.001/Bip001/Spine'), 'Spine')
        self.assertEqual(resolve_bone_name(rig, 'Tip'), 'Tip')
        self.assertIsNone(resolve_bone_name(rig, 'Hair_R/Tip'))
        self.assertIsNone(resolve_bone_name(rig, 'Other/Hair_R/Tip'))
        self.assertIsNone(resolve_bone_name(rig, '///'))

    def test_full_suffix_consistency_and_ambiguity(self):
        bone = 'Muscle Strand002'
        common = 'Root_G/Bip001/Spine/' + bone
        path = 'SceneRoot/Timeline/ActorRoot/Root_Female/Prefab/Body/' + common
        other = 'SceneRoot/Timeline/ActorRoot/Root_Female/Prefab/Shirt/' + common
        for scale in ((1, 1, 1), (3, 2, 1), BIND, (BIND[0] + 1e-6, *BIND[1:])):
            table = parse_bind_scale_json(json.dumps({path: BIND, other: scale}))
            self.assertEqual(table.resolve('Wrapper/Body/' + common, bone), BIND)
            self.assertEqual(table.resolve('Shirt/' + common, bone), scale if scale != (1, 1, 1) else None)
            self.assertEqual(table.resolve('Wrapper/Spine/' + bone, bone), BIND if scale[0] > 10 else None)
            self.assertIsNone(table.resolve(bone, bone))


PARENT = (0, 2, 0, 0, -3, 0, 0, 0, 0, 0, 4, 0, 5, 6, 7, 1)
# Parent multiplied by a local 90-degree Z rotation, uniformly mirrored.
CHILD = (3.3, 0, 0, 0, 0, 2.2, 0, 0, 0, 0, -4.4, 0, 1, 2, 3, 1)


def cluster_binary(links, code='d', compressed=False):
    nodes, connections = [], []
    for uid, (bone, values) in enumerate(links, 100):
        raw = pack('<16' + code, *values) if isinstance(values, tuple) else values
        if compressed:
            raw = zlib.compress(raw)
        array = code.encode() + pack('<III', 16, int(compressed), len(raw)) + raw
        nodes.append((b'Deformer', (uid, b'SubDeformer::', b'Cluster'), [(b'TransformLink', (), (), array)]))
        connections.append((b'C', (b'OO', bone, uid)))
    return binary_fbx(extra_models=nodes, extra_links=connections)


class SkinningBind(unittest.TestCase):
    def check_mirror(self, table, path):
        for value in table.resolve(path, MIRROR):
            self.assertAlmostEqual(value, -1.1, places=5)
        actual = table.resolve_rotation(path, MIRROR)
        for value, expected in zip(actual, (2 ** -.5, 0, 0, 2 ** -.5), strict=True):
            self.assertAlmostEqual(value, expected, places=5)

    def test_binary_local_rotation_and_nonuniform_parent(self):
        for code in ('f', 'd'):
            for compressed in (True, False):
                data = cluster_binary([(2, PARENT), (3, CHILD), (3, CHILD)], code, compressed)
                table = parse_fbx_bind_scales(data)
                self.assertEqual(table.resolve(MUSCLE, MUSCLE), (2, 3, 4))
                self.check_mirror(table, MIRROR)

    def test_ascii_scene_and_node_attribute_priority(self):
        names = ['SceneRoot', 'Timeline', 'ActorRoot', 'Root_Female', 'Prefab', 'Body', 'Root_G', MUSCLE, MIRROR]
        lines = []
        for uid, name in enumerate(names, 1):
            lines.append(f'Model: {uid}, "Model::{name}", "Null" {{')
            if name == MIRROR:
                lines.append('P: "Lcl Scaling", "", "", "", -3,-3,-3')
                lines.append('P: "Lcl Rotation", "", "", "", 20,30,40')
            lines.extend(['}', f'C: "OO",{uid},{uid - 1}'])
        for uid, values in [(8, PARENT), (9, CHILD)]:
            lines.append(f'Deformer: {uid+10}, "SubDeformer::", "Cluster" {{ TransformLink: *16 {{ a: ')
            lines.extend([','.join(map(str, values)), '}}', f'C: "OO",{uid},{uid+10}'])
        lines.extend(['Model: 21, "Model::GeoSphere002", "Null" {}',
                      'Model: 22, "Model::Accessory", "Null" { P: "Lcl Scaling", "", "", "", 2,3,4 }',
                      'NodeAttribute: 23, "NodeAttribute::Accessory", "LimbNode" {}', 'C: "OO",23,22',
                      'C: "OO",22,8', 'Model: 24, "Model::Accessory", "Null" {}',
                      'Model: 25, "Model::Strand", "LimbNode" { P: "Lcl Scaling", "", "", "", 4,5,6 }',
                      'C: "OO",25,8', 'Model: 26, "Model::Strand", "Null" {}'])
        table = parse_fbx_bind_scales('\n'.join(lines).encode())
        self.check_mirror(table, '/'.join(names))
        self.assertEqual(table.resolve('Accessory', 'Accessory'), (2, 3, 4))
        self.assertEqual(table.resolve('Strand', 'Strand'), (4, 5, 6))

    def test_parentless_rotation_fallback_and_default_reflection(self):
        # A world matrix cannot supply the local rotation without the parent's link.
        mirrored = (-2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4, 0, 0, 0, 0, 1)
        table = parse_fbx_bind_scales(cluster_binary([(1, mirrored)]))
        self.assertEqual(table.resolve('Root', 'Root'), (-2, 3, 4))
        self.assertEqual(table.resolve_rotation('Root', 'Root'), (1, 0, 0, 0))

    def test_bad_or_inconsistent_links_keep_model_bind(self):
        shear = (3.3, 0, 0, 0, 1.1, *CHILD[5:])
        for links in ([(3, CHILD)], [(2, PARENT), (3, shear)], [(2, PARENT), (3, CHILD), (3, PARENT)],
                      [(2, PARENT), (3, bytes(129))], [(2, PARENT), (3, (float('nan'), *CHILD[1:]))]):
            table = parse_fbx_bind_scales(cluster_binary(links, compressed=True))
            self.assertEqual(table.resolve(MIRROR, MIRROR), NEGATIVE)
            for value, expected in zip(table.resolve_rotation(MIRROR, MIRROR), REST_QUAT, strict=True):
                self.assertAlmostEqual(value, expected, places=6)
