# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Unity path resolution, FBX name matching and skinning bind data."""

from hashlib import sha1
from itertools import permutations
import json
from math import cos, hypot, sin
from struct import pack
import sys
import unittest
from unittest.mock import MagicMock, patch
import zlib

import _core_import  # noqa: F401
from dotanim.core.bind_scale import (
    BlenderBoneSnapshot as Bone, BlenderObjectSnapshot as Obj, _table, match_fbx_unity_names,
    parse_bind_scale_json, parse_fbx_bind_scales, parse_fbx_hierarchy,
)
from dotanim.core.math_utils import IDENTITY_MAT4
from dotanim.platform.i18n_catalog import CONTEXT, TRANSLATIONS_DICT
from test_bind_scale import BIND, MIRROR, MUSCLE, NEGATIVE, REST_QUAT, binary_fbx, rotation_fields

with patch.dict(sys.modules, bpy=MagicMock(), mathutils=MagicMock()):
    from dotanim.platform.rig_inspector import BoneInfo, RigInfo, exact_bone_name, resolve_bone_name


class FbxNames(unittest.TestCase):
    def hierarchy(self, rows):
        lines = []
        for uid, (name, kind, parent, x) in enumerate(rows, 1):
            lines.extend([f'Model: {uid}, "Model::{name}", "{kind}" {{',
                          f'P: "Lcl Translation", "Lcl Translation", "", "A", {x},0,0',
                          '}', f'C: "OO",{uid},{parent}'])
        return parse_fbx_hierarchy('\n'.join(lines).encode())

    def test_folded_roots_bone_names_and_bone_parented_mesh(self):
        hierarchy = self.hierarchy([
            ('Root', 'Null', 0, 0), ('Root', 'Null', 1, 0), ('Hips', 'LimbNode', 2, 0),
            ('Hair_L', 'LimbNode', 3, -100), ('Tip', 'LimbNode', 4, 0),
            ('Hair_R', 'LimbNode', 3, 100), ('Tip', 'LimbNode', 6, 0), ('Sword', 'Mesh', 3, 0),
        ])
        bones = (Bone('Hips'), Bone('Hair_L', 'Hips'), Bone('Hair_R', 'Hips'),
                 Bone('Tip', 'Hair_L'), Bone('Tip.001', 'Hair_R'))
        for empty, arm, renamed in [('Root', 'Root.001', 11), ('Root.001', 'Root', 10)]:
            objects = (Obj(11, arm, 'ARMATURE', 10, bones=bones), Obj(10, empty, 'EMPTY'),
                       Obj(12, 'Sword.001', 'MESH', 11, 'BONE', 'Hips'))
            result = match_fbx_unity_names(objects, hierarchy)
            self.assertEqual(result.object_names, {renamed: 'Root', 12: 'Sword'})
            self.assertEqual(result.bone_names, {(11, 'Tip.001'): 'Tip'})
            self.assertEqual(result.ambiguous_count, 0)

    def test_reparented_mesh_siblings_and_direct_children(self):
        for parent in (0, 1):
            hierarchy = self.hierarchy([
                ('Prefab', 'Null', 0, 0), ('Rig', 'Null', parent, 0), ('Hip', 'Limb', 2, 0),
                ('Body', 'Mesh', parent, 0), ('Coat', 'Mesh', 2, 0), ('Coat.001', 'Mesh', parent, 0),
                ('Other', 'Null', parent, 0), ('OtherHip', 'Limb', 7, 0),
            ])
            objects = [Obj(20, 'Rig.001', 'ARMATURE', bones=(Bone('Hip'),)),
                       Obj(21, 'Body.001', 'MESH', 20), Obj(22, 'Coat.001', 'MESH', 20),
                       Obj(23, 'Other.001', 'ARMATURE', bones=(Bone('OtherHip'),)),
                       Obj(24, 'Body.002', 'MESH', 23, location=(1, 0, 0))]
            result = match_fbx_unity_names(objects, hierarchy)
            self.assertEqual(result.object_names, {20: 'Rig', 21: 'Body', 22: 'Coat', 23: 'Other'})
            self.assertNotIn(24, result.matched_object_uids)

    def test_synthetic_and_attribute(self):
        data = (b'Model: 1, "Model::Hips", "Null" {} NodeAttribute: 2, "NodeAttribute::", "Limb" {} '
                b'C: "OO",2,1')
        hierarchy = parse_fbx_hierarchy(data)
        arm = Obj(11, 'Armature.001', 'ARMATURE', bones=(Bone('Hips'),))
        self.assertEqual(match_fbx_unity_names([arm], hierarchy).object_names, {11: ''})

    def test_shifted_suffixes_and_ties(self):
        for extent in (0, 1):
            hierarchy = self.hierarchy([('Prop', 'Mesh', 0, 100 * extent), ('Prop.001', 'Mesh', 0, 200 * extent),
                                        ('Prop', 'Camera', 0, 100 * extent)])
            objects = [Obj(42, 'Prop.002', 'MESH', location=(2 * extent, 0, 0)),
                       Obj(41, 'Prop.001', 'MESH', location=(extent, 0, 0))]
            result = match_fbx_unity_names(objects, hierarchy)
            self.assertEqual(result.object_names, {41: 'Prop', 42: 'Prop.001'} if extent else {})
            self.assertEqual(result.ambiguous_count, 0 if extent else 2)
        identical = self.hierarchy([('Prop', 'Mesh', 0, 0), ('Prop', 'Mesh', 0, 0)])
        result = match_fbx_unity_names([Obj(7, 'Prop.001', 'MESH')], identical)
        self.assertFalse(result.object_names)
        self.assertEqual(result.ambiguous_count, 1)

    def test_numbered_siblings_with_and_without_shift(self):
        hierarchy = self.hierarchy([('Prop.001', 'Mesh', 0, 100), ('Prop.002', 'Mesh', 0, 200)])
        for first in (1, 2):
            objects = [Obj(i, f'Prop.{first+i-1:03}', 'MESH', location=(i, 0, 0)) for i in (1, 2)]
            result = match_fbx_unity_names(objects, hierarchy)
            self.assertEqual(result.matched_object_uids, {1, 2})
            self.assertEqual(result.object_names, {} if first == 1 else {1: 'Prop.001', 2: 'Prop.002'})

    def test_owner_precedes_literal_suffix(self):
        bones = (Bone('Hips'), Bone('Tip.001', 'Hips'))
        for second, owner, expected_tip in [('RigB', 'RigA', 'Tip'), ('RigB', 'RigB', 'Tip.001'),
                                            ('RigB', 'Unknown', None), ('RigA', 'RigA', 'Tip.001')]:
            hierarchy = self.hierarchy([('RigA', 'Null', 0, 0), ('Hips', 'Limb', 1, 0), ('Tip', 'Limb', 2, 0),
                                        (second, 'Null', 0, 0), ('Hips', 'Limb', 4, 0), ('Tip.001', 'Limb', 5, 0)])
            result = match_fbx_unity_names([Obj(10, owner, 'ARMATURE', bones=bones)], hierarchy)
            self.assertEqual(result.bone_names, {(10, 'Tip.001'): 'Tip'} if expected_tip == 'Tip' else {})
            self.assertEqual(result.ambiguous_count, int(expected_tip is None))
            self.assertEqual(bool(result.matched_object_uids), expected_tip is not None)

    def test_identical_rigs_resolved_by_ancestor_and_position(self):
        hierarchy = self.hierarchy([('Scene', 'Null', 0, 0), ('Rig', 'Null', 1, 200), ('Hip', 'Limb', 2, 0),
                                    ('Rig', 'Null', 1, 100), ('Hip', 'Limb', 4, 0), ('Ball', 'Mesh', 3, 0)])
        objects = [Obj(10, 'Scene.001', 'EMPTY'), Obj(11, 'Rig.001', 'ARMATURE', 10, location=(1, 0, 0),
                                                      bones=(Bone('Hip'),)),
                   Obj(12, 'Rig.002', 'ARMATURE', 10, location=(2, 0, 0), bones=(Bone('Hip'),)),
                   Obj(13, 'Ball.001', 'MESH', 12, 'BONE', 'Hip')]
        result = match_fbx_unity_names(objects, hierarchy)
        self.assertEqual(result.object_names, {10: 'Scene', 11: 'Rig', 12: 'Rig', 13: 'Ball'})

    def test_overlap_requires_an_unambiguous_skeleton_root(self):
        hierarchy = self.hierarchy([('Rig', 'Null', 0, 0), ('Hips', 'Limb', 1, 0),
                                    ('Spine', 'Limb', 2, 0), ('Tip', 'Limb', 3, 0)])
        bones = (Bone('Hips'), Bone('Spine.001', 'Hips'))
        for extras in ((), (Bone('IK'),), (Bone('Tip', 'Spine.001'), Bone('IK', 'Hips'))):
            arm = Obj(10, 'Rig.001', 'ARMATURE', bones=bones + extras)
            result = match_fbx_unity_names([arm], hierarchy)
            self.assertEqual(result.object_names, {10: 'Rig'})
            self.assertEqual(result.bone_names, {(10, 'Spine.001'): 'Spine'})
            self.assertIn((10, 'Hips'), result.matched_bone_keys)
        for trimmed in ((Bone('Spine'), Bone('Tip', 'Spine')), (Bone('Hips'),)):
            arm = Obj(10, 'Unrelated', 'ARMATURE', bones=trimmed)
            self.assertFalse(match_fbx_unity_names([arm], hierarchy).matched_object_uids)
        tied = self.hierarchy([('Rig', 'Null', 0, 0), ('Hips', 'Limb', 1, 0), ('Spine', 'Limb', 2, 0),
                               ('Rig', 'Null', 0, 0), ('Hips', 'Limb', 4, 0), ('Spine', 'Limb', 5, 0)])
        arm = Obj(10, 'Rig.001', 'ARMATURE', bones=bones + (Bone('IK'),))
        self.assertEqual(match_fbx_unity_names([arm], tied).ambiguous_count, 1)

    def test_rotated_parent_local_translation(self):
        hierarchy = self.hierarchy([('Rig', 'Null', 0, 0), ('Hip', 'Limb', 1, 0),
                                    ('Tip', 'Limb', 2, 100), ('Tip.001', 'Limb', 2, -100)])
        bones = (Bone('Hip'), Bone('Tip.001', 'Hip', (-1, 0, 0), (1, 0, 0)),
                 Bone('Tip.002', 'Hip', (1, 0, 0), (-1, 0, 0)))
        result = match_fbx_unity_names([Obj(10, 'Rig', 'ARMATURE', bones=bones)], hierarchy)
        self.assertEqual(result.bone_names, {(10, 'Tip.001'): 'Tip', (10, 'Tip.002'): 'Tip.001'})

    def test_hash_and_binary_translation(self):
        original = 'LongName' * 10
        short = original[:55] + '_' + sha1(original.encode()).hexdigest()[:7]
        prop = (b'P', [b'Lcl Translation', b'Lcl Translation', b'', b'A', 12., 23., 34.])
        model = (b'Model', [78, original.encode(), b'Mesh'], [(b'Properties70', (), [prop])])
        hierarchy = parse_fbx_hierarchy(binary_fbx(extra_models=[model]))
        self.assertEqual(hierarchy.nodes[78].lcl_translation, (12, 23, 34))
        for name in (short, short[:59] + '.001'):
            self.assertEqual(match_fbx_unity_names([Obj(10, name, 'MESH')], hierarchy).object_names, {10: original})

    def test_duplicate_branches_resolved_by_grandchildren(self):
        hierarchy = self.hierarchy([('Rig', 'Null', 0, 0), ('Hair', 'Limb', 1, 0), ('Mid', 'Limb', 2, 0),
                                    ('Left', 'Limb', 3, 0), ('Hair', 'Limb', 1, 0), ('Mid', 'Limb', 5, 0),
                                    ('Right', 'Limb', 6, 0)])
        arm = Obj(10, 'Rig', 'ARMATURE', bones=(Bone('Hair'), Bone('Mid', 'Hair'), Bone('Right', 'Mid'),
                                               Bone('Hair.001'), Bone('Mid.001', 'Hair.001'), Bone('Left', 'Mid.001')))
        result = match_fbx_unity_names([arm], hierarchy)
        self.assertEqual(result.bone_names, {(10, 'Hair.001'): 'Hair', (10, 'Mid.001'): 'Mid'})
        self.assertEqual(result.ambiguous_count, 0)

    def test_bone_positions_and_ambiguous_rigs(self):
        hierarchy = self.hierarchy([('Rig', 'Null', 0, 0), ('Hair', 'Limb', 1, 100),
                                    ('Hair.001', 'Limb', 1, 200), ('Blade', 'Mesh', 3, 0)])
        arm = Obj(5, 'Rig', 'ARMATURE', bones=(Bone('Hair.002', head=(2, 0, 0)), Bone('Hair.001', head=(1, 0, 0))))
        result = match_fbx_unity_names([arm, Obj(6, 'Blade.001', 'MESH', 5, 'BONE', 'Hair.002')], hierarchy)
        self.assertEqual(result.bone_names, {(5, 'Hair.001'): 'Hair', (5, 'Hair.002'): 'Hair.001'})
        self.assertEqual(result.object_names, {6: 'Blade'})
        hierarchy = self.hierarchy([('Rig', 'Null', 0, 0), ('Hips', 'Limb', 1, 0),
                                    ('Rig', 'Null', 0, 0), ('Hips', 'Limb', 3, 0)])
        arm = Obj(5, 'Rig.001', 'ARMATURE', bones=(Bone('Hips'),))
        result = match_fbx_unity_names([arm], hierarchy)
        self.assertFalse(result.object_names)
        self.assertEqual(result.ambiguous_count, 1)


class Paths(unittest.TestCase):
    def test_blocker_locales(self):
        messages = (
            "Missing object: {path}",
            "Conflicting passthrough transform: {path}",
            "Conflicting authored Unity path: {path}",
            "Conflicting passthrough BlendShape: {path}",
            "Conflicting activation ownership: {path}",
            "Unity name cannot contain '/', '\\', or control characters",
        )
        for message in messages:
            for locale in ('en_US', 'zh_HANS', 'zh_HANT', 'ja_JP'):
                text = TRANSLATIONS_DICT.get(locale, {}).get((CONTEXT, message), message)
                self.assertEqual(text == message, locale == 'en_US', (message, locale))
                self.assertEqual(text.format(path='X/Tip').count('X/Tip'), message.count('{path}'))

    def test_optional_wrapper(self):
        rig = RigInfo('Rig', {}, {'Hip': 'Hip'}, {}, unity_armature_name='',
                      ancestor_aliases=(('Model',), ('Rig', '')))
        for path in ('Model/Hip', 'Model/Rig/Hip', 'Rig/Hip', 'Hip'):
            self.assertEqual(exact_bone_name(rig, path), 'Hip')
        self.assertIsNone(exact_bone_name(rig, 'Foreign/Hip'))

    def test_small_relative_scales_and_exact_path_priority(self):
        body = ('Body/Rig/Hips', [1e-5, 1, 1])
        shirt = ('Shirt/Rig/Hips', [1e-4, 1, 1])
        for entries in ((body, shirt), (shirt, body)):
            table = parse_bind_scale_json(json.dumps(dict(entries)))
            self.assertIsNone(table.resolve_source_scale('Rig/Hips', 'Hips'))
            self.assertIsNone(table.resolve('Rig/Hips', 'Hips'))
            for path, scale in entries:
                self.assertEqual(table.resolve(path, 'Hips'), tuple(scale))
            table = parse_bind_scale_json(json.dumps({**dict(entries), 'Rig/Hips': BIND}))
            self.assertEqual(table.resolve('Rig/Hips', 'Hips'), BIND)

        table = parse_bind_scale_json(json.dumps({shirt[0]: shirt[1], body[0]: [1.00001e-4, 1, 1]}))
        self.assertEqual(table.resolve('Rig/Hips', 'Hips'), tuple(shirt[1]))

    def test_three_branch_scale_consensus(self):
        for values, expected in (
            ((100, 100.009, 100.018), None),
            ((0.01, 0.0100009, 0.0100018), None),
            ((1e-5, 1e-4, 5.5e-5), None),
            ((100, 100.004, 100.008), (100, 1, 1)),
        ):
            entries = [(f'{branch}/Rig/Hips', [x, 1, 1]) for branch, x in zip('ABC', values)]
            for order in permutations(entries):
                with self.subTest(order=order):
                    table = parse_bind_scale_json(json.dumps(dict(order)))
                    self.assertEqual(table.resolve_source_scale('Rig/Hips', 'Hips'), expected)

    def test_three_branch_rotation_consensus(self):
        scale = (-2, 1, 1)
        for step, agrees in ((0.00008, False), (0.00004, True)):
            entries = []
            for index, branch in enumerate('ABC'):
                half = index * step / 2
                factor = -2 if index == 1 else 2
                rotation = (factor * cos(half), factor * sin(half), 0, 0)
                entries.append((f'{branch}/Rig/Hips', scale, rotation))
            results = set()
            for order in permutations(entries):
                with self.subTest(order=order):
                    table = _table(order, 'fbx')
                    self.assertEqual(table.resolve_source_scale('Rig/Hips', 'Hips'), scale if agrees else None)
                    rotation = table.resolve_rotation('Rig/Hips', 'Hips')
                    if agrees:
                        self.assertGreater(rotation[0], 0)
                        self.assertAlmostEqual(hypot(*rotation), 1)
                    else:
                        self.assertIsNone(rotation)
                    results.add(rotation)
            self.assertEqual(len(results), 1)

    def test_unit_source_scale_is_distinct_from_ambiguous_suffix(self):
        table = parse_bind_scale_json(json.dumps({'Body/Rig/Hips': [1, 1, 1], 'Shirt/Rig/Hips': BIND}))
        self.assertIsNone(table.resolve_source_scale('Rig/Hips', 'Hips'))
        self.assertIsNone(table.resolve('Body/Rig/Hips', 'Hips'))
        self.assertEqual(table.resolve_source_scale('Body/Rig/Hips', 'Hips'), (1, 1, 1))
        table = parse_bind_scale_json(json.dumps({'Body/Rig/Hips': [1.00001, 1, 1]}))
        for path in ('Rig/Hips', 'Hips'):
            self.assertEqual(table.resolve_source_scale(path, 'Hips'), (1, 1, 1))
            self.assertIsNone(table.resolve(path, 'Hips'))

    def test_opposite_small_signs_are_ambiguous(self):
        table = parse_bind_scale_json(json.dumps({'A/R/Tip': [-1e-5, 1, 1], 'B/R/Tip': [1e-5, 1, 1]}))
        self.assertIsNone(table.resolve('R/Tip', 'Tip'))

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
    def cluster_fixtures(self, links):
        lines = ['Model: 1, "Model::Root", "LimbNode" {}',
                 f'Model: 2, "Model::{MUSCLE}", "LimbNode" {{ P: "Lcl Scaling", "", "", "", 11.4556,3.1106,3.1106 }}',
                 f'Model: 3, "Model::{MIRROR}", "LimbNode" {{}}', 'C: "OO",2,1 C: "OO",3,2']
        for uid, (bone, values) in enumerate(links, 100):
            lines.append(f'Deformer: {uid}, "", "Cluster" {{ TransformLink: *16 {{ a: ')
            lines.extend([','.join(map(str, values)), '}}', f'C: "OO",{bone},{uid}'])
        yield '\n'.join(lines).encode()
        for code in ('f', 'd'):
            for compressed in (True, False):
                yield cluster_binary(links, code, compressed)

    def test_default_rrss_rotated_signed_parent(self):
        # The parent rotates 90 degrees around Z. Child columns are Rp Rc Sp Sc.
        for sign in (1, -1):
            parent = (0, 2 * sign, *PARENT[2:])
            for axes, scale in [(((0, 1, 0), (-1, 0, 0), (0, 0, 1)), (1, 1, 1)),
                                (((1/3, 2/3, 2/3), (2/3, 1/3, -2/3), (-2/3, 2/3, -1/3)), (2, 4, 5))]:
                child = []
                for (x, y, z), p, c in zip(axes, (2 * sign, 3, 4), scale, strict=True):
                    child.extend((-y * p * c, x * p * c, z * p * c, 0))
                child.extend((0, 0, 0, 1))
                for data in self.cluster_fixtures([(2, parent), (3, tuple(child))]):
                    table = parse_fbx_bind_scales(data)
                    actual = table.resolve(MIRROR, MIRROR) or (1, 1, 1)
                    for value, expected in zip(actual, scale, strict=True):
                        self.assertAlmostEqual(value, expected, places=5)

    def test_small_cluster_disagreements_preserve_model_in_either_order(self):
        def diagonal(x, y):
            return (x, 0, 0, 0, 0, y, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)

        first = diagonal(.001, .001)
        for other in (diagonal(-.001, .001), diagonal(-.001, -.001), diagonal(.002, .001)):
            for a, b in ((first, other), (other, first)):
                for data in self.cluster_fixtures([(2, a), (2, b), (2, a)]):
                    self.assertEqual(parse_fbx_bind_scales(data).resolve(MUSCLE, MUSCLE), BIND)

    def test_cluster_signs_inheritance_and_missing_link(self):
        data = b'''
        Model: 1, "Model::Root", "LimbNode" {}
        Model: 2, "Model::Tip", "LimbNode" { P: "InheritType", "enum", "", "", 2 }
        Model: 3, "Model::Mid", "LimbNode" {}
        Model: 4, "Model::End", "LimbNode" {}
        Model: 5, "Model::Mirror", "LimbNode" { P: "Lcl Scaling", "", "", "", -1,-1,1 }
        C: "OO",2,1 C: "OO",3,1 C: "OO",4,3 C: "OO",5,1
        Deformer: 11, "", "Cluster" { TransformLink: *16 { a: 2,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1 } }
        Deformer: 12, "", "Cluster" { TransformLink: *16 { a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1 } }
        Deformer: 15, "", "Cluster" { TransformLink: *16 { a: -4,0,0,0,0,-1,0,0,0,0,1,0,0,0,0,1 } }
        C: "OO",1,11 C: "OO",2,12 C: "OO",4,11 C: "OO",5,15
        '''
        table = parse_fbx_bind_scales(data)
        self.assertEqual(table.resolve('Root', 'Root'), (2, 1, 1))
        self.assertIsNone(table.resolve('Root/Tip', 'Tip'))
        self.assertIsNone(table.resolve('Root/Mid/End', 'End'))
        self.assertEqual(table.resolve('Root/Mirror', 'Mirror'), (-2, -1, 1))
        self.assertEqual(table.resolve_rotation('Root/Mirror', 'Mirror'), (1, 0, 0, 0))

    def test_same_leaf_null_and_limb_in_different_rigs(self):
        table = parse_fbx_bind_scales(b'''
        Model: 1, "Model::RigA", "Null" {}
        Model: 2, "Model::Tip", "LimbNode" { P: "Lcl Scaling", "", "", "", 2,1,1 }
        Model: 3, "Model::RigB", "Null" {}
        Model: 4, "Model::Tip", "Null" { P: "Lcl Scaling", "", "", "", 3,1,1 }
        Model: 5, "Model::Root", "Null" {}
        Model: 6, "Model::Root", "LimbNode" { P: "Lcl Scaling", "", "", "", 4,1,1 }
        C: "OO",2,1 C: "OO",4,3 C: "OO",6,5
        ''')
        self.assertEqual(table.resolve('RigA/Tip', 'Tip'), (2, 1, 1))
        self.assertEqual(table.resolve('RigB/Tip', 'Tip'), (3, 1, 1))
        self.assertIsNone(table.resolve('Unknown/Tip', 'Tip'))
        self.assertEqual(table.resolve('Unknown/Root', 'Root'), (4, 1, 1))

    def check_mirror(self, table, path):
        for value in table.resolve(path, MIRROR):
            self.assertAlmostEqual(value, -1.1, places=5)
        actual = table.resolve_rotation(path, MIRROR)
        for value, expected in zip(actual, (2 ** -.5, 0, 0, 2 ** -.5), strict=True):
            self.assertAlmostEqual(value, expected, places=5)

    def test_binary_local_rotation_and_nonuniform_parent(self):
        def rsrs(name):
            return {**rotation_fields(name), 'InheritType': (1,)}

        for code in ('f', 'd'):
            for compressed in (True, False):
                with patch('test_bind_scale.rotation_fields', rsrs):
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
                lines.append('P: "InheritType", "enum", "", "", 1')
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
