# SPDX-License-Identifier: GPL-3.0-or-later
"""Hybrid Humanoid level decoding and round trips with in-memory Actions."""

import sys
import unittest
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import test_h25_level as h25
from dotanim.core.ir import FloatTrack, Keyframe, TransformTrack

with patch.dict(sys.modules, bpy=MagicMock(), mathutils=MagicMock()):
    from dotanim.platform.rig_inspector import BoneInfo, RigInfo, resolve_bone_name


def hybrid_clip(level=.12, tip='Armature/Hips/Tail/Tail.001'):
    clip = h25.source(level)
    clip.float_tracks.extend([
        FloatTrack('Face', 'blendShape.Smile', 137, [Keyframe(0., 20.), Keyframe(1., 80.)]),
        FloatTrack('Face', 'blendShape.▲', 137, [Keyframe(0., 45.)]),
    ])
    clip.transform_tracks = [
        TransformTrack('Armature/Hips/Tail', position=([Keyframe(0., .1)], [Keyframe(0., .2)], [Keyframe(0., .3)])),
        TransformTrack(tip, euler=([Keyframe(0., 10.)], [Keyframe(0., 20.)], [Keyframe(0., 30.)])),
    ]
    return clip


class HybridLevelTests(unittest.TestCase):
    def setUp(self):
        parents = {
            'Root': None, 'Hips': 'Root', 'Sibling': 'Root', 'Spine': 'Hips',
            'LeftUpperLeg': 'Hips', 'Tail': 'Hips', 'Tail.001': 'Tail',
        }
        bones = {}
        for name, parent in parents.items():
            path = f'{bones[parent].path}/{name}' if parent and parent != 'Root' else name
            bones[name] = BoneInfo(name, parent, path, h25.REST['Hips'])
        self.rig = RigInfo('Armature', bones, {bone.path: bone.name for bone in bones.values()}, {})
        self.mapping = {name: name for name in ('Hips', 'Spine', 'LeftUpperLeg')}
        self.hips = SimpleNamespace(name='Hips', bone=SimpleNamespace(use_connect=False))
        self.enterContext(patch.object(h25.importer, 'resolve_bone_name', resolve_bone_name))

    def level(self, clip):
        return h25.importer.import_root_level(clip, self.hips, rig=self.rig, rig_to_human=self.mapping)

    def test_hybrid_decode_and_edited_export(self):
        case = h25.RootLevelTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.hips.name = 'Hips'
        h25.importer.inspect_armature.return_value = self.rig

        # Carry the extra channels through real Action metadata without Blender curve writers.
        def passthrough(clip, *args, unmatched_transforms, **kwargs):
            unmatched_transforms.extend(clip.transform_tracks)
            return set()

        h25.importer.import_extra_transforms.side_effect = passthrough
        _, reference = case.decode(hybrid_clip(0.))
        scale = case.calibration.human_scale
        for level in (.12, -.12):
            with self.subTest(level=level):
                clip = hybrid_clip(level)
                original = deepcopy(clip)
                self.assertEqual(self.level(clip), level)
                action, sample = case.decode(clip)
                self.assertEqual(h25.metadata.read_decoded_root_level(action, case.slot), level)
                for time in (0., .5, 1.):
                    delta = sample(time)['location'][2] - reference(time)['location'][2]
                    self.assertAlmostEqual(delta, -level * scale)
                location = sample(0.)['location']
                edited = (*location[:2], location[2] + .07 * scale)
                cleared = deepcopy(action)
                self.assertTrue(h25.fidelity.clear_source_fidelity(cleared, case.slot))
                with patch.dict(case.fingerprints, root_t=('rig', 'edited')):
                    for target in (action, cleared):
                        result = case.encode(target, edited)
                        h25.metadata.restore_clip_metadata(target, result, slot=case.slot, rig=self.rig)
                        root_y = [track for track in result.float_tracks if track.attribute == 'RootT.y']
                        self.assertEqual(len(root_y), 1)
                        self.assertAlmostEqual(root_y[0].keyframes[0].value, 1.17)
                        self.assertEqual(result.settings.level, level)
                        shapes = [track for track in result.float_tracks if track.class_id == 137]
                        self.assertEqual(shapes, original.float_tracks[3:])
                        self.assertEqual(result.transform_tracks, original.transform_tracks)
                self.assertEqual(clip, original)

    def test_leaf_resolution_and_independent_extras(self):
        clip = hybrid_clip(tip='Tail.001')
        self.assertEqual(self.level(clip), .12)
        self.assertEqual(self.level(replace(clip, float_tracks=clip.float_tracks[:3])), .12)
        shapes_only = replace(clip, transform_tracks=[])
        self.assertEqual(h25.importer.import_root_level(shapes_only, self.hips), .12)
        clip.float_tracks.append(replace(clip.float_tracks[-1], path='Body'))
        self.assertEqual(self.level(clip), .12)
        del clip.float_tracks[1]
        self.assertEqual(self.level(clip), 0.)

    def test_unsafe_transform_disables_level(self):
        clip = hybrid_clip()
        for path in ('', 'Armature', 'Hips', 'Root', 'Sibling', 'Armature/Hips/Missing',
                     'Armature/Hips/Spine', 'LeftUpperLeg'):
            with self.subTest(path=path):
                tracks = [*clip.transform_tracks, TransformTrack(path)]
                self.assertEqual(self.level(replace(clip, transform_tracks=tracks)), 0.)
        self.assertEqual(h25.importer.import_root_level(clip, self.hips), 0.)
        self.assertEqual(h25.importer.import_root_level(clip, self.hips, rig=self.rig), .12)
        self.mapping.clear()
        self.assertEqual(self.level(replace(clip, transform_tracks=[TransformTrack('Hips')])), 0.)
        self.hips.bone.use_connect = True
        self.assertEqual(self.level(clip), 0.)

    def test_broken_or_cyclic_hierarchy(self):
        clip = hybrid_clip()
        for bone, parent in (('Tail', 'Missing'), ('Tail', 'Tail.001'), ('Root', 'Hips')):
            with self.subTest(bone=bone, parent=parent), patch.object(self.rig.bones[bone], 'parent_name', parent):
                self.assertEqual(self.level(clip), 0.)

    def test_unsafe_float_disables_level(self):
        clip = hybrid_clip()
        shape = clip.float_tracks[-1]
        for track in (
            FloatTrack('Body', 'm_IsActive', 1, [Keyframe(0., 1.)]),
            FloatTrack('', 'CustomParameter', 95, [Keyframe(0., .25)]),
            replace(shape, class_id=0),
            replace(shape, attribute='m_Enabled'),
            replace(shape, script='{fileID: 77}'),
            replace(shape, is_int_curve=True),
        ):
            with self.subTest(track=track):
                self.assertEqual(self.level(replace(clip, float_tracks=[*clip.float_tracks, track])), 0.)
