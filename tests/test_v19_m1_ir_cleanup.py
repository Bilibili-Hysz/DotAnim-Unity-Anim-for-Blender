# SPDX-License-Identifier: GPL-3.0-or-later
"""Unity references, export state and v1.8 persistence."""

import base64
import json
from random import Random
import unittest
import zlib
from dataclasses import FrozenInstanceError
from unittest.mock import patch

from test_h25_safety import Action, metadata, service, snapshots
from dotanim.core import NULL_OBJECT_REF, ObjectRef
from dotanim.core.codec import parse_anim_text, write_anim_text
from dotanim.core.codec.yaml_writer import is_valid_object_reference
from dotanim.core.ir import AnimClipIR, AnimEvent, ClipBinding, ClipSettings, FloatTrack, Keyframe, TransformTrack
from dotanim.platform import edition_hooks, i18n_catalog


class StorageAndHookTests(unittest.TestCase):
    def test_hook_defaults(self):
        self.assertEqual(edition_hooks.I18N_CONTEXT, i18n_catalog.CONTEXT)
        self.assertFalse(edition_hooks.rotation_processing_active())
        self.assertEqual(edition_hooks.active_combine_strips(None, None), ())
        self.assertIsNone(edition_hooks.nla_strip_slot(None))
        curves = {('location', 0): object()}
        result, bounds = edition_hooks.visual_combine_curves(
            None, None, None, curves, (), include_root=True, fps=24, scene=None)
        self.assertIs(result, curves)
        self.assertEqual(bounds, ())
        self.assertIsNone(edition_hooks.tweak_base_action(None))
        self.assertIsNone(edition_hooks.extra_shape_key_binding(None, None, is_active=True))

    def test_plain_and_compressed_passthrough(self):
        for count in (1, 100):
            points = [Keyframe(i / 24, float(i)) for i in range(count)]
            floats = [FloatTrack('Prop', 'weight', 114, points)]
            transforms = [TransformTrack('Missing', position=(points, points, points))]
            action = Action()
            metadata.store_clip_metadata(action, AnimClipIR('Stored', float_tracks=floats),
                                         passthrough_transforms=transforms)
            for key in (metadata.PASSTHROUGH_FLOATS, metadata.PASSTHROUGH_TRANSFORMS):
                self.assertEqual(action[key].startswith('z85:'), count == 100)
            restored = AnimClipIR('Restored')
            metadata.restore_clip_metadata(action, restored)
            self.assertEqual(restored.float_tracks, floats)
            self.assertEqual(restored.transform_tracks, transforms)
            self.assertFalse(metadata.get_skipped_sections(action))
            if count == 100:
                action[metadata.PASSTHROUGH_TRANSFORMS] = action[metadata.PASSTHROUGH_TRANSFORMS][:-5]
                broken = AnimClipIR('Truncated')
                metadata.restore_clip_metadata(action, broken)
                self.assertIn(metadata.PASSTHROUGH_TRANSFORMS, broken.unsupported_sections)
                self.assertEqual(broken.float_tracks, floats)

    def test_oversized_passthrough_preserves_blockers(self):
        # Seeded, high-entropy strings exceed the actual 4 MiB compressed cap.
        path = base64.b64encode(Random(42).randbytes(4 * 1024 * 1024 + 1024)).decode('ascii')
        points = [Keyframe(0, 1)]
        clip = AnimClipIR('Large', float_tracks=[FloatTrack(path, 'weight', 114, points)],
                          unsupported_sections=('m_PPtrCurves',))
        transforms = [TransformTrack(path, position=(points, points, points))]
        action = Action()
        with self.assertWarnsRegex(UserWarning, 'storage limit'):
            metadata.store_clip_metadata(action, clip, passthrough_transforms=transforms)
        self.assertEqual(metadata.get_skipped_sections(action), (
            'm_PPtrCurves', metadata.PASSTHROUGH_FLOATS, metadata.PASSTHROUGH_TRANSFORMS))
        self.assertNotIn(metadata.PASSTHROUGH_FLOATS, action)
        self.assertNotIn(metadata.PASSTHROUGH_TRANSFORMS, action)


class ReferenceTests(unittest.TestCase):
    def test_values(self):
        self.assertIs(ObjectRef.parse('  '), NULL_OBJECT_REF)
        self.assertEqual(ObjectRef.parse('{fileID: 0}'), NULL_OBJECT_REF)
        self.assertEqual(NULL_OBJECT_REF.binding_key(), ())
        self.assertFalse(is_valid_object_reference(''))
        with self.assertRaises(TypeError):
            ObjectRef.parse(None)
        for number in (-(1 << 63), 1, (1 << 63) - 1):
            ref = ObjectRef.parse(f'{{fileID: {number}}}')
            self.assertEqual(ref, ObjectRef(number))
            self.assertEqual(ref.binding_key(), (f'fileID:{number}',))
        guid = 'ABcd1234' * 4
        ref = ObjectRef.parse(f' {{type: -3, guid: {guid}, fileID: 42}} ')
        self.assertIs(ObjectRef.parse(ref), ref)
        self.assertEqual(ref.binding_key(), ('fileID:42', 'guid:' + guid, 'type:-3'))
        self.assertEqual(ref.to_yaml(), f'{{fileID: 42, guid: {guid}, type: -3}}')
        self.assertEqual({ref, ObjectRef.parse(str(ref))}, {ObjectRef(42, guid, -3)})
        self.assertNotEqual(ref, str(ref))
        with self.assertRaises(FrozenInstanceError):
            ref.file_id = 2
        clip = AnimClipIR('Refs', float_tracks=[FloatTrack('', 'value', 114, script=str(ref))],
                          settings=ClipSettings(additive_reference_pose_clip=str(ref)),
                          events=[AnimEvent(object_reference_parameter=str(ref))])
        self.assertEqual(ClipBinding(0, 1, 114, script=str(ref)).script, ref)
        yaml = write_anim_text(clip)
        self.assertEqual(write_anim_text(parse_anim_text(yaml)), yaml)
        self.assertEqual(parse_anim_text(yaml), clip)

    def test_invalid(self):
        for raw in (' {fileID: 2, guid: deadbeef, type: 3} ', '{fileID: 1, extra: 2}',
                    '{fileID: 1, guid: "abc #def", type: 3}', '{fileID: 1, fileID: 2}',
                    '{fileID: 1, guid: ' + 'g' * 32 + ', type: 3}', '{fileID: 1}\nx: {fileID: 2}',
                    '{fileID: 9223372036854775808}', '{fileID: -9223372036854775809}'):
            ref = ObjectRef.parse(raw)
            self.assertEqual(ref.raw, raw)
            self.assertEqual(ref.to_yaml(), raw)
            self.assertFalse(ref.is_valid)
            with self.assertRaisesRegex(ValueError, 'Invalid Unity object reference'):
                write_anim_text(AnimClipIR('Invalid', events=[AnimEvent(object_reference_parameter=ref)]))
        self.assertEqual(ObjectRef.parse('{z: 1, a: 2}').binding_key(), ('a:2', 'z:1'))
        for value in (None, False, ObjectRef(False), ObjectRef(1, 'a' * 32, True)):
            with self.assertRaisesRegex(ValueError, 'Invalid Unity object reference'):
                write_anim_text(AnimClipIR('Bad', bindings=(ClipBinding(0, 1, 114, script=value),)))

    def test_context_and_metadata(self):
        action = Action()
        raw = '{fileID:0007}'
        action[metadata.EVENTS] = json.dumps([dict(time=0, object_reference_parameter=raw)])
        action[metadata.SETTINGS] = {'additive_reference_pose_clip': raw, '_preserve_' + 'zero_stop': True}
        action[metadata.BINDING_METADATA] = json.dumps([dict(path=1, attribute=2, class_id=114, script=raw)])
        action[metadata.PASSTHROUGH_FLOATS] = json.dumps([
            dict(path='Prop', attribute='value', class_id=114, script=raw, keyframes=[dict(time=1, value=3)])
        ])
        ctx = service.ExportBuildContext()
        clip = AnimClipIR('Legacy', transform_tracks=[TransformTrack('Root')])
        with patch.object(metadata, 'missing_hierarchy_paths', return_value=['Child', 'Child']):
            metadata.restore_clip_metadata(action, clip, hierarchy_bindings={}, context=ctx)
        self.assertFalse(hasattr(clip, 'hierarchy_paths'))
        self.assertFalse(hasattr(clip, 'passthrough_sections'))
        self.assertFalse(hasattr(clip.settings, '_preserve_' + 'zero_stop'))
        self.assertTrue(clip.settings.explicit_zero_stop)
        self.assertEqual(ctx.export_blockers, ['Missing object: Child'])
        self.assertEqual(ctx.hierarchy_paths, {'Root': 'Root'})
        self.assertEqual(ctx.passthrough_sections, [(clip.float_tracks[0], 'keyframes')])
        self.assertEqual(clip.unsupported_sections, ())
        for ref in (clip.events[0].object_reference_parameter, clip.settings.additive_reference_pose_clip,
                    clip.float_tracks[0].script, clip.bindings[0].script):
            self.assertEqual(ref, ObjectRef(7))
        metadata.store_clip_metadata(action, clip)
        self.assertEqual(action[metadata.SETTINGS]['additive_reference_pose_clip'], '{fileID: 7}')
        self.assertTrue(action[metadata.SETTINGS]['_preserve_' + 'zero_stop'])
        for key, field in ((metadata.BINDING_METADATA, 'script'), (metadata.PASSTHROUGH_FLOATS, 'script'),
                           (metadata.EVENTS, 'object_reference_parameter')):
            self.assertEqual(json.loads(action[key])[0][field], '{fileID: 7}')

    def test_snapshot(self):
        action = Action()
        row = dict(path='', attribute='RootQ.x', class_id=95, script='{fileID: 0}',
                   keyframes=[[0, 1, 0, 0, 0, 0, .3, .3]])
        group = dict(present=True, cal_digest=None, fc_digest=None, tracks=[row])
        data = dict(version=1, rate=60, frame_start=1, groups={'root_q': group})
        for script in (None, {}, '{fileID: abc}', '{fileID: 0}'):
            row['script'] = script
            encoded = snapshots.encode_source_snapshot(json.dumps(data).encode('ascii'))
            action[snapshots.SOURCE_FIDELITY_KEY] = encoded.decode('ascii')
            decoded = snapshots.load_humanoid_source_fidelity(action, None)
            if script != '{fileID: 0}':
                self.assertIsNone(decoded)
        track, = decoded['groups']['root_q']['tracks']
        self.assertEqual(track.script, NULL_OBJECT_REF)
        with patch.object(snapshots, 'humanoid_dependencies', return_value={}), \
             patch.object(snapshots, 'group_fingerprints', return_value=dict.fromkeys(('root_t', 'root_q'), (None, None))):
            snapshots.capture_humanoid_source_fidelity(action, None, None, AnimClipIR('Source', float_tracks=[track]),
                                                      None, {}, rate=60, frame_start=1)
        saved = json.loads(zlib.decompress(base64.b85decode(action[snapshots.SOURCE_FIDELITY_KEY])))
        self.assertEqual(saved['groups']['root_q']['tracks'][0]['script'], '{fileID: 0}')
