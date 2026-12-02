# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Standalone core tests. Run with python -m unittest discover -s tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dotanim.core.codec import (
    inspect_anim_header, parse_anim_file, parse_anim_text, parse_clip, write_anim_file, write_anim_text,
)
from dotanim.core.diagnostics import Message
from dotanim.core.evaluator import evaluate_curve
from dotanim.core.humanoid import (
    HumanLimit, SkeletonBonePose, calibrate_humanoid_rig, parse_human_description_text,
    parse_human_template_file, solve_humanoid_frame_forward, solve_humanoid_frame_inverse,
    write_fbx_meta_file, write_human_template_file,
)
from dotanim.core.ir import AnimClipIR, AnimEvent, ClipSettings, ClipType, FloatTrack, Keyframe, TransformTrack
from dotanim.core.math_utils import compose_trs, quat_dot


class CoreRoundTrips(unittest.TestCase):
    def test_yaml_versions(self):
        keys = [Keyframe(0, 0, out_slope=2), Keyframe(1, 2, in_slope=2)]
        for version in (6, 7, 8):
            with self.subTest(version=version):
                clip = AnimClipIR('Clip #1', sample_rate=24, yaml_version=version,
                                  transform_tracks=[TransformTrack('Hips/Spine', position=(keys, keys, keys))],
                                  float_tracks=[FloatTrack('Face', 'blendShape.Smile', 137, keys)],
                                  events=[AnimEvent(time=0.5, function_name='Step')],
                                  settings=ClipSettings(stop_time=1, loop_time=True))
                text = write_anim_text(clip)
                self.assertIn(f'\n  serializedVersion: {version}\n', text)
                self.assertEqual(parse_anim_text(text), clip)

    def test_unknown_yaml_version_warns_and_uses_version_seven(self):
        with self.assertWarnsRegex(UserWarning, r'serializedVersion 9.*Defaulting to 7'):
            clip = parse_anim_text('AnimationClip:\n  serializedVersion: 9\n  m_Name: Future\n')
        self.assertEqual(clip.yaml_version, 7)
        self.assertEqual(clip.name, 'Future')

    def test_invalid_yaml_version_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, r'serializedVersion must be an integer.*oops'):
            parse_anim_text('AnimationClip:\n  serializedVersion: oops\n')

    def test_parse_anim_file_size_limit(self):
        text = b'AnimationClip:\n  m_Name: Sized Clip\n'
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'clip.anim')
            path.write_bytes(text)

            with self.assertRaises(ValueError) as raised:
                parse_anim_file(path, max_bytes=16)
            message = raised.exception.args[0]
            self.assertIsInstance(message, Message)
            self.assertEqual(message.template, 'AnimationClip file exceeds the size limit ({size} > {limit} bytes)')
            self.assertEqual(message.values, {'size': len(text), 'limit': 16})
            self.assertEqual(parse_anim_file(path, max_bytes=None).name, 'Sized Clip')
            self.assertEqual(parse_anim_file(path, max_bytes=len(text)).name, 'Sized Clip')

    def test_parse_anim_file_rejects_nonpositive_size_limits(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'clip.anim')
            for limit in (0, -1):
                with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, 'max_bytes must be positive'):
                    parse_anim_file(path, max_bytes=limit)

    def test_parse_clip_forwards_size_limit(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'clip.anim')
            path.write_bytes(b'AnimationClip:\n  m_Name: Sized Clip\n')
            with self.assertRaisesRegex(ValueError, r'AnimationClip file exceeds the size limit \(\d+ > 16 bytes\)'):
                parse_clip(path, max_bytes=16)
            self.assertEqual(parse_clip(path, max_bytes=None).name, 'Sized Clip')

    def test_inspect_anim_header(self):
        cases = [
            (ClipType.LEGACY, [], 'Legacy'),
            (ClipType.GENERIC, [FloatTrack('Face', 'blendShape.Smile', 137)], 'Generic'),
            (ClipType.HUMANOID, [FloatTrack('', 'Spine Front-Back', 95)], 'Humanoid'),
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'clip.anim')
            for clip_type, tracks, label in cases:
                with self.subTest(clip_type=clip_type):
                    clip = AnimClipIR('Clip #1', clip_type, 24, float_tracks=tracks)
                    write_anim_file(clip, path)
                    self.assertEqual(inspect_anim_header(path), ('Clip #1', label, 24.0))

    def test_inspect_anim_header_without_reading_key_values(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'preview.anim')
            path.write_text(
                'AnimationClip:\n  m_Name: Preview\n  m_FloatCurves:\n'
                '  - curve:\n      m_Curve:\n      - time: broken\n'
                '    attribute: Spine Front-Back\n    path: ""\n    classID: 95\n',
                encoding='utf-8',
            )
            self.assertEqual(inspect_anim_header(path), ('Preview', 'Humanoid', None))
            path.write_text('GameObject:\n  m_Name: Other\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'No AnimationClip mapping'):
                inspect_anim_header(path)

    def test_inspect_anim_header_keeps_float_path_across_nested_keys(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'preview.anim')
            path.write_text(
                'AnimationClip:\n  m_Name: Preview\n  m_FloatCurves:\n'
                '  - path: ChildMesh\n    curve:\n      m_Curve:\n'
                '      - serializedVersion: 3\n        time: 0\n'
                '      - serializedVersion: 3\n        time: 1\n'
                '    attribute: RootT.x\n    classID: 95\n  m_SampleRate: 24\n',
                encoding='utf-8',
            )
            self.assertEqual(inspect_anim_header(path), ('Preview', 'Generic', 24.0))

    def test_curve_infinity(self):
        keys = [Keyframe(0, 0, out_slope=4), Keyframe(1, 4, in_slope=4)]
        for mode, expected in ((0, (3, 1)), (1, (1, 3)), (2, (0, 4)), (3, (3, 1)), (4, (1, 3))):
            with self.subTest(mode=mode):
                self.assertAlmostEqual(evaluate_curve(keys, -0.25, pre_infinity=mode), expected[0])
                self.assertAlmostEqual(evaluate_curve(keys, 1.25, post_infinity=mode), expected[1])

    def test_write_anim_file_keeps_destination_on_serialization_error(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'existing.anim')
            original = b'animation already on disk\n'
            path.write_bytes(original)
            track = TransformTrack('Hips', position=([Keyframe(0., 1.)], [], []))
            clip = AnimClipIR('Invalid', transform_tracks=[track])
            with self.assertRaisesRegex(ValueError, 'requires equal component key counts'):
                write_anim_file(clip, path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_muscles_and_root(self):
        mapping = {'Hips': 'pelvis', 'Spine': 'spine'}
        identity = (1., 0., 0., 0.)
        rest = {name: compose_trs((0., height, 0.), identity, (1., 1., 1.))
                for name, height in [('pelvis', 1.), ('spine', 1.3)]}
        calibration = calibrate_humanoid_rig(rest, mapping, parent_map={'pelvis': None, 'spine': 'pelvis'})
        muscles = {'Spine Front-Back': 0.42, 'Spine Left-Right': -0.25, 'Spine Twist Left-Right': 0.17}
        root_t, root_q = (0.7, 1.2, -0.3), (0.8, 0., 0.6, 0.)
        pose = solve_humanoid_frame_forward(muscles, root_t, root_q, calibration)
        solved, position, orientation = solve_humanoid_frame_inverse(pose, calibration)
        for name, value in muscles.items():
            self.assertAlmostEqual(solved[name], value)
        for actual, expected in zip(position, root_t, strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(abs(quat_dot(orientation, root_q)), 1.)

    def test_human_template(self):
        mapping = {'Hips': 'Root #1', 'LeftThumbProximal': 'Left Thumb: base'}
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'Avatar.ht')
            write_human_template_file(mapping, path)
            self.assertIn('Left Thumb Proximal:', path.read_text('utf-8'))
            self.assertEqual(parse_human_template_file(path), mapping)


class AvatarMetadata(unittest.TestCase):
    def test_upgrade_avatar_setup(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'rig.fbx.meta')
            for previous, expected in ((0, 1), (1, 1), (2, 2)):
                with self.subTest(previous=previous):
                    path.write_text(f'ModelImporter:\n  animationType: 2\n  avatarSetup: {previous} # setup\n', 'utf-8')
                    write_fbx_meta_file({'Hips': 'pelvis'}, path)
                    self.assertIn('  animationType: 3\n', path.read_text('utf-8'))
                    self.assertIn(f'  avatarSetup: {expected} # setup\n', path.read_text('utf-8'))

    def test_duplicate_model_importer_fields_keep_destination(self):
        fields = {
            'humanDescription': '  humanDescription:\n    human: []\n',
            'animationType': '  animationType: 2\n',
            'avatarSetup': '  avatarSetup: 0\n',
        }
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'rig.fbx.meta')
            for name, field in fields.items():
                with self.subTest(field=name):
                    original = ('ModelImporter:\n' + ''.join(fields.values()) + field).replace('\n', '\r\n').encode()
                    path.write_bytes(original)
                    with self.assertRaisesRegex(ValueError, f'exactly one {name}'):
                        write_fbx_meta_file({'Hips': 'pelvis'}, path)
                    self.assertEqual(path.read_bytes(), original)
                    self.assertEqual(list(path.parent.iterdir()), [path])

    def test_update_across_blank_lines_and_comments(self):
        source = '''fileFormatVersion: 2
guid: 0123456789abcdef0123456789abcdef
ModelImporter: # importer
  serializedVersion: 22200


# importer note
  avatarSetup: 2
  humanDescription: # avatar
    serializedVersion: 3

# bindings follow
    human: # humanoid bones
    - boneName: "old # pelvis" # old binding


# note within entry
      humanName: Hips
    - boneName: keep
      humanName: Spine
      limit:
        length: 0.125
        modified: 1

# after bones
    armStretch: 0.125
    hasTranslationDoF: 0 # user preference
    skeleton: []
  animationType: 2 # rig type
  meshes:
    globalScale: 3
otherTopLevel: keep
'''
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'rig.fbx.meta')
            path.write_bytes(source.replace('\n', '\r\n').encode())
            for name, tdof in [('new # pelvis', True), ('final', False)]:
                mapping = {'Hips': name, 'Spine': 'keep'}
                write_fbx_meta_file({**mapping, 'Chest': '', 'Unknown': 'skip'}, path, has_translation_dof=tdof)
                output = path.read_bytes().decode()
                self.assertNotIn('\r', output)
                for key in ('human:', 'hasTranslationDoF:', 'avatarSetup:'):
                    self.assertEqual(sum(line.lstrip().startswith(key) for line in output.splitlines()), 1)
                for fragment in ('guid: 0123456789abcdef0123456789abcdef', '\n\n\n# importer note',
                                 '\n\n\n# note within entry', '# after bones', '# bindings follow', '# old binding',
                                 'human: # humanoid bones', f'hasTranslationDoF: {int(tdof)} # user preference',
                                 'avatarSetup: 2', '    armStretch: 0.125', '    skeleton: []',
                                 '  animationType: 3 # rig type', '  meshes:\n    globalScale: 3\notherTopLevel: keep'):
                    self.assertIn(fragment, output)
                parsed = parse_human_description_text(output)
                self.assertEqual(parsed.bone_map, mapping)
                self.assertIs(parsed.has_translation_dof, tdof)
                self.assertEqual(parsed.limits['Spine'], HumanLimit(length=0.125, modified=True))
                self.assertNotIn('old # pelvis', output)

    def test_failed_verification_keeps_destination(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'rig.fbx.meta')
            for duplicate in ('human: []', 'hasTranslationDoF: 0'):
                with self.subTest(duplicate=duplicate):
                    source = f'ModelImporter:\n  humanDescription:\n    {duplicate}\n# gap\n    {duplicate}\n'
                    original = source.replace('\n', '\r\n').encode()
                    path.write_bytes(original)
                    with self.assertRaisesRegex(ValueError, 'exactly one'):
                        write_fbx_meta_file({'Hips': 'pelvis'}, path)
                    self.assertEqual(path.read_bytes(), original)
                    self.assertEqual(list(path.parent.iterdir()), [path])

    def test_readback_mismatch_keeps_destination(self):
        # The public reader sees the first description. Even unique generated
        # fields are insufficient if reopening the file will select a different map.
        source = b'other:\n  humanDescription:\n    human: []\nModelImporter:\n  avatarSetup: 2\n'
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'ambiguous.fbx.meta')
            path.write_bytes(source)
            with self.assertRaisesRegex(ValueError, 'does not match'):
                write_fbx_meta_file({'Hips': 'pelvis'}, path)
            self.assertEqual(path.read_bytes(), source)

    def test_new_and_empty_mapping(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'new.fbx.meta')
            write_fbx_meta_file({'Hips': 'pelvis'}, path)
            guid = path.read_text('utf-8').splitlines()[1]
            write_fbx_meta_file({}, path, has_translation_dof=True)
            output = path.read_text('utf-8')
            self.assertIn(guid, output)
            self.assertIn('    human: []\n', output)
            parsed = parse_human_description_text(output)
            self.assertEqual(parsed.bone_map, {})
            self.assertTrue(parsed.has_translation_dof)

    def test_idproperty_value_types(self):
        vector = [1, 2, 3]
        limit = HumanLimit(vector, vector, vector, '0.5', 1)
        pose = SkeletonBonePose('spine', vector, [1, 0, 0, 0], vector)
        vector[0] = 42
        for field in (limit.min, limit.max, limit.value, pose.position, pose.scale):
            self.assertEqual(field, (1., 2., 3.))
            self.assertTrue(all(type(x) is float for x in field))
        self.assertEqual(pose.rotation, (1., 0., 0., 0.))
        self.assertEqual(limit.length, 0.5)
        self.assertIs(limit.modified, True)
        self.assertEqual(len({limit, pose}), 2)
        for invalid in ([1, 2], [1, 2, float('inf')], [float('nan'), 2, 3]):
            with self.assertRaises(ValueError):
                HumanLimit(max=invalid)
        with self.assertRaises(ValueError):
            SkeletonBonePose('spine', vector, [1, 0, 0], vector)


if __name__ == '__main__':
    unittest.main()
