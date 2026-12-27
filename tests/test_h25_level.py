# SPDX-License-Identifier: GPL-3.0-or-later
"""In-memory Humanoid level round trips through the pose and metadata pipelines."""

import json
import sys
import unittest
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import _core_import  # noqa: F401

from dotanim.core.humanoid import calibrate_humanoid_rig
from dotanim.core.ir import AnimClipIR, ClipSettings, ClipType, FloatTrack, Keyframe, TransformTrack
from dotanim.core.math_utils import compose_trs


def load_pipeline():
    package = ModuleType('dotanim.pipeline')
    package.__path__ = [str(Path(__file__).resolve().parents[1] / 'dotanim' / 'pipeline')]
    stubs = {f'dotanim.{name}': MagicMock() for name in (
        'platform.rig_inspector', 'platform.session_state', 'platform.backup_store', 'state',
        'pipeline.clip_switcher', 'pipeline.generic_pipeline', 'pipeline.visual_binding',
    )}
    stubs['dotanim.pipeline'] = package
    stubs['idprop.types'] = SimpleNamespace(IDPropertyGroup=dict, IDPropertyArray=list)
    stubs.update(bpy=MagicMock(), mathutils=MagicMock())
    stubs['bpy'].types.FCurve = object
    with patch.dict(sys.modules, stubs):
        from dotanim.pipeline import clip_metadata, humanoid_import, humanoid_pipeline, humanoid_samples, source_fidelity
        return humanoid_import, humanoid_pipeline, humanoid_samples, clip_metadata, source_fidelity


importer, human, sampling, metadata, fidelity = load_pipeline()
IDENTITY = (1., 0., 0., 0.)
REST = {'Hips': compose_trs((0., 1., 0.), IDENTITY, (1., 1., 1.))}


def source(level=.12):
    tracks = [FloatTrack('', name, 95, [Keyframe(0., value, .5, -.25), Keyframe(1., value + .25)])
              for name, value in zip(human.ROOT_T, (.2, 1.1, -.3), strict=True)]
    settings = ClipSettings(stop_time=1., loop_blend_position_y=True, level=level)
    return AnimClipIR('Level', ClipType.HUMANOID, float_tracks=tracks, settings=settings)


class Action(dict):
    name = 'Level'
    session_uid = 1

    def update_tag(self):
        pass


class RootLevelTests(unittest.TestCase):
    def setUp(self):
        self.calibration = calibrate_humanoid_rig(REST, {'Hips': 'Hips'}, auto_tpose=False)
        self.calibration.human_scale = .810058
        self.hips = SimpleNamespace(bone=SimpleNamespace(use_connect=False), rotation_mode='QUATERNION',
                                    path_from_id=str, parent=None)
        self.armature = SimpleNamespace(name='Rig', pose=SimpleNamespace(bones={'Hips': self.hips}), animation_data=None)
        self.slot = SimpleNamespace(handle=7, target_id_type='OBJECT')
        self.fingerprints = dict.fromkeys(fidelity.humanoid_dependencies(self.calibration), ('rig', 'original'))
        self.enterContext(patch.object(fidelity, 'group_fingerprints', return_value=self.fingerprints))
        self.enterContext(patch.object(metadata, 'iter_slot_fcurves', return_value=[SimpleNamespace(is_empty=False)]))
        self.enterContext(patch.multiple(
            importer, ensure_armature_pose=MagicMock(), calibrate_rig=MagicMock(return_value=(self.calibration, REST)),
            inspect_armature=MagicMock(return_value=SimpleNamespace(meshes={}, bones={})),
            slot_fcurves=MagicMock(return_value={}), import_extra_transforms=MagicMock(return_value=set()),
            import_blendshapes=MagicMock(),
        ))
        self.enterContext(patch.multiple(
            human, ensure_armature_pose=importer.ensure_armature_pose, calibrate_rig=importer.calibrate_rig,
            inspect_armature=importer.inspect_armature, slot_fcurves=importer.slot_fcurves,
            object_slot_for_export=MagicMock(return_value=self.slot),
            action_rate=MagicMock(return_value=60.), direct_frame_range=MagicMock(return_value=(1., 61.)),
            warn_fcurve=MagicMock(), group_fingerprints=MagicMock(return_value=self.fingerprints),
        ))

    def decode(self, clip, **options):
        action = Action()
        action.slots = [self.slot]
        with (
            patch.object(importer, 'import_action_bindings', return_value=nullcontext((action, {}, None))),
            patch.object(importer, 'ensure_slot_channelbag', return_value=(self.slot, None)),
            patch.object(importer, 'write_pose') as write,
        ):
            human.import_humanoid_clip(clip, self.armature, assign=False, **options)
        sample = write.call_args.args[4]
        return action, sample

    def encode(self, action, position, *, visual=False, **options):
        curve = MagicMock(data_path='location', modifiers=(), keyframe_points=[SimpleNamespace(co=(1., 0.))])
        curve.evaluate.return_value = position[2]
        motion = {'Hips': sampling.BoneMotion('rotation_quaternion', (None,) * 4, IDENTITY,
                                              (None, None, curve), position)}
        pose = human._HumanoidExportPose(self.calibration, set(), set(), {'Hips'}, {'Hips'},
                                         False, False, False, True, None)
        prepared = pose, motion, visual, {'Hips'}
        grid = human.ExportGrid.from_knots([1.], set(), cubic=False, rate=60., start=1.)
        samples = sampling.HumanoidSamples(self.calibration, pose.names, pose.locations, False, visual=True)
        samples.append(sampling.sample_local_pose(self.armature, motion, self.calibration, REST, 1., is_active=True))
        with (
            patch.object(human, 'prepare_humanoid_export_pose', return_value=prepared),
            patch.object(human, '_sample_visual_humanoid', return_value=(grid, samples, {})),
        ):
            return human.export_humanoid_clip(action, self.armature, include_extra_transforms=False,
                                             include_blendshapes=False, **options)

    def test_original_and_dense_pose_at_fractional_times(self):
        for scale, options in product((.810058, 1.32), ({}, {'dense_rate': 30.}, {'linear_samples': True})):
            self.calibration.human_scale = scale
            _, reference = self.decode(source(0.), **options)
            for level in (.12, -.2, 1 / 37):
                with self.subTest(scale=scale, level=level, options=options):
                    clip = source(level)
                    original = deepcopy(clip)
                    action, sample = self.decode(clip, **options)
                    for time in (0., .125, .524, 1.):
                        before = reference(time)['location']
                        after = sample(time)['location']
                        self.assertEqual(after[:2], before[:2])
                        self.assertAlmostEqual(after[2] - before[2], -level * scale)
                    self.assertEqual(clip, original)
                    expected = asdict(clip.settings)
                    expected['additive_reference_pose_clip'] = str(clip.settings.additive_reference_pose_clip)
                    expected['_preserve_' + 'zero_stop'] = expected.pop('explicit_zero_stop')
                    self.assertEqual(human.get_clip_property(action, self.slot, human.SETTINGS), expected)
                    self.assertEqual(metadata.read_decoded_root_level(action, self.slot), level)

    def test_exact_source_edit_clear_copy_and_visual(self):
        clip = source(-.125)
        action, sample = self.decode(clip)
        snapshot = fidelity.load_humanoid_source_fidelity(action, self.slot)
        self.assertEqual(snapshot['groups']['root_t']['tracks'], clip.float_tracks)
        location = sample(0.)['location']
        self.assertEqual(self.encode(action, location).float_tracks, clip.float_tracks)
        self.fingerprints['root_q'] = ('rig', 'edited')
        mixed = self.encode(action, location)
        self.assertEqual([t for t in mixed.float_tracks if t.attribute in human.ROOT_T], clip.float_tracks)
        self.assertTrue(any(t.attribute in human.ROOT_Q for t in mixed.float_tracks))
        self.fingerprints['root_t'] = ('rig', 'edited')
        edited = (*location[:2], location[2] + .07 * self.calibration.human_scale)
        copy = deepcopy(action)
        self.assertTrue(fidelity.clear_source_fidelity(copy, self.slot))
        for target, visual in ((action, False), (copy, False), (action, True), (copy, True)):
            before = deepcopy(target)
            result = self.encode(target, edited, visual=visual)
            self.assertEqual(result, self.encode(target, edited, visual=visual))
            self.assertEqual(result.settings, clip.settings)
            values = {t.attribute: t.keyframes[0].value for t in result.float_tracks}
            self.assertAlmostEqual(values['RootT.y'], 1.17)
            self.assertAlmostEqual(values['RootT.x'], .2)
            self.assertAlmostEqual(values['RootT.z'], -.3)
            self.assertEqual(target, before)
        self.assertEqual(fidelity.load_humanoid_source_fidelity(action, self.slot), snapshot)

    def test_dense_original_amount_and_legacy(self):
        action, sample = self.decode(source(.12), dense_rate=60.)
        position = sample(0.)['location']
        human.get_clip_property(action, self.slot, human.SETTINGS)['level'] = -.25
        result = self.encode(action, position)
        metadata.restore_clip_metadata(action, result, slot=self.slot)
        self.assertAlmostEqual(result.float_tracks[1].keyframes[0].value, 1.1)
        self.assertEqual(result.settings.level, -.25)
        del human.clip_metadata_record(action, self.slot)['decoded_root_level']
        self.assertAlmostEqual(self.encode(action, position).float_tracks[1].keyframes[0].value, .98)
        zero, _ = self.decode(source(0.))
        self.assertNotIn('decoded_root_level', human.clip_metadata_record(zero, self.slot))

    def test_passthrough_and_repeated_restore(self):
        action, sample = self.decode(source(), dense_rate=30.)
        raw = source().float_tracks[1]
        metadata.set_clip_property(action, self.slot, metadata.PASSTHROUGH_FLOATS, json.dumps([dict(asdict(raw), script=str(raw.script))]))
        with patch.object(human, '_sample_keyed_humanoid', return_value=([], set())):
            result = self.encode(action, sample(0.)['location'])
        metadata.restore_clip_metadata(action, result, slot=self.slot)
        self.assertEqual(result.float_tracks, [raw])

    def test_slot_scope_and_damaged_metadata(self):
        action, sample = self.decode(source())
        other = SimpleNamespace(handle=9, target_id_type='OBJECT')
        action.slots.append(other)
        self.assertEqual(metadata.read_decoded_root_level(action, other), 0.)
        self.assertEqual(metadata.read_decoded_root_level(action, self.slot), .12)
        with patch.object(human, 'object_slot_for_export', return_value=other), self.assertRaises(ValueError):
            self.encode(action, sample(0.)['location'], binding_slot=self.slot)
        with self.assertRaises(ValueError):
            self.encode(action, sample(0.)['location'], binding_slot=other)
        self.hips.bone.use_connect = True
        with self.assertRaises(ValueError):
            self.encode(action, sample(0.)['location'])
        record = human.clip_metadata_record(action, self.slot)
        for value in (True, '0.12', float('nan'), float('inf'), 0.):
            record['decoded_root_level'] = value
            with self.assertRaises(ValueError):
                metadata.read_decoded_root_level(action, self.slot)
        record['decoded_root_level'] = .12
        metadata.set_clip_property(action, self.slot, human.SETTINGS, None)
        with self.assertRaises(ValueError):
            metadata.read_decoded_root_level(action, self.slot)

    def test_only_supported_original_baked_y(self):
        clip = source()
        for keep, bake, feet in product((False, True), repeat=3):
            settings = replace(clip.settings, keep_original_position_y=keep, loop_blend_position_y=bake,
                               height_from_feet=feet)
            expected = .12 if keep and bake and not feet else 0.
            self.assertEqual(importer.import_root_level(replace(clip, settings=settings), self.hips), expected)
        for change in ({'mirror': True}, {'has_additive_reference_pose': True}, {'cycle_offset': .1},
                       {'additive_reference_pose_clip': '{fileID: 74}'}, {'level': float('nan')}, {'level': True}):
            settings = replace(clip.settings, **change)
            self.assertEqual(importer.import_root_level(replace(clip, settings=settings), self.hips), 0.)
        for change in ({'clip_type': ClipType.GENERIC}, {'has_motion_float_curves': True}, {'compressed': True},
                       {'transform_tracks': [TransformTrack('Root')]}, {'unsupported_sections': ('unknown',)}):
            self.assertEqual(importer.import_root_level(replace(clip, **change), self.hips), 0.)
        x, y, z = clip.float_tracks
        for tracks in ([x, y], [x, z], [y, z], [x, y, z, y], [x, y, z, replace(y, attribute='MotionT.y')]):
            self.assertEqual(importer.import_root_level(replace(clip, float_tracks=tracks), self.hips), 0.)
        for change in ({'path': 'Child'}, {'class_id': 0}, {'is_int_curve': True}, {'keyframes': []},
                       {'flags': 99}, {'pre_infinity': 99}, {'script': '{fileID: 77}'}, {'keyframes': y.keyframes[::-1]}):
            tracks = [x, replace(y, **change), z]
            self.assertEqual(importer.import_root_level(replace(clip, float_tracks=tracks), self.hips), 0.)
        self.hips.bone.use_connect = True
        self.assertEqual(importer.import_root_level(clip, self.hips), 0.)
