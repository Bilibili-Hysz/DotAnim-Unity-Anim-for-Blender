# SPDX-License-Identifier: GPL-3.0-or-later
"""Source ownership, projection and publication regressions."""

import json
import unittest
from dataclasses import asdict, replace
from math import asin, degrees, dist
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import test_h25_safety as safety
import test_v19_m3_unity_golden as golden
from test_h24_time import Curve
from test_h25_level import IDENTITY, fidelity, human, sampling
from test_h34_wrap_crop import service
from test_limb_projection import limb, rotation

from dotanim.core.codec import parse_anim_text, write_anim_text
from dotanim.core.evaluator import evaluate_curve
from dotanim.core.humanoid import muscle_solver
from dotanim.core.ir import AnimClipIR, ClipBinding, FloatTrack, Keyframe, TransformTrack
from dotanim.platform import action_io


class SourceSafety(unittest.TestCase):
    def restored(self, tracks, transforms=()):
        meta = safety.metadata
        action = safety.Action()
        action[meta.PASSTHROUGH_FLOATS] = json.dumps([dict(asdict(t), script=str(t.script)) for t in tracks])
        action[meta.PASSTHROUGH_TRANSFORMS] = json.dumps([asdict(t) for t in transforms])
        clip = AnimClipIR('Opaque', sample_rate=30)
        self.context = safety.service.ExportBuildContext()
        meta.restore_clip_metadata(action, clip, context=self.context)
        return clip

    def test_glow_and_subframe_transform(self):
        keys = [Keyframe(0, 0, out_slope=120), Keyframe(1/30, 0, in_slope=-120)]
        glow = FloatTrack('Prop', 'material._Glow', 23, keys)
        peak = [Keyframe(0, 0), Keyframe(.005, 1), Keyframe(.01, 0)]
        prop = TransformTrack('Prop', position=(peak, peak, peak))
        clip = self.restored([glow], [prop])
        service._sample_crop_clip_range(clip, 0, 1/30, zero_origin=True, context=self.context)
        self.assertEqual(clip.transform_tracks, [prop])
        self.assertEqual(clip.float_tracks, [glow])
        self.assertAlmostEqual(evaluate_curve(clip.float_tracks[0].keyframes, 1/60), 1)
        with self.assertRaisesRegex(ValueError, 'material._Glow'):
            service._sample_crop_clip_range(clip, .002, .020, zero_origin=True, context=self.context)
        warnings = []
        service._sample_crop_clip_range(clip, .002, .020, zero_origin=True, context=self.context, warn=warnings.append)
        self.assertIn('Prop/position', warnings[0])
        self.assertTrue(self.context.limited_copy)
        self.assertIn('material._Glow', warnings[0])

    def test_rebase_weights_constants_and_cycles(self):
        keys = [Keyframe(1, 0, out_slope=4, weighted_mode=2, out_weight=.4), Keyframe(2, 1)]
        track = FloatTrack('', 'weight', 114, keys)
        clip = self.restored([track, FloatTrack('', 'constant', 23, [Keyframe(0, 3)])])
        service._sample_crop_clip_range(clip, 1, 2, zero_origin=True, context=self.context)
        self.assertEqual(clip.float_tracks[0].keyframes, [replace(k, time=k.time-1) for k in keys])
        self.assertEqual(clip.float_tracks[1].keyframes, [Keyframe(0, 3)])
        with self.assertRaisesRegex(ValueError, 'weight'):
            service._sample_crop_clip_range(self.restored([replace(track, post_infinity=3)]), 0, 3, zero_origin=True, context=self.context)

    def test_conflicting_runtime_sections_and_restored_records(self):
        floats = [FloatTrack('Prop', 'm_IsActive', 1, [Keyframe(0, v)]) for v in (0, 1)]
        parsed = parse_anim_text(write_anim_text(AnimClipIR('A', float_tracks=floats)))
        self.assertIn('m_FloatCurves', parsed.overwrite_blockers)
        with self.assertLogs(safety.metadata.__name__):
            clip = self.restored(floats)
        self.assertEqual(clip.float_tracks, floats)
        self.assertIn('m_FloatCurves', clip.overwrite_blockers)
        for field in ('position', 'scale', 'rotation', 'euler'):
            width = 4 if field == 'rotation' else 3
            tracks = [TransformTrack('Prop', **{field: ([Keyframe(0, v)],) * width}) for v in (0, 1)]
            parsed = parse_anim_text(write_anim_text(AnimClipIR('A', transform_tracks=tracks)))
            self.assertIn(f'm_{field.title()}Curves', parsed.overwrite_blockers)

    def test_v8_conflicting_bindings(self):
        first = ClipBinding(1, 2, 114, metadata=123)
        for other in (replace(first, metadata=456), replace(first, custom_type=7), replace(first, is_int_curve=True)):
            text = write_anim_text(AnimClipIR('V8', yaml_version=8, bindings=(first, other)))
            self.assertEqual(text.count('metaData:'), 2)
            self.assertIn('m_ClipBindingConstant', parse_anim_text(text).overwrite_blockers)

    def test_projection_and_active_dof(self):
        fit, chain = limb('Left', 'Arm', .5, .5)
        pose = human._HumanoidExportPose(fit, set(), set(), set(chain), set(), False, False, False, True, None)
        arm = SimpleNamespace(pose=SimpleNamespace(bones=dict.fromkeys(chain)))
        groups = {name: dict(cal_digest='same', fc_digest='same', present=False, tracks=[])
                  for name in fidelity.humanoid_dependencies(fit)}
        saved = FloatTrack('', 'Left Arm Down-Up', 95, [Keyframe(0, 0, out_slope=9)])
        groups['bone:LeftUpperArm'].update(present=True, tracks=[saved])
        for edited, axis, angle, rate in (
            ('LeftHand', 0, 30, 30), ('LeftLowerArm', 0, 20, 30), ('LeftHand', 2, 15, 30),
            ('LeftHand', 0, .09e-6, 24), ('LeftHand', 0, .11e-6, 24), ('LeftHand', 0, .49e-6, 60),
            ('LeftHand', 0, .51e-6, 60),
        ):
            with self.subTest(edited=edited, axis=axis, angle=angle, rate=rate):
                target = rotation(axis, angle)
                motion = {}
                for name in chain:
                    values = target if name == edited else IDENTITY
                    curves = tuple(Curve([1], lambda _, v=v: v) for v in values)
                    motion[name] = sampling.BoneMotion('rotation_quaternion', curves, IDENTITY, (None,)*3, (0.,)*3)
                fingerprints = dict.fromkeys(groups, ('same', 'same'))
                fingerprints['bone:' + edited] = ('same', 'edited')
                with patch.object(human, 'group_fingerprints', return_value=fingerprints):
                    tracks, _ = human._sample_keyed_humanoid(arm, pose, motion, {}, {}, groups, rate, 1,
                                                            original_groups=groups, use_tdof=False, frame_range=None)
                if axis == 2 or angle < 1e-7:
                    self.assertIn(saved, tracks)
                    continue
                self.assertNotIn(saved, tracks)
                if angle < 1e-6:
                    continue
                values = {track.attribute: track.keyframes[0].value for track in tracks}
                self.assertGreater(abs(values['Left Forearm Twist In-Out']), .01)
                local = muscle_solver.solve_humanoid_frame_forward(values, None, None, fit)
                actual = muscle_solver.posed_humanoid_world(local, fit)['LeftHand'][1]
                self.assertLess(degrees(4 * asin(dist(actual, target) / 2)), 1e-6)

    def test_inactive_pose_and_connected_travel(self):
        fit, _ = limb('Left', 'Arm', .5, .5)
        hips = SimpleNamespace(bone=SimpleNamespace(use_connect=True), rotation_mode='QUATERNION',
                               rotation_quaternion=IDENTITY, location=(0.,)*3, scale=(1.,)*3, path_from_id=str)
        arm = SimpleNamespace(pose=SimpleNamespace(bones={'Hips': hips}))
        deps = {'root_t': frozenset({'Hips'})}
        before = fidelity.group_fingerprints(arm, fit, {}, deps)
        hips.rotation_quaternion, hips.scale = rotation(0, 40), (2.,)*3
        self.assertEqual(before, fidelity.group_fingerprints(arm, fit, {}, deps, is_active=False))
        self.assertNotEqual(before, fidelity.group_fingerprints(arm, fit, {}, deps))
        curves = {('location', i): MagicMock(keyframe_points=(), sampled_points=(), mute=False,
                                            auto_smoothing='NONE', extrapolation='CONSTANT') for i in range(3)}
        record = dict(present=True, cal_digest='cal', location_digest=fidelity.location_digest(hips, curves))
        pose = SimpleNamespace(calibration=fit, travel_root=None, locations=set(), names=set())
        motion = {'Hips': SimpleNamespace(location=(None,)*3)}
        human._restore_connected_travel(arm, pose, motion, curves, record, ('cal', 'body edit'))
        self.assertEqual(motion['Hips'].location, tuple(curves.values()))

    def test_recalibrated_connected_hips_require_matching_travel(self):
        fit, _ = limb('Left', 'Arm', .5, .5)
        hips = SimpleNamespace(bone=SimpleNamespace(use_connect=True), path_from_id=str)
        arm = SimpleNamespace(pose=SimpleNamespace(bones={'Hips': hips}))
        curves = {('location', i): MagicMock(keyframe_points=(), sampled_points=(), mute=False,
                                            auto_smoothing='NONE', extrapolation='CONSTANT') for i in range(3)}
        location = fidelity.location_digest(hips, curves)
        for digest, body, recover in ((location, 'edited', True), (None, 'same', True),
                                      (None, 'edited', False), ('edited', 'same', False)):
            with self.subTest(digest=digest, body=body):
                record = dict(present=True, cal_digest='old', fc_digest='same')
                if digest is not None:
                    record['location_digest'] = digest
                pose = human._HumanoidExportPose(fit, set(), set(), set(), set(), False, False, False, True, None)
                motion = {'Hips': SimpleNamespace(location=(None,)*3)}
                human._restore_connected_travel(arm, pose, motion, curves, record, ('new', body))
                self.assertEqual(motion['Hips'].location, tuple(curves.values()) if recover else (None,)*3)
                self.assertEqual('Hips' in pose.locations, recover)
                self.assertEqual(bool(pose.travel_blocker), not recover)

    def test_partial_body_and_thumb_digest_scope(self):
        rigs = json.loads(golden.FIXTURE.read_text(encoding='utf-8'))['rigs']
        for rig in rigs:
            fit = golden.calibrate(rig)
            deps = fidelity.humanoid_dependencies(fit)

            def digests():
                return {group: fidelity.calibration_group_digest(
                    names, fit, include_root_frame=group.startswith(('root_', 'ik_goal:')),
                ) for group, names in deps.items()}

            baseline = digests()
            x, y, z = fit.body_rest_pos
            fit.body_rest_pos = (x + .01, y, z - .02)
            moved = digests()
            changed = {group for group in deps if baseline[group] != moved[group]}
            body = {group for group in deps if group == 'root_t' or group.startswith('ik_goal:')}
            self.assertEqual(changed, body if rig['name'].startswith('folded_') else set())
            thumb = fit.bones['LeftThumbProximal']
            thumb.pre_q = thumb.neutral_frame_q = thumb.post_q
            previous = digests()
            self.assertEqual({k for k in deps if moved[k] != previous[k]}, {'bone:LeftThumbProximal'})
            fit.human_scale += .01
            self.assertTrue(all(previous[k] != v for k, v in digests().items()))

    def test_legacy_snapshot_is_read_only_and_static_group_recomputes(self):
        self.assertEqual((fidelity.SNAPSHOT_VERSION, fidelity.DIGEST_VERSION), (1, 1))
        track = dict(path='', attribute='RootT.x', class_id=95, keyframes=[[0, 1, 0, 0, 0, 0, 0, 0]])
        record = dict(present=True, tracks=[track], cal_digest='old', fc_digest='same')
        data = dict(version=1, rate=30, frame_start=1, groups={'root_t': record})
        raw = fidelity.encode_source_snapshot(json.dumps(data).encode()).decode()
        action = {fidelity.SOURCE_FIDELITY_KEY: raw}
        with patch.object(fidelity, 'has_multiple_object_slots', return_value=False):
            groups = fidelity.load_humanoid_source_fidelity(action, None)['groups']
        pose = SimpleNamespace(calibration=None, travel_root=False)
        tracks, batches, _ = human._collect_keyed_batches(
            pose, {}, {'root_t': set()}, groups, {'root_t': ('new', 'same')},
            human._keyed_schedule(1, None), use_tdof=False,
        )
        self.assertFalse(tracks)
        self.assertEqual([batch.groups for batch in batches.values()], [{'root_t'}])
        self.assertEqual(action, {fidelity.SOURCE_FIDELITY_KEY: raw})

    def test_removed_mapping_and_fold(self):
        fit, _ = limb('Left', 'Arm', .5, .5)
        del fit.bones['LeftHand']
        groups = {name: {'present': True} for name in ('bone:LeftHand', 'tdof:Chest', 'bone:LeftShoulder')}
        self.assertEqual(human._removed_mappings(groups, fit), ['Chest', 'LeftHand'])

    def test_detached_shape_and_ambiguous_companion(self):
        io = action_io
        action, companion, slot = MagicMock(), MagicMock(), MagicMock(target_id_type='KEY', name_display='Old')
        companion.slots = [slot]
        action.slots = [SimpleNamespace(target_id_type='OBJECT')]
        first, second = MagicMock(animation_data=None), MagicMock(animation_data=None)
        owners = MagicMock()
        owners.get.return_value = None
        owners.__iter__.return_value = [first, second]
        curve = SimpleNamespace(data_path='key_blocks["Smile"].value', is_empty=False)
        with (patch.object(io, 'SUPPORTS_SLOTTED_ACTIONS', True), patch.object(io.bpy.data, 'shape_keys', owners),
              patch.object(io, '_companion_items', return_value=[('Old', companion)]),
              patch.object(io, '_recorded_key_owner', return_value=None),
              patch.object(io, 'iter_slot_fcurves', return_value=[curve]),
              patch.object(safety.planner, 'companion_actions', return_value=(companion,)),
              patch.object(safety.planner, 'iter_slot_fcurves', return_value=[curve])):
            for owner in (first, second):
                self.assertIsNone(io.find_key_action_slot(action, owner)[1])
            self.assertIn('Smile', safety.planner.shape_limitation(action, None, None, None))
            owners.__iter__.return_value = [first]
            self.assertEqual(io.find_key_action_slot(action, first), (companion, slot))

    def test_batch_reserves_later_missing_source(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        walk, run = safety.Action(), safety.Action()
        walk.name, run.name = 'Walk', 'Run'
        safety.metadata.set_source_path(run, folder / 'WALK.anim')
        with patch.object(safety.service, 'export_anim_file') as publish:
            publish.return_value = SimpleNamespace(path=folder / 'copy.anim', warnings=())
            for order in ((walk, run), (run, walk)):
                publish.reset_mock()
                safety.service.batch_export_actions(iter(order), None, folder, options=service.ExportOptions())
                self.assertIn('walk', publish.call_args_list[0].kwargs['_batch_names'])
