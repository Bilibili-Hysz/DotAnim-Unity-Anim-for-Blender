# SPDX-License-Identifier: GPL-3.0-or-later
"""Live Action timing, parent inverse projection and FREE handle parity."""

from math import acos, degrees
from unittest.mock import patch

from .helpers import bpy
import blender_dotanim_e2e_test as legacy
from mathutils import Matrix, Quaternion
from dotanim.core.codec.yaml_bindings import make_activation_float_track
from dotanim.core.evaluator import evaluate_curve
from dotanim.core.ir import AnimClipIR, ClipSettings, ClipType, FloatTrack, Keyframe, TransformTrack
from dotanim.core.math_utils import BezierPoint, blender_quat_to_unity, quat_dot, quat_normalize
from dotanim.pipeline import humanoid_pipeline
from dotanim.pipeline.clip_metadata import get_skipped_sections
from dotanim.pipeline.curve_export import encode_scalar_fcurve
from dotanim.pipeline.generic_pipeline import export_generic_clip, import_generic_clip
from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip, import_humanoid_clip
from dotanim.platform.action_io import (
    active_action_slot, create_slotted_action, ensure_slot_channelbag, write_fcurve_bezier_bulk,
)


MODES = ('FCURVE', 'DEPSGRAPH', 'AUTO')


def sample(channels, time):
    return tuple(evaluate_curve(keys, time) for keys in channels)


def angle(a, b):
    return degrees(2 * acos(min(1, abs(quat_dot(quat_normalize(a), quat_normalize(b))))))


class Precision(legacy.ClipFixture):
    def animate(self, obj, path='location'):
        for frame, value in ((1, .25), (25, 1.1)):
            getattr(obj, path)[2] = value
            obj.keyframe_insert(path, index=2, frame=frame)
        self.scene.frame_set(1)

    def assert_timing(self, clip, rate):
        self.assertEqual(clip.sample_rate, rate)
        self.assertAlmostEqual(clip.settings.stop_time, 1)

    def test_mixed_hierarchy_shape_and_activation(self):
        root = self.object('Prefab')
        face, _ = self.make_face()
        face.parent = root
        position = tuple([Keyframe(0, 0), Keyframe(1, 1)] for _ in range(3))
        source = AnimClipIR('Tree', sample_rate=24, settings=ClipSettings(stop_time=1),
                            transform_tracks=[TransformTrack(path, position=position) for path in ('', face.name)],
                            float_tracks=[make_activation_float_track('', [(0, 1), (1, 0)]),
                                          FloatTrack(face.name, 'blendShape.Smile', 137, [Keyframe(0, 0), Keyframe(1, 80)])])
        action = import_generic_clip(source, root, include_activation_tracks=True)
        face.constraints.new('LIMIT_LOCATION')
        self.scene.render.fps = 30  # The imported Action still spans frames 1..25 at 24 fps.
        self.addCleanup(setattr, self.scene.render, 'fps', 24)
        for mode in MODES:
            for rate in (None, 24, 60):
                with self.subTest(mode=mode, rate=rate):
                    clip = export_generic_clip(action, root, sample_rate=rate, evaluation_mode=mode,
                                               include_activation_tracks=True)
                    self.assert_timing(clip, rate or 24)
                    positions = {t.path: t.position[0] for t in clip.transform_tracks}
                    self.assertEqual(set(positions), {'', face.name})
                    self.assertEqual({t.attribute for t in clip.float_tracks}, {'blendShape.Smile', 'm_IsActive'})
                    for keys in [*positions.values(), *(t.keyframes for t in clip.float_tracks)]:
                        self.assertAlmostEqual(keys[-1].time, 1)
                    if mode == 'AUTO' and rate == 60:
                        self.assertGreaterEqual(len(positions[face.name]), 61)
                        self.assertLess(len(positions['']), len(positions[face.name]))

    def test_armature_and_humanoid_timebase(self):
        self.animate(self.arm.pose.bones['Hips'])
        action = self.arm.animation_data.action
        for mode in MODES:
            for rate in (None, 24, 60):
                with self.subTest(mode=mode, rate=rate):
                    args = dict(sample_rate=rate, evaluation_mode=mode)
                    clip = export_generic_clip(action, self.arm, **args)
                    self.assert_timing(clip, rate or 24)
                    self.assertEqual(clip.transform_tracks[0].position[0][-1].time, 1)
                    human = export_humanoid_clip(action, self.arm, bone_map={'Hips': 'Hips'}, auto_tpose=False, **args)
                    self.assert_timing(human, rate or 24)
                    self.assertEqual(max(t.keyframes[-1].time for t in human.float_tracks), 1)
                    if mode == 'DEPSGRAPH' and rate == 60:
                        self.assertGreaterEqual(len(clip.transform_tracks[0].position[0]), 61)
        for export in (export_generic_clip, export_humanoid_clip):
            with self.assertRaisesRegex(ValueError, 'frame rate'):
                export(action, self.arm, sample_rate=float('nan'))

    def test_humanoid_snapshot_requires_both_rates(self):
        args = dict(bone_map={'Hips': 'Hips'}, auto_tpose=False)
        tracks = [FloatTrack('', name, 95, [Keyframe(0, 0), Keyframe(1, .5)])
                  for name in ('RootT.x', 'MotionT.z', 'LeftFootT.x')]
        source = AnimClipIR('Snapshot', ClipType.HUMANOID, 24, float_tracks=tracks, settings=ClipSettings(stop_time=1))
        action = import_humanoid_clip(source, self.arm, **args)
        for rate in (None, 24, 60):
            with patch.object(humanoid_pipeline, 'keyed_group_decisions',
                              wraps=humanoid_pipeline.keyed_group_decisions) as decisions:
                clip = export_humanoid_clip(action, self.arm, sample_rate=rate, evaluation_mode='FCURVE', **args)
                self.assertEqual(bool(decisions.call_args.args[4]), rate != 60)
                self.assert_timing(clip, rate or 24)
                exported = {t.attribute: t.keyframes[-1].time for t in clip.float_tracks}
                for track in tracks:
                    self.assertEqual(exported[track.attribute], 1)

    def assert_same_trs(self, direct, visual):
        for tick in range(25):
            time = tick / 24
            self.assertLess(angle(sample(direct.rotation, time), sample(visual.rotation, time)), 1e-4)
            for channel in ('position', 'scale'):
                a = sample(getattr(direct, channel), time)
                b = sample(getattr(visual, channel), time)
                for x, y in zip(a, b, strict=True):
                    self.assertAlmostEqual(x, y, delta=1e-5)

    def test_camera_chain_and_translation_only(self):
        root = self.object('Root')
        root.parent = self.object('Outside')
        camera = bpy.data.cameras.new('Lens')
        self.addCleanup(bpy.data.cameras.remove, camera)
        child = self.object('Camera', camera)
        leaf = self.object('Leaf')
        child.parent, leaf.parent = root, child
        translation = Matrix.Translation((1, 2, 3))
        root.matrix_parent_inverse = translation @ Matrix.Diagonal((2, 2, 2, 1))
        child.matrix_parent_inverse = root.matrix_parent_inverse
        leaf.matrix_parent_inverse = Matrix.Diagonal((2, 2, 2, 1))
        leaf.scale = (1, -1, 1)
        for obj in (root, child, leaf):
            self.animate(obj, 'rotation_euler')
        for inverse in (child.matrix_parent_inverse.copy(), translation):
            child.matrix_parent_inverse = inverse
            outputs = []
            for mode in MODES[:2]:
                messages = []
                clip = export_generic_clip(root.animation_data.action, root, evaluation_mode=mode, warn=messages.append)
                self.assertFalse(clip.overwrite_blockers or messages)
                tracks = {t.path: t for t in clip.transform_tracks}
                self.assert_fields(tracks[''], 'rotation')
                if inverse == translation:
                    self.assert_fields(tracks[child.name], 'rotation')
                else:
                    self.assertEqual(sample(tracks[child.name].position, 0), (-1, 3, -2))
                    for value in sample(tracks[child.name].scale, 0):
                        self.assertAlmostEqual(value, 2, places=5)
                outputs.append(tracks)
            for path in outputs[0]:
                if path and (path != child.name or inverse != translation):
                    self.assert_same_trs(outputs[0][path], outputs[1][path])

    def test_shear_projection_and_disclosure(self):
        root = self.object('Root')
        self.animate(root)
        child = self.object('Sheared')
        for obj, target in ((child, root), (self.arm, self.arm)):
            obj.parent = root
            obj.matrix_parent_inverse = Matrix.Diagonal((10, 1, 1, 1))
            obj.scale = (1, -2, 1)
            self.animate(obj, 'rotation_euler')
            pair = []
            for mode in MODES[:2]:
                messages = []
                clip = export_generic_clip(target.animation_data.action, target, evaluation_mode=mode, warn=messages.append)
                self.assertEqual(len(messages), 1)
                self.assertIn('shear', messages[0])
                self.assertEqual(clip.overwrite_blockers, tuple(messages))
                track = next(t for t in clip.transform_tracks if t.path == (child.name if obj == child else ''))
                self.assertLess(sample(track.scale, .5)[2], 0)
                pair.append(track)
            self.assert_same_trs(*pair)

    def test_import_polar_rotation_and_signed_scale(self):
        root, child = self.object('Root'), self.object('Child')
        child.parent = root
        q = tuple(Quaternion((0, 0, 1), .75))
        w, x, y, z = blender_quat_to_unity(q)
        rotation = tuple([Keyframe(0, value)] for value in (x, y, z, w))
        scale = tuple([Keyframe(0, value)] for value in (1, 1, -1))
        track = TransformTrack(child.name, rotation=rotation, scale=scale)
        source = AnimClipIR('Polar', sample_rate=24, transform_tracks=[track])
        for stretch in (2, 4, 10):
            child.matrix_parent_inverse = Matrix.Diagonal((stretch, 1, 1, 1))
            with self.assertWarnsRegex(UserWarning, 'shear'):
                action = import_generic_clip(source, root, rotation_mode='QUATERNION')
            self.scene.frame_set(1)
            self.assertLess(angle(q, child.rotation_quaternion), 1e-4)
            self.assertLess(child.scale.y, 0)
            self.assertIn('shear', str(get_skipped_sections(action, active_action_slot(root))))
            self.assertFalse(source.overwrite_blockers)
        child.rotation_quaternion = (1, 0, 0, 0)
        track.rotation = None
        action = import_generic_clip(source, root, rotation_mode='QUATERNION')
        self.scene.frame_set(1)
        self.assertFalse(get_skipped_sections(action, active_action_slot(root)))
        self.assertEqual(tuple(child.rotation_quaternion), (1, 0, 0, 0))
        self.assertLess(child.scale.y, 0)

    def test_free_handle_evaluation(self):
        action = create_slotted_action('Handles')
        self.addCleanup(bpy.data.actions.remove, action)
        _, bag = ensure_slot_channelbag(action, 'OBJECT', self.arm.name)
        cases = [((1.5, 7.5), (.75, 1)), ((.25, 0), (-.5, -6.5)), ((.8, 4), (.2, -1)),
                 ((-.2, 1), (.75, 1)), ((.25, 0), (1.2, -1)), ((0, 1), (1, -1)), ((1, 5), (0, -2))]
        for right, left in cases:
            curve = write_fcurve_bezier_bulk(bag, 'location', 0, [
                BezierPoint(0, 0, (-2, 0), right), BezierPoint(1, 1, left, (3, 1)),
            ])
            for raw in (False, True):
                with self.subTest(right=right, left=left, raw=raw):
                    if raw:
                        curve.keyframe_points[0].handle_right = right
                        curve.keyframe_points[1].handle_left = left
                    keys = encode_scalar_fcurve(curve, 24, 0)
                    for key in keys:
                        self.assertTrue(0 <= key.in_weight <= 1 and 0 <= key.out_weight <= 1)
                    error = max(abs(evaluate_curve(keys, i / 24000) - curve.evaluate(i / 1000)) for i in range(1001))
                    self.assertLess(error, 2e-5)
