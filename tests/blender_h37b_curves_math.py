# SPDX-License-Identifier: GPL-3.0-or-later
"""Live Blender F-Curve regression checks for H37-B."""

import sys
import unittest
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dotanim
from dotanim.core.codec import write_anim_text
from dotanim.core.evaluator import evaluate_curve, evaluate_quaternion_channels
from dotanim.core.ir import AnimClipIR, Keyframe, TransformTrack
from dotanim.core.math_utils import quat_dot, quat_normalize
from dotanim.pipeline import service
from dotanim.pipeline.curve_infinity import apply_curve_infinity
from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip
from dotanim.pipeline.track_codec import export_object_transform, import_extra_transforms
from dotanim.platform.action_io import assign_action_slot, create_slotted_action, ensure_slot_channelbag


class BlenderCurves(unittest.TestCase):
    def setUp(self):
        self.action = create_slotted_action('Curves')
        self.addCleanup(bpy.data.actions.remove, self.action)
        self.slot, self.bag = ensure_slot_channelbag(self.action, 'OBJECT', 'Rig')
        self.obj = bpy.data.objects.new('Rig', None)
        self.addCleanup(bpy.data.objects.remove, self.obj, do_unlink=True)
        self.obj.rotation_mode = 'QUATERNION'

    def curve(self, path, axis, keys):
        curve = self.bag.fcurves.new(path, index=axis)
        for frame, value in keys:
            point = curve.keyframe_points.insert(frame, value)
            point.interpolation = 'LINEAR'
        curve.update()
        return curve

    def export(self):
        curves = {(c.data_path, c.array_index): c for c in self.bag.fcurves}
        return export_object_transform(self.obj, curves, 30, 0, sample_cycles=True)

    def test_linear_quaternion(self):
        for i, pair in enumerate(zip((1, 0, 0, 0), (-.8, .6, 0, 0), strict=True)):
            self.curve('rotation_quaternion', i, enumerate(pair))
        channels = [(keys, 2, 2) for keys in self.export().rotation]
        for frame in (.25, .5, .625, .75):
            actual, = evaluate_quaternion_channels(channels, [frame / 30])
            expected = quat_normalize((.6 * frame, 0, 0, 1 - 1.8 * frame))
            self.assertGreater(abs(quat_dot(actual, expected)), .99999)

    def test_multi_turn_euler(self):
        y = [Keyframe(0, 0, out_slope=1080), Keyframe(4, 4320, in_slope=1080)]
        clip = AnimClipIR('Spin', transform_tracks=[TransformTrack('', euler=([], y, []))])
        import_extra_transforms(clip, self.obj, None, self.bag, 30, 0, import_root_object=True)
        curves = sorted(self.bag.fcurves, key=lambda c: c.array_index)
        for turn in range(12):
            q = quat_normalize(tuple(c.evaluate(5 + 10 * turn) for c in curves))
            self.assertAlmostEqual(abs(q[3]), 1, places=5)

    def test_vector_crop(self):
        curve = self.curve('location', 0, [(0, 0), (30, 1)])
        apply_curve_infinity(curve, (1, 1))
        track = self.export()
        clip = AnimClipIR('Vector', sample_rate=30, transform_tracks=[track])
        service._sample_crop_clip_range(clip, 0, 1.5, zero_origin=True)
        self.assertEqual([len(keys) for keys in track.position], [47] * 3)
        self.assertIn('m_PositionCurves:', write_anim_text(clip))

    def test_keyed_humanoid_cycles(self):
        data = bpy.data.armatures.new('Skeleton')
        self.addCleanup(bpy.data.armatures.remove, data)
        rig = bpy.data.objects.new('Body', data)
        self.addCleanup(bpy.data.objects.remove, rig, do_unlink=True)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        hips = data.edit_bones.new('Hips')
        hips.head, hips.tail = (0, 0, 1), (0, 0, 2)
        bpy.ops.object.mode_set(mode='OBJECT')
        assign_action_slot(rig, self.action, self.slot)
        curve = self.curve('pose.bones["Hips"].location', 0, enumerate([0, 1, 0, 1], 1))
        apply_curve_infinity(curve, (1, 1))
        for bounds in (None, (1, 7)):
            clip = export_humanoid_clip(
                self.action, rig, bone_map={'Hips': 'Hips'}, auto_tpose=False, sample_rate=30,
                evaluation_mode='FCURVE', visual_frame_range=bounds,
            )
            root = next(t for t in clip.float_tracks if t.attribute == 'RootT.x')
            if bounds is None:
                self.assertEqual(root.post_infinity, 1)
            fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
            service._sample_crop_clip_range(clip, 0, 6 / fps, zero_origin=True)
            self.assertAlmostEqual(evaluate_curve(root.keyframes, 4 / fps), -1, places=5)


if __name__ == '__main__':
    dotanim.register()
    try:
        result = unittest.main(argv=[sys.argv[0]], exit=False, verbosity=2).result
        if not result.wasSuccessful():
            raise RuntimeError('Blender curve regressions failed')
    finally:
        dotanim.unregister()
