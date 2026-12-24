# SPDX-License-Identifier: GPL-3.0-or-later
"""FBX skeleton, object and Humanoid coordinate boundaries in Blender 4.2 and 5.x."""

from math import dist, pi
from pathlib import Path
import sys
import unittest
import warnings

import bpy
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_dotanim_e2e_test import ClipOperators, setUpModule  # noqa: E402, F401
from dotanim.core.codec import parse_anim_file, write_anim_file, write_anim_text  # noqa: E402
from dotanim.core.evaluator import evaluate_curve  # noqa: E402
from dotanim.core.humanoid import solve_humanoid_frame_forward  # noqa: E402
from dotanim.core.ir import AnimClipIR, ClipType, FloatTrack, Keyframe, TransformTrack  # noqa: E402
from dotanim.core.math_utils import (  # noqa: E402
    float32, mat4_inv_trs, quat_conjugate, quat_mul, unity_pos_to_blender, unity_quat_to_blender,
)
from dotanim.pipeline.clip_metadata import get_skipped_sections, stored_passthrough_floats  # noqa: E402
from dotanim.pipeline.generic_pipeline import export_generic_clip, import_generic_clip  # noqa: E402
from dotanim.pipeline.humanoid_calibration import calibrate_rig, transform_position  # noqa: E402
from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip, import_humanoid_clip  # noqa: E402
from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves  # noqa: E402
from dotanim.platform.rig_inspector import inspect_armature  # noqa: E402


RATE = 24
END = .125
MODES = ('FCURVE', 'DEPSGRAPH')
ROOT_T = (.125, 1.25, -.375)
ROOT_Q = (.8, .2, -.4, .4)


def axes(start, end):
    return tuple([Keyframe(0, a), Keyframe(END, b)] for a, b in zip(start, end, strict=True))


def transform(path, scale=(.8, 1.2, .9)):
    return TransformTrack(
        path,
        position=axes((.1, .25, -.4), (-.25, .375, .5)),
        rotation=axes((.2, -.4, .4, .8), (-.4, .2, .4, .8)),
        scale=axes(scale, tuple(value * .75 for value in scale)),
    )


def root_motion():
    tracks = []
    for prefix, components, values in (('RootT', 'xyz', ROOT_T), ('RootQ', 'xyzw', (*ROOT_Q[1:], ROOT_Q[0]))):
        for axis, value in zip(components, values, strict=True):
            keys = [Keyframe(0, value, out_slope=.125), Keyframe(END, value, in_slope=-.25)]
            tracks.append(FloatTrack('', f'{prefix}.{axis}', 95, keys, flags=0))
    return tracks


def local_matrix(track, index):
    x, y, z = (axis[index].value for axis in track.position)
    qx, qy, qz, qw = (axis[index].value for axis in track.rotation)
    sx, sy, sz = (axis[index].value for axis in track.scale)
    if track.path:
        return Matrix.LocRotScale(Vector((-x, y, z)), Quaternion((qw, qx, -qy, -qz)), Vector((sx, sy, sz)))
    return Matrix.LocRotScale(Vector((-x, -z, y)), Quaternion((qw, qx, qz, -qy)), Vector((sx, sz, sy)))


class FbxBasis(ClipOperators):
    def check_local(self, track, index):
        if track.path:
            bone = self.arm.pose.bones[track.path.split('/')[-1]]
            local = bone.parent.matrix.inverted() @ bone.matrix if bone.parent else bone.matrix
        else:
            local = self.arm.matrix_local
        for row, expected in zip(local, local_matrix(track, index), strict=True):
            self.assertLess(dist(row, expected), 1e-6, (track.path, row, expected))

    def check_exports(self, tracks, direct, visual):
        exports = [{track.path: track for track in clip.transform_tracks} for clip in (direct, visual)]
        for output in exports:
            self.assertEqual(set(output), {track.path for track in tracks})
        for source in tracks:
            for field in ('position', 'rotation', 'scale'):
                for time in (0, 1 / RATE, 2 / RATE, END):
                    a, b = (tuple(evaluate_curve(keys, time) for keys in getattr(output[source.path], field))
                            for output in exports)
                    pairs = [(a, b)]
                    if time in (0, END):
                        expected = tuple(evaluate_curve(keys, time) for keys in getattr(source, field))
                        pairs.extend(((a, expected), (b, expected)))
                    for left, right in pairs:
                        error = dist(left, right)
                        if field == 'rotation':
                            error = min(error, dist(left, tuple(-v for v in right)))
                        self.assertLess(error, 1e-6, (source.path, field, time, left, right))

    def check_skeleton(self, *, parented, exact):
        if parented:
            self.arm.parent = self.object('FBX')
            self.arm.parent.rotation_euler = (pi / 2, 0, 0)
            bpy.context.view_layer.update()
        else:
            self.assertEqual(self.arm.matrix_world, Matrix.Identity(4))
        tracks = [transform('Hips', (-.8, 1.1, .9)), transform('Hips/Spine', (.75, -.9, 1.125))]
        clip = AnimClipIR('Skeleton', ClipType.GENERIC, RATE, tracks)
        action = import_generic_clip(clip, self.arm, exact_source=exact)
        self.addCleanup(bpy.data.actions.remove, action)
        # Hips has an axis-aligned rest frame, so its affine axes keep the two source knots.
        curves = list(iter_slot_fcurves(action, active_action_slot(self.arm)))
        for prop in ('location', 'scale'):
            path = self.arm.pose.bones['Hips'].path_from_id(prop)
            channels = [curve for curve in curves if curve.data_path == path]
            self.assertEqual(len(channels), 3)
            for channel in channels:
                frames = {point.co.x for point in channel.keyframe_points}
                if exact:
                    self.assertEqual(frames, {1, 4})
                else:
                    self.assertTrue({1, 2, 3, 4} <= frames, frames)
        self.check_generic(action, tracks)

    def check_generic(self, action, tracks):
        for index, frame in enumerate((1, 4)):
            self.scene.frame_set(frame)
            for track in tracks:
                self.check_local(track, index)
        exports = [export_generic_clip(action, self.arm, evaluation_mode=mode, include_armature_prefix=False)
                   for mode in MODES]
        self.check_exports(tracks, *exports)

    def test_affine(self):
        self.check_skeleton(parented=False, exact=True)

    def test_sampled(self):
        self.check_skeleton(parented=False, exact=False)

    def test_assetstudio_affine(self):
        self.check_skeleton(parented=True, exact=True)

    def test_assetstudio_sampled(self):
        self.check_skeleton(parented=True, exact=False)

    def test_armature_object_and_bone_in_one_clip(self):
        tracks = [transform(''), transform('Hips')]
        clip = AnimClipIR('Object and bone', ClipType.GENERIC, RATE, tracks)
        action = import_generic_clip(clip, self.arm, rotation_mode='QUATERNION')
        self.addCleanup(bpy.data.actions.remove, action)
        self.check_generic(action, tracks)

    def test_hybrid_mapped_body_and_extra_ear(self):
        bpy.ops.object.mode_set(mode='EDIT')
        ear = self.arm.data.edit_bones.new('Ear')
        ear.parent = self.arm.data.edit_bones['Spine']
        ear.head, ear.tail = ear.parent.tail, (.1, .4, 2.3)
        bpy.ops.object.mode_set(mode='OBJECT')
        mapping = {'Hips': 'Hips', 'Spine': 'Spine'}
        calibration, rest = calibrate_rig(inspect_armature(self.arm), self.arm, mapping, None, False)
        muscle = FloatTrack('', 'Spine Front-Back', 95, [Keyframe(0, .25), Keyframe(END, .5)])
        extra = transform('Hips/Spine/Ear', (.8, 1.2, -.9))
        clip = AnimClipIR('Hybrid', ClipType.HUMANOID, RATE, [extra], [*root_motion(), muscle])
        action = import_humanoid_clip(clip, self.arm, bone_map=mapping, auto_tpose=False)
        self.addCleanup(bpy.data.actions.remove, action)
        for index, frame in enumerate((1, 4)):
            self.scene.frame_set(frame)
            solved = solve_humanoid_frame_forward(
                {muscle.attribute: muscle.keyframes[index].value}, ROOT_T, ROOT_Q, calibration,
            )
            location = transform_position(mat4_inv_trs(rest['Hips']), solved['Hips'][0])
            self.assertLess(dist(self.arm.pose.bones['Hips'].location, unity_pos_to_blender(location)), 1e-6)
            for name in mapping:
                delta = quat_mul(quat_conjugate(calibration.bones[name].rest_local_q), solved[name][1])
                self.assertLess(dist(self.arm.pose.bones[name].rotation_quaternion, unity_quat_to_blender(delta)), 1e-6)
            self.check_local(extra, index)
        self.check_exports([extra], *(export_humanoid_clip(
            action, self.arm, bone_map=mapping, auto_tpose=False, evaluation_mode=mode, include_armature_prefix=False,
        ) for mode in MODES))

    def test_sample_tick_sharing_a_unity_time_keeps_the_authored_subframe(self):
        # At 60 FPS the preceding Blender float and frame 63 map to the same Unity time.
        self.scene.render.fps = 60
        subframe = 62.999996185302734
        for frame, value in ((1, 0), (subframe, .5), (65, 1)):
            self.spine.location.x = value
            self.spine.keyframe_insert('location', frame=frame)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        for mode in MODES:
            clip = export_generic_clip(action, self.arm, evaluation_mode=mode, include_armature_prefix=False)
            track, = clip.transform_tracks
            times = [key.time for key in track.position[0]]
            self.assertIn((subframe - 1) / 60, times)
            self.assertEqual(len(times), len(set(map(float32, times))))

    def test_v6_generic_root_motion_passthrough(self):
        source = AnimClipIR('Generic', ClipType.GENERIC, RATE, [transform('Hips')], root_motion(), yaml_version=6)
        text = write_anim_text(source).replace('typeID:', 'classID:')
        path = self.directory / 'source.anim'
        path.write_text(text.replace('    - serializedVersion: 2\n      path:', '    - path:'), encoding='utf-8')
        messages = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            clip = parse_anim_file(path)
            self.assertEqual(clip.clip_type, ClipType.GENERIC)
            self.assertEqual(clip.float_tracks, source.float_tracks)
            self.assertFalse(clip.overwrite_blockers)
            action = import_generic_clip(clip, self.arm)
            self.addCleanup(bpy.data.actions.remove, action)
            slot = active_action_slot(self.arm)
            self.assertFalse(get_skipped_sections(action, slot))
            stored = stored_passthrough_floats(action, slot)
            self.assertCountEqual([row['attribute'] for row in stored], [t.attribute for t in clip.float_tracks])
            for mode in MODES:
                out = export_generic_clip(action, self.arm, evaluation_mode=mode, include_armature_prefix=False,
                                          warn=messages.append)
                target = self.directory / f'{mode}.anim'
                write_anim_file(out, target)
                self.assertEqual(target.read_text(encoding='utf-8').count('typeID: 95\n      customType: 8'), 7)
                result = parse_anim_file(target)
                self.assertEqual((result.clip_type, result.yaml_version), (ClipType.GENERIC, 6))
                self.assertEqual(result.float_tracks, clip.float_tracks)
                self.assertFalse(result.unsupported_sections)
                self.assertFalse(result.overwrite_blockers)
        self.assertFalse(messages)
        self.assertFalse([str(item.message) for item in caught])


if __name__ == '__main__':
    suite = unittest.TestSuite(FbxBasis(name) for name in vars(FbxBasis) if name.startswith('test_'))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
