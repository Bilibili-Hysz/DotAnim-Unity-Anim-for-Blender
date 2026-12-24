# SPDX-License-Identifier: GPL-3.0-or-later
"""FBX skeleton, object and Humanoid coordinate boundaries in Blender 4.2 and 5.x."""

from math import dist, inf, pi
from pathlib import Path
import sys
import unittest
import warnings

import bpy
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_dotanim_e2e_test import ClipOperators, setUpModule  # noqa: E402, F401
from dotanim.core.codec import inspect_anim_preview, parse_anim_file, write_anim_file, write_anim_text  # noqa: E402
from dotanim.core.codec.yaml_bindings import binding_hash  # noqa: E402
from dotanim.core.evaluator import evaluate_curve, packed_rotation_samples  # noqa: E402
from dotanim.core.humanoid import solve_humanoid_frame_forward  # noqa: E402
from dotanim.core.ir import AnimClipIR, ClipType, FloatTrack, Keyframe, TransformTrack  # noqa: E402
from dotanim.core.math_utils import (  # noqa: E402
    float32, mat4_inv_trs, quat_conjugate, quat_mul, unity_pos_to_blender, unity_quat_to_blender,
)
from dotanim.pipeline import service  # noqa: E402
from dotanim.pipeline.clip_metadata import (  # noqa: E402
    get_skipped_sections, set_skipped_sections, stored_passthrough_floats,
)
from dotanim.pipeline.export_planner import inspect_export_plan  # noqa: E402
from dotanim.pipeline.generic_pipeline import export_generic_clip, import_generic_clip  # noqa: E402
from dotanim.pipeline.humanoid_calibration import calibrate_rig, transform_position  # noqa: E402
from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip, import_humanoid_clip  # noqa: E402
from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves  # noqa: E402
from dotanim.platform.blend_schema import BINDING_METADATA  # noqa: E402
from dotanim.platform.clip_properties import set_clip_property  # noqa: E402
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

    def test_mirrored_armature_object_keeps_unity_scale_axes(self):
        for scale in ((.8, -1.2, .9), (.8, 1.2, -.9), (.8, -1.2, -.9)):
            with self.subTest(scale=scale):
                tracks = [transform('', scale)]
                clip = AnimClipIR('Mirrored object', ClipType.GENERIC, RATE, tracks)
                action = import_generic_clip(clip, self.arm, rotation_mode='QUATERNION')
                self.addCleanup(bpy.data.actions.remove, action)
                self.check_generic(action, tracks)

    def test_armature_delta_scale_crossing_keeps_unkeyed_rotation(self):
        self.arm.rotation_euler = (.3, -.6, .25)
        self.arm.delta_scale = (1, -2, -.5)
        self.arm.constraints.new('COPY_LOCATION').target = self.object('Offset')
        for frame, scale in ((1, (1, -1, 3)), (3, (1, 1, 3))):
            self.arm.scale = scale
            self.arm.keyframe_insert('scale', frame=frame)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        for mode in ('AUTO', 'DEPSGRAPH'):
            (track,) = export_generic_clip(action, self.arm, evaluation_mode=mode).transform_tracks
            self.assertEqual(track.path, '')
            self.assertIsNone(track.rotation)
            for frame, expected in ((1, (1, -1.5, 2)), (2, (1, -1.5, 0)), (3, (1, -1.5, -2))):
                actual = tuple(evaluate_curve(axis, (frame - 1) / RATE) for axis in track.scale)
                self.assertLess(dist(actual, expected), 1e-5, (mode, frame, actual))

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

    def test_unverified_binding_protects_source_and_warns_before_copy(self):
        path = 'path_123'
        track = TransformTrack(path, position=axes((0, 0, 0), (1, 2, 3)))
        clip = AnimClipIR('Extract', ClipType.GENERIC, RATE, [track, transform('Hips')], yaml_version=6)
        source = self.directory / 'Extract.anim'
        text = write_anim_text(clip).replace(f'path: {binding_hash(path)}\n', 'path: 123\n')
        source.write_bytes(text.encode())
        result = service.import_anim_file(source, self.arm, scene_fps=RATE, options=service.ImportOptions())
        action = result.action
        self.addCleanup(bpy.data.actions.remove, action)
        slot = active_action_slot(self.arm)
        section = 'm_ClipBindingConstant'
        self.assertIn(section, inspect_anim_preview(source).unsupported_sections)
        self.assertEqual(get_skipped_sections(action, slot), (section,))
        self.assertIn(section, inspect_export_plan(action, self.arm, source).all_blocked_sections)
        options = service.ExportOptions(include_armature_prefix=False)
        alias = self.directory / 'sub' / '..' / source.name
        (self.directory / 'sub').mkdir()
        with self.assertRaisesRegex(ValueError, section):
            service.export_anim_file(action, self.arm, alias, options=options)
        with self.assertRaisesRegex(ValueError, section):
            service.quick_reexport_action(action, self.arm, options=options)
        reports = []

        def report(messages):
            reports.append((messages, set(self.directory.glob('*.anim'))))

        batch = service.batch_export_actions([action], self.arm, self.directory, options=options, report_warnings=report)
        self.assertFalse(batch.failed)
        self.assertEqual(reports, [(batch.warnings, {source})])
        self.assertIn('unverified m_ClipBindingConstant', ' '.join(batch.warnings))
        copy, = batch.exported
        self.assertNotEqual(copy, source)
        self.assertFalse(parse_anim_file(copy).overwrite_blockers)
        self.assertNotIn('      path: 123\n', copy.read_text(encoding='utf-8'))
        # A pre-guard Action can have an unmatched row but no skipped-section marker.
        set_skipped_sections(action, (), slot)
        set_clip_property(action, slot, BINDING_METADATA, '[{"path":123,"attribute":1,"class_id":4}]')
        for target in (source, copy):
            before = target.read_bytes()
            with self.assertRaisesRegex(ValueError, section):
                service.export_anim_file(action, self.arm, target, options=options)
            self.assertEqual(target.read_bytes(), before)
        limited = self.directory / 'Limited.anim'
        exported = service.export_anim_file(action, self.arm, limited, options=options, report_warnings=report)
        self.assertEqual(reports[-1], (exported.warnings, {source, copy}))
        self.assertIn('unverified m_ClipBindingConstant', ' '.join(exported.warnings))
        self.assertFalse(parse_anim_file(limited).overwrite_blockers)
        self.assertEqual(source.read_bytes(), text.encode())

    def test_constant_mirrored_bones_warn_once_and_keep_signed_axes(self):
        tracks = [TransformTrack('Hips', scale=axes((1, -1, 1), (1, -.9999998, 1))),
                  TransformTrack('Hips/Spine', scale=axes((1, 1, -1), (1, 1, -1)))]
        source = self.directory / 'Mirror.anim'
        write_anim_file(AnimClipIR('Mirror', ClipType.GENERIC, RATE, tracks), source)
        result = service.import_anim_file(source, self.arm, scene_fps=RATE, options=service.ImportOptions())
        self.addCleanup(bpy.data.actions.remove, result.action)
        message, = result.warnings
        self.assertIn('mirrored scale (2)', message)
        self.assertIn('FBX rest pose', message)
        self.assertIn('Original scale retained', message)
        for mode in MODES:
            out = export_generic_clip(result.action, self.arm, evaluation_mode=mode, include_armature_prefix=False)
            scales = {track.path: track.scale for track in out.transform_tracks}
            for track in tracks:
                for t in (0, END):
                    expected = tuple(evaluate_curve(keys, t) for keys in track.scale)
                    actual = tuple(evaluate_curve(keys, t) for keys in scales[track.path])
                    self.assertLess(dist(expected, actual), 1e-6)

    def test_mirror_advisory_excludes_objects_unbound_and_varying_scales(self):
        mirror = axes((-1, 1, 1), (-1, 1, 1))
        arch = axes((-1, 1, 1), (-1, 1, 1))
        arch[0][0].out_slope = 2
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            for values in ((1, 1, 1), (-1, -1, 1), (-1, 1, 0), (-1, 1, 1)):
                scale = arch if values == (-1, 1, 1) else axes(values, values)
                tracks = [TransformTrack('', scale=mirror), TransformTrack('Unknown', scale=mirror),
                          TransformTrack('Hips', scale=scale), transform('Hips/Spine', (1, 1, -1))]
                action = import_generic_clip(AnimClipIR('Other', ClipType.GENERIC, RATE, tracks), self.arm)
                self.addCleanup(bpy.data.actions.remove, action)
            loose = self.object('Loose')
            clip = AnimClipIR('Loose', ClipType.GENERIC, RATE, [TransformTrack('', scale=mirror)])
            self.addCleanup(bpy.data.actions.remove, import_generic_clip(clip, loose))
            partial = FloatTrack('Hips', 'm_LocalScale.y', 4, mirror[0])
            clip = AnimClipIR('Partial', ClipType.GENERIC, RATE, float_tracks=[partial])
            self.addCleanup(bpy.data.actions.remove, import_generic_clip(clip, self.arm))
        self.assertFalse([item for item in caught if 'FBX rest pose' in str(item.message)])

    def test_packed_rotation_hold_and_independent_scalar_axes(self):
        rotation = tuple([Keyframe(0, a), Keyframe(END, b, in_slope=slope), Keyframe(2 * END, c)]
                         for a, b, c, slope in zip((0, 0, 0, 1), (0, 0, .6, .8), (0, 0, .8, .6),
                                                  (-inf, 0, .25, -.125), strict=True))
        packed = TransformTrack('Hips', rotation=rotation)
        scalars = [FloatTrack('', f'm_LocalRotation.{axis}', 4, keys)
                   for axis, keys in zip('xyzw', rotation, strict=True)]
        clip = AnimClipIR('Packed', ClipType.GENERIC, RATE, [packed], scalars)
        original = write_anim_text(clip)
        for exact in (True, False):
            action = import_generic_clip(clip, self.arm, exact_source=exact, rotation_mode='QUATERNION',
                                         dense_rate=None if exact else RATE * 2)
            self.addCleanup(bpy.data.actions.remove, action)
            self.scene.frame_set(3, subframe=.75)
            hips = self.arm.pose.bones['Hips']
            self.assertLess(dist(hips.matrix.to_quaternion(), (1, 0, 0, 0)), 1e-6)
            self.assertGreater(abs(self.arm.rotation_quaternion.y), .5)
            self.scene.frame_set(4)
            self.assertLess(dist(hips.matrix.to_quaternion(), (.8, 0, 0, -.6)), 1e-6)
            self.scene.frame_set(5)
            self.assertLess(hips.matrix.to_quaternion().z, -.6)
            self.assertEqual(write_anim_text(clip), original)
            out = export_generic_clip(action, self.arm, evaluation_mode='FCURVE', include_armature_prefix=False)
            bone = next(track for track in out.transform_tracks if track.path == 'Hips')
            self.assertEqual(bone.rotation, rotation)
            self.assertAlmostEqual(evaluate_curve(packed_rotation_samples(bone.rotation)[2], END * .95), 0, places=6)
            self.assertAlmostEqual(evaluate_curve(bone.rotation[2], END), .6, places=6)

    def test_crop_holds_packed_rotation_but_interpolates_root_q(self):
        rotation = axes((0, 0, 0, 1), (0, 0, .6, .8))
        rotation[0][1].in_slope = inf
        track = TransformTrack('Hips', rotation=rotation)
        root = [FloatTrack('', f'RootQ.{axis}', 95, keys) for axis, keys in zip('xyzw', rotation, strict=True)]
        clip = AnimClipIR('Crop', ClipType.GENERIC, RATE, [track], root)
        service._sample_crop_clip_range(clip, 0, END, zero_origin=False)
        self.assertEqual(evaluate_curve(track.rotation[2], END * .99), 0)
        self.assertAlmostEqual(evaluate_curve(track.rotation[2], END), .6)
        self.assertGreater(evaluate_curve(root[2].keyframes, END / 2), .2)
        self.assertEqual(rotation[2][0].out_slope, 0)

    def test_untouched_packed_rotation_preserves_original_tangents(self):
        rotation = tuple([
            Keyframe(.2500019, a, out_slope=outgoing, weighted_mode=2, out_weight=.25),
            Keyframe(.5166683, b, in_slope=incoming),
        ] for a, b, outgoing, incoming in zip(
            (0, 0, -.3135, .9496), (0, 0, -.0071, 1), (0, 0, 1.798, .5955),
            (-inf, inf, .30540004, .0024000765), strict=True,
        ))
        tracks = [TransformTrack(path, rotation=rotation) for path in ('Hips', 'Unknown', '')]
        source = self.directory / 'Hold.anim'
        write_anim_file(AnimClipIR('Hold', ClipType.GENERIC, RATE, tracks), source)
        expected = parse_anim_file(source).transform_tracks[0].rotation
        result = service.import_anim_file(source, self.arm, scene_fps=RATE, options=service.ImportOptions())
        self.addCleanup(bpy.data.actions.remove, result.action)
        frame = 1 + .5083333 * RATE
        self.scene.frame_set(int(frame), subframe=frame % 1)
        self.assertAlmostEqual(self.arm.pose.bones['Hips'].matrix.to_quaternion().z, .3134965, places=6)
        options = service.ExportOptions(include_armature_prefix=False, evaluation_mode='FCURVE')
        target = self.directory / 'Roundtrip.anim'
        service.export_anim_file(result.action, self.arm, target, options=options)
        output = parse_anim_file(target)
        self.assertCountEqual([track.path for track in output.transform_tracks], ['Hips', 'Unknown', ''])
        for track in output.transform_tracks:
            self.assertEqual(track.rotation, expected, track.path)
        # An edit must invalidate reuse of the source rotation.
        path = self.arm.pose.bones['Hips'].path_from_id('rotation_quaternion')
        curves = iter_slot_fcurves(result.action, active_action_slot(self.arm))
        curve = next(c for c in curves if c.data_path == path and c.array_index == 3)
        curve.keyframe_points[0].co.y += .25
        curve.update()
        service.export_anim_file(result.action, self.arm, target, options=options)
        edited = {track.path: track.rotation for track in parse_anim_file(target).transform_tracks}
        self.assertNotEqual(edited['Hips'], expected)
        self.assertEqual(edited[''], expected)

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
