# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with blender --background --factory-startup --python tests/blender_bind_scale.py."""

from hashlib import sha256
import json
from math import inf
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import bpy
from mathutils import Quaternion

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_dotanim_e2e_test import ClipOperators, RecordingLayout, setUpModule  # noqa: E402, F401
from test_bind_scale import BIND, MIRROR, MUSCLE, NEGATIVE, REST_QUAT, binary_fbx, prefab  # noqa: E402
from dotanim.core import AnimClipIR, Keyframe, TransformTrack  # noqa: E402
from dotanim.core.bind_scale import BindCompensation, BindScaleTable, parse_fbx_bind_scales  # noqa: E402
from dotanim.core.codec import parse_anim_file, write_anim_file  # noqa: E402
from dotanim.core.evaluator import evaluate_curve  # noqa: E402
from dotanim.pipeline import bind_scale_io, service, source_fidelity, track_codec  # noqa: E402
from dotanim.platform.action_io import active_action_slot, ensure_slot_channelbag  # noqa: E402
from dotanim.platform.blend_schema import UNITY_BIND_SCALE_COUNT_KEY  # noqa: E402
from dotanim.platform.rig_inspector import inspect_armature  # noqa: E402
from dotanim.state.session_notice import clear_notice, get_notice  # noqa: E402
from dotanim.ui import panels  # noqa: E402

START = (8.1285, 4.3839, 4.3839)
SCALES = {MUSCLE: BIND, MIRROR: NEGATIVE}


def clip(start):
    muscle = tuple([Keyframe(0, value, out_slope=2), Keyframe(1, value + 1, in_slope=-1)] for value in start)
    mirror = tuple([Keyframe(0, value), Keyframe(1, value)] for value in NEGATIVE)
    return AnimClipIR('Scale', sample_rate=24, transform_tracks=[
        TransformTrack(MUSCLE, scale=muscle), TransformTrack(f'{MUSCLE}/{MIRROR}', scale=mirror),
    ])


class BindScale(ClipOperators):
    def setUp(self):
        super().setUp()
        self.arm.data.bones['Hips'].name = MUSCLE
        self.arm.data.bones['Spine'].name = MIRROR

    def check_vector(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-5)

    def capture(self, extension):
        path = self.directory / ('source.' + extension)
        if extension == 'anim':
            write_anim_file(clip(BIND), path)
        elif extension == 'fbx':
            path.write_bytes(binary_fbx())
        elif extension == 'prefab':
            path.write_text(prefab(), encoding='utf8')
        else:
            path.write_text(json.dumps(SCALES), encoding='utf8')
        self.assertEqual(bpy.ops.dotanim.capture_bind_scale(filepath=str(path)), {'FINISHED'})
        self.assertEqual(bind_scale_io.cached_bind_scale_count(self.arm), 2)
        for name, scale in SCALES.items():
            self.check_vector(self.arm.data.bones[name]['unity_bind_scale'], scale)

    def test_recapture_unrelated_then_unit_reference(self):
        self.capture('fbx')
        data = self.arm.data
        mirror = data.bones[MIRROR]
        offset = tuple(mirror['unity_bind_rot_offset'])
        path = self.directory / 'reference.json'
        path.write_text(json.dumps({'OtherRig/OtherBone': BIND}), encoding='utf8')
        self.assertEqual(bpy.ops.dotanim.capture_bind_scale(filepath=str(path)), {'CANCELLED'})
        self.assertEqual(bind_scale_io.cached_bind_scale_count(self.arm), 2)
        self.assertEqual(data[UNITY_BIND_SCALE_COUNT_KEY], 2)
        for name, scale in SCALES.items():
            self.check_vector(data.bones[name]['unity_bind_scale'], scale)
        self.assertEqual(tuple(mirror['unity_bind_rot_offset']), offset)

        path.write_text(json.dumps({name: [1, 1, 1] for name in SCALES}), encoding='utf8')
        self.assertEqual(bpy.ops.dotanim.capture_bind_scale(filepath=str(path)), {'FINISHED'})
        self.assertEqual(bind_scale_io.cached_bind_scale_count(self.arm), 0)
        self.assertNotIn(UNITY_BIND_SCALE_COUNT_KEY, data)
        for bone in data.bones:
            self.assertNotIn('unity_bind_scale', bone)
            self.assertNotIn('unity_bind_rot_offset', bone)

    def test_partial_unit_capture_preserves_unmatched_parent(self):
        bones = self.arm.data.bones
        hips = bones[MUSCLE]
        hips.name = 'Hips'
        bones[MIRROR].name = 'Spine'
        hips['unity_bind_scale'] = [-2, 1, 1]
        hips['unity_bind_rot_offset'] = [0, 1, 0, 0]
        path = self.directory / 'reference.json'
        for source in ('Rig/Hips/Spine', 'OtherRig/Spine'):
            with self.subTest(source=source):
                bones['Spine']['unity_bind_scale'] = [3, 1, 1]
                path.write_text(json.dumps({source: [1, 1, 1]}), encoding='utf8')
                self.assertEqual(bpy.ops.dotanim.capture_bind_scale(filepath=str(path)), {'FINISHED'})
                self.assertNotIn('unity_bind_scale', bones['Spine'])
                self.assertEqual(tuple(hips['unity_bind_scale']), (-2, 1, 1))
                self.assertEqual(tuple(hips['unity_bind_rot_offset']), (0, 1, 0, 0))
                self.assertEqual(bind_scale_io.cached_bind_scale_count(self.arm), 1)

        path.write_text(json.dumps({'Rig/Hips': [1, 1, 1], 'Rig/Hips/Spine': [1, 1, 1]}), encoding='utf8')
        self.assertEqual(bpy.ops.dotanim.capture_bind_scale(filepath=str(path)), {'FINISHED'})
        self.assertNotIn('unity_bind_scale', hips)
        self.assertNotIn('unity_bind_rot_offset', hips)
        self.assertEqual(bind_scale_io.cached_bind_scale_count(self.arm), 0)

    def test_capture_and_constant_time_draw(self):
        for ext in ('fbx', 'anim', 'prefab', 'json'):
            self.capture(ext)
            # A redraw may use session_uid only. No bone collection exists on this proxy.
            proxy = SimpleNamespace(data=SimpleNamespace(session_uid=self.arm.data.session_uid),
                                    is_property_set=lambda key: False, is_editable=True)
            panel = SimpleNamespace(layout=RecordingLayout())
            panel.layout.open_panels.add('DOTANIM_PT_fbx_naming')
            with (patch.object(panels, 'active_armature', return_value=proxy),
                  patch.object(Path, 'open', side_effect=AssertionError),
                  patch('builtins.open', side_effect=AssertionError),
                  patch.object(bind_scale_io, 'read_rig_bind_scales', side_effect=AssertionError)):
                panels.DOTANIM_PT_rig_setup.draw(panel, bpy.context)
            self.assertIn('dotanim.clear_bind_scale', panel.layout.operators)
            self.assertIn('dotanim.capture_bind_scale', panel.layout.operators)
            self.assertIn('dotanim.import_unity_fbx', panel.layout.operators)
            self.assertEqual(bpy.ops.dotanim.clear_bind_scale(), {'FINISHED'})
            self.assertEqual(bind_scale_io.cached_bind_scale_count(self.arm), 0)
            self.assertFalse(any('unity_bind_scale' in bone for bone in self.arm.data.bones))

    def test_persisted_count_and_single_pass(self):
        table = parse_fbx_bind_scales(binary_fbx())
        self.assertEqual(bind_scale_io.apply_bind_scale_table(self.arm, table), 2)
        self.assertEqual(self.arm.data[UNITY_BIND_SCALE_COUNT_KEY], 2)
        bind_scale_io.clear_bind_scale_cache()
        with (patch.object(bind_scale_io, '_bones', side_effect=AssertionError),
              patch.object(bind_scale_io, 'read_rig_bind_scales', side_effect=AssertionError)):
            self.assertEqual(bind_scale_io.cached_bind_scale_count(self.arm), 2)
            panel = SimpleNamespace(layout=RecordingLayout())
            panel.layout.open_panels.add('DOTANIM_PT_fbx_naming')
            panels.DOTANIM_PT_rig_setup.draw(panel, bpy.context)
            self.assertIn('dotanim.clear_bind_scale', panel.layout.operators)
        with patch.object(bind_scale_io, '_bones', return_value=iter(self.arm.data.bones)) as bones:
            comp = bind_scale_io.read_rig_bind_compensation(self.arm)
            bones.assert_called_once_with(self.arm)
        self.assertEqual(comp.scales, SCALES)
        self.assertEqual(set(comp.rot_offsets), {MIRROR})
        self.assertEqual(comp.rot_offsets, bind_scale_io.read_rig_bind_rot_offsets(self.arm))
        self.assertEqual(bind_scale_io.clear_rig_bind_scales(self.arm), 2)
        self.assertNotIn(UNITY_BIND_SCALE_COUNT_KEY, self.arm.data)
        bind_scale_io.clear_bind_scale_cache()
        self.assertEqual(bind_scale_io.cached_bind_scale_count(self.arm), 0)
        for bad in (-1, 1.5, '2'):
            self.arm.data[UNITY_BIND_SCALE_COUNT_KEY] = bad
            self.assertEqual(bind_scale_io.cached_bind_scale_count(self.arm), 0)

    def test_negative_parent_advisory(self):
        leaf = bind_scale_io.apply_bind_scale_table_detailed(self.arm, parse_fbx_bind_scales(binary_fbx()))
        self.assertEqual(leaf, bind_scale_io.BindScaleApplyResult(2, 1, ()))
        table = BindScaleTable({}, {MUSCLE: NEGATIVE}, frozenset(), 'json')
        parent = bind_scale_io.apply_bind_scale_table_detailed(self.arm, table)
        self.assertEqual(parent, bind_scale_io.BindScaleApplyResult(1, 0, (MUSCLE,)))
        self.assertEqual(bind_scale_io.cached_bind_scale_count(self.arm), 2)

    def test_synthetic_tip_and_missing_offset(self):
        self.capture('fbx')
        bone = self.arm.data.bones[MIRROR]
        bind_scale_io.apply_bind_scale_table(self.arm, BindScaleTable({}, SCALES, frozenset(), 'json'))
        self.assertNotIn('unity_bind_rot_offset', bone)
        tip = MUSCLE + '_end'
        bone.name = tip
        for paths, names, ambiguous, expected in (
            ({}, {}, (), ()), ({'Root/' + tip: BIND}, {}, (), (MUSCLE,)),
            ({}, {tip: BIND}, (), (MUSCLE,)), ({}, {}, (tip,), (MUSCLE,)),
        ):
            table = BindScaleTable(paths, {MUSCLE: NEGATIVE, **names}, frozenset(ambiguous), 'json')
            result = bind_scale_io.apply_bind_scale_table_detailed(self.arm, table)
            self.assertEqual(result.non_leaf_negative_bones, expected)

    def test_empty_transform_channels_apply_no_factors(self):
        self.capture('fbx')
        track = TransformTrack(MIRROR, scale=([], [], []), rotation=([], [], [], []), euler=([], [], []))
        with (patch.object(track_codec, '_bind_extra_transforms', return_value=({MIRROR: track}, {}, {}, {})),
              patch.object(track_codec, 'normalize_scale_channels', side_effect=AssertionError),
              patch.object(track_codec, '_write_extra_transforms') as write):
            track_codec.import_extra_transforms(AnimClipIR('Empty'), self.arm, inspect_armature(self.arm), None, 24, 1)
        self.assertTrue(write.call_args.kwargs['bind_compensation'].empty)

    def test_import_snapshot_precedes_capture(self):
        path = self.directory / 'before.anim'
        write_anim_file(clip(START), path)
        action = service.import_anim_file(path, self.arm, scene_fps=24, options=service.ImportOptions()).action
        self.addCleanup(bpy.data.actions.remove, action)
        slot = active_action_slot(self.arm)
        for key in (bind_scale_io.BIND_SCALE_SNAPSHOT, bind_scale_io.BIND_ROT_OFFSET_SNAPSHOT):
            self.assertEqual(bind_scale_io.get_clip_property(action, slot, key), '{}')
        self.capture('fbx')
        self.assertTrue(bind_scale_io.export_bind_compensation(action, self.arm, slot).empty)
        for mode in ('FCURVE', 'DEPSGRAPH'):
            self.check_vector([axis[0].value for axis in self.exported(action, mode, 'before')[MIRROR]], NEGATIVE)
        bind_scale_io.set_bind_compensation_snapshot(action, BindCompensation({MIRROR: NEGATIVE}), slot)
        self.assertEqual(bind_scale_io.export_bind_compensation(action, self.arm, slot), BindCompensation({MIRROR: NEGATIVE}))
        bind_scale_io.set_clip_property(action, slot, bind_scale_io.BIND_ROT_OFFSET_SNAPSHOT, None)
        self.assertFalse(bind_scale_io.export_bind_rot_offsets(action, self.arm, slot))

    def test_compensation_snapshot_compatibility(self):
        self.capture('fbx')
        self.arm.pose.bones[MUSCLE].keyframe_insert('scale', frame=1)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        slot = active_action_slot(self.arm)
        snap = BindCompensation({MUSCLE: START}, {MIRROR: (0., 0., 0., 1.)})
        bind_scale_io.set_bind_compensation_snapshot(action, snap, slot)
        merged = bind_scale_io.export_bind_compensation(action, self.arm, slot)
        self.assertEqual(merged.scales, {MUSCLE: START, MIRROR: NEGATIVE})
        self.assertEqual(merged.rot_offsets, snap.rot_offsets)
        self.assertEqual(bind_scale_io.export_bind_scales(action, self.arm, slot), merged.scales)
        self.assertEqual(bind_scale_io.export_bind_rot_offsets(action, self.arm, slot), merged.rot_offsets)

    def test_sampled_rotation_digest(self):
        rig = inspect_armature(self.arm)
        args = (self.arm, rig, MIRROR, {}, 24, 1)
        digest = source_fidelity.sampled_rotation_digest
        curve_hash = source_fidelity._bone_digest(
            self.arm, MIRROR, {}, source_fidelity._curve_digest, location=False, is_active=False,
        )
        basis = (curve_hash, rig.bones[MIRROR].rest_local, rig.bones[MUSCLE].rest_local, 24., 1.)
        self.assertEqual(digest(*args), sha256(source_fidelity._bytes(basis)).hexdigest())
        self.assertEqual(digest(*args), digest(*args, bind_rot_offset=None))
        mirrored = digest(*args, bind_rot_offset=REST_QUAT)
        self.assertNotEqual(mirrored, digest(*args))
        self.assertNotEqual(mirrored, digest(*args, bind_rot_offset=(0, 0, 1, 0)))

    def test_capture_notice_action(self):
        self.addCleanup(clear_notice)
        for index in (0, 1):
            clear_notice()
            source = clip(START)
            source.transform_tracks = [source.transform_tracks[index]]
            self.import_clip(source)
            self.addCleanup(bpy.data.actions.remove, self.arm.animation_data.action)
            self.assertEqual(get_notice().actions, ('CAPTURE_BIND_SCALE',))
            layout = RecordingLayout()
            panels._draw_notice(layout, bpy.context)
            self.assertIn('dotanim.capture_bind_scale', layout.operators)

    def test_edit_mode_capture_and_clear(self):
        path = self.directory / 'source.json'
        path.write_text(json.dumps(SCALES), encoding='utf8')
        for capture in (True, False):
            bpy.ops.object.mode_set(mode='EDIT')
            try:
                if capture:
                    self.assertEqual(bpy.ops.dotanim.capture_bind_scale(filepath=str(path)), {'FINISHED'})
                else:
                    self.assertEqual(bpy.ops.dotanim.clear_bind_scale(), {'FINISHED'})
            finally:
                bpy.ops.object.mode_set(mode='OBJECT')
            self.assertEqual(bind_scale_io.read_rig_bind_scales(self.arm), SCALES if capture else {})

    def exported(self, action, mode, suffix):
        path = self.directory / f'{mode}{suffix}.anim'
        options = service.ExportOptions(evaluation_mode=mode, include_armature_prefix=False)
        service.export_anim_file(action, self.arm, path, options=options, update_source_link=False)
        return {t.path.split('/')[-1]: t.scale for t in parse_anim_file(path).transform_tracks}

    def test_signed_round_trip_and_snapshot(self):
        self.capture('json')
        path = self.directory / 'input.anim'
        source = clip(START)
        write_anim_file(source, path)
        result = service.import_anim_file(path, self.arm, scene_fps=24, options=service.ImportOptions())
        action = result.action
        self.addCleanup(bpy.data.actions.remove, action)
        self.assertFalse(result.warnings)
        self.assertEqual(bind_scale_io.get_bind_scale_snapshot(action, active_action_slot(self.arm)), SCALES)
        for frame in (1, 13, 25):
            self.scene.frame_set(frame)
            expected = [evaluate_curve(keys, (frame - 1) / 24) / factor
                        for keys, factor in zip(source.transform_tracks[0].scale, BIND, strict=True)]
            self.check_vector(self.arm.pose.bones[MUSCLE].scale, expected)
            self.check_vector(self.arm.pose.bones[MIRROR].scale, (1, 1, 1))
        for state in ('original', 'changed', 'cleared'):
            if state == 'changed':
                self.arm.data.bones[MUSCLE]['unity_bind_scale'] = [7.0] * 3
            if state == 'cleared':
                self.assertEqual(bpy.ops.dotanim.clear_bind_scale(), {'FINISHED'})
            for mode in ('FCURVE', 'DEPSGRAPH'):
                with self.subTest(state=state, mode=mode):
                    tracks = self.exported(action, mode, state)
                    self.check_vector([keys[0].value for keys in tracks[MUSCLE]], START)
                    self.check_vector([keys[0].value for keys in tracks[MIRROR]], NEGATIVE)
                    for keys, original in zip(tracks[MUSCLE], source.transform_tracks[0].scale, strict=True):
                        self.assertAlmostEqual(evaluate_curve(keys, .5), evaluate_curve(original, .5), delta=1e-5)
                        self.assertAlmostEqual(keys[0].out_slope, 2, delta=.002)
                        self.assertAlmostEqual(keys[-1].in_slope, -1, delta=.002)

    def check_rotation(self, actual, expected):
        # A quaternion and its negative encode the same orientation.
        actual = Quaternion(actual)
        if actual.dot(expected) < 0:
            actual.negate()
        self.check_vector(actual, expected)

    def test_mirror_x(self):
        self.check_mirror((0, 1, 0, 0), capture_in_edit=True, include_scale=True)

    def test_mirror_z(self):
        self.check_mirror((0, 0, 0, 1), capture_in_edit=False, include_scale=True)

    def test_mirror_rotation_only(self):
        self.check_mirror((0, 0, 0, 1), capture_in_edit=False, include_scale=False)

    def check_mirror(self, flip, *, capture_in_edit, include_scale):
        table = parse_fbx_bind_scales(binary_fbx())
        rest = Quaternion(REST_QUAT).normalized()
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            bones = self.arm.data.edit_bones
            mirror = bones[MIRROR]
            local = (rest @ Quaternion(flip)).to_matrix().to_4x4()
            local.translation.y = 1.0
            mirror.matrix = mirror.parent.matrix @ local
            sibling = bones.new('Tip')
            sibling.parent = mirror.parent
            sibling.head, sibling.tail = (0, 0, 1), (1, 0, 1)
            if capture_in_edit:
                self.assertEqual(bind_scale_io.apply_bind_scale_table(self.arm, table), 3)
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        if not capture_in_edit:
            self.assertEqual(bind_scale_io.apply_bind_scale_table(self.arm, table), 3)
        bones = self.arm.data.bones
        self.check_vector(bones[MIRROR]['unity_bind_scale'], NEGATIVE)
        self.check_rotation(bones[MIRROR]['unity_bind_rot_offset'], Quaternion(flip))
        self.check_vector(bones['Tip']['unity_bind_scale'], BIND)
        for name in (MUSCLE, 'Tip'):
            self.assertNotIn('unity_bind_rot_offset', bones[name])

        animated = Quaternion((.3, .8, -.2), .75) @ rest
        unity = [Quaternion((q.w, q.x, -q.y, -q.z)) for q in (rest, animated)]
        rotation = tuple([Keyframe(0, unity[0][i]), Keyframe(1, unity[1][i])] for i in (1, 2, 3, 0))
        scale = tuple([Keyframe(0, v), Keyframe(1, v)] for v in NEGATIVE) if include_scale else None
        track = TransformTrack(f'{MUSCLE}/{MIRROR}', rotation=rotation, scale=scale)
        path = self.directory / 'rotation.anim'
        write_anim_file(AnimClipIR('Rotation', sample_rate=24, transform_tracks=[track]), path)
        action = service.import_anim_file(path, self.arm, scene_fps=24, options=service.ImportOptions()).action
        self.addCleanup(bpy.data.actions.remove, action)
        slot = active_action_slot(self.arm)
        snapshot = bind_scale_io.get_bind_rot_offset_snapshot(action, slot)
        self.assertEqual(set(snapshot), {MIRROR})
        self.check_rotation(snapshot[MIRROR], Quaternion(flip))
        self.assertEqual(bind_scale_io.get_bind_scale_snapshot(action, slot), {**SCALES, 'Tip': BIND})
        pose = self.arm.pose.bones[MIRROR]
        self.scene.frame_set(1)
        self.check_rotation(pose.rotation_quaternion, Quaternion())
        self.scene.frame_set(25)
        self.check_vector(pose.scale, (1, 1, 1))
        local_pose = pose.parent.matrix.inverted() @ pose.matrix
        local_rest = pose.parent.bone.matrix_local.inverted() @ pose.bone.matrix_local
        skinning = (local_pose @ local_rest.inverted()).to_quaternion()
        self.check_rotation(skinning, animated @ rest.inverted())

        for state in ('captured', 'recaptured', 'cleared'):
            if state == 'recaptured':
                changed = BindScaleTable({}, {MIRROR: (-2.,) * 3}, frozenset(), 'fbx',
                                         rotations_by_name={MIRROR: tuple(animated)})
                bind_scale_io.apply_bind_scale_table(self.arm, changed, clear_existing=True)
                self.assertNotEqual(bind_scale_io.read_rig_bind_rot_offsets(self.arm), snapshot)
            if state == 'cleared':
                bind_scale_io.clear_rig_bind_scales(self.arm)
                self.assertNotIn('unity_bind_rot_offset', bones[MIRROR])
            for mode in ('FCURVE', 'DEPSGRAPH'):
                with self.subTest(mode=mode, state=state):
                    path = self.directory / f'{state}-{mode}.anim'
                    options = service.ExportOptions(evaluation_mode=mode, include_armature_prefix=False)
                    service.export_anim_file(action, self.arm, path, options=options, update_source_link=False)
                    result = next(t for t in parse_anim_file(path).transform_tracks if t.path == track.path)
                    for time, expected in enumerate(unity):
                        x, y, z, w = (evaluate_curve(keys, time) for keys in result.rotation)
                        self.check_rotation((w, x, y, z), expected)
                    if include_scale:
                        for keys, expected in zip(result.scale, NEGATIVE, strict=True):
                            error = max(abs(evaluate_curve(keys, i / 24) - expected) for i in range(25))
                            self.assertLess(error, 1e-4)
                    else:
                        self.assertIsNone(result.scale)

    def test_stale_rotation_offset(self):
        self.capture('fbx')
        mirror = self.arm.data.bones[MIRROR]
        self.assertIn('unity_bind_rot_offset', mirror)
        local = mirror.parent.matrix_local.inverted() @ mirror.matrix_local
        same = BindScaleTable({}, SCALES, frozenset(), 'fbx', rotations_by_name={MIRROR: tuple(local.to_quaternion())})
        bind_scale_io.apply_bind_scale_table(self.arm, same)
        self.assertNotIn('unity_bind_rot_offset', mirror)
        self.capture('fbx')
        positive = BindScaleTable({}, {MIRROR: BIND}, frozenset(), 'fbx', rotations_by_name={MIRROR: REST_QUAT})
        bind_scale_io.apply_bind_scale_table(self.arm, positive)
        self.assertNotIn('unity_bind_rot_offset', mirror)

    def test_packed_rotation_and_repeated_import(self):
        self.capture('json')
        source = clip(START)
        source.transform_tracks[0].rotation = tuple(
            [Keyframe(0, a), Keyframe(1, b, in_slope=slope)]
            for a, b, slope in zip((0, 0, 0, 1), (0, 0, .6, .8), (-inf, inf, .25, -.125), strict=True)
        )
        path = self.directory / 'packed.anim'
        write_anim_file(source, path)
        original = parse_anim_file(path).transform_tracks[0]
        for index in range(2):
            options = service.ImportOptions(repair_decompiler_slopes='OFF')
            result = service.import_anim_file(path, self.arm, scene_fps=24, options=options)
            self.addCleanup(bpy.data.actions.remove, result.action)
            self.assertEqual(result.clip.transform_tracks[0].scale, original.scale)
            scales = self.exported(result.action, 'FCURVE', index)
            self.check_vector([axis[0].value for axis in scales[MUSCLE]], START)
            output = parse_anim_file(self.directory / f'FCURVE{index}.anim')
            track = next(t for t in output.transform_tracks if t.path == MUSCLE)
            self.assertEqual(track.rotation, original.rotation)

    def test_new_blender_action_and_slot_isolation(self):
        self.capture('fbx')
        self.arm.pose.bones[MUSCLE].keyframe_insert('scale', frame=1)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        for mode in ('FCURVE', 'DEPSGRAPH'):
            self.check_vector([axis[0].value for axis in self.exported(action, mode, 'new')[MUSCLE]], BIND)
        if hasattr(action, 'slots'):
            first = active_action_slot(self.arm)
            bind_scale_io.set_bind_scale_snapshot(action, SCALES, first)
            offsets = {MIRROR: (0, 1, 0, 0)}
            bind_scale_io.set_bind_rot_offset_snapshot(action, offsets, first)
            second, _ = ensure_slot_channelbag(action, 'OBJECT', 'Second')
            self.assertFalse(bind_scale_io.get_bind_scale_snapshot(action, second))
            self.assertFalse(bind_scale_io.get_bind_rot_offset_snapshot(action, second))
            bind_scale_io.set_bind_rot_offset_snapshot(action, {MIRROR: (0, 0, 0, 1)}, second)
            self.assertEqual(bind_scale_io.get_bind_rot_offset_snapshot(action, first), offsets)
            bind_scale_io.set_bind_scale_snapshot(action, {MUSCLE: NEGATIVE}, second)
            self.assertEqual(bind_scale_io.get_bind_scale_snapshot(action, first), SCALES)
            self.assertEqual(bind_scale_io.get_bind_scale_snapshot(action, second), {MUSCLE: NEGATIVE})

    def test_real_fbx_import(self):
        path = self.directory / 'pose.fbx'
        self.arm.pose.bones[MUSCLE].scale = BIND
        bpy.context.view_layer.update()
        self.assertEqual(bpy.ops.export_scene.fbx(
            filepath=str(path), object_types={'ARMATURE'}, use_selection=True, add_leaf_bones=False, bake_anim=False,
        ), {'FINISHED'})
        self.assertEqual(bpy.ops.dotanim.import_unity_fbx(filepath=str(path)), {'FINISHED'})
        imported = bpy.context.active_object
        self.assertNotEqual(imported, self.arm)
        self.addCleanup(bpy.data.armatures.remove, imported.data)
        self.addCleanup(bpy.data.objects.remove, imported, do_unlink=True)
        self.check_vector(bind_scale_io.read_bone_bind_scale(imported, MUSCLE), BIND)
        self.assertFalse(bind_scale_io.read_rig_bind_scales(self.arm))

    def test_fbx_importer_version_priority(self):
        with patch.object(bind_scale_io, 'bpy') as api:
            legacy = api.ops.import_scene.fbx
            native = api.ops.wm.fbx_import
            for version, preferred, fallback in (
                ((4, 5, 0), legacy, native),
                ((5, 0, 0), native, legacy),
                ((5, 3, 0), native, legacy),
            ):
                with self.subTest(version=version):
                    api.app.version = version
                    preferred.poll.return_value = True
                    fallback.poll.return_value = True
                    self.assertIs(bind_scale_io._fbx_importer(), preferred)
                    preferred.poll.return_value = False
                    self.assertIs(bind_scale_io._fbx_importer(), fallback)

    def test_fbx_importer_availability_and_cancel(self):
        path = self.directory / 'cancelled.fbx'
        with patch.object(bind_scale_io, 'bpy', Mock(data=bpy.data)) as api:
            api.app.version = (4, 5, 0)
            api.ops.import_scene.fbx.poll.side_effect = AttributeError('disabled')
            fallback = api.ops.wm.fbx_import
            fallback.poll.return_value = False
            self.assertFalse(bind_scale_io.fbx_importer_available())
            with self.assertRaisesRegex(RuntimeError, "Blender's FBX importer is unavailable"):
                bind_scale_io.import_unity_fbx_file(bpy.context, path)
            fallback.poll.return_value = True
            fallback.get_rna_type.return_value.properties = {'filepath', 'use_anim', 'ignore_leaf_bones'}
            fallback.return_value = {'CANCELLED'}
            self.assertTrue(bind_scale_io.fbx_importer_available())
            with patch.object(bind_scale_io, 'remember_io_directory') as remember:
                self.assertIsNone(bind_scale_io.import_unity_fbx_file(bpy.context, path))
                remember.assert_not_called()
            fallback.assert_called_once_with(filepath=str(path), use_anim=False, ignore_leaf_bones=False)
            bind_scale_io.import_unity_fbx_file(bpy.context, path, use_anim=True)
            fallback.assert_called_with(filepath=str(path), use_anim=True, ignore_leaf_bones=False)

    def test_import_unity_fbx_operators(self):
        path = self.directory / 'model.fbx'
        path.write_bytes(binary_fbx())

        def import_model(**kwargs):
            data = self.arm.data.copy()
            self.addCleanup(bpy.data.armatures.remove, data)
            self.object('Imported', data)
            return {'FINISHED'}

        for standard in (True, False, None):
            if standard is None:
                path.write_bytes(b'invalid FBX metadata')
            importer = Mock(side_effect=import_model)
            importer.poll.return_value = standard
            if standard is None:
                importer.poll.side_effect = AttributeError('unregistered importer')
            fallback = Mock(side_effect=import_model)
            fallback.poll.return_value = True
            common = {'filepath', 'use_anim', 'ignore_leaf_bones'}
            importer.get_rna_type.return_value.properties = common | {
                'automatic_bone_orientation', 'primary_bone_axis', 'secondary_bone_axis',
            }
            fallback.get_rna_type.return_value.properties = common
            with patch.object(bind_scale_io, 'bpy', Mock(data=bpy.data)) as api:
                api.app.version = (4, 5, 0)
                api.ops.import_scene.fbx = importer
                api.ops.wm.fbx_import = fallback
                self.assertEqual(bpy.ops.dotanim.import_unity_fbx(filepath=str(path)), {'FINISHED'})
            if standard:
                importer.assert_called_once_with(filepath=str(path), ignore_leaf_bones=False,
                                                 automatic_bone_orientation=False, use_anim=False,
                                                 primary_bone_axis='Y', secondary_bone_axis='X')
                fallback.assert_not_called()
            else:
                fallback.assert_called_once_with(filepath=str(path), use_anim=False, ignore_leaf_bones=False)
            rig = bpy.context.active_object
            self.assertNotEqual(rig, self.arm)
            self.assertTrue(rig.select_get())
            self.assertEqual(bind_scale_io.read_rig_bind_scales(rig), SCALES if standard is not None else {})
            self.assertFalse(bind_scale_io.read_rig_bind_scales(self.arm))


if __name__ == '__main__':
    suite = unittest.TestSuite(BindScale(name) for name in vars(BindScale) if name.startswith('test_'))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
