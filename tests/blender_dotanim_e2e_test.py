# SPDX-License-Identifier: GPL-3.0-or-later
"""blender --background --factory-startup --python tests/blender_dotanim_e2e_test.py"""

import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import bpy
    from bpy import context  # A bpy namespace package alone does not provide a Blender runtime.
except ImportError:
    raise unittest.SkipTest('Requires Blender')

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dotanim
from dotanim.core.evaluator import evaluate_curve
from dotanim.core.ir import AnimClipIR, ClipSettings, ClipType, FloatTrack, Keyframe, TransformTrack
from dotanim.core.parsers import parse_anim_file
from dotanim.core.writers import write_anim_file


class Registration(unittest.TestCase):
    def test_non_armature_scene_skips_legacy_rna(self):
        from dotanim.blender_io.rig_profile import restore_rig_profiles

        with patch.object(bpy.props, 'PointerProperty') as pointer_property:
            restore_rig_profiles(iter(()))
            restore_rig_profiles(obj for obj in bpy.data.objects if obj.type == 'MESH')
        pointer_property.assert_not_called()

    def test_reload_and_unregister(self):
        def handlers():
            return [fn for fn in bpy.app.handlers.load_post if fn.__module__.startswith('dotanim.')]

        dotanim.register()
        self.addCleanup(dotanim.unregister)
        self.assertTrue(hasattr(bpy.types.Object, 'dotanim_rig'))
        original, = handlers()
        dotanim.register()
        self.assertEqual(handlers(), [original])
        old_timer = dotanim.blender_io._lifecycle._restore_startup_profiles
        importlib.reload(dotanim)
        dotanim.register()
        current, = handlers()
        self.assertIsNot(original, current)
        self.assertFalse(bpy.app.timers.is_registered(old_timer))
        timer = dotanim.blender_io._lifecycle._restore_startup_profiles
        self.assertTrue(bpy.app.timers.is_registered(timer))
        classes = dotanim.blender_io.CLASSES
        self.assertTrue(all(cls.is_registered for cls in classes))
        self.assertTrue(bpy.ops.dotanim.export_clip.get_rna_type())
        dotanim.unregister()
        self.assertFalse(hasattr(bpy.types.Object, 'dotanim_rig'))
        self.assertFalse(any(cls.is_registered for cls in classes))
        self.assertFalse(bpy.app.timers.is_registered(timer))
        self.assertEqual(handlers(), [])
        dotanim.unregister()
        importlib.reload(dotanim)
        self.assertFalse(hasattr(bpy.types.Object, 'dotanim_rig'))
        self.assertEqual(handlers(), [])


class ClipOperators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dotanim.register()
        cls.addClassCleanup(dotanim.unregister)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.scene = context.scene
        self.scene.render.fps = 24
        self.scene.frame_set(1)
        data = bpy.data.armatures.new('Armature')
        self.addCleanup(bpy.data.armatures.remove, data)
        self.arm = self.object('Rig', data)
        bpy.context.view_layer.objects.active = self.arm
        self.arm.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        hips = data.edit_bones.new('Hips')
        hips.head, hips.tail = (0, 0, 0), (0, 0, 1)
        spine = data.edit_bones.new('Spine')
        spine.parent = hips
        spine.head, spine.tail = hips.tail, (0, 0.2, 2)
        spine.roll = 0.35
        bpy.ops.object.mode_set(mode='OBJECT')
        self.spine = self.arm.pose.bones['Spine']

    def object(self, name, data=None):
        obj = bpy.data.objects.new(name, data)
        self.scene.collection.objects.link(obj)
        self.addCleanup(bpy.data.objects.remove, obj, do_unlink=True)
        return obj

    def export(self, mode):
        path = self.directory / 'output.anim'
        path.unlink(missing_ok=True)
        self.assertEqual(bpy.ops.dotanim.export_clip(filepath=str(path), evaluation_mode=mode,
                         include_armature_prefix=False, include_ik_goals=False), {'FINISHED'})
        return parse_anim_file(path)

    def import_clip(self, clip):
        path = self.directory / 'input.anim'
        write_anim_file(clip, path)
        self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(path), use_clip_fps=True), {'FINISHED'})

    def key_location(self, owner, start=0., end=2.):
        for frame, value in [(1, start), (5, end)]:
            owner.location.x = value
            owner.keyframe_insert(data_path='location', index=0, frame=frame)
        self.scene.frame_set(1)

    def assert_fields(self, track, *expected):
        fields = {field for field in ('position', 'rotation', 'scale', 'euler') if getattr(track, field) is not None}
        self.assertEqual(fields, set(expected), track.path)

    def make_face(self):
        mesh = bpy.data.meshes.new('FaceMesh')
        self.addCleanup(bpy.data.meshes.remove, mesh)
        mesh.from_pydata([(0, 0, 0)], [], [])
        face = self.object('Face', mesh)
        face.parent = self.arm
        face.shape_key_add(name='Basis')
        return face, face.shape_key_add(name='Smile')

    def test_generic_legacy_and_shape_key_round_trip(self):
        face, smile = self.make_face()
        mesh = face.data
        pos = ([Keyframe(0, 1), Keyframe(0.5, 2)], [Keyframe(0, 1), Keyframe(0.5, 1)],
               [Keyframe(0, 0), Keyframe(0.5, -1)])
        for kind in (ClipType.GENERIC, ClipType.LEGACY):
            with self.subTest(kind=kind):
                clip = AnimClipIR('Smile', kind, 24, [TransformTrack('Hips/Spine', position=pos)],
                                  [FloatTrack('Face', 'blendShape.Smile', 137, [Keyframe(0, 0), Keyframe(0.5, 75)])])
                self.import_clip(clip)
                action = self.arm.animation_data.action
                shape_ad = mesh.shape_keys.animation_data
                if bpy.app.version < (4, 4, 0):
                    self.assertNotEqual(action, shape_ad.action)
                    self.assertEqual(shape_ad.action.id_root, 'KEY')
                else:
                    self.assertEqual(action, shape_ad.action)
                    self.assertEqual(shape_ad.action_slot.target_id_type, 'KEY')
                    self.assertEqual(self.arm.animation_data.action_slot.target_id_type, 'OBJECT')
                self.scene.frame_set(13)
                self.assertAlmostEqual(smile.value, 0.75)
                result = self.export('AUTO')
                self.assertEqual(result.clip_type, kind)
                track, = result.transform_tracks
                self.assertEqual(track.path, 'Hips/Spine')
                self.assert_fields(track, 'position')
                for actual, expected in zip(track.position, pos, strict=True):
                    for index in (0, -1):
                        self.assertAlmostEqual(actual[index].time, expected[index].time)
                        self.assertAlmostEqual(actual[index].value, expected[index].value, places=5)
                shape, = result.float_tracks
                self.assertEqual((shape.path, shape.attribute, shape.class_id), ('Face', 'blendShape.Smile', 137))
                self.assertAlmostEqual(shape.keyframes[-1].value, 75.)

    def test_legacy_companion_shape_key_upgrade(self):
        from dotanim.blender_io._clip_metadata import BLENDSHAPE_PATHS
        from dotanim.blender_io._curve_import import write_shape
        from dotanim.blender_io.action_io import (
            LEGACY_SLOT_NAME, _LEGACY_KEY_ACTIONS, assign_action_slot, ensure_slot_channelbag,
            supports_slotted_actions,
        )

        face, smile = self.make_face()
        keys = face.data.shape_keys
        path = smile.path_from_id('value')
        unity_path = 'Character/Geometry/Face'
        shape = FloatTrack(unity_path, 'blendShape.Smile', 137, [Keyframe(0, 0), Keyframe(0.5, 75)])
        self.key_location(self.arm.pose.bones['Hips'])
        action = self.arm.animation_data.action
        if supports_slotted_actions():
            companion = bpy.data.actions.new('Upgraded ShapeKeys')
            self.addCleanup(bpy.data.actions.remove, companion, do_unlink=True)
            slot, bag = ensure_slot_channelbag(companion, 'KEY', 'Legacy Slot')
            action[_LEGACY_KEY_ACTIONS] = {keys.name: companion}
            companion[LEGACY_SLOT_NAME] = keys.name
        else:
            slot, bag = ensure_slot_channelbag(action, 'KEY', keys.name)
            companion = slot.target
            self.addCleanup(bpy.data.actions.remove, companion, do_unlink=True)
        write_shape(bag, path, shape, 24, 1)
        companion[BLENDSHAPE_PATHS] = json.dumps({'': {path: unity_path}})
        for active in (True, False):
            if active:
                assign_action_slot(keys, companion, slot)
            else:
                keys.animation_data.action = None
            for mode in ('AUTO', 'FCURVE', 'DEPSGRAPH'):
                with self.subTest(active=active, mode=mode):
                    result = self.export(mode)
                    self.assertTrue(any(track.path == 'Hips' and track.position for track in result.transform_tracks))
                    exported, = result.float_tracks
                    self.assertEqual((exported.path, exported.attribute), (unity_path, shape.attribute))
                    self.assertAlmostEqual(exported.keyframes[-1].value, 75.)
        independent = bpy.data.actions.new('Independent ShapeKeys')
        self.addCleanup(bpy.data.actions.remove, independent, do_unlink=True)
        independent_slot, independent_bag = ensure_slot_channelbag(independent, 'KEY', keys.name)
        write_shape(independent_bag, path, FloatTrack(face.name, shape.attribute, 137, [
            Keyframe(0, 0), Keyframe(0.5, 25),
        ]), 24, 1)
        assign_action_slot(keys, independent, independent_slot)
        for mode in ('AUTO', 'DEPSGRAPH'):
            with self.subTest(independent=True, mode=mode):
                exported, = self.export(mode).float_tracks
                self.assertEqual(exported.path, face.name)
                self.assertAlmostEqual(exported.keyframes[-1].value, 25.)

    def test_generic_auto_exports_keyframed_object_delta(self):
        self.key_location(self.arm.pose.bones['Hips'])
        for frame, value in ((1, 0.), (5, 2.)):
            self.arm.delta_location.x = value
            self.arm.keyframe_insert(data_path='delta_location', index=0, frame=frame)
        for mode in ('AUTO', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                tracks = {track.path: track for track in self.export(mode).transform_tracks}
                self.assertIn('Hips', tracks)
                self.assert_fields(tracks[''], 'position')
                x = tracks[''].position[0]
                self.assertAlmostEqual(x[-1].value - x[0].value, -2.)

    def test_pick_bone_mirror_uses_current_event_or_explicit_property(self):
        from dotanim.blender_io.ops_mapping import DOTANIM_OT_pick_active_bone_for_slot

        operator = DOTANIM_OT_pick_active_bone_for_slot
        self.assertTrue(bpy.ops.dotanim.pick_active_bone_for_slot.get_rna_type().properties['mirror'].is_skip_save)
        for explicit, previous, shift, expected in (
            (False, True, False, False), (False, False, True, True),
            (True, True, False, True), (True, False, True, False),
        ):
            with self.subTest(explicit=explicit, previous=previous, shift=shift):
                fake = SimpleNamespace(
                    mirror=previous,
                    properties=SimpleNamespace(is_property_set=lambda name: explicit and name == 'mirror'),
                    execute=lambda context: {'FINISHED'},
                )
                self.assertEqual(operator.invoke(fake, context, SimpleNamespace(shift=shift)), {'FINISHED'})
                self.assertIs(fake.mirror, expected)

    def test_muted_action_group_exports_no_motion(self):
        from dotanim.blender_io.action_io import active_action_slot, iter_slot_fcurves

        hips = self.arm.pose.bones['Hips']
        for frame, value in ((1, 0.), (5, 2.)):
            hips.location.x = value
            hips.keyframe_insert(data_path='location', index=0, frame=frame, group='Hips')
        action = self.arm.animation_data.action
        curve, = iter_slot_fcurves(action, active_action_slot(self.arm))
        self.scene.frame_set(1)
        curve.group.mute = True
        self.assertFalse(curve.mute)
        for mode in ('AUTO', 'FCURVE', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                self.assertFalse(self.export(mode).transform_tracks)
                self.assertFalse(curve.mute)
                self.assertTrue(curve.group.mute)

    def test_transform_and_shape_infinity_round_trip(self):
        face, smile = self.make_face()
        position = ([Keyframe(0, 0, out_slope=4), Keyframe(1, 4, in_slope=4)],
                    *([Keyframe(0, 0), Keyframe(1, 0)] for _ in range(2)))
        scale = tuple([Keyframe(0, 1), Keyframe(2, 1)] for _ in range(3))
        weights = [Keyframe(0, 0, out_slope=80), Keyframe(1, 80, in_slope=80)]
        for code, quarter in ((0, 0.25), (1, 0.75), (3, 0.25), (4, 0.75)):
            with self.subTest(code=code):
                tracks = [TransformTrack(path, position=position, scale=scale,
                                         section_meta={'position': (code, code, 4)}) for path in ('Hips', '')]
                self.import_clip(AnimClipIR('Infinity', ClipType.GENERIC, 24, tracks, [
                    FloatTrack(face.name, 'blendShape.Smile', 137, weights, code, code),
                ], settings=ClipSettings(stop_time=2.)))
                checks = ((-0.25, 1 - quarter), (1.25, quarter), (1.5, 0.5))
                for time, fraction in checks:
                    self.scene.frame_set(int(1 + 24 * time))
                    self.assertAlmostEqual(self.arm.pose.bones['Hips'].location.x, -4. * fraction, places=4)
                    self.assertAlmostEqual(self.arm.location.x, -4. * fraction, places=4)
                    self.assertAlmostEqual(smile.value, 0.8 * fraction, places=5)
                for mode in ('AUTO', 'FCURVE', 'DEPSGRAPH'):
                    with self.subTest(mode=mode):
                        result = self.export(mode)
                        self.assertAlmostEqual(result.settings.stop_time, 2.)
                        self.assertEqual({track.path for track in result.transform_tracks}, {'Hips', ''})
                        shape, = result.float_tracks
                        self.assertEqual((shape.pre_infinity, shape.post_infinity), (code, code))
                        self.assertEqual(len(shape.keyframes), 2)
                        self.assertAlmostEqual(shape.keyframes[-1].time, 1.)
                        for track in result.transform_tracks:
                            pre, post, _ = track.curve_meta('position')
                            self.assertEqual((pre, post), (code, code))
                            self.assertAlmostEqual(track.position[0][-1].time, 1.)
                            for time, fraction in checks:
                                self.assertAlmostEqual(evaluate_curve(track.position[0], time, pre, post), 4. * fraction, places=4)
                                self.assertAlmostEqual(evaluate_curve(shape.keyframes, time, code, code), 80. * fraction, places=4)

    def test_staggered_transform_channels_sample_their_own_intervals(self):
        x = [Keyframe(0, 0, out_slope=4), Keyframe(1, 4, in_slope=4)]
        y = [Keyframe(0, 0, out_slope=2), Keyframe(2, 4, in_slope=2)]
        for code in (0, 1):
            with self.subTest(code=code):
                self.import_clip(AnimClipIR('Staggered', ClipType.GENERIC, 24, float_tracks=[
                    FloatTrack('Hips', 'm_LocalPosition.x', 4, x, post_infinity=code),
                    FloatTrack('Hips', 'm_LocalPosition.y', 4, y, post_infinity=code),
                ], settings=ClipSettings(stop_time=3.)))
                track, = self.export('AUTO').transform_tracks
                for time in (1.25, 1.5, 2.5):
                    self.scene.frame_set(int(1 + 24 * time))
                    expected = evaluate_curve(x, time, post_infinity=code)
                    self.assertAlmostEqual(self.arm.pose.bones['Hips'].location.x, -expected, places=4)
                    self.assertAlmostEqual(evaluate_curve(track.position[0], time), expected, places=4)

    def test_translated_parent_inverse_keeps_root_position_only(self):
        from mathutils import Matrix

        self.arm.parent = self.object('Parent')
        self.arm.matrix_parent_inverse = Matrix.Translation((3., 0., 0.))
        self.key_location(self.arm)
        for mode in ('AUTO', 'FCURVE', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                root, = self.export(mode).transform_tracks
                self.assertEqual(root.path, '')
                self.assert_fields(root, 'position')
                self.assertAlmostEqual(root.position[0][0].value, -3.)
                self.assertAlmostEqual(root.position[0][-1].value, -5.)

    def test_external_avatar_custom_limit(self):
        path = self.directory / 'external.fbx.meta'
        path.write_text('''ModelImporter:
  humanDescription:
    human:
    - boneName: Hips
      humanName: Hips
    - boneName: Spine
      humanName: Spine
      limit:
        min: {x: -15, y: -25, z: -35}
        max: {x: 20, y: 30, z: 40}
        value: {x: 1, y: 2, z: 3}
        length: 0.25
        modified: 1
    skeleton:
    - name: Spine
      parentName: Hips
      position: {x: 0, y: 1, z: 0}
      rotation: {w: 1, x: 0, y: 0, z: 0}
      scale: {x: 1, y: 1, z: 1}
''', encoding='utf-8')
        self.assertEqual(bpy.ops.dotanim.load_meta_mapping(filepath=str(path)), {'FINISHED'})
        self.assertEqual(self.arm.dotanim_rig.calibration_source, 'EXTERNAL_AVATAR')
        from dotanim.blender_io._humanoid_calibration import stored_avatar_description
        description = stored_avatar_description(self.arm)
        self.assertEqual(description.limits['Spine'].min, (-15., -25., -35.))
        self.assertIs(description.limits['Spine'].modified, True)
        self.assertEqual(description.skeleton['Spine'].rotation, (1., 0., 0., 0.))
        muscle = 'Spine Front-Back'
        self.import_clip(AnimClipIR('Bend', ClipType.HUMANOID, 24, float_tracks=[
            FloatTrack('', muscle, 95, [Keyframe(0, 0), Keyframe(0.5, 0.6)])]))
        for mode in ('FCURVE', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                result = self.export(mode)
                self.assertEqual(result.clip_type, ClipType.HUMANOID)
                keys = next(track.keyframes for track in result.float_tracks if track.attribute == muscle)
                self.assertAlmostEqual(keys[0].value, 0., places=5)
                self.assertAlmostEqual(keys[-1].value, 0.6, places=5)

    def test_sparse_spine_and_root(self):
        self.key_location(self.spine)
        for keyed_rotation in (False, True):
            if keyed_rotation:
                self.spine.keyframe_insert(data_path='rotation_quaternion', frame=1)
                self.key_location(self.arm, end=1.)
            for kind in (ClipType.GENERIC, ClipType.LEGACY):
                self.arm.dotanim_rig.export_clip_type = kind.name
                for mode in ('FCURVE', 'AUTO', 'DEPSGRAPH'):
                    with self.subTest(kind=kind, mode=mode, keyed_rotation=keyed_rotation):
                        clip = self.export(mode)
                        self.assertEqual(clip.clip_type, kind)
                        tracks = {track.path: track for track in clip.transform_tracks}
                        self.assertEqual(tracks.keys(), {'', 'Hips/Spine'} if keyed_rotation else {'Hips/Spine'})
                        if keyed_rotation:
                            self.assert_fields(tracks[''], 'position')
                            self.assertAlmostEqual(tracks[''].position[0][-1].value, -1., places=5)
                        expected = ('position', 'rotation') if keyed_rotation else ('position',)
                        self.assert_fields(tracks['Hips/Spine'], *expected)
                        positions = tracks['Hips/Spine'].position
                        delta = [axis[-1].value - axis[0].value for axis in positions]
                        self.assertAlmostEqual(sum(x * x for x in delta), 4., places=5)

    def test_constrained_rotation_and_constant_driver(self):
        self.key_location(self.spine)
        target = self.object('Rotation target')
        for frame, angle in [(1, 0.), (5, 0.7)]:
            target.rotation_euler.z = angle
            target.keyframe_insert(data_path='rotation_euler', frame=frame)
        constraint = self.spine.constraints.new('COPY_ROTATION')
        constraint.target = target
        constraint.owner_space = 'LOCAL'
        scale_driver = self.arm.driver_add('scale', 0)
        scale_driver.driver.expression = '1.0'
        self.scene.frame_set(1)
        for kind in (ClipType.GENERIC, ClipType.LEGACY):
            self.arm.dotanim_rig.export_clip_type = kind.name
            for mode in ('AUTO', 'DEPSGRAPH'):
                with self.subTest(kind=kind, mode=mode):
                    tracks = {t.path: t for t in self.export(mode).transform_tracks}
                    self.assert_fields(tracks[''], 'scale')
                    self.assert_fields(tracks['Hips/Spine'], 'position', 'rotation')
                    rotation = tracks['Hips/Spine'].rotation
                    dot = sum(axis[0].value * axis[-1].value for axis in rotation)
                    self.assertLess(abs(dot), 0.99)
        scale_driver.mute = True
        self.scene.frame_set(1)
        tracks = {track.path: track for track in self.export('DEPSGRAPH').transform_tracks}
        self.assertNotIn('', tracks)

    def test_visual_export_preserves_subframe_jump_with_driven_motion(self):
        from dotanim.blender_io.action_io import active_action_slot, iter_slot_fcurves

        jump_frame = 3.25
        for frame, position in ((1, (0., 0., 0.)), (jump_frame, (2., 3., 0.))):
            self.arm.location = position
            self.arm.keyframe_insert(data_path='location', frame=frame)
        action = self.arm.animation_data.action
        for curve in iter_slot_fcurves(action, active_action_slot(self.arm)):
            for key in curve.keyframe_points:
                key.interpolation = 'CONSTANT' if curve.array_index == 0 else 'LINEAR'
        action.use_frame_range = True
        action.frame_start, action.frame_end = 20, 30
        self.arm.driver_add('delta_location', 0).driver.expression = 'frame * 0.1'
        self.scene.frame_set(2, subframe=0.125)

        clip = self.export('DEPSGRAPH')
        root = next(track for track in clip.transform_tracks if not track.path)
        horizontal, _, depth = root.position
        jump_time = (jump_frame - 1) / clip.sample_rate
        self.assertAlmostEqual(horizontal[0].time, 0.)
        self.assertAlmostEqual(horizontal[-1].time, jump_time)
        self.assertAlmostEqual(horizontal[-1].value, -2.325, places=4)
        self.assertAlmostEqual(evaluate_curve(horizontal, jump_time - 0.0001), -0.325, places=2)
        self.assertAlmostEqual(evaluate_curve(depth, jump_time / 2), -1.5, places=4)
        self.assertEqual(self.scene.frame_current, 2)
        self.assertAlmostEqual(self.scene.frame_subframe, 0.125)

    def test_ik_moves_unkeyed_parent_rotation(self):
        target = self.object('IK goal')
        target.location = self.spine.tail
        self.key_location(target, start=target.location.x, end=0.7)
        self.key_location(self.arm, end=0.)
        ik = self.spine.constraints.new('IK')
        ik.target = target
        ik.chain_count = 2
        ik.use_stretch = False
        self.scene.frame_set(1)
        for mode in ('AUTO', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                tracks = {t.path: t for t in self.export(mode).transform_tracks}
                self.assert_fields(tracks['Hips'], 'rotation')
                rotation = tracks['Hips'].rotation
                dot = sum(axis[0].value * axis[-1].value for axis in rotation)
                self.assertLess(abs(dot), 0.9999)

    def test_static_humanoid_placement(self):
        self.arm.dotanim_rig.export_clip_type = 'HUMANOID'
        self.spine.keyframe_insert(data_path='rotation_quaternion', frame=1)
        self.spine.rotation_quaternion = (0.8, 0.6, 0., 0.)
        self.spine.keyframe_insert(data_path='rotation_quaternion', frame=5)
        self.spine.constraints.new('LIMIT_ROTATION').owner_space = 'LOCAL'
        self.arm.location.x = 5.
        self.arm.rotation_euler = (0.2, -0.4, 0.75)
        self.scene.frame_set(3)
        for mode in ('FCURVE', 'DEPSGRAPH', 'AUTO'):
            with self.subTest(mode=mode):
                result = self.export(mode)
                self.assertTrue(any(t.attribute.startswith('Spine ') for t in result.float_tracks))
                for track in result.float_tracks:
                    if track.attribute.startswith(('RootT.', 'RootQ.')):
                        for key in track.keyframes:
                            expected = float(track.attribute == 'RootQ.w')
                            self.assertAlmostEqual(abs(key.value), expected, places=5)
                self.assertEqual(self.scene.frame_current, 3)

    def assert_root_motion(self):
        self.scene.frame_set(3)
        for mode in ('DEPSGRAPH', 'AUTO'):
            with self.subTest(mode=mode):
                result = self.export(mode)
                root = next(track for track in result.float_tracks if track.attribute == 'RootT.x')
                self.assertAlmostEqual(root.keyframes[0].value, 0., places=5)
                self.assertAlmostEqual(root.keyframes[-1].value, -2., places=5)
                self.assertEqual(self.scene.frame_current, 3)

    def test_object_keyed_humanoid_motion(self):
        self.arm.dotanim_rig.export_clip_type = 'HUMANOID'
        for start in (0., 5.):
            with self.subTest(start=start):
                self.key_location(self.arm, start, start + 2.)
                self.assert_root_motion()

    def test_constrained_and_inherited_humanoid_motion(self):
        self.arm.dotanim_rig.export_clip_type = 'HUMANOID'
        self.key_location(self.spine, end=0.)
        target = self.object('Moving stage')
        self.key_location(target, 5., 7.)
        constraint = self.arm.constraints.new('COPY_LOCATION')
        constraint.target = target
        self.assert_root_motion()
        self.arm.constraints.remove(constraint)
        self.arm.parent = target
        self.assert_root_motion()


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
