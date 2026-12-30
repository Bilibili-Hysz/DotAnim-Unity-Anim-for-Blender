# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression coverage for shared rig binding, export and mapping workflows."""

from importlib.util import module_from_spec, spec_from_file_location
import sys
from unittest.mock import Mock, patch

from .helpers import bpy, context
import blender_dotanim_e2e_test as legacy
from dotanim.core.codec import parse_anim_file
from dotanim.core.evaluator import evaluate_curve
from dotanim.core.humanoid import HumanDescription, write_human_template_file
from dotanim.core.ir import AnimClipIR, FloatTrack, Keyframe
from dotanim.core.math_utils import blender_pos_to_unity
from dotanim.pipeline import humanoid_calibration as calibration
from dotanim.pipeline.activation_tracks import activation_target_objects
from dotanim.pipeline.generic_pipeline import export_generic_clip, import_generic_clip
from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip
from dotanim.pipeline.options import ExportOptions
from dotanim.pipeline.service import export_anim_file
from dotanim.pipeline.source_fidelity import clear_source_fidelity
from dotanim.platform import blend_schema as schema, gpu_hud, session_state
from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves
from dotanim.platform.rig_inspector import inspect_armature, resolve_mesh_object
from dotanim.ui.ops_mapping import load_avatar_mapping


setUpModule = legacy.setUpModule
MODES = ('AUTO', 'FCURVE', 'DEPSGRAPH')


class Workflow(legacy.ClipFixture):
    def test_nested_mesh_owners_and_paths(self):
        meshes = {}
        for name in ('GroupA', 'GroupB'):
            group = self.object(name)
            group.parent = self.arm
            mesh, block = self.make_face()
            mesh.name = 'Body'
            mesh.parent = group
            mesh[schema.UNITY_NAME_KEY] = 'Body'
            meshes[name + '/Body'] = mesh, block
        rig = inspect_armature(self.arm)
        self.assertIsNone(resolve_mesh_object(rig, 'Body', shape_key='Smile'))
        candidates = activation_target_objects(self.arm, rig)
        for path, (mesh, _) in meshes.items():
            self.assertEqual(resolve_mesh_object(rig, '/' + path.replace('/', '//')), mesh)
            self.assertEqual(candidates[path], mesh)
        self.assertNotIn('GroupA/GroupA/Body', candidates)
        values = {'GroupB/Body': 70, 'GroupA/Body': 20}
        clip = AnimClipIR('Two owners', float_tracks=[
            FloatTrack(path, 'blendShape.Smile', 137, [Keyframe(0, value)]) for path, value in values.items()
        ])
        action = import_generic_clip(clip, self.arm)
        self.scene.frame_set(1)
        for path, (_, block) in meshes.items():
            self.assertAlmostEqual(block.value * 100, values[path], places=4)
        for mode in MODES:
            result = export_generic_clip(action, self.arm, evaluation_mode=mode)
            self.assertEqual({t.path: round(t.keyframes[0].value) for t in result.float_tracks}, values)

    def test_synthetic_and_bone_parent_frames(self):
        root = self.object('Prefab')
        root.location.y = 12
        self.key_location(root, 3, 4)
        self.arm.parent = root
        self.arm.location.x = 5
        self.spine.bone[schema.UNITY_NAME_KEY] = 'Hand'
        self.key_location(self.spine, 0, 3)
        shield = self.object('Shield')
        shield.parent = self.arm
        self.key_location(shield, 1, 2)
        sword = self.object('Sword')
        sword.parent = self.arm
        sword.parent_type = 'BONE'
        sword.parent_bone = self.spine.name
        self.key_location(sword, 2, 3)
        for wrapper in ('Arm', ''):
            self.arm[schema.UNITY_NAME_KEY] = wrapper
            prefix = wrapper + '/' if wrapper else ''
            for mode in MODES:
                with self.subTest(wrapper=wrapper, mode=mode):
                    clip = export_generic_clip(root.animation_data.action, root, evaluation_mode=mode)
                    tracks = {t.path: t for t in clip.transform_tracks}
                    shield_track = tracks[prefix + 'Shield']
                    sword_track = tracks[prefix + 'Hips/Hand/Sword']
                    for frame in (1, 5):
                        self.scene.frame_set(frame)
                        time = (frame - 1) / 24
                        parent = self.arm if wrapper else root
                        for track, child, world in ((shield_track, shield, parent.matrix_world),
                                                    (sword_track, sword, self.arm.matrix_world @ self.spine.matrix)):
                            expected = blender_pos_to_unity((world.inverted() @ child.matrix_world).translation)
                            for channel, value in zip(track.position, expected, strict=True):
                                self.assertAlmostEqual(evaluate_curve(channel, time), value, places=4)

    def test_shape_modifiers_over_export_range(self):
        root = self.object('Prefab')
        self.key_location(root)
        self.key_location(self.spine)
        mesh, block = self.make_face()
        for frame, value in ((1, .2), (10, .35)):
            block.value = value
            block.keyframe_insert('value', frame=frame)
        keys = mesh.data.shape_keys
        curve, = iter_slot_fcurves(keys.animation_data.action, active_action_slot(keys))
        for kind in ('REPEAT_OFFSET', 'NOISE', 'REPEAT', 'MIRROR', 'MUTED'):
            block.slider_max = .5 if kind == 'REPEAT_OFFSET' else 1.
            modifier = curve.modifiers.new('NOISE' if kind in ('NOISE', 'MUTED') else 'CYCLES')
            if modifier.type == 'NOISE':
                modifier.strength = .05
                modifier.mute = kind == 'MUTED'
            else:
                modifier.mode_before = modifier.mode_after = kind
            for target, export, options in (
                (self.arm, export_generic_clip, {}),
                (self.arm, export_humanoid_clip, {'bone_map': {'Hips': 'Hips'}, 'auto_tpose': False}),
                (root, export_generic_clip, {}),
            ):
                mesh.parent = target
                context.view_layer.update()
                for mode in MODES:
                    with self.subTest(kind=kind, target=target.name, export=export.__name__, mode=mode):
                        clip = export(target.animation_data.action, target, evaluation_mode=mode,
                                      visual_frame_range=(1, 30), **options)
                        track, = [t for t in clip.float_tracks if t.attribute == 'blendShape.Smile']
                        if kind in ('REPEAT', 'MIRROR', 'MUTED'):
                            self.assertEqual(len(track.keyframes), 2)
                            continue
                        for frame in (1, 10, 14, 19, 25, 30):
                            expected = min(block.slider_max, max(block.slider_min, curve.evaluate(frame)))
                            self.assertAlmostEqual(evaluate_curve(track.keyframes, (frame - 1) / 24),
                                                   expected * 100, delta=.002)
            curve.modifiers.remove(modifier)

    def test_scene_and_preview_files_sample_past_last_shape_key(self):
        self.key_location(self.spine)
        mesh, block = self.make_face()
        for frame, value in ((1, .1), (10, .3)):
            block.value = value
            block.keyframe_insert('value', frame=frame)
        keys = mesh.data.shape_keys
        curve, = iter_slot_fcurves(keys.animation_data.action, active_action_slot(keys))
        modifier = curve.modifiers.new('CYCLES')
        modifier.mode_after = 'REPEAT_OFFSET'
        scene = self.scene
        for prop in ('frame_start', 'frame_end', 'use_preview_range', 'frame_preview_start', 'frame_preview_end'):
            self.addCleanup(setattr, scene, prop, getattr(scene, prop))
        scene.frame_start, scene.frame_end = 1, 30
        scene.use_preview_range = True
        scene.frame_preview_start, scene.frame_preview_end = 12, 26
        for bounds, start, end in (('SCENE', 1, 30), ('PREVIEW', 12, 26)):
            for mode in MODES:
                path = self.directory / f'{bounds}-{mode}.anim'
                options = ExportOptions(frame_range_mode=bounds, zero_origin=True, evaluation_mode=mode)
                export_anim_file(self.arm.animation_data.action, self.arm, path, options=options, update_source_link=False)
                track, = parse_anim_file(path).float_tracks
                for frame in range(start, end + 1):
                    self.assertAlmostEqual(evaluate_curve(track.keyframes, (frame - start) / 24),
                                           curve.evaluate(frame) * 100, delta=.002, msg=(bounds, mode, frame))

    def test_avatar_to_virtual_and_template(self):
        path = self.directory / 'Rig.fbx.meta'
        path.write_text('humanDescription:\n  human:\n  - boneName: Hips\n    humanName: Hips\n'
                        '  armStretch: 0.75\n  legStretch: 0.25\n', encoding='utf-8')
        operator = Mock()
        load_avatar_mapping(operator, self.arm, path, fill_missing=False)
        keys = (schema.AVATAR_DESCRIPTION_KEY, schema.ARM_STRETCH_KEY, schema.LEG_STRETCH_KEY, schema.FOOT_LENGTHS_KEY)
        self.assertTrue(all(key in self.arm for key in keys))
        settings = self.arm.dotanim_settings
        rig = inspect_armature(self.arm)

        def fit(description=None):
            return calibration.calibrate_rig(rig, self.arm, {'Hips': 'Hips'}, description, None)[0]

        self.assertAlmostEqual(fit().arm_stretch, .75)
        settings.calibration_source = 'AUTO_VIRTUAL'
        self.arm[schema.FOOT_LENGTHS_KEY] = {'LeftFoot': .9}
        virtual = fit()
        self.assertAlmostEqual(virtual.arm_stretch, HumanDescription().arm_stretch)
        self.assertAlmostEqual(virtual.leg_stretch, HumanDescription().leg_stretch)
        self.assertAlmostEqual(fit(HumanDescription(arm_stretch=.3)).arm_stretch, .3)
        settings.calibration_source = 'EXTERNAL_AVATAR'
        template = self.directory / 'Rig.ht'
        write_human_template_file({'Hips': 'Hips'}, template)
        load_avatar_mapping(operator, self.arm, template, fill_missing=False)
        self.assertEqual(settings.calibration_source, 'AUTO_VIRTUAL')
        self.assertTrue(all(key not in self.arm for key in keys))
        self.assertEqual(fit(), virtual)

    def test_missing_manual_snapshot_uses_none(self):
        self.arm.dotanim_settings.calibration_source = 'MANUAL_SNAPSHOT'
        with patch.object(calibration, 'calibrate_humanoid_rig', wraps=calibration.calibrate_humanoid_rig) as solve:
            calibration.calibrate_rig(inspect_armature(self.arm), self.arm, {'Hips': 'Hips'}, None, None)
            self.assertIsNone(solve.call_args.kwargs['tpose_world_mats_unity'])

    def test_clear_one_snapshot_keeps_other_slot_synced(self):
        action = bpy.data.actions.new('Two snapshots')
        self.addCleanup(bpy.data.actions.remove, action)
        if not hasattr(action, 'slots'):
            self.skipTest('Requires native Action slots')
        first, second = (action.slots.new(id_type='OBJECT', name=name) for name in ('First', 'Second'))
        action[schema.SOURCE_FIDELITY_KEY] = {str(first.handle): 'a', str(second.handle): 'b'}
        for slot in (first, second):
            session_state.mark_action_synced(action, slot)
        self.assertTrue(clear_source_fidelity(action, first))
        self.assertEqual(session_state.refresh_action_sync_status(action, first), 'DIRTY')
        self.assertEqual(session_state.refresh_action_sync_status(action, second), 'SYNCED')

    def test_two_hud_handlers_share_manager(self):
        spec = spec_from_file_location('dotanim.platform.other_hud', gpu_hud.__file__)
        other = module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, {spec.name: other}))
        spec.loader.exec_module(other)
        other.__package__ = 'other.platform'
        area = next(area for area in context.screen.areas if area.type == 'VIEW_3D')
        region = next(region for region in area.regions if region.type == 'WINDOW')
        self.enterContext(context.temp_override(area=area, region=region))
        workspace = Mock()
        for hud in (gpu_hud, other):
            self.enterContext(patch.object(hud, 'interactive_region', return_value=region))
            self.enterContext(patch.object(hud, '_start_modal', return_value=True))
            self.addCleanup(hud.disable_overlay)
            self.assertIsNotNone(hud.enable_overlay(context, None, self.arm.session_uid, lambda _: None, tab='BODY'))
            hud.set_status_hint(workspace, hud.__package__)
        for corner in ('TOP_LEFT', 'BOTTOM_RIGHT'):
            x1, _, w1, _ = gpu_hud.hud_rect(region, 2, corner)
            x2, _, w2, _ = other.hud_rect(region, 1, corner)
            self.assertTrue(x1 + w1 <= x2 or x2 + w2 <= x1)
        workspace.reset_mock()
        gpu_hud.disable_overlay()
        workspace.status_text_set.assert_not_called()
        self.assertEqual(context.window_manager[schema.HUD_STATUS_OWNER], other.__package__)
        other.disable_overlay()
        workspace.status_text_set.assert_called_once_with(None)
        self.assertNotIn(schema.HUD_ACTIVE_PACKAGES, context.window_manager)
        self.assertNotIn(schema.HUD_STATUS_OWNER, context.window_manager)
