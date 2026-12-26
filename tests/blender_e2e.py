# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the DotAnim Blender suite and Unity path regression tests."""

import json
from pathlib import Path
from struct import pack
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_dotanim_e2e_test as base  # noqa: E402
import blender_v19_m2_planner as planner  # noqa: E402
from dotanim.core import AnimClipIR, FloatTrack, Keyframe, TransformTrack  # noqa: E402
from dotanim.core.bind_scale import parse_bind_scale_json, parse_fbx_bind_scales, parse_fbx_hierarchy  # noqa: E402
from dotanim.core.codec.yaml_bindings import make_activation_float_track  # noqa: E402
from dotanim.core.codec import parse_anim_file, write_anim_file  # noqa: E402
from dotanim.core.ir import ClipType  # noqa: E402
from dotanim.pipeline import activation_tracks, bind_scale_io, clip_metadata, service, track_codec  # noqa: E402
from dotanim.pipeline.export_planner import inspect_export_plan  # noqa: E402
from dotanim.pipeline.options import ExportOptions, ImportOptions  # noqa: E402
from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves  # noqa: E402
from dotanim.platform.blend_schema import UNITY_NAME_COUNT_KEY, UNITY_NAME_KEY  # noqa: E402
from dotanim.platform.clip_properties import CONFLICTING_BONE_PATHS, set_clip_property  # noqa: E402
from dotanim.platform.rig_inspector import (  # noqa: E402
    exact_bone_name, inspect_anim_target, inspect_armature, object_unity_name, resolve_mesh_object,
)
from dotanim.state.session_notice import get_notice  # noqa: E402
from dotanim.ui import panels  # noqa: E402

setUpModule = planner.setUpModule


class PathGuards(unittest.TestCase):
    setUp = planner.Planner.setUp
    object = base.ClipOperators.object
    import_clip = base.ClipOperators.import_clip
    key_location = base.ClipOperators.key_location
    make_face = base.ClipOperators.make_face

    def export_fixture(self, objects):
        path = self.directory / 'original.fbx'
        bpy.ops.object.select_all(action='DESELECT')
        for obj in objects:
            obj.select_set(True)
        self.scene.frame_set(1)
        bpy.context.view_layer.update()
        self.assertEqual(bpy.ops.export_scene.fbx(
            filepath=str(path), use_selection=True, add_leaf_bones=False, bake_anim=False, use_mesh_modifiers=False,
        ), {'FINISHED'})
        return path

    def import_fixture(self, path):
        before = {obj.session_uid for obj in bpy.data.objects}
        with patch.object(bind_scale_io, 'load_fbx_metadata_from_file',
                          wraps=bind_scale_io.load_fbx_metadata_from_file) as parse:
            result = bind_scale_io.import_unity_fbx_file(bpy.context, path)
            parse.assert_called_once_with(path)
        for obj in bpy.data.objects:
            if obj.session_uid in before:
                continue
            if obj.type == 'ARMATURE':
                self.addCleanup(bpy.data.armatures.remove, obj.data)
            if obj.type == 'MESH':
                self.addCleanup(bpy.data.meshes.remove, obj.data)
            self.addCleanup(bpy.data.objects.remove, obj, do_unlink=True)
        self.assertIsNone(result.capture_error)
        return result

    def duplicate_fbx(self):
        self.arm.name = 'RigA'
        outer = self.object('Wrap')
        self.arm.parent = outer
        bpy.ops.object.mode_set(mode='EDIT')
        bones = self.arm.data.edit_bones
        bones.remove(bones['Spine'])
        for side, tip, x in [('L', 'Tip', -1), ('R', 'End', 1)]:
            hair = bones.new('Hair_' + side)
            hair.parent = bones['Hips']
            hair.head, hair.tail = (x, 0, 1), (x, 0, 2)
            leaf = bones.new(tip)
            leaf.parent = hair
            leaf.head, leaf.tail = hair.tail, (x, 0, 3)
        bpy.ops.object.mode_set(mode='OBJECT')
        self.arm.pose.bones['Tip'].scale = (2, 2, 2)
        self.arm.pose.bones['End'].scale = (3, 3, 3)
        data = bpy.data.meshes.new('BodyMesh')
        self.addCleanup(bpy.data.meshes.remove, data)
        data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
        body = self.object('Body', data)
        body.parent = self.arm
        body.shape_key_add(name='Basis')
        body.shape_key_add(name='Smile').data[0].co.z = 0.5
        path = self.export_fixture([outer, self.arm, body])
        body.name = 'SourceBody'
        # Equal-length replacements preserve binary node offsets while allowing duplicate Model names.
        raw = path.read_bytes()
        for old, new in [(b'Wrap', b'Root'), (b'RigA', b'Root'), (b'End', b'Tip')]:
            marker = b'\x00\x01Model'
            self.assertIn(old + marker, raw)
            raw = raw.replace(old + marker, new + marker)
        path.write_bytes(raw)
        return path

    def new_action_export(self, arm, bone, keys=None):
        arm.animation_data_clear()
        for pose_bone in arm.pose.bones:
            pose_bone.matrix_basis.identity()
        self.key_location(arm.pose.bones[bone])
        action = arm.animation_data.action
        if keys:
            keys.animation_data_clear()
            keys.key_blocks['Smile'].keyframe_insert('value', frame=1)
        for mode in ('FCURVE', 'DEPSGRAPH'):
            options = ExportOptions(evaluation_mode=mode, include_armature_prefix=True)
            plan = inspect_export_plan(action, arm, options=options)
            output = self.directory / f'{mode}.anim'
            result = service.export_anim_file(action, arm, output, options=options, update_source_link=False)
            for messages in (plan.warnings, result.warnings):
                self.assertFalse(any('Blender may have renamed' in warning for warning in messages), messages)
            yield parse_anim_file(output)

    def test_real_rotated_parent_and_recapture(self):
        bpy.ops.object.mode_set(mode='EDIT')
        bones = self.arm.data.edit_bones
        bones.remove(bones['Spine'])
        hips = bones['Hips']
        hips.head, hips.tail = (0, 0, 0), (0, -1, 0)
        for name, x in [('Tip', -1), ('Tip.001', 1)]:
            bone = bones.new(name)
            bone.parent = hips
            bone.head, bone.tail = (x, -1, 0), (x, -2, 0)
        bpy.ops.object.mode_set(mode='OBJECT')
        path = self.export_fixture([self.arm])
        hierarchy = parse_fbx_hierarchy(path.read_bytes())
        translations = {node.name: node.lcl_translation for node in hierarchy.nodes.values()}
        arm, = self.import_fixture(path).armatures
        self.arm.name = 'Original'
        arm.name = next(node.name for node in hierarchy.nodes.values() if not node.is_limb)
        arm.data.bones['Hips'][UNITY_NAME_KEY] = 'Stale'
        arm.data[UNITY_NAME_COUNT_KEY] = 1
        bind_scale_io.apply_fbx_unity_names([arm], hierarchy)
        self.assertNotIn(UNITY_NAME_KEY, arm)
        self.assertNotIn(UNITY_NAME_KEY, arm.data.bones['Hips'])
        self.assertNotIn(UNITY_NAME_COUNT_KEY, arm.data)
        self.assertEqual(bind_scale_io.cached_unity_name_count(arm), 0)
        arm.data.bones['Tip.001'].name = 'Tip.002'
        arm.data.bones['Tip'].name = 'Tip.001'
        bpy.context.view_layer.objects.active = arm
        for mode in ('OBJECT', 'EDIT'):
            bpy.ops.object.mode_set(mode=mode)
            snapshot = bind_scale_io._snapshot(arm)
            for bone in snapshot.bones:
                if bone.name == 'Hips':
                    continue
                source = 'Tip' if bone.name == 'Tip.001' else 'Tip.001'
                self.assertGreater(bone.local_translation[0] * translations[source][0], 0)
            applied = bind_scale_io.apply_fbx_unity_names([arm], hierarchy)
            self.assertEqual(applied.bone_count, 2)
            bones = arm.data.edit_bones if mode == 'EDIT' else arm.data.bones
            self.assertEqual(bones['Tip.001'][UNITY_NAME_KEY], 'Tip')
            self.assertEqual(bones['Tip.002'][UNITY_NAME_KEY], 'Tip.001')
        bpy.ops.object.mode_set(mode='OBJECT')

    def test_sibling_skin_import(self):
        body, _ = self.make_face()
        body.parent = None
        body.name = 'Body'
        body.modifiers.new('Skin', 'ARMATURE').object = self.arm
        body.vertex_groups.new(name='Hips').add([0], 1.0, 'REPLACE')
        path = self.export_fixture([self.arm, body])
        hierarchy = parse_fbx_hierarchy(path.read_bytes())
        nodes = {node.name: node for node in hierarchy.nodes.values()}
        self.assertEqual(nodes['Body'].parent_uid, nodes[self.arm.name].parent_uid)
        arm, = self.import_fixture(path).armatures
        mesh, = inspect_armature(arm).meshes.values()
        self.assertEqual(mesh[UNITY_NAME_KEY], 'Body')

    def test_fbx_duplicate_names_roundtrip(self):
        path = self.duplicate_fbx()
        for index in range(2):
            result = self.import_fixture(path)
            arm, = result.armatures
            body, = inspect_armature(arm).meshes.values()
            self.assertEqual(body.name, 'Body.001' if index else 'Body')
            self.assertEqual(result.unity_name_object_count, 3 if index else 1)
            for obj in (arm, arm.parent, body):
                expected = 'Body' if obj == body else 'Root'
                self.assertEqual(object_unity_name(obj), expected)
                self.assertEqual(UNITY_NAME_KEY in obj, obj.name != expected)
            self.assertEqual(result.unity_name_bone_count, 1)
            self.assertEqual(arm.data.bones['Tip.001'][UNITY_NAME_KEY], 'Tip')
            self.assertEqual(arm.data[UNITY_NAME_COUNT_KEY], 1)
            for leaf in ('Tip', 'Tip.001'):
                factor = 2 if arm.data.bones[leaf].parent.name == 'Hair_L' else 3
                self.assertAlmostEqual(bind_scale_io.read_bone_bind_scale(arm, leaf)[0], factor, places=4)
        rig = inspect_armature(arm)
        self.assertEqual(rig.armature_name, arm.name)
        self.assertEqual(rig.unity_armature_name, 'Root')
        self.assertEqual(resolve_mesh_object(rig, 'body'), body)
        candidates = activation_tracks.activation_target_objects(arm, rig)
        self.assertEqual(candidates['Body'], body)
        for prefix in ('Root', arm.name, 'Armature'):
            self.assertEqual(activation_tracks.resolve_activation_object(arm, rig, prefix + '/Body'), body)
        paths = ['Root/Hips/Hair_L/Tip', 'Root/Hips/Hair_R/Tip']
        clip = AnimClipIR('Tips', sample_rate=24, transform_tracks=[
            TransformTrack(name, scale=tuple([Keyframe(0, value)] for _ in range(3)))
            for name, value in zip(paths, (4, 9), strict=True)
        ], float_tracks=[FloatTrack('Body', 'blendShape.Smile', 137, [Keyframe(0, 75)])])
        write_anim_file(clip, self.source)
        first_smile = bpy.data.objects['Body'].data.shape_keys.key_blocks['Smile']
        original_value = first_smile.value
        imported = service.import_anim_file(self.source, arm, scene_fps=24, options=ImportOptions())
        self.assertEqual((imported.bone_count, imported.blendshape_count), (2, 1), imported.warnings)
        self.scene.frame_set(1)
        keys = body.data.shape_keys
        self.assertAlmostEqual(keys.key_blocks['Smile'].value, .75, places=4)
        self.assertAlmostEqual(first_smile.value, original_value)
        for side, factor in [('L', 2), ('R', 3)]:
            leaf, = arm.pose.bones['Hair_' + side].children
            self.assertAlmostEqual(leaf.scale.x, factor, places=4)
        output = self.directory / 'roundtrip.anim'
        service.export_anim_file(imported.action, arm, output, options=ExportOptions(), update_source_link=False)
        restored = parse_anim_file(output)
        self.assertCountEqual([t.path for t in restored.transform_tracks], paths)
        self.assertEqual([t.path for t in restored.float_tracks], ['Body'])
        right, = arm.pose.bones['Hair_R'].children
        for exported in self.new_action_export(arm, right.name, keys):
            self.assertEqual([t.path for t in exported.transform_tracks], [paths[1]])
            self.assertEqual([(t.path, t.attribute) for t in exported.float_tracks], [('Body', 'blendShape.Smile')])

    def test_capture_edit_clear_and_cached_draw(self):
        path = self.duplicate_fbx()
        self.object('Body')
        arm, = self.import_fixture(path).armatures
        self.assertEqual(bpy.ops.dotanim.clear_unity_names(), {'FINISHED'})
        self.assertNotIn(UNITY_NAME_KEY, bpy.data.objects['Body.001'])
        self.assertNotIn(UNITY_NAME_KEY, arm.data.bones['Tip.001'])
        self.assertEqual(bind_scale_io.cached_unity_name_count(arm), 0)
        self.assertEqual(bpy.ops.dotanim.edit_unity_name(unity_name='Custom'), {'FINISHED'})
        self.assertEqual(object_unity_name(arm), 'Custom')
        self.assertEqual(bpy.ops.dotanim.edit_unity_name(clear_override=True), {'FINISHED'})
        self.assertNotIn(UNITY_NAME_KEY, arm)
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            self.assertEqual(bpy.ops.dotanim.capture_fbx_names(filepath=str(path)), {'FINISHED'})
            self.assertEqual(arm.data.edit_bones['Tip.001'][UNITY_NAME_KEY], 'Tip')
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        self.assertEqual(bpy.data.objects['Body.001'][UNITY_NAME_KEY], 'Body')
        self.assertEqual(object_unity_name(arm), 'Root')
        self.assertEqual(arm.data.bones['Tip.001'][UNITY_NAME_KEY], 'Tip')
        bind_scale_io.clear_unity_name_cache()
        proxy = SimpleNamespace(get=arm.get, is_property_set=lambda key: False, is_editable=True,
                                data=SimpleNamespace(session_uid=arm.data.session_uid, get=arm.data.get))
        panel = SimpleNamespace(layout=base.RecordingLayout())
        with patch.object(panels, 'active_armature', return_value=proxy):
            panels.DOTANIM_PT_rig_setup.draw(panel, bpy.context)
        self.assertIn('1 bones', panel.layout.labels)
        for name in ('clear_unity_names', 'edit_unity_name', 'capture_fbx_names'):
            self.assertIn('dotanim.' + name, panel.layout.operators)

    def test_synthetic_wrapper_export(self):
        path = self.export_fixture([self.arm])
        nodes = parse_fbx_hierarchy(path.read_bytes()).nodes
        hips, = [node for node in nodes.values() if node.name == 'Hips']
        # Reparent the skeleton to the FBX scene root, leaving a standalone Null.
        connection = b'OO' + pack('<cqc', b'L', hips.uid, b'L')
        raw = path.read_bytes()
        self.assertIn(connection + pack('<q', hips.parent_uid), raw)
        path.write_bytes(raw.replace(connection + pack('<q', hips.parent_uid), connection + pack('<q', 0)))
        self.object('Armature')
        arm, = self.import_fixture(path).armatures
        self.assertEqual(arm.name, 'Armature.001')
        self.assertEqual(arm[UNITY_NAME_KEY], '')
        for exported in self.new_action_export(arm, 'Spine'):
            self.assertEqual([t.path for t in exported.transform_tracks], ['Hips/Spine'])

    def test_object_only_capture_and_duplicate_safety(self):
        root = self.object('Group')
        child = self.object('Prop')
        child.parent = root
        path = self.export_fixture([root, child])
        result = self.import_fixture(path)
        self.assertEqual(result.armatures, ())
        self.assertEqual(result.unity_name_object_count, 2)
        target = bpy.data.objects['Group.001']
        bpy.context.view_layer.objects.active = target
        self.assertEqual(bpy.ops.dotanim.clear_unity_names(), {'FINISHED'})
        self.assertEqual(bpy.ops.dotanim.capture_fbx_names(filepath=str(path)), {'FINISHED'})
        self.assertIn('Prop', inspect_anim_target(target).objects)
        duplicate = target.children[0].copy()
        self.scene.collection.objects.link(duplicate)
        self.addCleanup(bpy.data.objects.remove, duplicate, do_unlink=True)
        with self.assertWarnsRegex(UserWarning, 'Duplicate Unity'):
            rig = inspect_anim_target(target)
        self.assertEqual(set(rig.objects.values()), {target, *target.children})
        self.assertIn(duplicate.name, rig.objects)
        bpy.context.view_layer.objects.active = self.arm
        self.arm.data.bones['Hips'][UNITY_NAME_KEY] = 'Root'
        bpy.ops.object.mode_set(mode='EDIT')
        bones = self.arm.data.edit_bones
        other = bones.new('Spine.001')
        other.head, other.tail, other.parent = (0, 0, 1), (1, 0, 2), bones['Hips']
        other[UNITY_NAME_KEY] = 'Spine'
        bpy.ops.object.mode_set(mode='OBJECT')
        with self.assertWarns(UserWarning):
            self.assertEqual(len(inspect_armature(self.arm).path_to_bone), 3)

    def test_bind_scale_duplicate_siblings_edit_and_object(self):
        bpy.ops.object.mode_set(mode='EDIT')
        bones = self.arm.data.edit_bones
        other = bones.new('Spine.001')
        other.head, other.tail, other.parent = (0, 0, 1), (1, 0, 2), bones['Hips']
        other[UNITY_NAME_KEY] = 'Spine'
        table = parse_bind_scale_json(json.dumps({'Spine': [2, 1, 1], 'Spine.001': [3, 1, 1]}))
        for mode in ('EDIT', 'OBJECT'):
            bpy.ops.object.mode_set(mode=mode)
            with self.assertWarns(UserWarning):
                self.assertEqual(bind_scale_io.apply_bind_scale_table(self.arm, table, clear_existing=True), 2)
            self.assertEqual(bind_scale_io.read_bone_bind_scale(self.arm, 'Spine.001'), (3, 1, 1))
            self.assertEqual(bind_scale_io.read_bone_bind_scale(self.arm, 'Spine'), (2, 1, 1))

    def test_optional_armature_and_bone_name_namespace(self):
        self.arm.parent = self.object('Model')
        self.arm[UNITY_NAME_KEY] = ''
        self.arm.data.bones['Hips'].name = 'Arm'
        self.arm.data.bones['Spine'].name = 'Tip'
        bpy.ops.object.mode_set(mode='EDIT')
        bone = self.arm.data.edit_bones.new('Tip.001')
        bone.head, bone.tail = (1, 0, 0), (1, 0, 1)
        bone[UNITY_NAME_KEY] = 'Tip'
        bpy.ops.object.mode_set(mode='OBJECT')
        rig = inspect_armature(self.arm)
        self.assertEqual(exact_bone_name(rig, 'Model/Tip'), 'Tip.001')
        self.assertEqual(exact_bone_name(rig, 'Model/' + self.arm.name + '/Tip'), 'Tip.001')
        for key in ('Tip', 'Arm/Tip'):
            paths = clip_metadata._resolve_imported_paths({key: 'Arm/Tip'}, rig)
            self.assertNotIn('Tip', paths)
        tracks = [self.scale_track('Arm/Tip', 2), self.scale_track('Tip', 7)]
        self.import_clip(AnimClipIR('Alias', transform_tracks=tracks))
        action = self.arm.animation_data.action
        service.quick_reexport_action(action, self.arm, options=ExportOptions())
        self.assert_scales({'Arm/Tip': 2, 'Tip': 7})
        set_clip_property(action, active_action_slot(self.arm), CONFLICTING_BONE_PATHS,
                          json.dumps({'Tip': 'Arm/Tip', 'Tip.001': 'Arm/Tip'}))
        plan = inspect_export_plan(action, self.arm, self.source, options=ExportOptions(preserve_imported_paths=True))
        self.assertIn('Conflicting authored Unity path: Arm/Tip', plan.all_blocked_sections)
        with self.assertRaises(service.ExportBlockedError):
            service.quick_reexport_action(action, self.arm, options=ExportOptions())
        self.assert_scales({'Arm/Tip': 2, 'Tip': 7})

    @staticmethod
    def scale_track(path, value):
        return TransformTrack(path, scale=tuple([Keyframe(0, value)] for _ in range(3)))

    def assert_scales(self, expected):
        tracks = parse_anim_file(self.source).transform_tracks
        self.assertEqual(len(tracks), len(expected))
        self.assertEqual({track.path: round(track.scale[0][0].value, 4) for track in tracks}, expected)

    def import_target(self, target, clip, **kwargs):
        write_anim_file(clip, self.source)
        return service.import_anim_file(self.source, target, scene_fps=24, options=ImportOptions(**kwargs)).action

    def assert_blocked(self, action, target, options, message):
        original = self.source.read_bytes()
        plan = inspect_export_plan(action, target, self.source, options=options)
        self.assertIn(message, plan.all_blocked_sections)
        with self.assertRaises(service.ExportBlockedError) as error:
            service.export_anim_file(action, target, self.source, options=options)
        self.assertEqual(error.exception.plan.all_blocked_sections, plan.all_blocked_sections)
        self.assertEqual(self.source.read_bytes(), original)

    def test_shape_passthrough_collision_and_live_action(self):
        clip = AnimClipIR('ShapeConflict', transform_tracks=[self.scale_track('Hips', 2)], float_tracks=[
            FloatTrack('Face', 'blendShape.Smile', 137, [Keyframe(0, 75)]),
        ])
        action = self.import_target(self.arm, clip)
        mesh, smile = self.make_face()
        mesh.name = 'NewMesh'
        mesh[UNITY_NAME_KEY] = 'Face'
        smile.keyframe_insert('value', frame=1)
        keys = mesh.data.shape_keys
        self.assertNotEqual(keys.animation_data.action, action)
        for mode in ('FCURVE', 'DEPSGRAPH'):
            if mode == 'DEPSGRAPH':
                curve, = iter_slot_fcurves(keys.animation_data.action, active_action_slot(keys))
                curve.modifiers.new('GENERATOR')
            for preserve in (True, False):
                options = ExportOptions(evaluation_mode=mode, preserve_imported_paths=preserve)
                self.assert_blocked(action, self.arm, options, 'Conflicting passthrough BlendShape: Face (blendShape.Smile)')
            with self.assertRaisesRegex(service.ExportBlockedError, 'Conflicting passthrough BlendShape'):
                service.quick_reexport_action(action, self.arm, options=options)
        options = ExportOptions(include_live_shapekeys=False, preserve_imported_paths=True)
        self.assertFalse(inspect_export_plan(action, self.arm, self.source, options=options).blockers)

    def test_activation_ownership_after_unity_name_swap(self):
        root = self.object('Container')
        children = {name: self.object('Obj' + name) for name in ('X', 'Y')}
        for name, obj in children.items():
            obj.parent = root
            obj[UNITY_NAME_KEY] = name
        tracks = [make_activation_float_track(name, [(0, i), (1, 1-i)]) for i, name in enumerate(children)]
        action = self.import_target(root, AnimClipIR('Swap', float_tracks=tracks), include_activation_tracks=True)
        slot = active_action_slot(root)
        children['X'][UNITY_NAME_KEY], children['Y'][UNITY_NAME_KEY] = 'Y', 'X'
        owners = activation_tracks.activation_bound_objects(action, slot, root, inspect_anim_target(root))
        self.assertEqual(owners, children)
        options = ExportOptions(include_activation_tracks=True)
        self.assertFalse(inspect_export_plan(action, root, self.source, options=options).blockers)
        service.quick_reexport_action(action, root, options=options)
        restored = parse_anim_file(self.source).float_tracks
        self.assertEqual({t.path: [k.value for k in t.keyframes] for t in restored}, {'X': [0, 1], 'Y': [1, 0]})
        records = activation_tracks.read_activation_bindings(action, slot)
        if records[1]['slot_key']:
            records[1]['slot_key'] = '99999999'
            set_clip_property(action, slot, activation_tracks.ACTIVATION_PATHS, json.dumps(records))
            plan = inspect_export_plan(action, root, self.source, options=options)
            self.assertIn('Conflicting activation ownership: Y', plan.all_blocked_sections)
        records[1].update(slot_key=records[0]['slot_key'], object=records[0]['object'])
        set_clip_property(action, slot, activation_tracks.ACTIVATION_PATHS, json.dumps(records))
        plan = inspect_export_plan(action, root, self.source, options=options)
        self.assertIn('Conflicting activation ownership: Y', plan.all_blocked_sections)
        with self.assertRaisesRegex(service.ExportBlockedError, 'Conflicting activation ownership'):
            service.quick_reexport_action(action, root, options=options)

    def test_armature_prefix_cannot_shadow_relative_bone(self):
        self.arm.name = 'Rig'
        self.arm.data.bones['Hips'].name = 'Rig'
        self.arm.data.bones['Spine'].name = 'Tip.001'
        self.arm.data.bones['Tip.001'][UNITY_NAME_KEY] = 'Tip'
        bpy.ops.object.mode_set(mode='EDIT')
        tip = self.arm.data.edit_bones.new('Tip')
        tip.head, tip.tail = (1, 0, 0), (1, 0, 1)
        bpy.ops.object.mode_set(mode='OBJECT')
        action = self.import_target(self.arm, AnimClipIR('Prefix', transform_tracks=[self.scale_track('Tip', 3)]))
        for mode in ('FCURVE', 'DEPSGRAPH'):
            options = ExportOptions(evaluation_mode=mode, include_armature_prefix=True)
            self.assert_blocked(action, self.arm, options, 'Conflicting authored Unity path: Rig/Tip')
            service.quick_reexport_action(action, self.arm, options=options)
            self.assert_scales({'Tip': 3})

    def test_repeated_publication_after_bone_swap(self):
        bpy.ops.object.mode_set(mode='EDIT')
        tip = self.arm.data.edit_bones.new('Tip')
        tip.head, tip.tail = (1, 0, 0), (1, 0, 1)
        bpy.ops.object.mode_set(mode='OBJECT')
        expected = {'Hips': 2, 'Tip': 7}
        tracks = [self.scale_track(path, value) for path, value in expected.items()]
        action = self.import_target(self.arm, AnimClipIR('SwapBones', transform_tracks=tracks))
        self.arm.data.bones['Hips'][UNITY_NAME_KEY] = 'Tip'
        self.arm.data.bones['Tip'][UNITY_NAME_KEY] = 'Hips'
        for prefix in (True, False):
            for mode in ('FCURVE', 'DEPSGRAPH'):
                options = ExportOptions(include_armature_prefix=prefix, evaluation_mode=mode, preserve_imported_paths=True)
                publications = []
                for _ in range(2):
                    self.assertFalse(inspect_export_plan(action, self.arm, self.source, options=options).blockers)
                    service.quick_reexport_action(action, self.arm, options=options)
                    self.assert_scales(expected)
                    publications.append(self.source.read_bytes())
                self.assertEqual(*publications)

    def test_scalar_transform_conflicts_only_with_same_field(self):
        root = self.object('Container')
        scalar = FloatTrack('Other', 'm_LocalScale.x', 4, [Keyframe(0, 7)])
        clip = AnimClipIR('Scalar', transform_tracks=[self.scale_track('', 2)], float_tracks=[scalar])
        action = self.import_target(root, clip)
        child = self.object('Other')
        child.parent = root
        self.key_location(child)
        self.assertFalse(inspect_export_plan(action, root, self.source).blockers)
        child.scale.x = 3
        child.keyframe_insert('scale', frame=1)
        for mode in ('FCURVE', 'DEPSGRAPH'):
            options = ExportOptions(evaluation_mode=mode)
            self.assert_blocked(action, root, options, 'Conflicting passthrough transform: Other')
            output = self.directory / f'{mode}.anim'
            result = service.export_anim_file(action, root, output, options=options, update_source_link=False)
            self.assertTrue(any('Conflicting passthrough transform' in w for w in result.warnings))
            self.assertFalse(parse_anim_file(output).float_tracks)

    def test_retroactive_multirig_capture(self):
        self.arm.name = 'RigA'
        self.arm.data.bones['Spine'].name = 'Tip.001'
        data = b'''
        Model: 1, "Model::RigA", "Null" {}
        Model: 2, "Model::Hips", "LimbNode" {}
        Model: 3, "Model::Tip", "LimbNode" { P: "Lcl Scaling", "", "", "", 2,1,1 }
        Model: 4, "Model::RigB", "Null" {}
        Model: 5, "Model::Hips", "LimbNode" {}
        Model: 6, "Model::Tip.001", "LimbNode" { P: "Lcl Scaling", "", "", "", 7,1,1 }
        C: "OO",2,1 C: "OO",3,2 C: "OO",5,4 C: "OO",6,5
        '''
        bind_scale_io.apply_fbx_unity_names([self.arm], parse_fbx_hierarchy(data))
        self.assertEqual(object_unity_name(self.arm), 'RigA')
        self.assertEqual(self.arm.data.bones['Tip.001'][UNITY_NAME_KEY], 'Tip')
        bind_scale_io.apply_bind_scale_table(self.arm, parse_fbx_bind_scales(data))
        self.assertEqual(bind_scale_io.read_bone_bind_scale(self.arm, 'Tip.001'), (2, 1, 1))

    def test_exact_mesh_reserves_shared_shape(self):
        mesh, smile = self.make_face()
        mesh.name = 'Face.001'
        mesh[UNITY_NAME_KEY] = 'Face'
        tracks = [FloatTrack(path, 'blendShape.Smile', 137, [Keyframe(0, value)])
                  for path, value in [('Foreign/Face', 15), ('Face', 80)]]
        action = self.import_target(self.arm, AnimClipIR('Exact', float_tracks=tracks))
        self.scene.frame_set(1)
        self.assertAlmostEqual(smile.value, .8, places=5)
        service.quick_reexport_action(action, self.arm, options=ExportOptions())
        restored = parse_anim_file(self.source).float_tracks
        self.assertEqual({t.path: round(t.keyframes[0].value) for t in restored}, {'Face': 80, 'Foreign/Face': 15})

    def test_mesh_rename_keeps_shape_and_transform_together(self):
        root = self.object('Container')
        mesh, _ = self.make_face()
        mesh.parent = root
        mesh[UNITY_NAME_KEY] = 'Prop2'
        clip = AnimClipIR('RenameMesh', transform_tracks=[self.scale_track('Prop2', 2)], float_tracks=[
            FloatTrack('Prop2', 'blendShape.Smile', 137, [Keyframe(0, 75)]),
        ])
        action = self.import_target(root, clip)
        mesh[UNITY_NAME_KEY] = 'NewProp'
        for mode in ('FCURVE', 'DEPSGRAPH'):
            if mode == 'DEPSGRAPH':
                keys = mesh.data.shape_keys
                curve, = iter_slot_fcurves(keys.animation_data.action, active_action_slot(keys))
                curve.modifiers.new('GENERATOR')
            for preserve, expected in [(False, 'NewProp'), (True, 'Prop2')]:
                options = ExportOptions(evaluation_mode=mode, preserve_imported_paths=preserve)
                self.assertFalse(inspect_export_plan(action, root, self.source, options=options).blockers)
                output = self.directory / f'{mode}{preserve}.anim'
                service.export_anim_file(action, root, output, options=options, update_source_link=False)
                restored = parse_anim_file(output)
                self.assertEqual([t.path for t in restored.transform_tracks], [expected])
                self.assertEqual([t.path for t in restored.float_tracks], [expected])
        service.export_anim_file(action, root, self.source, options=ExportOptions())
        published = parse_anim_file(self.source)
        self.assertEqual([t.path for t in published.transform_tracks], ['NewProp'])
        self.assertEqual([t.path for t in published.float_tracks], ['NewProp'])

    def test_foreign_shape_alias_survives_mesh_rename(self):
        root = self.object('Container')
        mesh, _ = self.make_face()
        mesh.parent = root
        clip = AnimClipIR('Alias', transform_tracks=[self.scale_track('Face', 2)], float_tracks=[
            FloatTrack('Foreign/Face', 'blendShape.Smile', 137, [Keyframe(0, 75)]),
        ])
        action = self.import_target(root, clip)
        mesh[UNITY_NAME_KEY] = 'NewFace'
        output = self.directory / 'alias.anim'
        service.export_anim_file(action, root, output, options=ExportOptions(), update_source_link=False)
        restored = parse_anim_file(output)
        self.assertEqual([t.path for t in restored.transform_tracks], ['NewFace'])
        self.assertEqual([t.path for t in restored.float_tracks], ['Foreign/Face'])

    def test_unity_name_validation(self):
        self.arm[UNITY_NAME_KEY] = 'Safe'
        for bad in ('A/B', r'A\B', 'A\nB', 'A\x1fB', 'A\x7fB'):
            with self.assertRaisesRegex(RuntimeError, 'Unity name cannot contain'):
                bpy.ops.dotanim.edit_unity_name(unity_name=bad)
            self.assertEqual(object_unity_name(self.arm), 'Safe')
        self.assertEqual(bpy.ops.dotanim.edit_unity_name(unity_name=''), {'FINISHED'})
        self.assertEqual(object_unity_name(self.arm), '')

    def test_promoted_wrapper_siblings_and_shadow_guard(self):
        root = self.object('Character')
        self.arm.parent = root
        self.arm[UNITY_NAME_KEY] = ''
        mesh, _ = self.make_face()
        mesh.name = 'Body'
        spine = self.object('Spine')
        spine.parent = self.arm
        rig = inspect_anim_target(root)
        self.assertEqual(rig.objects, {'': root, 'Body': mesh, 'Spine': spine})
        self.assertEqual(rig.mesh_paths[mesh.name], 'Body')
        self.assertIsNone(rig.object_path('Hips/Spine', transform=True))
        direct = self.object('Direct')
        direct.parent = root
        direct[UNITY_NAME_KEY] = 'Body'
        with self.assertWarnsRegex(UserWarning, 'Duplicate Unity'):
            rig = inspect_anim_target(root)
        self.assertEqual(rig.objects, {'': root, 'Body': mesh, 'Spine': spine, 'Direct': direct})

    def test_renamed_bound_slot_preserves_unmatched_transform(self):
        root = self.object('Container')
        prop = self.object('Prop')
        prop.parent = root
        for source in ('Prop', 'Wrapper/Prop'):
            tracks = [self.scale_track(source, 2), self.scale_track('Other', 7)]
            name = 'Rename' if source == 'Prop' else 'RenameAlias'
            self.source = self.directory / f'{name}.anim'
            write_anim_file(AnimClipIR(name, transform_tracks=tracks), self.source)
            action = service.import_anim_file(self.source, root, scene_fps=24, options=ImportOptions()).action
            if source == 'Prop':
                # Legacy clips recorded only non-identical aliases.
                set_clip_property(action, active_action_slot(root), CONFLICTING_BONE_PATHS, None)
            prop[UNITY_NAME_KEY] = 'Other'
            original = self.source.read_bytes()
            plan = inspect_export_plan(action, root, self.source)
            self.assertIn('Conflicting passthrough transform: Other', plan.all_blocked_sections)
            with self.assertRaises(service.ExportBlockedError) as error:
                service.export_anim_file(action, root, self.source, options=ExportOptions())
            self.assertEqual(plan.all_blocked_sections, error.exception.plan.all_blocked_sections)
            self.assertEqual(self.source.read_bytes(), original)
            for mode in ('FCURVE', 'DEPSGRAPH'):
                options = ExportOptions(evaluation_mode=mode, preserve_imported_paths=True)
                self.assertFalse(inspect_export_plan(action, root, self.source, options=options).blockers)
                service.quick_reexport_action(action, root, options=options)
                self.assert_scales({source: 2, 'Other': 7})
            del prop[UNITY_NAME_KEY]

    def test_unbound_new_track_cannot_replace_a_passthrough(self):
        root = self.object('Container')
        tracks = [self.scale_track('', 2), self.scale_track('Other', 7)]
        write_anim_file(AnimClipIR('NewTrack', transform_tracks=tracks), self.source)
        action = service.import_anim_file(self.source, root, scene_fps=24, options=ImportOptions()).action
        other = self.object('Other')
        other.parent = root
        self.key_location(other)
        self.assertFalse(inspect_export_plan(action, root, self.source).blockers)
        service.quick_reexport_action(action, root, options=ExportOptions())
        merged, = [t for t in parse_anim_file(self.source).transform_tracks if t.path == 'Other']
        self.assertIsNotNone(merged.position)
        self.assertEqual(merged.scale[0][0].value, 7)
        other.scale.x = 3
        other.keyframe_insert('scale', frame=1)
        for preserve in (True, False):
            options = ExportOptions(preserve_imported_paths=preserve)
            plan = inspect_export_plan(action, root, self.source, options=options)
            self.assertIn('Conflicting passthrough transform: Other', plan.all_blocked_sections)
            with self.assertRaises(service.ExportBlockedError):
                service.export_anim_file(action, root, self.source, options=options)
            self.assert_scales({'': 2, 'Other': 7})

    def test_bone_unity_name_collision(self):
        tracks = [self.scale_track('Hips/Spine', 2), self.scale_track('Hips/Other', 7)]
        self.import_clip(AnimClipIR('BoneRename', transform_tracks=tracks))
        action = self.arm.animation_data.action
        self.arm.data.bones['Spine'][UNITY_NAME_KEY] = 'Other'
        options = ExportOptions(include_armature_prefix=False)
        self.assertTrue(inspect_export_plan(action, self.arm, self.source, options=options).blockers)
        with self.assertRaises(service.ExportBlockedError):
            service.export_anim_file(action, self.arm, self.source, options=options)
        service.quick_reexport_action(action, self.arm, options=options)
        self.assert_scales({'Hips/Spine': 2, 'Hips/Other': 7})

    def test_ancestor_binding_and_exact_reservation(self):
        self.arm.parent = self.object('Model')
        self.arm.parent.parent = self.object('CharRoot')
        self.arm.name = 'Root_G'
        rig = inspect_armature(self.arm)
        path = 'CharRoot/Model/Root_G/Hips/Spine'
        for exact in (path, 'Hips/Spine', 'Armature/Hips/Spine'):
            scalar = FloatTrack(exact, 'm_LocalScale.x', 4, [Keyframe(0, 2)])
            for fallback in ('Spine', 'Foreign/Hips/Spine'):
                alias = TransformTrack(fallback, scale=tuple([Keyframe(0, 3)] for _ in range(3)))
                clip = AnimClipIR('Reserve', transform_tracks=[alias], float_tracks=[scalar])
                unmatched = []
                with self.assertWarnsRegex(UserWarning, 'conflicting transform'):
                    tracks, paths, _, _ = track_codec._bind_extra_transforms(clip, rig, True, set(), set(), unmatched)
                self.assertEqual(paths, {'Spine': exact})
                self.assertEqual(tracks['Spine'].scale[0][0].value, 2)
                self.assertEqual(unmatched, [alias])
        table = parse_bind_scale_json(json.dumps({path: [2, 3, 4], 'Other/Model/Root_G/Hips/Spine': [4, 5, 6]}))
        self.assertEqual(bind_scale_io.apply_bind_scale_table(self.arm, table), 1)
        self.assertEqual(bind_scale_io.read_rig_bind_scales(self.arm)['Spine'], (2, 3, 4))

    def check_notice(self, root):
        notice = get_notice()
        self.assertEqual(notice.actions, ('SELECT_OBJECT',))
        self.assertEqual(notice.target_uid, self.arm.session_uid)
        layout = base.RecordingLayout()
        panels._draw_notice(layout, bpy.context)
        self.assertIn('dotanim.select_notice_target', layout.operators)
        self.assertEqual(bpy.context.active_object, root)
        if root.type == 'MESH':
            bpy.ops.object.mode_set(mode='EDIT')
        self.assertEqual(bpy.ops.dotanim.select_notice_target(target_uid=notice.target_uid), {'FINISHED'})
        self.assertEqual(bpy.context.active_object, self.arm)
        self.assertTrue(self.arm.select_get())
        self.assertIsNone(get_notice())

    def test_humanoid_container(self):
        clip = AnimClipIR('Human', ClipType.HUMANOID, 24, float_tracks=[
            FloatTrack('', 'RootT.y', 95, [Keyframe(0, 1)]),
        ])
        write_anim_file(clip, self.source)
        mesh = bpy.data.meshes.new('Container')
        self.addCleanup(bpy.data.meshes.remove, mesh)
        for root in (self.object('EmptyContainer'), self.object('MeshContainer', mesh)):
            self.arm.parent = root
            root.select_set(True)
            bpy.context.view_layer.objects.active = root
            with self.assertRaisesRegex(ValueError, self.arm.name) as raised:
                service.import_anim_file(self.source, root, scene_fps=24, options=ImportOptions())
            self.assertEqual(raised.exception.suggested_armature_uid, self.arm.session_uid)
            with self.assertRaisesRegex(RuntimeError, self.arm.name):
                bpy.ops.dotanim.import_clip(filepath=str(self.source))
            self.check_notice(root)

    def test_generic_container_and_unrelated_mesh(self):
        root = self.object('Container')
        self.arm.parent = root
        mesh, _ = self.make_face()
        mesh.name = 'Spine'
        mesh.parent = root
        bpy.context.view_layer.objects.active = root
        path = f'{self.arm.name}/Hips/Spine'
        scale = tuple([Keyframe(0, 2)] for _ in range(3))
        clip = AnimClipIR('Generic', transform_tracks=[TransformTrack(path, scale=scale)])
        write_anim_file(clip, self.source)
        result = service.import_anim_file(self.source, root, scene_fps=24, options=ImportOptions())
        self.assertEqual(result.suggested_armature_uid, self.arm.session_uid)
        self.assertEqual(result.suggested_armature_name, self.arm.name)
        self.assertTrue(any('child Armature' in warning for warning in result.warnings))
        self.assertEqual(root.animation_data.action, result.action)
        self.assertIsNone(self.arm.animation_data)
        self.assertIsNone(mesh.animation_data)
        self.import_clip(clip)
        self.check_notice(root)
        clip.transform_tracks[0].path = mesh.name
        write_anim_file(clip, self.source)
        result = service.import_anim_file(self.source, root, scene_fps=24, options=ImportOptions())
        self.assertIsNone(result.suggested_armature_uid)
        self.assertIsNotNone(mesh.animation_data.action)

    def test_bone_leaf_fallback_guard_and_exact_object(self):
        root = self.object('Container')
        self.arm.parent = root
        mesh, _ = self.make_face()
        mesh.parent = root
        empty = self.object('Unrelated')
        empty.parent = root
        for obj, path in [(mesh, 'Hips/Spine'), (empty, 'Rig/Hips/Spine'), (mesh, 'Rig/Hips/Spine')]:
            obj.name = 'Spine'
            if obj == mesh and path.startswith('Rig/'):
                self.arm.data.bones['Spine'].name = 'Spine.001'
                self.arm.data.bones['Spine.001'][UNITY_NAME_KEY] = 'Spine'
            rig = inspect_anim_target(root)
            self.assertIsNone(rig.object_path(path, transform=True))
            self.assertEqual(rig.object_path('Spine', transform=True), 'Spine')
            self.assertEqual(rig.object_path(path), 'Spine')
            write_anim_file(AnimClipIR('Guard', transform_tracks=[self.scale_track(path, 3)]), self.source)
            result = service.import_anim_file(self.source, root, scene_fps=24, options=ImportOptions())
            self.assertEqual(result.suggested_armature_uid, self.arm.session_uid)
            self.assertIsNone(obj.animation_data)
            obj.name = 'Unused'
        mesh.parent = self.object('Hips')
        mesh.parent.parent = root
        mesh.name = 'Spine'
        self.assertEqual(inspect_anim_target(root).object_path('Hips/Spine', transform=True), 'Hips/Spine')

    def test_shared_mesh_names_and_child_only_clear(self):
        self.object('Body')
        self.key_location(self.spine)
        action = self.arm.animation_data.action
        meshes = {}
        for name in ('Body.001', 'Body.002'):
            mesh, smile = self.make_face()
            mesh.name = name
            mesh[UNITY_NAME_KEY] = 'Body'
            smile.keyframe_insert('value', frame=1)
            meshes[name] = mesh
        layout = base.RecordingLayout()
        panels._draw_unity_names(layout, self.arm, armature=True)
        self.assertIn('dotanim.clear_unity_names', layout.operators)
        with self.assertWarnsRegex(UserWarning, 'Duplicate Unity'):
            rig = inspect_armature(self.arm)
            candidates = activation_tracks.activation_target_objects(self.arm, rig)
        self.assertNotIn('Body', candidates)
        for name, mesh in meshes.items():
            self.assertEqual(candidates[name], mesh)
            self.assertEqual(resolve_mesh_object(rig, name), mesh)
        for mode in ('FCURVE', 'DEPSGRAPH'):
            if mode == 'DEPSGRAPH':
                # Force the visual shape encoder as well as the direct F-Curve encoder.
                for mesh in meshes.values():
                    keys = mesh.data.shape_keys
                    curve, = iter_slot_fcurves(keys.animation_data.action, active_action_slot(keys))
                    modifier = curve.modifiers.new('GENERATOR')
                    modifier.use_additive = True
                    modifier.coefficients = (0, 0)
            with self.assertWarnsRegex(UserWarning, 'Duplicate Unity'):
                self.check_risks(action, self.arm, list(meshes), evaluation_mode=mode)
            output = self.directory / ('export0.anim' if mode == 'FCURVE' else 'export1.anim')
            self.assertCountEqual([(t.path, t.attribute) for t in parse_anim_file(output).float_tracks],
                                  [(name, 'blendShape.Smile') for name in meshes])

    def test_scalar_multiple_candidates(self):
        root = self.object('Container')
        self.arm.parent = root
        other = self.object('SecondRig', self.arm.data)
        other.parent = root
        clip = AnimClipIR('Generic', float_tracks=[FloatTrack('Hips/Spine', 'm_LocalScale.x', 4, [Keyframe(0, 2)])])
        write_anim_file(clip, self.source)
        result = service.import_anim_file(self.source, root, scene_fps=24, options=ImportOptions())
        self.assertIsNone(result.suggested_armature_uid)
        self.assertTrue(any(self.arm.name in msg and other.name in msg for msg in result.warnings))

    def check_risks(self, action, target, expected, **kwargs):
        options = ExportOptions(**kwargs)
        plan = inspect_export_plan(action, target, options=options)
        index = len(list(self.directory.glob('export*.anim')))
        output = self.directory / f'export{index}.anim'
        result = service.export_anim_file(action, target, output, options=options, update_source_link=False)
        for messages in (plan.warnings, result.warnings):
            risks = [message for message in messages if 'Blender may have renamed' in message]
            self.assertEqual(len(risks), int(bool(expected)), messages)
            if expected:
                self.assertEqual(set(risks[0].split(': ')[1].split(', ')), set(expected))

    def test_planned_and_emitted_paths(self):
        self.object('Root')
        self.arm.name = 'Root.001'
        self.key_location(self.spine)
        action = self.arm.animation_data.action
        self.check_risks(action, self.arm, ['Root.001'])
        self.check_risks(action, self.arm, [], include_armature_prefix=False)
        self.object('Body')
        face, key = self.make_face()
        face.name = 'Body.001'
        self.check_risks(action, self.arm, ['Root.001'])
        key.keyframe_insert(data_path='value', frame=1)
        self.check_risks(action, self.arm, ['Root.001', 'Body.001'])
        self.check_risks(action, self.arm, ['Root.001'], include_blendshapes=False)
        self.check_risks(action, self.arm, ['Body.001'], include_extra_transforms=False)
        face.name = 'Crate.001'
        self.check_risks(action, self.arm, [], include_extra_transforms=False)

    def test_preserved_and_hierarchy_paths(self):
        self.object('Root')
        self.arm.name = 'Root.001'
        scale = tuple([Keyframe(0, 2)] for _ in range(3))
        clip = AnimClipIR('Generic', transform_tracks=[TransformTrack('Hips/Spine', scale=scale)])
        self.import_clip(clip)
        self.check_risks(self.arm.animation_data.action, self.arm, [], preserve_imported_paths=True)
        self.check_risks(self.arm.animation_data.action, self.arm, ['Root.001'])
        root = self.object('Container')
        self.arm.parent = root
        clip.transform_tracks[0].path = self.arm.name
        write_anim_file(clip, self.source)
        result = service.import_anim_file(self.source, root, scene_fps=24, options=ImportOptions())
        self.check_risks(result.action, root, ['Root.001'])

    def test_pure_humanoid(self):
        self.object('Root')
        self.arm.name = 'Root.001'
        action = planner.Planner.humanoid(self)
        self.check_risks(action, self.arm, [])


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PathGuards)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(base))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
