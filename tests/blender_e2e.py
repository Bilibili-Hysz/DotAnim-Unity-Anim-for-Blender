# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the DotAnim Blender suite and Phase 1 regression tests."""

import json
from pathlib import Path
import sys
import unittest

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_dotanim_e2e_test as base  # noqa: E402
import blender_v19_m2_planner as planner  # noqa: E402
from dotanim.core import AnimClipIR, FloatTrack, Keyframe, TransformTrack  # noqa: E402
from dotanim.core.bind_scale import parse_bind_scale_json  # noqa: E402
from dotanim.core.codec import write_anim_file  # noqa: E402
from dotanim.core.ir import ClipType  # noqa: E402
from dotanim.pipeline import bind_scale_io, service, track_codec  # noqa: E402
from dotanim.pipeline.export_planner import inspect_export_plan  # noqa: E402
from dotanim.pipeline.options import ExportOptions, ImportOptions  # noqa: E402
from dotanim.platform.rig_inspector import inspect_armature  # noqa: E402
from dotanim.state.session_notice import get_notice  # noqa: E402
from dotanim.ui import panels  # noqa: E402

setUpModule = planner.setUpModule


class PathGuards(unittest.TestCase):
    setUp = planner.Planner.setUp
    object = base.ClipOperators.object
    import_clip = base.ClipOperators.import_clip
    key_location = base.ClipOperators.key_location
    make_face = base.ClipOperators.make_face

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
