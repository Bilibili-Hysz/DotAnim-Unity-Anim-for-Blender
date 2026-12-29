# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender-side regression coverage for shared sampling and inspection."""

from math import cos, sin
from unittest.mock import Mock, patch
from types import SimpleNamespace

import blender_dotanim_e2e_test as legacy
import blender_v19_m2_planner as planner_fixture
from mathutils import Matrix, Vector
from .helpers import bpy, context
from dotanim.core.humanoid import HUMAN_BONE_PARENTS
from dotanim.core.math_utils import BezierPoint, compose_trs, quat_normalize
from dotanim.pipeline import curve_export, source_fidelity, track_codec
from dotanim.pipeline.export_planner import inspect_export_plan
from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip
from dotanim.pipeline.options import ExportOptions
from dotanim.pipeline.service import check_copy_loss
from dotanim.platform.action_io import (
    active_action_slot, create_slotted_action, ensure_slot_channelbag, slot_metadata_owner, write_fcurve_bezier_bulk,
)
from dotanim.platform.rig_inspector import estimate_rig_ground_y_unity, inspect_armature
from dotanim.state.rig_profile import set_stored_bone_map


class SharedSpeed(legacy.ClipFixture):
    def test_live_metadata_for_visual_and_planner(self):
        action = planner_fixture.Planner.humanoid(self)
        slot = active_action_slot(self.arm)
        path = self.directory / 'input.anim'
        options = ExportOptions(evaluation_mode='DEPSGRAPH')
        source_fidelity.clear_snapshot_validation_cache()
        with patch.object(source_fidelity, 'Keyframe', side_effect=AssertionError('unpacked snapshot')):
            self.assertEqual(source_fidelity.inspect_source_fidelity(action, slot).state, 'ACTIVE')
        with patch.object(source_fidelity, '_load_snapshot', side_effect=AssertionError('reloaded snapshot')):
            self.assertTrue(inspect_export_plan(action, self.arm, path).reused_groups)
            plan = inspect_export_plan(action, self.arm, path, options=options)
            self.assertTrue(plan.visual_bypass_groups)
            self.assertTrue(export_humanoid_clip(action, self.arm, evaluation_mode='DEPSGRAPH').float_tracks)
            mapping = {name: name for name in HUMAN_BONE_PARENTS if name != 'LeftIndexProximal'}
            set_stored_bone_map(self.arm, mapping)
            plan = inspect_export_plan(action, self.arm, path, options=options)
            self.assertIn('REMOVED_HUMANOID_MAPPINGS', {item.code for item in plan.blockers})
            clip = export_humanoid_clip(action, self.arm, evaluation_mode='DEPSGRAPH', bone_map=mapping)
            self.assertIn('LeftIndexProximal', str(clip.overwrite_blockers))
        owner, handle = slot_metadata_owner(action, slot)
        owner[source_fidelity.SOURCE_FIDELITY_KEY] = {handle: 'broken'} if handle else 'broken'
        with self.assertRaisesRegex(ValueError, 'Invalid source snapshot'):
            check_copy_loss(action, slot, [], overwriting=True)

    def test_shared_rotation_scale_probes(self):
        obj = self.object('Child')
        obj.parent = self.arm
        obj.matrix_parent_inverse = Matrix.Diagonal((2., 2., 2., 1.))
        obj.rotation_mode = 'QUATERNION'
        for frame in (1., 4.):
            obj.location.z = frame
            obj.scale = (frame,) * 3
            for path in ('location', 'rotation_quaternion', 'scale'):
                obj.keyframe_insert(path, frame=frame)
        action = obj.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        curves = track_codec.slot_fcurves(action, active_action_slot(obj))
        with patch.object(track_codec, '_apply_parent_matrix', wraps=track_codec._apply_parent_matrix) as apply:
            with patch.object(curve_export, '_needs_quat_split', return_value=False):
                track = track_codec.export_object_transform(obj, curves, 24, 1)
        self.assertEqual(apply.call_count, 3 * (len(track.rotation[0]) - 1) + 1)
        self.assertEqual([key.value for key in track.scale[0]][::3], [2., 8.])
        self.assertEqual([key.value for key in track.position[1]][::3], [2., 8.])

    def test_rigid_and_affine_bases(self):
        position = (.25, -.5, .75)
        q = quat_normalize((-.3, .4, .5, .6))
        uniform = (2.,) * 3
        matrix = compose_trs(position, q, uniform)
        rigid = track_codec._rigid_basis(matrix)
        self.assertIsNotNone(rigid)
        for rot in (q, (1., 0., 0., 0.), (0., 0., 0., 0.)):
            args = matrix, True, position, rot, uniform
            reference = track_codec._apply_parent_matrix(*args)
            with patch.object(track_codec, 'polar_rotation_scale', side_effect=AssertionError):
                result = track_codec._apply_parent_matrix(*args, rigid=rigid)
            for values, expected in zip(result, reference):
                for actual, value in zip(values, expected):
                    self.assertAlmostEqual(actual, value, delta=1e-14)
        shear = [list(row) for row in matrix]
        shear[0][1] += .000001
        for affine in (shear, compose_trs(position, q, (-1., 1., 1.)), compose_trs(position, q, (1., 1., 1.00001))):
            self.assertIsNone(track_codec._rigid_basis(affine))
            args = affine, True, position, q, uniform
            expected = track_codec._apply_parent_matrix(*args)
            self.assertEqual(track_codec._apply_parent_matrix(*args, rigid=track_codec._rigid_basis(affine)), expected)
        for scale in ((-1., 1., 1.), (1., 2., 3.), (0., 0., 0.)):
            args = matrix, True, position, q, scale
            self.assertEqual(track_codec._apply_parent_matrix(*args, rigid=rigid), track_codec._apply_parent_matrix(*args))

    def test_refinement_keeps_weights_modifiers_and_arc(self):
        action = create_slotted_action('Probe')
        self.addCleanup(bpy.data.actions.remove, action)
        _, bag = ensure_slot_channelbag(action, 'OBJECT', self.arm.name)
        curve = write_fcurve_bezier_bulk(bag, 'location', 0, [
            BezierPoint(0, 0, (-1, 0), (1, 2)), BezierPoint(3, 1, (2, -1), (4, 1)),
        ])
        grid = curve_export.ExportGrid.from_curves
        with patch.object(curve_export, '_needs_cubic_split', side_effect=AssertionError):
            self.assertEqual(grid([curve], rate=24, start=0).frames, [0, 1, 2, 3])
        def arc(t):
            return cos(t * 2), sin(t * 2), 0., 0.
        self.assertGreater(len(grid([curve], rate=24, start=0, eval_quat=arc).frames), 4)
        curve.keyframe_points[0].handle_right.x = .2
        self.assertGreater(len(grid([curve], rate=24, start=0).frames), 4)
        curve.keyframe_points[0].handle_right.x = 1.
        curve.modifiers.new('NOISE')
        with patch.object(curve_export, '_needs_cubic_split', return_value=False) as check:
            grid([curve], rate=24, start=0)
            self.assertIn(curve, check.call_args.args[0])

    def test_bulk_ground_matches_transformed_vertices_and_foot_priority(self):
        def add(name, points, weighted=()):
            data = bpy.data.meshes.new(name)
            self.addCleanup(bpy.data.meshes.remove, data)
            data.from_pydata(points, [], [])
            obj = self.object(name, data)
            obj.parent = self.arm
            obj.matrix_local = Matrix.Rotation(.64, 4, 'Y') @ Matrix.Diagonal((1.25, -.75, 2., 1.))
            if weighted:
                obj.vertex_groups.new(name='Spine').add(weighted, .5, 'REPLACE')
            return obj

        floor = add('Floor', [(0, 0, -30)])
        foot = add('Foot', [(0, 0, -2), (3, 4, 1), (1, -2, 5)], [1, 2])
        toe = add('Toe', [(8, -2, 6), (-1, 3, 4)], [0])
        context.view_layer.update()
        rig = inspect_armature(self.arm)
        rig.meshes = {m.name: m for m in (floor, foot, toe)}
        # Verify that even a tilted scan reads coordinates through RNA in bulk.
        vertices = Mock(wraps=floor.data.vertices)
        vertices.__len__ = Mock(return_value=len(floor.data.vertices))
        proxy = SimpleNamespace(data=SimpleNamespace(vertices=vertices), matrix_world=floor.matrix_world)
        single = SimpleNamespace(meshes={'floor': proxy}, humanoid_basis=rig.humanoid_basis)
        estimate_rig_ground_y_unity(single, self.arm, up_axis_blender=(.2, .3, .4))
        self.assertEqual(vertices.foreach_get.call_args.args[0], 'co')
        for up in ((0., 0., 1.), (.23, -.47, .8), (-.9, .67, -.3)):
            for names in ((), ('Spine',)):
                expected = min(Vector(up).dot(m.matrix_world @ v.co) for m in rig.meshes.values()
                               for v in m.data.vertices if not names or v.groups)
                self.assertEqual(estimate_rig_ground_y_unity(rig, self.arm, up_axis_blender=up, foot_bones=names),
                                 expected)
