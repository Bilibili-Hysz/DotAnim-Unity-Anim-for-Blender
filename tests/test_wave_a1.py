# SPDX-License-Identifier: GPL-3.0-or-later
"""Small in-memory checks of rig routing, sampling and UI state."""

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import _core_import  # noqa: F401
from test_h24_time import Curve
from dotanim.core.humanoid import HumanDescription
from dotanim.core.math_utils import IDENTITY_MAT4
from dotanim.platform import blend_schema as schema


pipeline = ModuleType('dotanim.pipeline')
pipeline.__path__ = [str(Path(__file__).resolve().parents[1] / 'dotanim' / 'pipeline')]
stubs = {name: MagicMock() for name in ('bpy', 'mathutils', 'gpu', 'blf', 'gpu_extras.batch', 'dotanim.state',
                                       'dotanim.pipeline.clip_switcher', 'dotanim.platform.session_state')}
stubs['dotanim.pipeline'] = pipeline
stubs['idprop.types'] = SimpleNamespace(IDPropertyGroup=type('Group', (dict,), {}), IDPropertyArray=list)
with patch.dict(sys.modules, stubs):
    from dotanim.pipeline import curve_export, humanoid_calibration as calibration, object_hierarchy
    from dotanim.platform import gpu_hud
    from dotanim.platform.clip_properties import clip_metadata_digest
    from dotanim.platform.rig_inspector import BoneInfo, RigInfo, resolve_mesh_object


class Node(dict):
    parent_type = 'OBJECT'
    library = None

    def __init__(self, name, parent=None, unity_name=None):
        super().__init__()
        self.name = name
        self.parent = parent
        if unity_name:
            self[schema.UNITY_NAME_KEY] = unity_name


class Translation(float):
    def __matmul__(self, other):
        return Translation(self + other)

    def inverted_safe(self):
        return Translation(-self)


class Kernel(unittest.TestCase):
    def test_external_and_nested_meshes_use_parent_segments(self):
        arm = Node('Rig')
        first = Node('Body', Node('GroupA', arm))
        second = Node('Body.001', Node('Empty', arm, 'GroupB'), 'Body')
        external = Node('Body.002', Node('Other', Node('Scene')), 'Body')
        direct = Node('Coat', arm)
        rig = RigInfo('Rig', {}, {}, {m.name: m for m in (first, second, external, direct)})
        self.assertEqual(rig.mesh_paths, {'Coat': 'Coat', 'Body': 'GroupA/Body', 'Body.001': 'GroupB/Body',
                                          'Body.002': 'Scene/Other/Body'})
        self.assertIs(resolve_mesh_object(rig, r'GroupB\Body'), second)
        self.assertIs(resolve_mesh_object(rig, 'scene/other/body'), external)
        self.assertIsNone(resolve_mesh_object(rig, 'Body'))
        self.assertIsNone(resolve_mesh_object(rig, 'Missing/Body', shape_key='Smile'))
        self.assertIs(resolve_mesh_object(rig, 'Foreign/Coat'), direct)

    def test_promoted_and_bone_frames(self):
        parent = SimpleNamespace(type='ARMATURE', matrix_world=Translation(8))
        child = SimpleNamespace(parent=parent, parent_type='OBJECT', matrix_world=Translation(10))
        root = SimpleNamespace(matrix_world=Translation(3))
        self.assertEqual(object_hierarchy._hierarchy_matrix(child, False, root), 7)
        self.assertEqual(object_hierarchy._hierarchy_matrix(child, False, None), 10)
        parent.pose = SimpleNamespace(bones={'Hand': SimpleNamespace(matrix=Translation(1.5))})
        child.parent_type, child.parent_bone = 'BONE', 'Hand'
        self.assertEqual(object_hierarchy._hierarchy_matrix(child, False, root), .5)

    def test_modified_keyed_scalar_extends_both_ends(self):
        curve = Curve((4, 10), lambda frame: .01 * frame)
        curve.modifiers = [SimpleNamespace(type='NOISE', mute=False, is_valid=True)]
        keys = curve_export.encode_scalar_fcurve(curve, 24, 1, modifier_frame_range=(1, 30))
        self.assertEqual((keys[0].time, keys[-1].time), (0, 29 / 24))
        self.assertAlmostEqual(keys[-1].value, .3)

    def test_virtual_source_and_missing_snapshot(self):
        arm = Node('Rig')
        arm[schema.ARM_STRETCH_KEY] = .7
        rig = RigInfo('Rig', {'Hips': BoneInfo('Hips', None, 'Hips', IDENTITY_MAT4)}, {'Hips': 'Hips'}, {})
        settings = SimpleNamespace(calibration_source=None, tpose_snapshot=[])
        self.enterContext(patch.object(calibration, 'rig_options', return_value=settings))
        self.enterContext(patch.object(calibration, 'estimate_rig_ground_y_unity', return_value=None))
        self.enterContext(patch.object(calibration.rig_profile, 'profile_snapshot', return_value=None))
        solve = self.enterContext(patch.object(calibration, 'calibrate_humanoid_rig'))

        def arguments(mode, description=None):
            settings.calibration_source = mode
            calibration.calibrate_rig(rig, arm, {'Hips': 'Hips'}, description, None)
            return solve.call_args.kwargs

        self.assertEqual(arguments(None)['human_description'].arm_stretch, .7)
        self.assertIsNone(arguments('AUTO_VIRTUAL')['human_description'])
        explicit = HumanDescription(arm_stretch=.6)
        self.assertIs(arguments('AUTO_VIRTUAL', explicit)['human_description'], explicit)
        self.assertIsNone(arguments('MANUAL_SNAPSHOT')['tpose_world_mats_unity'])

    def test_snapshot_digest_uses_presence_and_recorded_size_only(self):
        class Action(dict):
            def get(self, key, default=None):
                if key == schema.SOURCE_FIDELITY_KEY:
                    raise AssertionError('Digest read the snapshot payload')
                return super().get(key, default)

        action = Action()
        empty = clip_metadata_digest(action)
        action[schema.SOURCE_FIDELITY_KEY] = object()
        legacy = clip_metadata_digest(action)
        self.assertNotEqual(empty, legacy)
        action[schema.SIZE_KEY] = {'action': 100}
        captured = clip_metadata_digest(action)
        self.assertNotEqual(captured, legacy)
        action[schema.SIZE_KEY]['action'] = 200
        self.assertNotEqual(captured, clip_metadata_digest(action))

    def test_foreign_status_and_missing_manager(self):
        manager = {}
        gpu_hud.bpy.context.window_manager = manager
        workspace = Mock()
        gpu_hud.set_status_hint(workspace, 'First')
        manager[schema.HUD_STATUS_OWNER] = 'other.platform'
        gpu_hud.disable_overlay()
        workspace.status_text_set.assert_called_once_with('First')
        self.assertEqual(manager[schema.HUD_STATUS_OWNER], 'other.platform')
        gpu_hud.bpy.context.window_manager = None
        gpu_hud.disable_overlay()
