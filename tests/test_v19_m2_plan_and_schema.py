# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Check the wire registry and export decisions without Blender."""

import ast
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import sys
import re
import unittest

import _core_import  # noqa: F401
from dotanim.core import ClipType, ExportPlanInputs, GroupPlanEntry, build_export_plan
from dotanim.platform import blend_schema as schema

PACKAGE = Path(__file__).resolve().parents[1] / 'dotanim'


class PersistenceTests(unittest.TestCase):
    def test_all_keys_registered(self):
        keys = set()
        for path in PACKAGE.rglob('*.py'):
            tree = ast.parse(path.read_bytes())
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if re.fullmatch(r'_?(?:dotanim|unity_anim)_[A-Za-z0-9_]+', node.value):
                        keys.add(node.value)
        self.assertLessEqual(keys, schema.BLEND_SCHEMA_BY_KEY.keys())
        self.assertEqual(len(schema.BLEND_PROPERTY_SPECS), len(schema.BLEND_SCHEMA_BY_KEY))
        for key in ('dotanim_source_fidelity', 'dotanim_conflicting_bone_paths', 'dotanim_lossy_originals'):
            spec = schema.schema_spec(key)
            self.assertFalse(spec.o1_safe)
            self.assertEqual(spec.category, 'payload_blob')
            self.assertNotIn(key, schema.o1_safe_keys())
        self.assertIn('dotanim_source_fidelity_sizes', schema.o1_safe_keys())
        self.assertIn('unity_anim_clip_type', schema.legacy_keys())
        self.assertEqual(schema.schema_spec('unity_anim_rig').replaced_by, 'dotanim_rig_profile_v1')
        self.assertIsNone(schema.schema_spec('unknown'))

    def test_version(self):
        for value in (None, True, False, -1, 1.0, '1', []):
            self.assertEqual(schema.normalize_schema_version(value), 0)
        self.assertEqual(schema.normalize_schema_version(7), 7)


class ExportPlanTests(unittest.TestCase):
    def test_standalone_import(self):
        self.assertNotIn('bpy', sys.modules)
        self.assertTrue(build_export_plan(ExportPlanInputs(ClipType.GENERIC)).can_overwrite)

    def test_blockers(self):
        inputs = ExportPlanInputs(ClipType.HUMANOID, overwriting_source=True, removed_humanoid_mappings=('Spine',))
        self.assertEqual(build_export_plan(inputs).suggested_actions, ('CLEAR_SNAPSHOT', 'SAVE_AS_COPY'))
        plan = build_export_plan(replace(
            inputs, skipped_sections=('m_PPtrCurves',), missing_hierarchy_paths=('Prop',),
            protected_components=('field of view',), unsupported_sections=('Other', 'm_PPtrCurves', 'Other'),
        ))
        self.assertFalse(plan.can_overwrite)
        self.assertEqual([b.code for b in plan.blockers], [
            'SKIPPED_SECTIONS', 'REMOVED_HUMANOID_MAPPINGS', 'MISSING_HIERARCHY_OBJECTS',
            'PROTECTED_COMPONENTS', 'UNSUPPORTED_CLIP_SECTIONS',
        ])
        self.assertEqual(plan.blockers[0].suggested_actions, ('SAVE_AS_COPY',))
        self.assertEqual(plan.suggested_actions, ('SAVE_AS_COPY', 'CLEAR_SNAPSHOT'))
        self.assertEqual(plan.all_blocked_sections, ('m_PPtrCurves', 'Spine', 'Prop', 'field of view', 'Other'))
        self.assertTrue(all(b.reason for b in plan.blockers))

    def test_groups_and_warnings(self):
        groups = (
            GroupPlanEntry('root_q', 'REUSE_SOURCE', 'Unchanged'),
            GroupPlanEntry('bone:Hips', 'RESOLVE_CURVES', 'Changed'),
            GroupPlanEntry('motion_q', 'VISUAL_BYPASS', 'Visual'),
        )
        inputs = ExportPlanInputs(
            ClipType.HUMANOID, group_statuses=groups, integer_curve_downgrade=True, schema_newer=True,
            external_conflict=True, copied_or_renamed=True, has_source_snapshot=True,
        )
        plan = build_export_plan(inputs)
        self.assertEqual(plan, build_export_plan(inputs))
        self.assertTrue(plan.can_overwrite)
        self.assertFalse(plan.suggested_actions)
        linked = build_export_plan(replace(inputs, overwriting_source=True))
        self.assertFalse(linked.can_overwrite)
        self.assertIn('isIntCurve', linked.all_blocked_sections)
        self.assertEqual(plan.reused_groups + plan.resolved_groups + plan.visual_bypass_groups, groups)
        self.assertEqual(len(plan.warnings), 5)
        self.assertIn('Invalid', plan.warnings[-1])
        for field in ('snapshot_rate_matches', 'snapshot_start_matches'):
            changed = build_export_plan(replace(inputs, snapshot_valid=True, **{field: False}))
            self.assertIn('start frame', changed.warnings[-1])
        with self.assertRaises(FrozenInstanceError):
            plan.groups = ()
