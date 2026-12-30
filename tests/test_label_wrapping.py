# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise label translation, display width and icon placement without Blender."""

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import _core_import  # noqa: F401


def load_common():
    ui = ModuleType('dotanim.ui')
    ui.__path__ = [str(Path(__file__).resolve().parents[1] / 'dotanim/ui')]
    modules = {f'dotanim.{name}': MagicMock() for name in (
        'pipeline.clip_inspector', 'platform.action_io', 'platform.clip_properties',
        'platform.rig_inspector', 'platform.session_state', 'state.session_notice',
    )}
    modules['dotanim.ui'] = ui
    with patch.dict(sys.modules, modules, bpy=MagicMock()):
        from dotanim.ui import common
        return common


common = load_common()


class MappingRedrawTests(unittest.TestCase):
    def test_revision_miss_and_hit_skip_hierarchy_validation(self):
        self.addCleanup(common.clear_mapping_cache)
        rig = SimpleNamespace(session_uid=3, mode='OBJECT', data=SimpleNamespace(session_uid=9, bones={'Hip': object()}))
        rows = [SimpleNamespace(human_bone='Hips', rig_bone='Hip')]
        with (patch.object(common, '_mapped_bone_parents', side_effect=AssertionError),
              patch.object(common, 'validate_bone_map', side_effect=AssertionError),
              patch.object(common, 'cache_revision', side_effect=[1, 1, 2])):
            cold = common.mapping_status_cached(rig, rows)
            self.assertEqual(cold[0], {'Hips': 'MAPPED'})
            self.assertIs(common.mapping_status_cached(rig, rows), cold)
            self.assertIsNot(common.mapping_status_cached(rig, rows), cold)


class LabelWrappingTests(unittest.TestCase):
    def test_translated_labels_use_display_columns(self):
        for locale, text, expected in (
            ('en_US', 'Open the clip', ['Open the', 'clip']),
            ('zh_HANS', '导入动画文件', ['导入动画', '文件']),
            ('ja_JP', 'アニメーション', ['アニメー', 'ション']),
            ('mixed', '导入Unity动画', ['导入', 'Unity动', '画']),
            ('fullwidth', 'ＡＢＣＤＥ', ['ＡＢＣＤ', 'Ｅ']),
            ('long', 'ABCDEFGHIJK中文', ['ABCDEFGH', 'IJK中文']),
            ('break', '导入失败\nHips 骨骼', ['导入失败', 'Hips', '骨骼']),
        ):
            with self.subTest(locale=locale):
                layout = MagicMock()
                translate = common.bpy.app.translations.pgettext_iface
                translate.return_value = text
                common.label_multiline(layout, 'Open the clip', (8 + 9) * 7 * 2, icon='INFO', ui_scale=2.)
                translate.assert_called_with('Open the clip', common.CONTEXT)
                calls = layout.column.return_value.label.call_args_list
                self.assertEqual([call.kwargs['text'] for call in calls], expected)
                self.assertEqual([call.kwargs['icon'] for call in calls], ['INFO'] + ['BLANK1'] * (len(calls) - 1))
                self.assertTrue(all(call.kwargs['translate'] is False for call in calls))
