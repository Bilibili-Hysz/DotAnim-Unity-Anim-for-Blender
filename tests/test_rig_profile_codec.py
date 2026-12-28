# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable profile validation without Blender or RNA storage."""

from math import inf, nan
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import _core_import  # noqa: F401

state = ModuleType('dotanim.state')
state.__path__ = [str(Path(__file__).resolve().parents[1] / 'dotanim' / 'state')]
with patch.dict(sys.modules, {'dotanim.state': state}):
    from dotanim.state import rig_profile_codec as codec


class RigProfileCodecTests(unittest.TestCase):
    def test_json_object_and_legacy_fallback(self):
        self.assertEqual(codec.decode_profile('{"bone_map":{"Hips":"\\u8170"}}'), {'bone_map': {'Hips': '\u8170'}})
        for raw in (None, b'{}', {}, '{', 'null', 'false', '[]', '123', '"{}"', '[' * 5000 + ']' * 5000):
            with self.subTest(raw=repr(raw)[:20]):
                self.assertIsNone(codec.decode_profile(raw))
        limit = '{}'.ljust(4 * 1024 * 1024)
        self.assertEqual(codec.decode_profile(limit), {})
        self.assertIsNone(codec.decode_profile(limit + ' '))

    def test_finite_numbers_exclude_boolean_and_overflow(self):
        for value in (0, -1, 1e308, 1e-300):
            self.assertTrue(codec.is_finite_number(value))
        for value in (True, False, None, '2', nan, inf, -inf, 10**400):
            self.assertFalse(codec.is_finite_number(value))

    def test_utf8_validation_on_both_sides(self):
        codec.validate_utf8_strings({'Hips': '', '\u8170': 'Hip.001'})
        for bad in ('before\0after', '\ud800', '\udfff', 7, None):
            self.assertFalse(codec.is_utf8_string(bad))
            for mapping in ({bad: 'Bone'}, {'Hips': bad}):
                with self.assertRaisesRegex(ValueError, 'UTF-8'):
                    codec.validate_utf8_strings(mapping)

    def test_only_canonical_bound_bones_survive(self):
        mapping = {'Hips': '\u8170', 'Chest': '', 'Spine': '\udfff', 'Fake': 'Bone', 'Head': 4}
        self.assertEqual(codec.profile_bone_map(mapping), {'Hips': '\u8170'})
        self.assertEqual(codec.profile_bone_map(list(mapping.items())), {})

    def test_snapshot_absent_versus_empty(self):
        self.assertIsNone(codec.profile_snapshot({}))
        self.assertIsNone(codec.profile_snapshot({'tpose_snapshot': []}))
        self.assertEqual(codec.profile_snapshot({'tpose_snapshot': {}}), {})

    def test_snapshot_filters_individual_rows(self):
        good = [1.25, *range(15)]
        rows = {'\u8170': good, '': good, 'a\0b': good, '\ud800': good, 0: good,
                'short': good[:-1], 'long': good + [0], 'tuple': tuple(good)}
        for value in (True, None, '1', nan, inf, -inf, 10**400):
            rows[str(value)] = [*good[:-1], value]
        self.assertEqual(codec.profile_snapshot({'tpose_snapshot': rows}), {'\u8170': good})
