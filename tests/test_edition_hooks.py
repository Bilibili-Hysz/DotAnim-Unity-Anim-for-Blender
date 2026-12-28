# SPDX-License-Identifier: GPL-3.0-or-later
"""Verify the public interface and inert defaults of the optional hooks."""

import inspect
import unittest

import _core_import  # noqa: F401
from dotanim.platform import edition_hooks as hooks, i18n_catalog


class EditionHookTests(unittest.TestCase):
    def test_public_signatures(self):
        expected = {
            'rotation_processing_active': '() -> bool',
            'active_combine_strips': '(owner, action) -> tuple',
            'nla_strip_slot': '(strip)',
            'visual_combine_curves': '(armature, action, slot, base_curves, strips, *, include_root, fps, scene)',
            'tweak_base_action': '(action)',
            'extra_shape_key_binding': '(action, keys, *, is_active)',
        }
        actual = {name: str(inspect.signature(func)) for name, func in inspect.getmembers(hooks, inspect.isfunction)
                  if not name.startswith('_')}
        self.assertEqual(actual, expected)
        self.assertEqual(hooks.I18N_CONTEXT, i18n_catalog.CONTEXT)

    def test_default_bindings(self):
        owner, action, keys = object(), object(), object()
        self.assertIs(hooks.rotation_processing_active(), False)
        self.assertEqual(hooks.active_combine_strips(owner, action), ())
        self.assertIsNone(hooks.nla_strip_slot(object()))
        self.assertIsNone(hooks.tweak_base_action(action))
        for active in (False, True):
            self.assertIsNone(hooks.extra_shape_key_binding(action, keys, is_active=active))

    def test_visual_curves_pass_through(self):
        curve = object()
        base = [curve]
        for include_root in (True, False):
            result, boundaries = hooks.visual_combine_curves(
                object(), object(), None, base, [object()], include_root=include_root, fps=24., scene=object(),
            )
            self.assertIs(result, base)
            self.assertEqual(base, [curve])
            self.assertEqual(boundaries, ())
