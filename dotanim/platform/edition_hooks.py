# SPDX-License-Identifier: GPL-3.0-or-later
"""Defaults for optional animation processing and binding behavior."""

from . import i18n_catalog

I18N_CONTEXT: str = i18n_catalog.CONTEXT


def rotation_processing_active() -> bool:
    """Whether the exporter must use live rotation curves over preserved source keys."""
    return False


def active_combine_strips(owner, action) -> tuple:
    """Return additional strips participating in this Action's visual evaluation."""
    return ()


def nla_strip_slot(strip):
    """Resolve a participating strip's Action slot."""
    return None


def visual_combine_curves(armature, action, slot, base_curves, strips, *, include_root, fps, scene):
    """Return authored visual channels and additional sampling boundaries in frames."""
    return base_curves, ()


def tweak_base_action(action):
    """Return the base Action that may own a layer's ShapeKey bindings."""
    return None


def extra_shape_key_binding(action, keys, *, is_active):
    """Resolve an additional ShapeKey binding when the clip has no matching slot."""
    return None
