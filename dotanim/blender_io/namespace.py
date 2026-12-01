# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender identifiers shared by the registration and UI entry points."""

from __future__ import annotations

import bpy

from ..core._edition import IS_PRO

OPERATOR_PREFIX = 'dotanim_pro' if IS_PRO else 'dotanim'
CLASS_PREFIX = OPERATOR_PREFIX.upper()
RIG_PROPERTY = OPERATOR_PREFIX + '_rig'


def edition_classes(classes: tuple[type, ...]) -> tuple[type, ...]:
    """Set shared classes' Lite RNA names before registration."""
    if not IS_PRO:
        for cls in classes:
            cls.__name__ = cls.__name__.replace('DOTANIM_PRO_', 'DOTANIM_', 1)
            cls.__qualname__ = cls.__name__
    return classes


def rig_options(armature: bpy.types.Object):
    """Return this edition's armature settings when registered."""
    return getattr(armature, RIG_PROPERTY, None)


def pro_active() -> bool:
    """Report whether Pro has registered its main workspace panel."""
    return hasattr(bpy.types, 'DOTANIM_PRO_PT_main')


def lite_enabled(context: bpy.types.Context) -> bool:
    """Look for Lite in any enabled extension repository."""
    return any(addon.module == 'dotanim' or addon.module.endswith('.dotanim')
               for addon in context.preferences.addons)
