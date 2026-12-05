# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender identifiers and product metadata shared by the adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import bpy

EXTENSION_ID = "dotanim"
DISPLAY_NAME = "DotAnim"
VERSION = "1.7.0"
WEBSITE = "https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender"

# Blender identifies installed extensions by their repository-qualified module name.
EXTENSION_MODULE = __package__.rpartition('.')[0] if __package__.startswith('bl_ext.') else EXTENSION_ID
CLASS_PREFIX = EXTENSION_ID.upper()
RIG_PROPERTY = f'{EXTENSION_ID}_rig'


def rig_options(armature: bpy.types.Object) -> bpy.types.PropertyGroup | None:
    """Return the armature settings registered by this extension."""
    return getattr(armature, RIG_PROPERTY, None)
