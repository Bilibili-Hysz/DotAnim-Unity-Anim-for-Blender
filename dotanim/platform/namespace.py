# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender identifiers and product metadata shared by the adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .. import __package__ as _ROOT_PACKAGE

if TYPE_CHECKING:
    import bpy

EXTENSION_ID = "dotanim"
DISPLAY_NAME = "DotAnim"
VERSION = "1.7.1"
WEBSITE = "https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender"

# Blender identifies installed extensions by their repository-qualified module name.
EXTENSION_MODULE = _ROOT_PACKAGE or EXTENSION_ID
RIG_PROPERTY = "dotanim_settings"


def rig_options(armature: bpy.types.Object) -> bpy.types.PropertyGroup | None:
    """Return the armature settings registered by this extension."""
    return getattr(armature, RIG_PROPERTY, None)


def stored_rig_options(armature: bpy.types.Object | None) -> bpy.types.PropertyGroup | None:
    """Read rig settings without allocating storage, including in standalone callers."""
    if armature is not None and RIG_PROPERTY in armature.bl_rna.properties and armature.is_property_set(RIG_PROPERTY):
        return rig_options(armature)
    return None
