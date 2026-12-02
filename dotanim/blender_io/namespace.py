# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender identifiers and product metadata shared by the adapter."""

from __future__ import annotations

from pathlib import Path
import tomllib

import bpy

ADDON_ID = __package__.rsplit('.', 1)[0]
with (Path(__file__).resolve().parents[1] / 'blender_manifest.toml').open('rb') as manifest:
    _MANIFEST = tomllib.load(manifest)

EXTENSION_ID: str = _MANIFEST['id']
DISPLAY_NAME: str = _MANIFEST['name']
VERSION: str = _MANIFEST['version']
OPERATOR_PREFIX = EXTENSION_ID
CLASS_PREFIX = EXTENSION_ID.upper()
PANEL_PREFIX = f'{CLASS_PREFIX}_PT_'
RIG_PROPERTY = f'{EXTENSION_ID}_rig'

def rig_options(armature: bpy.types.Object) -> bpy.types.PropertyGroup | None:
    """Return the armature settings registered by this extension."""
    return getattr(armature, RIG_PROPERTY, None)
