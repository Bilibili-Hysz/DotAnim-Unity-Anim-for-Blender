# SPDX-License-Identifier: GPL-3.0-or-later
"""Locate the extension user directory for mapping presets."""

from pathlib import Path

import bpy


ADDON_PACKAGE = __package__.rsplit('.', 1)[0]


def preset_directory() -> Path:
    """Create and return this extension's user preset directory."""
    path = bpy.utils.extension_path_user(ADDON_PACKAGE, create=True)
    if not path:
        raise OSError('Could not access the user presets folder.')
    directory = Path(path) / 'presets'
    directory.mkdir(exist_ok=True)
    return directory
