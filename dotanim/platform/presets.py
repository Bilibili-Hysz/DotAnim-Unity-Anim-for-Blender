# SPDX-License-Identifier: GPL-3.0-or-later
"""Locate the extension user directory for mapping presets."""

from pathlib import Path

import bpy

from .namespace import EXTENSION_MODULE


def preset_directory(*, create: bool = True) -> Path:
    """Locate this extension's user preset directory."""
    path = bpy.utils.extension_path_user(EXTENSION_MODULE, create=create)
    if not path:
        raise OSError('Could not access the user presets folder.')
    directory = Path(path) / 'presets'
    if create:
        directory.mkdir(exist_ok=True)
    return directory
