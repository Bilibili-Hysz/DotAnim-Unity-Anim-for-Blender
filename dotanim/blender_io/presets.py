# SPDX-License-Identifier: GPL-3.0-or-later
"""User preset paths and read-only copies from Lite into Pro."""

from pathlib import Path
from shutil import copyfileobj

import bpy

ADDON_PACKAGE = __package__.rsplit('.', 1)[0]


def preset_directory() -> Path:
    """Create and return this extension's user preset directory."""
    path = bpy.utils.extension_path_user(ADDON_PACKAGE, create=True)
    if not path:
        raise OSError('Could not access the DotAnim user presets folder.')
    directory = Path(path) / 'presets'
    directory.mkdir(exist_ok=True)
    return directory


def copy_lite_presets(source: Path, destination: Path) -> int:
    """Copy JSON files exclusively, preserving existing presets in both editions."""
    count = 0
    for path in sorted(source.iterdir()):
        if path.suffix.casefold() != '.json' or not path.is_file():
            continue
        target = destination / path.name
        with path.open('rb') as preset:
            try:
                output = target.open('xb')
            except FileExistsError:
                continue
            try:
                with output:
                    copyfileobj(preset, output)
            except OSError:
                target.unlink(missing_ok=True)
                raise
        count += 1
    return count


def migrate_lite_presets() -> None:
    """Copy presets from sibling Lite user directories across repositories."""
    if not ADDON_PACKAGE.startswith('bl_ext.'):
        return
    path = bpy.utils.extension_path_user(ADDON_PACKAGE)
    if not path:
        return
    root = Path(path).parents[1]
    for source in sorted(root.glob('*/dotanim/presets')):
        if source.is_dir():
            copy_lite_presets(source, preset_directory())
