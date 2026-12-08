# SPDX-License-Identifier: GPL-3.0-or-later
"""Locate and validate mapping presets under the extension user directory."""

import os
from pathlib import Path

from ..core.diagnostics import Message
from .managed_storage import extension_user_root, managed_path


def preset_directory(*, create: bool = True, root: Path | None = None) -> Path:
    trusted = extension_user_root(root, create=create, unavailable='Could not access the user presets folder.')
    directory = managed_path(trusted, trusted / 'presets', directory=True)
    if create:
        directory.mkdir(exist_ok=True, mode=0o700)
    return directory


def preset_file(path: Path, *, root: Path | None = None, managed_only: bool = False) -> Path:
    """Validate managed selections while allowing explicit imports and exports elsewhere."""
    trusted = extension_user_root(root, create=False, unavailable='Could not access the user presets folder.')
    directory = trusted / 'presets'
    absolute = Path(os.path.abspath(path))
    if absolute.is_relative_to(trusted) and (not managed_only or absolute.is_relative_to(directory)):
        return managed_path(trusted, absolute)
    if managed_only or absolute.resolve().is_relative_to(trusted.resolve()):
        raise ValueError(Message('Select a JSON mapping preset in the user presets folder'))
    return absolute
