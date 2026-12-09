# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep user presets and backups under bpy.utils.extension_path_user, separate from installs and projects.
Reject symlinks, junctions, and other reparse points in managed paths to prevent redirected writes.
"""

import os
from pathlib import Path
from stat import FILE_ATTRIBUTE_REPARSE_POINT, S_ISDIR, S_ISREG

try:
    import bpy
except ModuleNotFoundError:
    bpy = None  # Standalone callers can supply an explicit trusted root.

from .namespace import EXTENSION_MODULE


def extension_user_root(root: Path | None, *, create: bool, unavailable: str) -> Path:
    if root is None:
        directory = bpy.utils.extension_path_user(EXTENSION_MODULE, create=create) if bpy is not None else None
        if not directory:
            raise OSError(unavailable)
        root = Path(directory)
    root = Path(os.path.abspath(root))
    _check_component(root, directory=True)
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def _check_component(path: Path, *, directory: bool) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if (
        os.path.islink(path)
        or getattr(path, "is_junction", lambda: False)()
        or getattr(info, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT
        or not (S_ISDIR if directory else S_ISREG)(info.st_mode)
    ):
        raise OSError(f"Managed storage path is unsafe: {str(path)}")


def managed_path(root: Path, path: Path, *, directory: bool = False) -> Path:
    """Check each component before allowing access to a managed file or directory."""
    path = Path(os.path.abspath(path))
    if not path.is_relative_to(root) or path == root:
        raise OSError(f"Managed storage path is unsafe: {str(path)}")
    _check_component(root, directory=True)
    current = root
    for part in path.relative_to(root).parts:
        current /= part
        _check_component(current, directory=directory or current != path)
    if not Path(os.path.realpath(path)).is_relative_to(os.path.realpath(root)):
        raise OSError(f"Managed storage path is unsafe: {str(path)}")
    return path
