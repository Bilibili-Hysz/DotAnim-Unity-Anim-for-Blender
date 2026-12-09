# SPDX-License-Identifier: GPL-3.0-or-later
"""Collect allowlisted Blender environment facts and error categories."""

import contextlib
import sys

import bpy

ERROR_OPERATIONS = frozenset({"Import", "Export", "Mapping"})
_last_error: tuple[str, str] | None = None


def record_error(operation: str, error: Exception) -> None:
    """Remember an operation and a fixed error category, omitting exception text."""
    if operation not in ERROR_OPERATIONS:
        raise ValueError(operation)
    global _last_error
    if isinstance(error, OSError):
        category = "File access error"
    elif isinstance(error, (ValueError, KeyError)):
        category = "Invalid input"
    else:
        category = "Operation failed"
    _last_error = operation, category


def get_last_error() -> tuple[str, str] | None:
    """Return the last operation and error category, if any."""
    return _last_error


def clear_last_error() -> None:
    global _last_error
    _last_error = None


def detect_os_name() -> str:
    """Return the operating system name reported by Python."""
    return {"win32": "Windows", "cygwin": "Windows", "darwin": "macOS", "linux": "Linux"}.get(
        sys.platform,
        sys.platform,
    )


def detect_gpu_backend(context: bpy.types.Context) -> str | None:
    """Return the display name of Blender's GPU backend, if known."""
    backend = getattr(context.preferences.system, "gpu_backend", "")
    if not bpy.app.background:
        import gpu

        with contextlib.suppress(RuntimeError, SystemError):
            backend = gpu.platform.backend_type_get()
    return {"VULKAN": "Vulkan", "OPENGL": "OpenGL", "METAL": "Metal"}.get(backend)
