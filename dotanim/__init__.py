# SPDX-License-Identifier: GPL-3.0-or-later
"""DotAnim extension entry points."""

import sys
from importlib import reload

# Reload only an already imported Blender adapter. Core stays importable outside Blender.
if (adapter := sys.modules.get(f'{__name__}.blender_io')) is not None:
    reload(adapter)


def register() -> None:
    """Register the current Blender adapter."""
    from . import blender_io

    blender_io.register()


def unregister() -> None:
    """Unregister the current Blender adapter."""
    from . import blender_io

    blender_io.unregister()
