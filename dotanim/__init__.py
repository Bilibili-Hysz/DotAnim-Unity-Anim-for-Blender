# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender extension entry points with a Blender-independent core."""

import sys
from importlib import reload

if (adapter := sys.modules.get(f"{__name__}.blender_io")) is not None:
    reload(adapter)


def register() -> None:
    """Register the Blender UI and operators."""
    from . import blender_io

    blender_io.register()


def unregister() -> None:
    """Unregister the Blender UI and operators."""
    from . import blender_io

    blender_io.unregister()
