# SPDX-License-Identifier: GPL-3.0-or-later
"""DotAnim extension entry points."""

import sys
from importlib import import_module, reload

_ADAPTER_MODULE = f'{__name__}.blender_io'

# Reload only an already imported Blender adapter. Core stays importable outside Blender.
if (adapter := sys.modules.get(_ADAPTER_MODULE)) is not None:
    reload(adapter)


def register() -> None:
    """Register the current Blender adapter."""
    import_module(_ADAPTER_MODULE).register()


def unregister() -> None:
    """Unregister the current Blender adapter."""
    import_module(_ADAPTER_MODULE).unregister()
