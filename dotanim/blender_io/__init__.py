# SPDX-License-Identifier: GPL-3.0-or-later
"""Initialize the DotAnim Blender adapter."""

from importlib import reload

import bpy

from . import _lifecycle, i18n, ops_io, ops_mapping, rig_profile, rig_settings
from ._registration import Registration as _BaseRegistration


def _reload_modules() -> None:
    for module in (i18n, rig_profile, rig_settings, ops_mapping, ops_io, _panels, _lifecycle):
        reload(module)


class _Registration(_BaseRegistration):
    def rebuild(self) -> _BaseRegistration:
        _reload_modules()
        return _build_registration()


def _build_registration() -> _BaseRegistration:
    global CLASSES
    CLASSES = (
        i18n.Preferences,
        *rig_settings.CLASSES,
        *ops_mapping.CLASSES,
        *ops_io.CLASSES,
        *_panels.CLASSES,
    )
    return _Registration(
        CLASSES,
        (
            (bpy.types.TOPBAR_MT_file_import, ops_io.draw_import_menu),
            (bpy.types.TOPBAR_MT_file_export, ops_io.draw_export_menu),
        ),
        _lifecycle.install_lifecycle,
    )


def register() -> None:
    """Install the adapter's Blender resources."""
    _registrar.register()


def unregister() -> None:
    """Release the adapter's Blender resources."""
    _registrar.unregister()


if '_registrar' in globals():
    _was_registered = _registrar.registered
    unregister()
    _registrar = _registrar.rebuild()
    if _was_registered:
        register()
else:
    from . import ui_panels as _panels

    _registrar = _build_registration()
