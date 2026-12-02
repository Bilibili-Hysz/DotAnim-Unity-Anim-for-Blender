# SPDX-License-Identifier: GPL-3.0-or-later
"""Initialize the DotAnim Blender adapter."""

from importlib import reload

import bpy

from . import _lifecycle, i18n, ops_io, ops_mapping, rig_profile, rig_settings
from ._registration import Registration


def _reload_modules() -> None:
    for module in (i18n, rig_profile, rig_settings, ops_mapping, ops_io, _standard_panels, _lifecycle):
        reload(module)


class _StandardRegistration(Registration):
    def rebuild(self) -> Registration:
        _reload_modules()
        return _build_registration()


def _build_registration() -> Registration:
    global CLASSES
    CLASSES = (
        i18n.Preferences,
        *rig_settings.CLASSES,
        *ops_mapping.CLASSES,
        *ops_io.CLASSES,
        *_standard_panels.CLASSES,
    )
    return _StandardRegistration(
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
    from . import ui_panels as _standard_panels

    _registrar = _build_registration()
