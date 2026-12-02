# SPDX-License-Identifier: GPL-3.0-or-later
"""Initialize the DotAnim Blender adapter."""

from importlib import reload

import bpy

from . import _lifecycle, i18n, ops_io, ops_mapping, rig_settings, ui_panels
from ._registration import Registration


def _reload_blender_types(registration: Registration) -> bool:
    was_registered = registration.registered
    registration.unregister()
    # Reload Blender RNA definitions and their lifecycle callbacks. Core modules
    # and the import/export implementation stay loaded during an add-on reload.
    for module in (i18n, rig_settings, ops_mapping, ops_io, ui_panels, _lifecycle):
        reload(module)
    return was_registered


_previous_registration = globals().get('_registrar')
_restore_registration = _previous_registration is not None and _reload_blender_types(_previous_registration)
del _previous_registration

CLASSES = (
    i18n.DOTANIM_AP_preferences,
    *rig_settings.CLASSES,
    *ops_mapping.CLASSES,
    *ops_io.CLASSES,
    *ui_panels.CLASSES,
)
_registrar = Registration(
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


if _restore_registration:
    register()
