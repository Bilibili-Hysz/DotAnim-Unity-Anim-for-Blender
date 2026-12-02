# SPDX-License-Identifier: GPL-3.0-or-later
"""Initialize the DotAnim Blender adapter."""

import sys
from contextlib import ExitStack
from importlib import import_module, reload

import bpy

from ..platform import i18n, lifecycle
from ..platform.namespace import RIG_PROPERTY
from ..platform.registry import PropertyBinding, Registration
from ..state import rig_profile, rig_settings
from . import ops_io, ops_mapping, ui_panels
from ._ui_common import active_armature

_PREFERENCES_MODULE = f'{__package__.rpartition(".")[0]}.ui.preferences'


def _reload_blender_types(registration: Registration | None) -> bool:
    was_registered = registration is not None and registration.registered
    if registration is not None:
        registration.unregister()
    # Reload Blender RNA definitions and their lifecycle callbacks. Core modules
    # and the import/export implementation stay loaded during an add-on reload.
    for module in (
        i18n, lifecycle, rig_profile, rig_settings, sys.modules.get(_PREFERENCES_MODULE),
        ops_mapping, ops_io, ui_panels,
    ):
        if module is not None:
            reload(module)
    return was_registered


_restore_registration = '_registrar' in globals() and _reload_blender_types(globals()['_registrar'])
_registrar: Registration | None = None
CLASSES: tuple[type, ...] = ()


def _translation_hook(teardown: ExitStack) -> None:
    teardown.callback(i18n.unregister_translations)
    i18n.register_translations()


def _on_active_changed() -> None:
    rig = active_armature(bpy.context)
    if rig is not None:
        rig_profile.hydrate_rig_profile(rig)


def _on_startup() -> None:
    rig_profile.restore_rig_profiles(
        bpy.data.objects, legacy_settings_type=rig_settings.DOTANIM_PG_rig_settings,
    )
    _on_active_changed()


def _on_load_post() -> None:
    _on_startup()
    i18n.register_translations()


def _lifecycle_hook(teardown: ExitStack) -> None:
    lifecycle.install_lifecycle(
        teardown, on_active_changed=_on_active_changed, on_startup=_on_startup, on_load_post=_on_load_post,
    )


def register() -> None:
    """Install the adapter's Blender resources."""
    global CLASSES, _registrar
    if _registrar is None:
        # Preferences can import _ui_common before the adapter is registered.
        preferences = import_module(_PREFERENCES_MODULE)
        CLASSES = (
            preferences.DOTANIM_AP_preferences,
            *rig_settings.CLASSES,
            *ops_mapping.CLASSES,
            *ops_io.CLASSES,
            *ui_panels.CLASSES,
        )
        _registrar = Registration(
            classes=CLASSES,
            property_bindings=(PropertyBinding(
                bpy.types.Object, RIG_PROPERTY,
                lambda: bpy.props.PointerProperty(type=rig_settings.DOTANIM_PG_rig_settings),
            ),),
            menus=(
                (bpy.types.TOPBAR_MT_file_import, ops_io.draw_import_menu),
                (bpy.types.TOPBAR_MT_file_export, ops_io.draw_export_menu),
            ),
            hooks=(_translation_hook, _lifecycle_hook),
        )
    _registrar.register()


def unregister() -> None:
    """Release the adapter's Blender resources."""
    if _registrar is not None:
        _registrar.unregister()


if _restore_registration:
    register()
