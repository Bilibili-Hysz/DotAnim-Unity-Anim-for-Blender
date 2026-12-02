# SPDX-License-Identifier: GPL-3.0-or-later
"""Compose DotAnim's Blender registration and lifecycle callbacks."""

from contextlib import ExitStack
from importlib import reload

import bpy

from .platform import i18n, lifecycle
from .platform.namespace import RIG_PROPERTY
from .platform.registry import PropertyBinding, Registration
from .state import rig_profile, rig_settings
from .ui import common, file_browser, ops_io, ops_mapping, panels, preferences, support


def _reload_blender_types(registration: Registration) -> bool:
    was_registered = registration.registered
    registration.unregister()
    # Refresh RNA callbacks and their UI dependencies in dependency order.
    for module in (
        i18n, lifecycle, rig_profile, rig_settings,
        common, file_browser, support, preferences, ops_mapping, ops_io, panels,
    ):
        reload(module)
    return was_registered


_previous_registration = globals().get('_registrar')
_restore_registration = _previous_registration is not None and _reload_blender_types(_previous_registration)
del _previous_registration


def _translation_hook(teardown: ExitStack) -> None:
    teardown.callback(i18n.unregister_translations)
    i18n.register_translations()


def _on_active_changed() -> None:
    rig = common.active_armature(bpy.context)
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


CLASSES = (
    preferences.DOTANIM_AP_preferences,
    *rig_settings.CLASSES,
    *ops_mapping.CLASSES,
    *ops_io.CLASSES,
    *panels.CLASSES,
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


def register() -> None:
    """Install DotAnim's Blender resources."""
    _registrar.register()


def unregister() -> None:
    """Release DotAnim's Blender resources."""
    _registrar.unregister()


if _restore_registration:
    register()
