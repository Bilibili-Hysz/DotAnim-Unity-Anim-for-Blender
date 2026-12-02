# SPDX-License-Identifier: GPL-3.0-or-later
"""Restore mapping profiles when opening files or changing the active rig."""

from contextlib import ExitStack

import bpy

from . import i18n, rig_settings
from ._ui_common import active_armature


_msgbus_owner = object()


def _notify_ui() -> None:
    rig = active_armature(bpy.context)
    if rig is not None:
        rig_settings.hydrate_rig_profile(rig)


def _subscribe_ui() -> None:
    bpy.msgbus.clear_by_owner(_msgbus_owner)
    for key in ((bpy.types.LayerObjects, 'active'), (bpy.types.Window, 'workspace')):
        bpy.msgbus.subscribe_rna(key=key, owner=_msgbus_owner, args=(), notify=_notify_ui)


def _restore_startup_profiles() -> None:
    rig_settings.restore_rig_profiles(bpy.data.objects)
    _notify_ui()


@bpy.app.handlers.persistent
def _load_post(_filepath: str) -> None:
    _restore_startup_profiles()
    _subscribe_ui()
    i18n.register_translations()


def _cancel_startup_restore() -> None:
    if bpy.app.timers.is_registered(_restore_startup_profiles):
        bpy.app.timers.unregister(_restore_startup_profiles)


def install_lifecycle(teardown: ExitStack) -> None:
    """Restore rig profiles and subscribe to active workspace changes."""
    teardown.callback(bpy.msgbus.clear_by_owner, _msgbus_owner)
    _subscribe_ui()
    bpy.app.handlers.load_post.append(_load_post)
    teardown.callback(bpy.app.handlers.load_post.remove, _load_post)
    _notify_ui()
    bpy.app.timers.register(_restore_startup_profiles)
    teardown.callback(_cancel_startup_restore)
