# SPDX-License-Identifier: GPL-3.0-or-later
"""Manage Blender startup, file load, and active object notifications."""

from collections.abc import Callable
from contextlib import ExitStack

import bpy

_startup_timer: Callable[[], None] | None = None


def active_startup_timer() -> Callable[[], None] | None:
    """Return the startup callback while Blender has it registered."""
    if _startup_timer is not None and bpy.app.timers.is_registered(_startup_timer):
        return _startup_timer
    return None


def install_lifecycle(
    teardown: ExitStack,
    *,
    on_active_changed: Callable[[], None],
    on_startup: Callable[[], None],
    on_load_post: Callable[[], None],
) -> None:
    """Install callbacks and release them with the owning registration."""
    global _startup_timer
    owner = object()

    def subscribe_active_changes() -> None:
        bpy.msgbus.clear_by_owner(owner)
        for key in ((bpy.types.LayerObjects, 'active'), (bpy.types.Window, 'workspace')):
            bpy.msgbus.subscribe_rna(key=key, owner=owner, args=(), notify=on_active_changed)

    @bpy.app.handlers.persistent
    def load_post(_filepath: str) -> None:
        # Blender clears message bus subscriptions when it loads a file.
        subscribe_active_changes()
        on_load_post()

    def startup_timer() -> None:
        on_startup()

    def cancel_startup_timer() -> None:
        global _startup_timer
        if bpy.app.timers.is_registered(startup_timer):
            bpy.app.timers.unregister(startup_timer)
        _startup_timer = None

    teardown.callback(bpy.msgbus.clear_by_owner, owner)
    subscribe_active_changes()
    bpy.app.handlers.load_post.append(load_post)
    teardown.callback(bpy.app.handlers.load_post.remove, load_post)
    bpy.app.timers.register(startup_timer)
    _startup_timer = startup_timer
    teardown.callback(cancel_startup_timer)
