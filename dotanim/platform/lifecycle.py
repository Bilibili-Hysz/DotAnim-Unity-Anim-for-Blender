# SPDX-License-Identifier: GPL-3.0-or-later
"""Manage Blender startup, file load, and active object notifications."""

from collections.abc import Callable
from contextlib import ExitStack

import bpy

_startup_timer: Callable[[], None] | None = None
_scene_epoch: int = globals().get('_scene_epoch', 0)
_epoch_handlers_installed = False


def scene_epoch() -> int:
    """Return the current revision for scene-dependent caches."""
    return _scene_epoch


def bump_scene_epoch() -> None:
    global _scene_epoch
    _scene_epoch += 1


def scene_epoch_handlers_installed() -> bool:
    """Check whether Blender events are updating the epoch."""
    return _epoch_handlers_installed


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
    on_history_post: Callable[[], None] | None = None,
) -> None:
    """Install callbacks and release them with the owning registration."""
    global _startup_timer, _epoch_handlers_installed
    owner = object()

    def subscribe_active_changes() -> None:
        bpy.msgbus.clear_by_owner(owner)
        for key in ((bpy.types.LayerObjects, 'active'), (bpy.types.Window, 'workspace')):
            bpy.msgbus.subscribe_rna(key=key, owner=owner, args=(), notify=on_active_changed)
        for id_type in (bpy.types.Object, bpy.types.Key, bpy.types.Action):
            bpy.msgbus.subscribe_rna(key=(id_type, 'name'), owner=owner, args=(), notify=bump_scene_epoch)

    @bpy.app.handlers.persistent
    def load_post(_filepath: str) -> None:
        bump_scene_epoch()
        # Blender clears message bus subscriptions when it loads a file.
        subscribe_active_changes()
        on_load_post()

    @bpy.app.handlers.persistent
    def history_post(*_args) -> None:
        bump_scene_epoch()
        if on_history_post is not None:
            on_history_post()

    @bpy.app.handlers.persistent
    def depsgraph_post(_scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph) -> None:
        if any(isinstance(update.id, (bpy.types.Action, bpy.types.Armature, bpy.types.Key, bpy.types.Object))
               for update in depsgraph.updates):
            bump_scene_epoch()

    def startup_timer() -> None:
        on_startup()

    def cancel_startup_timer() -> None:
        global _startup_timer
        if bpy.app.timers.is_registered(startup_timer):
            bpy.app.timers.unregister(startup_timer)
        _startup_timer = None

    def stop_tracking_epoch() -> None:
        global _epoch_handlers_installed
        _epoch_handlers_installed = False
        bump_scene_epoch()

    teardown.callback(bpy.msgbus.clear_by_owner, owner)
    subscribe_active_changes()
    for handlers, callback in (
        (bpy.app.handlers.load_post, load_post),
        (bpy.app.handlers.undo_post, history_post),
        (bpy.app.handlers.redo_post, history_post),
        (bpy.app.handlers.depsgraph_update_post, depsgraph_post),
    ):
        handlers.append(callback)
        teardown.callback(handlers.remove, callback)
    _epoch_handlers_installed = True
    bump_scene_epoch()
    teardown.callback(stop_tracking_epoch)
    bpy.app.timers.register(startup_timer)
    _startup_timer = startup_timer
    teardown.callback(cancel_startup_timer)
