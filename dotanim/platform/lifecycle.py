# SPDX-License-Identifier: GPL-3.0-or-later
"""Manage Blender startup, file load, and active object notifications."""

from collections.abc import Callable
from contextlib import ExitStack

import bpy

_startup_timer: Callable[[], None] | None = None
_scene_epoch: int = globals().get('_scene_epoch', 0)
_epoch_handlers_installed = False
_dirty_actions: set[int] = set()
_legacy_slot_counts: dict[int, tuple[int, bool]] = {}


def mark_action_synced(action: bpy.types.Action) -> None:
    _dirty_actions.discard(action.session_uid)


def mark_action_dirty(action: bpy.types.Action) -> None:
    _dirty_actions.add(action.session_uid)


def is_action_dirty(action: bpy.types.Action | None) -> bool:
    return action is not None and action.session_uid in _dirty_actions


def clear_dirty_actions() -> None:
    _dirty_actions.clear()


def has_multiple_object_slots(action: bpy.types.Action) -> bool:
    return _legacy_slot_counts.get(getattr(action, 'session_uid', None), (0, False))[1]


def index_legacy_snapshot_slots(action: bpy.types.Action) -> None:
    """Index ambiguous unqualified snapshots before the inspector draws them."""
    slots = getattr(action, 'slots', ())
    multiple = len(slots) > 1 and sum(s.target_id_type == 'OBJECT' for s in slots) > 1
    _legacy_slot_counts[action.session_uid] = len(slots), multiple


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
        clear_dirty_actions()
        _legacy_slot_counts.clear()
        bump_scene_epoch()
        # Blender clears message bus subscriptions when it loads a file.
        subscribe_active_changes()
        on_load_post()

    @bpy.app.handlers.persistent
    def history_post(*_args) -> None:
        bump_scene_epoch()
        _legacy_slot_counts.clear()
        anim = getattr(bpy.context.active_object, 'animation_data', None)
        if anim and anim.action:
            mark_action_dirty(anim.action)
        if on_history_post is not None:
            on_history_post()

    @bpy.app.handlers.persistent
    def depsgraph_post(_scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph) -> None:
        changed = False
        for update in depsgraph.updates:
            item = update.id
            if isinstance(item, bpy.types.Action):
                action = item.original
                mark_action_dirty(action)
                legacy = _legacy_slot_counts.get(action.session_uid)
                count = len(getattr(action, 'slots', ()))
                if (legacy is None and count > 1) or (legacy is not None and legacy[0] != count):
                    index_legacy_snapshot_slots(action)
            elif isinstance(item, bpy.types.Key):
                anim = item.original.animation_data
                if anim and anim.action:
                    mark_action_dirty(anim.action)
            elif not isinstance(item, (bpy.types.Armature, bpy.types.Object)):
                continue
            changed = True
        if changed:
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
    teardown.callback(clear_dirty_actions)
    teardown.callback(_legacy_slot_counts.clear)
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
