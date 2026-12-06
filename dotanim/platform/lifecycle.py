# SPDX-License-Identifier: GPL-3.0-or-later
"""Manage Blender startup, file load, and active object notifications."""

from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import bpy

from .action_io import active_shape_rig_bindings, companion_actions, object_slot_count, slot_binding_key

_startup_timer: Callable[[], None] | None = None
_scene_epoch: int = globals().get('_scene_epoch', 0)
_epoch_handlers_installed = False
_sync_states: dict[int, dict[str, str]] = {}
_slot_counts: dict[int, tuple[int, int]] = {}
_companion_owners: dict[int, set[int]] = {}
_owner_companions: dict[int, set[int]] = {}
_io_directory: Path | None = None


def remember_io_directory(path: Path | str | None) -> None:
    """Remember the directory used for the most recent clip I/O."""
    global _io_directory
    if path:
        target = Path(path)
        if not target.is_dir():
            target = target.parent
        _io_directory = target.resolve() if target.exists() else target


def last_io_directory() -> Path | None:
    """Return the remembered directory while it is available."""
    return _io_directory if _io_directory is not None and _io_directory.is_dir() else None


def clear_io_directory() -> None:
    global _io_directory
    _io_directory = None


def preferred_io_directory(source_path: str | Path | None = None) -> Path | None:
    """Prefer the linked clip's directory, then the last directory used in this file."""
    if source_path and (parent := Path(source_path).parent).is_dir():
        return parent
    return last_io_directory()


def mark_action_synced(action, slot=None) -> None:
    states = _sync_states.setdefault(action.session_uid, {})
    if slot is None and hasattr(action, 'slots'):
        objects = [s for s in action.slots if s.target_id_type == 'OBJECT']
        if len(objects) > 1:
            return
        slot = next(iter(objects), None)
    states[slot_binding_key(action, slot)] = 'SYNCED'
    index_action_bindings((action,))


def mark_action_dirty(action, slot=None) -> None:
    states = _sync_states.setdefault(action.session_uid, {})
    if slot is not None and slot.target_id_type == 'OBJECT':
        states[slot_binding_key(action, slot)] = 'DIRTY'
    else:
        handles = [str(s.handle) for s in getattr(action, 'slots', ()) if s.target_id_type == 'OBJECT']
        states.update(dict.fromkeys(handles or [''], 'DIRTY'))
    for uid in _companion_owners.get(action.session_uid, ()):
        owners = _sync_states.setdefault(uid, {})
        owners.update(dict.fromkeys(owners or [''], 'DIRTY'))


def action_sync_status(action, slot=None) -> str:
    states = _sync_states.get(action.session_uid, {}) if action is not None else {}
    if slot is None and len(states) == 1 and not has_multiple_object_slots(action, cached_only=True):
        return next(iter(states.values()))
    return states.get(slot_binding_key(action, slot), 'UNKNOWN')


def is_action_dirty(action, slot=None) -> bool:
    return action_sync_status(action, slot) == 'DIRTY'


def clear_dirty_actions() -> None:
    _sync_states.clear()
    _companion_owners.clear()
    _owner_companions.clear()


def has_multiple_object_slots(action, *, cached_only=False) -> bool:
    slots = getattr(action, 'slots', ())
    if len(slots) <= 1:
        return False
    if cached_only:
        # Refuse an ambiguous legacy read until the next lifecycle index pass.
        cached = _slot_counts.get(action.session_uid)
        return not cached or cached[0] != len(slots) or cached[1] > 1
    return object_slot_count(action) > 1


def index_legacy_snapshot_slots(action) -> None:
    _slot_counts[action.session_uid] = len(getattr(action, 'slots', ())), object_slot_count(action)


def index_action_bindings(actions) -> None:
    for action in actions:
        index_legacy_snapshot_slots(action)
        uid = action.session_uid
        companions = {target.session_uid for target in companion_actions(action)}
        for target in _owner_companions.pop(uid, set()) - companions:
            _companion_owners[target].discard(uid)
            if not _companion_owners[target]:
                del _companion_owners[target]
        if companions:
            _owner_companions[uid] = companions
            for target in companions:
                _companion_owners.setdefault(target, set()).add(uid)
            states = _sync_states.setdefault(uid, {})
            for slot in getattr(action, 'slots', ()):
                if slot.target_id_type == 'OBJECT':
                    states.setdefault(str(slot.handle), 'UNKNOWN')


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
        clear_io_directory()
        clear_dirty_actions()
        _slot_counts.clear()
        bump_scene_epoch()
        # Blender clears message bus subscriptions when it loads a file.
        subscribe_active_changes()
        on_load_post()

    @bpy.app.handlers.persistent
    def history_post(*_args) -> None:
        bump_scene_epoch()
        _slot_counts.clear()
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
                index_action_bindings((action,))
            elif isinstance(item, bpy.types.Key):
                keys = item.original
                anim = keys.animation_data
                if anim and anim.action:
                    bindings = (tuple(active_shape_rig_bindings(keys))
                                if has_multiple_object_slots(anim.action) else ())
                    if bindings:
                        for action, slot in bindings:
                            mark_action_dirty(action, slot)
                    else:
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
    teardown.callback(clear_io_directory)
    teardown.callback(clear_dirty_actions)
    teardown.callback(_slot_counts.clear)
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
