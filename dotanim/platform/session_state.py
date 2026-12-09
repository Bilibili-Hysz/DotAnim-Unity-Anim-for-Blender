# SPDX-License-Identifier: GPL-3.0-or-later
"""Small in-memory session state updated by DotAnim operations."""

from pathlib import Path

from .action_io import (
    action_channel_signature,
    companion_actions,
    object_slot_count,
    slot_binding_key,
)
from .clip_properties import clip_metadata_digest

_cache_revision = 0
_sync_states: dict[int, dict[str, str]] = {}
_synced_signatures: dict[int, dict[str, tuple]] = {}
_slot_counts: dict[int, tuple[int, int]] = {}
_companion_owners: dict[int, set[int]] = {}
_owner_companions: dict[int, set[int]] = {}
_io_directory: Path | None = None
_approved_exports: dict[tuple[int, str], str] = {}


def approve_export_path(action, slot, resolved_path: Path) -> None:
    _approved_exports[action.session_uid, slot_binding_key(action, slot)] = str(resolved_path)


def is_export_path_approved(action, slot, resolved_path: Path) -> bool:
    key = action.session_uid, slot_binding_key(action, slot)
    if _approved_exports.get(key) == str(resolved_path) and resolved_path.is_file():
        return True
    _approved_exports.pop(key, None)
    return False


def clear_export_path_approvals() -> None:
    _approved_exports.clear()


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


def _export_signature(action, slot):
    channels = action_channel_signature(action, object_slot=slot)
    return channels, clip_metadata_digest(action, slot)


def mark_action_synced(action, slot=None) -> None:
    states = _sync_states.setdefault(action.session_uid, {})
    if slot is None and hasattr(action, "slots"):
        objects = [s for s in action.slots if s.target_id_type == "OBJECT"]
        if len(objects) > 1:
            return
        slot = next(iter(objects), None)
    key = slot_binding_key(action, slot)
    states[key] = "SYNCED"
    _synced_signatures.setdefault(action.session_uid, {})[key] = _export_signature(action, slot)
    index_action_bindings((action,))


def mark_action_dirty(action, slot=None, *, clear_baseline: bool = False) -> None:
    states = _sync_states.setdefault(action.session_uid, {})
    if slot is not None and slot.target_id_type == "OBJECT":
        handles = [slot_binding_key(action, slot)]
    else:
        handles = [str(s.handle) for s in getattr(action, "slots", ()) if s.target_id_type == "OBJECT"] or [""]
    states.update(dict.fromkeys(handles, "DIRTY"))
    if clear_baseline and (baselines := _synced_signatures.get(action.session_uid)):
        for handle in handles:
            baselines.pop(handle, None)
    for uid in _companion_owners.get(action.session_uid, ()):
        owners = _sync_states.setdefault(uid, {})
        owners.update(dict.fromkeys(owners or [""], "DIRTY"))


def action_sync_status(action, slot=None, *, cached_only=False) -> str:
    """Read sync status, optionally limiting the lookup to the last cached operation state."""
    if action is None:
        return "UNKNOWN"
    states = _sync_states.get(action.session_uid, {})
    key = slot_binding_key(action, slot)
    if slot is None and len(states) == 1 and not has_multiple_object_slots(action, cached_only=True):
        key = next(iter(states))
    state = states.get(key, "UNKNOWN")
    if not cached_only and state == "SYNCED":
        baseline = _synced_signatures.get(action.session_uid, {}).get(key)
        if slot is None and key:
            slot = next((candidate for candidate in action.slots if str(candidate.handle) == key), None)
        if baseline is not None and _export_signature(action, slot) != baseline:
            return "DIRTY"
    return state


def refresh_action_sync_status(action, slot=None) -> str:
    if action is None:
        return "UNKNOWN"
    if slot is None and not has_multiple_object_slots(action):
        slot = next(
            (candidate for candidate in getattr(action, "slots", ()) if candidate.target_id_type == "OBJECT"), None
        )
    key = slot_binding_key(action, slot)
    baseline = _synced_signatures.get(action.session_uid, {}).get(key)
    if baseline is not None:
        result = "SYNCED" if _export_signature(action, slot) == baseline else "DIRTY"
        _sync_states.setdefault(action.session_uid, {})[key] = result
        return result
    return action_sync_status(action, slot)


def clear_dirty_actions() -> None:
    _sync_states.clear()
    _synced_signatures.clear()
    _slot_counts.clear()
    _companion_owners.clear()
    _owner_companions.clear()


def has_multiple_object_slots(action, *, cached_only=False) -> bool:
    slots = getattr(action, "slots", ())
    if len(slots) <= 1:
        return False
    cached = _slot_counts.get(action.session_uid)
    if cached_only:
        return not cached or cached[0] != len(slots) or cached[1] > 1
    count = object_slot_count(action)
    _slot_counts[action.session_uid] = len(slots), count
    return count > 1


def index_legacy_snapshot_slots(action) -> None:
    _slot_counts[action.session_uid] = len(getattr(action, "slots", ())), object_slot_count(action)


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
            for slot in getattr(action, "slots", ()):
                if slot.target_id_type == "OBJECT":
                    states.setdefault(str(slot.handle), "UNKNOWN")


def cache_revision() -> int:
    """Return the revision used by DotAnim's lazy UI caches."""
    return _cache_revision


def bump_cache_revision() -> None:
    global _cache_revision
    _cache_revision += 1
