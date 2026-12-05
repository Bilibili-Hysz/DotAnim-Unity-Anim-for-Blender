# SPDX-License-Identifier: GPL-3.0-or-later
"""Summarize rig Actions for the clip list and inspector."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

import bpy

from ..core.codec.yaml_bindings import is_empty_script_ref
from ..core.ir import AnimEvent
from ..platform.action_io import (
    SlotBindingIndex, action_channel_signature, action_frame_range, collect_action_channel_summary, find_action_slot,
    find_key_action_slot, index_slot_bindings, is_companion_action, iter_action_slots, legacy_companion_action_pointers,
    supports_slotted_actions,
)
from ..platform.lifecycle import scene_epoch
from ..platform.backup_store import has_backup
from ..platform.rig_inspector import inspect_armature
from .source_fidelity import inspect_source_fidelity
from .clip_metadata import CLIP_TYPE_KEY, export_origin, get_source_path, read_clip_inspector_meta


@dataclass(frozen=True, slots=True)
class BoneTrackSummary:
    name: str
    channels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RigContentSummary:
    has_root_transform: bool
    bones: tuple[BoneTrackSummary, ...]
    keyframe_count: int
    unmatched_transforms: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ShapeKeyTrackSummary:
    mesh_name: str
    key_name: str
    keyframe_count: int
    min_value: float
    max_value: float
    muted: bool


@dataclass(frozen=True, slots=True)
class EventSummary:
    time: float
    frame: float
    function_name: str
    summary: str


@dataclass(frozen=True, slots=True)
class ClipBadgeSummary:
    clip_type: str
    is_imported: bool
    has_bones: bool
    has_blendshapes: bool
    event_count: int


@dataclass(frozen=True, slots=True)
class ClipContentSummary:
    action_name: str
    clip_type: str
    fps: float | None
    loop_time: bool
    frame_range: tuple[float, float] | None
    source_path: str
    rig: RigContentSummary
    blendshapes: tuple[ShapeKeyTrackSummary, ...]
    unmatched_blendshapes: tuple[str, ...]
    events: tuple[EventSummary, ...]


_CACHE_LIMIT = 128


@dataclass(frozen=True, slots=True)
class _CacheEntry:
    signature: tuple[int, ...]
    meshes: tuple[tuple[str, int, str], ...]
    scene_fps: float
    summary: ClipContentSummary


_cache: OrderedDict[tuple[int, int, int], _CacheEntry] = OrderedDict()
_display: OrderedDict[tuple[int, int], tuple[int, float, ClipContentSummary]] = OrderedDict()
_pending: dict[tuple[int, int], tuple[str, str, float]] = {}
_visible: dict[int, tuple[int, set[int]]] = {}
_pending_rigs: dict[int, str] = {}


def clear_inspector_cache() -> None:
    _cache.clear()
    _display.clear()
    _pending.clear()
    _visible.clear()
    _pending_rigs.clear()
    if bpy.app.timers.is_registered(_refresh_display):
        bpy.app.timers.unregister(_refresh_display)


def refresh_display_summary(rig, action, *, scene_fps):
    summary = inspect_rig_clip(rig, action, scene_fps=scene_fps)
    slot = find_action_slot(action, rig, 'OBJECT')
    inspect_source_fidelity(action, slot)
    has_backup(get_source_path(action, slot))
    key = (rig.session_uid, action.session_uid)
    _display[key] = scene_epoch(), scene_fps, summary
    _display.move_to_end(key)
    if len(_display) > _CACHE_LIMIT:
        _display.popitem(last=False)


def _refresh_display():
    for uid, name in _pending_rigs.items():
        rig = bpy.data.objects.get(name)
        if rig and rig.session_uid == uid:
            actions = bpy.data.actions[:]
            mask = visible_rig_action_mask(rig, actions)
            _visible[uid] = scene_epoch(), {action.session_uid for action, show in zip(actions, mask) if show}
    _pending_rigs.clear()
    pending = _pending.copy()
    _pending.clear()
    for key, (rig_name, action_name, fps) in pending.items():
        rig, action = bpy.data.objects.get(rig_name), bpy.data.actions.get(action_name)
        if rig and action and key == (rig.session_uid, action.session_uid):
            refresh_display_summary(rig, action, scene_fps=fps)
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _schedule_display_refresh():
    if not bpy.app.timers.is_registered(_refresh_display):
        bpy.app.timers.register(_refresh_display)


def display_visible_actions(rig) -> set[int] | None:
    """Keep RNA slot compatibility checks outside native UIList drawing."""
    cached = _visible.get(rig.session_uid)
    if cached is None or cached[0] != scene_epoch():
        _pending_rigs[rig.session_uid] = rig.name
        _schedule_display_refresh()
    return cached[1] if cached else None


def display_clip_summary(rig, action, *, scene_fps):
    """Use the last prepared summary while the next UI revision is queued."""
    key = (rig.session_uid, action.session_uid)
    cached = _display.get(key)
    if cached is None or cached[:2] != (scene_epoch(), scene_fps):
        _pending[key] = rig.name, action.name, scene_fps
        _schedule_display_refresh()
    return cached[2] if cached else None


def _event_summary(event: AnimEvent, frame: float) -> EventSummary:
    arguments = []
    if event.data:
        arguments.append(event.data)
    if event.float_parameter:
        arguments.append(f'{event.float_parameter:g}')
    if event.int_parameter:
        arguments.append(str(event.int_parameter))
    if not is_empty_script_ref(event.object_reference_parameter):
        arguments.append(event.object_reference_parameter)
    return EventSummary(event.time, frame, event.function_name, ', '.join(arguments))


def inspect_rig_clip(
    armature: bpy.types.Object, action: bpy.types.Action, *, scene_fps: float = 60.0,
) -> ClipContentSummary:
    """Return a cached snapshot of the Action's channels and stored Unity metadata."""
    key = (action.as_pointer(), armature.as_pointer(), scene_epoch())
    rig = inspect_armature(armature)
    meshes = tuple(sorted((name, keys.as_pointer(), keys.name) for name, mesh in rig.meshes.items()
                          if (keys := mesh.data.shape_keys) is not None))
    signature = action_channel_signature(action)
    if (cached := _cache.get(key)) is not None and cached.signature == signature and cached.meshes == meshes:
        summary = cached.summary
        if summary.action_name == action.name and (
            summary.fps is not None or not summary.events or cached.scene_fps == scene_fps
        ):
            _cache.move_to_end(key)
            return summary

    channels = collect_action_channel_summary(action, armature, rig.meshes)
    kind, fps, loop, events, unmatched_shapes, unmatched_transforms = read_clip_inspector_meta(action)
    try:
        origin = export_origin(action, 1.0)
    except (TypeError, ValueError, OverflowError):
        origin = 1.0
    if not isfinite(origin):
        origin = 1.0
    rate = fps if fps is not None else scene_fps
    source = get_source_path(action, find_action_slot(action, armature, 'OBJECT'))
    summary = ClipContentSummary(
        action.name, kind.title(), fps, loop, action_frame_range(action), str(source) if source is not None else '',
        RigContentSummary(channels.has_root_transform,
                          tuple(BoneTrackSummary(name, tags) for name, tags in sorted(channels.bone_channels.items())),
                          channels.bone_keyframe_count, unmatched_transforms),
        tuple(ShapeKeyTrackSummary(*row) for row in channels.shapekeys), unmatched_shapes,
        tuple(_event_summary(event, origin + rate * event.time) for event in events),
    )
    _cache[key] = _CacheEntry(signature, meshes, scene_fps, summary)
    _cache.move_to_end(key)
    if len(_cache) > _CACHE_LIMIT:
        _cache.popitem(last=False)
    return summary


def clip_badge_summary(
    armature: bpy.types.Object, action: bpy.types.Action, *, scene_fps: float = 60.0,
) -> ClipBadgeSummary:
    summary = inspect_rig_clip(armature, action, scene_fps=scene_fps)
    return ClipBadgeSummary(summary.clip_type, CLIP_TYPE_KEY in action,
                            summary.rig.has_root_transform or bool(summary.rig.bones),
                            bool(summary.blendshapes), len(summary.events))


def _rig_keys(armature: bpy.types.Object) -> tuple[bpy.types.Key, ...]:
    return tuple(dict.fromkeys(keys for mesh in inspect_armature(armature).meshes.values()
                               if (keys := mesh.data.shape_keys) is not None))


def _has_visible_binding(
    armature: bpy.types.Object, action: bpy.types.Action, keys: tuple[bpy.types.Key, ...],
    bindings: SlotBindingIndex | None = None,
) -> bool:
    slots = tuple(iter_action_slots(action))
    if not slots:
        return True
    if not supports_slotted_actions() and slots[0].target_id_type == 'KEY':
        return False
    if find_action_slot(action, armature, 'OBJECT', bindings=bindings, slots=slots) is not None:
        return True
    return any(find_key_action_slot(action, key, bindings=bindings)[1] is not None for key in keys)


def is_visible_rig_action(
    armature: bpy.types.Object, action: bpy.types.Action, *, filter_mode: str = 'ALL',
) -> bool:
    """Check whether an Action can appear in the rig's clip list."""
    if (filter_mode == 'IMPORTED' and CLIP_TYPE_KEY not in action) or is_companion_action(action):
        return False
    return _has_visible_binding(armature, action, _rig_keys(armature))


def visible_rig_action_mask(
    armature: bpy.types.Object, actions: Sequence[bpy.types.Action], *, filter_mode: str = 'ALL', query: str = '',
) -> list[bool]:
    """Filter Actions using one scan of companion references, rig meshes, and slot users."""
    companions = legacy_companion_action_pointers()
    keys = _rig_keys(armature)
    bindings = index_slot_bindings()
    query = query.casefold()
    return [(not query or query in action.name.casefold())
            and (filter_mode != 'IMPORTED' or CLIP_TYPE_KEY in action)
            and action.as_pointer() not in companions
            and _has_visible_binding(armature, action, keys, bindings) for action in actions]
