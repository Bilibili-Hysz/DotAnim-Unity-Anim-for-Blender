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
    SlotBindingIndex, action_frame_range, active_action_slot, collect_action_channel_summary, find_action_slot,
    find_key_action_slot, index_slot_bindings, is_companion_action, iter_action_slots, legacy_companion_action_pointers,
    slot_binding_key, supports_slotted_actions,
)
from ..platform.lifecycle import cache_revision
from ..platform.namespace import rig_options
from ..platform.rig_inspector import inspect_armature
from .clip_metadata import CLIP_TYPE_KEY, export_origin, get_source_path, read_clip_inspector_meta
from .source_fidelity import inspect_source_fidelity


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


_cache: OrderedDict[tuple[int, int, int, float, str], ClipContentSummary] = OrderedDict()
_inspected_slots: OrderedDict[tuple[int, int, int, float], str] = OrderedDict()
_clip_visibility: OrderedDict[tuple[int, tuple[int, ...], str, int], list[bool]] = OrderedDict()


def clear_inspector_cache() -> None:
    _cache.clear()
    _inspected_slots.clear()


def _summary_key(rig, action, slot, scene_fps):
    return rig.session_uid, action.session_uid, cache_revision(), scene_fps, slot_binding_key(action, slot)


def cached_clip_summary(rig, action, *, scene_fps):
    """Read the inspected summary for the active slot without resolving a binding."""
    animation = rig.animation_data
    if animation is not None and animation.action == action:
        return _cache.get(_summary_key(rig, action, active_action_slot(rig), scene_fps))
    base = rig.session_uid, action.session_uid, cache_revision(), scene_fps
    handle = _inspected_slots.get(base)
    return _cache.get((*base, handle)) if handle is not None else None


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
    animation = armature.animation_data
    slot = (
        active_action_slot(armature)
        if animation is not None and animation.action == action
        else find_action_slot(action, armature, 'OBJECT')
    )
    key = _summary_key(armature, action, slot, scene_fps)
    _inspected_slots[key[:-1]] = key[-1]
    _inspected_slots.move_to_end(key[:-1])
    if len(_inspected_slots) > _CACHE_LIMIT:
        _inspected_slots.popitem(last=False)
    if (summary := _cache.get(key)) is not None:
        _cache.move_to_end(key)
        return summary

    rig = inspect_armature(armature)
    channels = collect_action_channel_summary(action, armature, rig.meshes, object_slot=slot)
    kind, fps, loop, events, unmatched_shapes, unmatched_transforms = read_clip_inspector_meta(action)
    try:
        origin = export_origin(action, 1.0)
    except (TypeError, ValueError, OverflowError):
        origin = 1.0
    if not isfinite(origin):
        origin = 1.0
    rate = fps if fps is not None else scene_fps
    source = get_source_path(action, slot)
    inspect_source_fidelity(action, slot)
    summary = ClipContentSummary(
        action.name, kind.title(), fps, loop, action_frame_range(action, object_slot=slot),
        str(source) if source is not None else '',
        RigContentSummary(channels.has_root_transform,
                          tuple(BoneTrackSummary(name, tags) for name, tags in sorted(channels.bone_channels.items())),
                          channels.bone_keyframe_count, unmatched_transforms),
        tuple(ShapeKeyTrackSummary(*row) for row in channels.shapekeys), unmatched_shapes,
        tuple(_event_summary(event, origin + rate * event.time) for event in events),
    )
    _cache[key] = summary
    if len(_cache) > _CACHE_LIMIT:
        _cache.popitem(last=False)
    return summary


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


def clear_clip_list_cache() -> None:
    _clip_visibility.clear()


def _visibility_key(rig, actions, mode):
    return rig.session_uid, tuple(action.session_uid for action in actions), mode, cache_revision()


def refresh_clip_list_cache(rig, mode=None) -> None:
    """Resolve rig bindings after an explicit clip operation."""
    if rig_options(rig) is None:
        return
    actions = bpy.data.actions[:]
    modes = (mode,) if mode is not None else ('ALL', 'IMPORTED')
    full_mask = visible_rig_action_mask(rig, actions, filter_mode=mode or 'ALL')
    for current in modes:
        key = _visibility_key(rig, actions, current)
        _clip_visibility[key] = (
            [visible and CLIP_TYPE_KEY in action for action, visible in zip(actions, full_mask, strict=True)]
            if current == 'IMPORTED' and mode is None else full_mask
        )
        _clip_visibility.move_to_end(key)
        if len(_clip_visibility) > _CACHE_LIMIT:
            _clip_visibility.popitem(last=False)


def cached_rig_action_mask(rig, actions, *, query='') -> list[bool]:
    """Apply a name search to cached bindings or to Action metadata on a cold list."""
    mode = rig_options(rig).clip_list_filter
    mask = _clip_visibility.get(_visibility_key(rig, actions, mode))
    if mask is None:
        companions = legacy_companion_action_pointers(actions)
        mask = [(mode != 'IMPORTED' or CLIP_TYPE_KEY in action)
                and action.as_pointer() not in companions
                and _has_compatible_slot_type(action)
                for action in actions]
    if not query:
        return mask
    query = query.casefold()
    return [visible and query in action.name.casefold() for action, visible in zip(actions, mask, strict=True)]


def _has_compatible_slot_type(action) -> bool:
    slots = getattr(action, 'slots', ())
    return not slots or any(slot.target_id_type in {'OBJECT', 'KEY', 'UNSPECIFIED'} for slot in slots)
