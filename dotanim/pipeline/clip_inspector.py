# SPDX-License-Identifier: GPL-3.0-or-later
"""Summarize rig Actions for the clip list and inspector."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

import bpy

from ..core.codec.yaml_bindings import is_empty_script_ref
from ..core.ir import AnimEvent
from ..platform.action_io import (
    SlotBindingIndex,
    action_frame_range,
    active_action_slot,
    collect_action_channel_summary,
    find_action_slot,
    find_key_action_slot,
    index_slot_bindings,
    iter_action_slots,
    legacy_companion_action_pointers,
    slot_binding_key,
    supports_slotted_actions,
)
from ..platform.clip_properties import CLIP_TYPE_KEY, get_clip_property
from ..platform.session_state import cache_revision, refresh_action_sync_status
from ..platform.namespace import rig_options
from ..platform.rig_inspector import inspect_armature
from .clip_metadata import export_origin, get_source_path, read_clip_inspector_meta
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
_clip_visibility = OrderedDict()
_clip_queries: dict[tuple[int, int], str] = {}


def clear_inspector_cache() -> None:
    _cache.clear()
    _inspected_slots.clear()


def _summary_key(rig, action, slot, scene_fps):
    return rig.session_uid, action.session_uid, cache_revision(), scene_fps, slot_binding_key(action, slot)


def cached_clip_summary(rig, action, *, scene_fps):
    """Read the inspected summary for the active slot without resolving a binding."""
    animation = rig.animation_data
    base = rig.session_uid, action.session_uid, cache_revision(), scene_fps
    if animation is not None and animation.action == action:
        key = _summary_key(rig, action, active_action_slot(rig), scene_fps)
    else:
        handle = _inspected_slots.get(base)
        if handle is None:
            return None
        key = (*base, handle)
    return _cache.get(key)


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
    armature: bpy.types.Object, action: bpy.types.Action, *, scene_fps: float = 60.0, force: bool = False,
) -> ClipContentSummary:
    """Inspect a clip explicitly or reuse the summary in the current session revision."""
    if not force and (summary := cached_clip_summary(armature, action, scene_fps=scene_fps)) is not None:
        return summary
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
    if force:
        refresh_action_sync_status(action, slot)
        inspect_source_fidelity(action, slot)

    rig = inspect_armature(armature)
    channels = collect_action_channel_summary(action, armature, rig.meshes, object_slot=slot)
    kind, fps, loop, events, unmatched_shapes, unmatched_transforms = read_clip_inspector_meta(action, slot)
    origin = export_origin(action, 1.0, slot)
    rate = fps if fps is not None else scene_fps
    source = get_source_path(action, slot)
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
    _cache.move_to_end(key)
    if len(_cache) > _CACHE_LIMIT:
        _cache.popitem(last=False)
    return summary


def _rig_keys(armature: bpy.types.Object, *, scene=None) -> tuple[bpy.types.Key, ...]:
    return tuple(dict.fromkeys(keys for mesh in inspect_armature(armature, scene=scene).meshes.values()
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


def _scan_visibility(armature, actions, *, scene=None):
    companions = legacy_companion_action_pointers(actions)
    keys = _rig_keys(armature, scene=scene)
    bindings = index_slot_bindings()
    return tuple((action.name.casefold(),
                  get_clip_property(action, find_action_slot(action, armature, 'OBJECT', bindings=bindings),
                                    CLIP_TYPE_KEY) is not None,
                  action.as_pointer() not in companions and _has_visible_binding(armature, action, keys, bindings))
                 for action in actions)


def _filter_visibility(rows, mode, query):
    return [visible and (mode != 'IMPORTED' or imported) and (not query or query in name)
            for name, imported, visible in rows]


def visible_rig_action_mask(
    armature: bpy.types.Object, actions: Sequence[bpy.types.Action], *, filter_mode: str = 'ALL', query: str = '',
    scene: bpy.types.Scene | None = None,
) -> list[bool]:
    """Filter Actions using one scan of companion references, rig meshes, and slot users."""
    rows = _scan_visibility(armature, actions, scene=scene)
    return _filter_visibility(rows, filter_mode, query.casefold())


def clear_clip_list_cache() -> None:
    _clip_visibility.clear()
    _clip_queries.clear()


def clip_list_query(rig, scene) -> str:
    return _clip_queries.get((rig.session_uid, scene.session_uid if scene is not None else 0), '')


def _visibility_key(rig, actions, scene):
    animation = rig.animation_data
    action = animation.action if animation is not None else None
    slot = active_action_slot(rig) if action is not None and supports_slotted_actions() else None
    bone = rig.data.bones.active if rig.data is not None else None
    parent = bone.parent if bone is not None else None
    return (cache_revision(), rig.session_uid, len(actions), action.session_uid if action is not None else 0,
            action.name if action is not None else '', slot.handle if slot is not None else 0,
            bone.name if bone is not None else '', parent.name if parent is not None else '',
            scene.session_uid if scene is not None else 0)


def _visibility_entry(rig, actions, scene):
    key = _visibility_key(rig, actions, scene)
    if key not in _clip_visibility:
        _clip_visibility[key] = _scan_visibility(rig, actions, scene=scene), {}
        if len(_clip_visibility) > _CACHE_LIMIT:
            _clip_visibility.popitem(last=False)
    _clip_visibility.move_to_end(key)
    return _clip_visibility[key]


def refresh_clip_list_cache(rig, mode=None, *, scene=None) -> None:
    """Resolve rig bindings after an explicit clip operation."""
    if rig_options(rig) is None:
        return
    scene = scene if scene is not None else getattr(bpy.context, 'scene', None)
    actions = bpy.data.actions
    _clip_visibility.pop(_visibility_key(rig, actions, scene), None)
    _visibility_entry(rig, actions, scene)


def cached_rig_action_mask(rig, actions, *, query='', scene=None) -> list[bool]:
    """Reuse visibility and the last name search for each filter mode."""
    scene = scene if scene is not None else getattr(bpy.context, 'scene', None)
    mode = rig_options(rig).clip_list_filter
    query = query.casefold()
    _clip_queries[rig.session_uid, scene.session_uid if scene is not None else 0] = query
    rows, filters = _visibility_entry(rig, actions, scene)
    previous = filters.get(mode)
    if previous is None or previous[0] != query:
        previous = filters[mode] = query, _filter_visibility(rows, mode, query)
    return previous[1]
