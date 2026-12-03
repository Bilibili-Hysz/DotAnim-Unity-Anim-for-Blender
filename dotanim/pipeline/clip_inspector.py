# SPDX-License-Identifier: GPL-3.0-or-later
"""Summarize rig Actions for the clip list and inspector."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from math import isfinite

import bpy

from ..core.codec.yaml_bindings import is_empty_script_ref
from ..core.ir import AnimEvent
from ..platform.action_io import (
    action_channel_layout, action_channel_signature, action_frame_range, collect_action_channel_summary, find_action_slot,
    find_key_action_slot, is_companion_action, iter_action_slots,
)
from ..platform.lifecycle import scene_epoch, scene_epoch_handlers_installed
from ..platform.rig_inspector import inspect_armature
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
_CacheKey = tuple[int, int, int, tuple[int, ...]]
_cache: OrderedDict[_CacheKey, tuple[float, ClipContentSummary]] = OrderedDict()
_recent_keys: dict[tuple[int, int, int], _CacheKey] = {}


def clear_inspector_cache() -> None:
    _cache.clear()
    _recent_keys.clear()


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
    prefix = (action.as_pointer(), armature.as_pointer(), scene_epoch())
    key = _recent_keys.get(prefix)
    if key is not None:
        expected = key[-1]
        # Blender invalidates key and mute edits through the epoch while registered.
        # Standalone callers can edit curves without lifecycle handlers.
        if scene_epoch_handlers_installed():
            valid = expected[:2] == action_channel_layout(action)
        else:
            valid = expected == action_channel_signature(action)
        if valid:
            cached_fps, summary = _cache[key]
            if summary.action_name == action.name and (
                summary.fps is not None or not summary.events or cached_fps == scene_fps
            ):
                _cache.move_to_end(key)
                return summary
        del _cache[key]

    rig = inspect_armature(armature)
    channels = collect_action_channel_summary(action, armature, rig.meshes)
    kind, fps, loop, events, unmatched_shapes, unmatched_transforms = read_clip_inspector_meta(action)
    try:
        origin = export_origin(action, 1.0)
    except (TypeError, ValueError, OverflowError):
        origin = 1.0
    if not isfinite(origin):
        origin = 1.0
    rate = fps if fps is not None else scene_fps
    source = get_source_path(action)
    summary = ClipContentSummary(
        action.name, kind.title(), fps, loop, action_frame_range(action), str(source) if source is not None else '',
        RigContentSummary(channels.has_root_transform,
                          tuple(BoneTrackSummary(name, tags) for name, tags in sorted(channels.bone_channels.items())),
                          channels.bone_keyframe_count, unmatched_transforms),
        tuple(ShapeKeyTrackSummary(*row) for row in channels.shapekeys), unmatched_shapes,
        tuple(_event_summary(event, origin + rate * event.time) for event in events),
    )
    key = (*prefix, channels.signature)
    _cache[key] = scene_fps, summary
    _recent_keys[prefix] = key
    if len(_cache) > _CACHE_LIMIT:
        oldest, _ = _cache.popitem(last=False)
        del _recent_keys[oldest[:3]]
    return summary


def clip_badge_summary(
    armature: bpy.types.Object, action: bpy.types.Action, *, scene_fps: float = 60.0,
) -> ClipBadgeSummary:
    summary = inspect_rig_clip(armature, action, scene_fps=scene_fps)
    return ClipBadgeSummary(summary.clip_type, CLIP_TYPE_KEY in action,
                            summary.rig.has_root_transform or bool(summary.rig.bones),
                            bool(summary.blendshapes), len(summary.events))


def is_visible_rig_action(
    armature: bpy.types.Object, action: bpy.types.Action, *, filter_mode: str = 'ALL',
) -> bool:
    """Check whether an Action can appear in the rig's clip list."""
    if is_companion_action(action) or (filter_mode == 'IMPORTED' and CLIP_TYPE_KEY not in action):
        return False
    if find_action_slot(action, armature, 'OBJECT') is not None:
        return True
    if not any(True for _ in iter_action_slots(action)):
        return True
    return any(
        find_key_action_slot(action, keys)[1] is not None
        for mesh in inspect_armature(armature).meshes.values() if (keys := mesh.data.shape_keys) is not None
    )
