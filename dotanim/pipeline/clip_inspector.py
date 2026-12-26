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
    companion_actions,
    collect_action_channel_summary,
    find_action_slot,
    find_key_action_slot,
    index_slot_bindings,
    iter_action_slots,
    legacy_companion_action_pointers,
    object_slot_count,
    rig_key_action_slots,
    is_hierarchy_action,
    slot_binding_key,
    supports_slotted_actions,
)
from ..platform.clip_properties import CLIP_TYPE_KEY, get_binding_property, get_clip_property, key_slot_count
from ..platform.namespace import RIG_PROPERTY, rig_options
from ..platform.rig_inspector import inspect_anim_target, inspect_armature
from ..platform.session_state import cache_revision, refresh_action_sync_status, watch_history
from .clip_metadata import export_origin, get_source_path, read_clip_inspector_meta
from .activation_tracks import ActivationTrackSummary, summarize_activation_tracks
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
    muted_meshes: frozenset[str] = frozenset()
    activations: tuple[ActivationTrackSummary, ...] = ()


_CACHE_LIMIT = 128


_cache: OrderedDict[tuple[int, int, int, float, str], ClipContentSummary] = OrderedDict()
_inspected_slots: OrderedDict[tuple[int, int, int, float], str] = OrderedDict()
_MeshKeys = tuple[tuple[str, int, int], ...]
_clip_visibility: OrderedDict[tuple[int, int, int, int], tuple[dict[int, bool], set[int], _MeshKeys]] = OrderedDict()
_inspected_rig_keys: OrderedDict[tuple[int, int], _MeshKeys] = OrderedDict()
_legacy_companions: dict[int, None] = {}
_clip_queries: dict[tuple[int, int, int], str] = {}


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
        arguments.append(f"{event.float_parameter:g}")
    if event.int_parameter:
        arguments.append(str(event.int_parameter))
    if not is_empty_script_ref(event.object_reference_parameter):
        arguments.append(event.object_reference_parameter.to_yaml())
    return EventSummary(event.time, frame, event.function_name, ", ".join(arguments))


def inspect_rig_clip(
    armature: bpy.types.Object,
    action: bpy.types.Action,
    *,
    scene_fps: float = 60.0,
    force: bool = False,
) -> ClipContentSummary:
    """Inspect a clip explicitly or reuse the summary in the current session revision."""
    if not force and (summary := cached_clip_summary(armature, action, scene_fps=scene_fps)) is not None:
        return summary
    watch_history()
    animation = armature.animation_data
    slot = (
        active_action_slot(armature)
        if animation is not None and animation.action == action
        else find_action_slot(action, armature, "OBJECT")
    )
    key = _summary_key(armature, action, slot, scene_fps)
    _inspected_slots[key[:-1]] = key[-1]
    _inspected_slots.move_to_end(key[:-1])
    if len(_inspected_slots) > _CACHE_LIMIT:
        _inspected_slots.popitem(last=False)
    rig = inspect_armature(armature) if armature.type == "ARMATURE" else inspect_anim_target(armature)
    channels = collect_action_channel_summary(action, armature, rig.meshes, object_slot=slot)
    key_slots = rig_key_action_slots(action, rig.meshes.values())
    metadata_slot = slot
    if slot is None and object_slot_count(action) == 0 and key_slot_count(action) > 1:
        scoped = key_slots.intersection(action.slots)
        if len(scoped) == 1:
            metadata_slot = scoped.pop()
    if force:
        refresh_action_sync_status(action, metadata_slot)
        inspect_source_fidelity(action, metadata_slot)
    kind, fps, loop, events, unmatched_shapes, unmatched_transforms = read_clip_inspector_meta(action, metadata_slot)
    origin = export_origin(action, 1.0, metadata_slot)
    rate = fps if fps is not None else scene_fps
    source = get_source_path(action, metadata_slot)
    shapes = tuple(ShapeKeyTrackSummary(*row) for row in channels.shapekeys)
    activations = summarize_activation_tracks(action, metadata_slot, armature, rig)
    muted_meshes = {track.mesh_name for track in shapes} - {track.mesh_name for track in shapes if not track.muted}
    summary = ClipContentSummary(
        action.name,
        kind.title(),
        fps,
        loop,
        action_frame_range(action) if rig.objects or is_hierarchy_action(action) else action_frame_range(
            action, object_slot=slot, key_slots=key_slots
        ),
        str(source) if source is not None else "",
        RigContentSummary(
            channels.has_root_transform,
            tuple(BoneTrackSummary(name, tags) for name, tags in sorted(channels.bone_channels.items())),
            channels.bone_keyframe_count,
            unmatched_transforms,
        ),
        shapes,
        unmatched_shapes,
        tuple(_event_summary(event, origin + rate * event.time) for event in events),
        frozenset(muted_meshes),
        activations,
    )
    _cache[key] = summary
    _cache.move_to_end(key)
    if len(_cache) > _CACHE_LIMIT:
        _cache.popitem(last=False)
    return summary


def _rig_mesh_keys(armature: bpy.types.Object, *, scene=None) -> tuple[tuple[bpy.types.Object, bpy.types.Key], ...]:
    inspect = inspect_armature if armature.type == "ARMATURE" else inspect_anim_target
    return tuple(
        (mesh, keys)
        for mesh in inspect(armature, scene=scene).meshes.values()
        if (keys := mesh.data.shape_keys) is not None
    )


def _has_visible_binding(
    armature: bpy.types.Object,
    action: bpy.types.Action,
    keys: tuple[bpy.types.Key, ...],
    bindings: SlotBindingIndex | None = None,
) -> bool:
    slots = tuple(iter_action_slots(action))
    if not slots:
        return True
    if not supports_slotted_actions() and slots[0].target_id_type == "KEY":
        return False
    if find_action_slot(action, armature, "OBJECT", bindings=bindings, slots=slots) is not None:
        return True
    return any(find_key_action_slot(action, key, bindings=bindings)[1] is not None for key in keys)


def _scan_visibility(armature, actions, *, scene=None):
    companions = legacy_companion_action_pointers()
    mesh_keys = _rig_mesh_keys(armature, scene=scene)
    keys = tuple(dict.fromkeys(keys for _, keys in mesh_keys))
    bindings = index_slot_bindings()
    visible = {}
    imported = set()
    for action in actions:
        uid = action.session_uid
        visible[uid] = action.as_pointer() not in companions and _has_visible_binding(armature, action, keys, bindings)
        if visible[uid]:
            slot = find_action_slot(action, armature, "OBJECT", bindings=bindings)
            if get_clip_property(action, slot, CLIP_TYPE_KEY) is not None:
                imported.add(uid)
    # Keep an animated mesh first for a single live binding lookup on a redraw cache miss.
    animated, idle = [], []
    for mesh, keys in mesh_keys:
        group = animated if keys.animation_data and keys.animation_data.action else idle
        group.append((mesh.name, mesh.session_uid, keys.session_uid))
    return visible, imported, tuple(animated + idle)


def _filter_visibility(actions, visibility, mode, query):
    visible, imported, _ = visibility
    return [
        visible.get(action.session_uid, False)
        and (mode != "IMPORTED" or action.session_uid in imported)
        and (not query or query in action.name.casefold())
        for action in actions
    ]


def visible_rig_action_mask(
    armature: bpy.types.Object,
    actions: Sequence[bpy.types.Action],
    *,
    filter_mode: str = "ALL",
    query: str = "",
    scene: bpy.types.Scene | None = None,
) -> list[bool]:
    """Filter Actions using one scan of companion references, rig meshes, and slot users."""
    visibility = _scan_visibility(armature, actions, scene=scene)
    return _filter_visibility(actions, visibility, filter_mode, query.casefold())


def clear_clip_list_cache() -> None:
    _clip_visibility.clear()
    _clip_queries.clear()
    _inspected_rig_keys.clear()
    _legacy_companions.clear()


def _query_key(rig, scene, area) -> tuple[int, int, int]:
    return (
        rig.session_uid,
        scene.session_uid if scene is not None else 0,
        area.as_pointer() if area is not None else 0,
    )


def clip_list_query(rig, scene, *, area=None) -> str:
    return _clip_queries.get(_query_key(rig, scene, area), "")


def _visibility_key(rig, actions, scene):
    return cache_revision(), rig.session_uid, len(actions), scene.session_uid if scene is not None else 0


def _visibility_entry(rig, actions, scene):
    key = _visibility_key(rig, actions, scene)
    entry = _clip_visibility.get(key)
    if entry is None or any(action.session_uid not in entry[0] for action in actions):
        watch_history()
        entry = _clip_visibility[key] = _scan_visibility(rig, actions, scene=scene)
        if len(_clip_visibility) > _CACHE_LIMIT:
            _clip_visibility.popitem(last=False)
    _clip_visibility.move_to_end(key)
    return entry


def cached_rig_keys(rig, scene):
    """Look up inspected mesh and ShapeKey pairs for live ownership checks."""
    key = rig.session_uid, scene.session_uid if scene is not None else 0
    pairs = []
    for name, mesh_uid, keys_uid in _inspected_rig_keys.get(key, ()):
        mesh = bpy.data.objects.get(name)
        if mesh is None or mesh.session_uid != mesh_uid or mesh.type != "MESH":
            continue
        keys = mesh.data.shape_keys
        if keys is not None and keys.session_uid == keys_uid:
            pairs.append((mesh, keys))
    return tuple(pairs)


def legacy_companion_parents(*, cached_only):
    """Cache companion membership only. Resolve live parents during explicit scans."""
    if cached_only:
        return _legacy_companions
    watch_history()
    parents = {}
    for parent in bpy.data.actions:
        for companion in companion_actions(parent):
            if companion != parent:
                uid = companion.session_uid
                if parents.setdefault(uid, parent) != parent:
                    parents[uid] = None
    _legacy_companions.clear()
    _legacy_companions.update(dict.fromkeys(parents))
    return parents


def refresh_clip_list_cache(rig, *, scene=None) -> None:
    """Resolve rig bindings after an explicit clip operation."""
    if not hasattr(bpy.types.Object, RIG_PROPERTY):
        return
    scene = scene if scene is not None else getattr(bpy.context, "scene", None)
    actions = bpy.data.actions
    if not supports_slotted_actions():
        legacy_companion_parents(cached_only=False)
    _clip_visibility.pop(_visibility_key(rig, actions, scene), None)
    _, _, keys = _visibility_entry(rig, actions, scene)
    key = rig.session_uid, scene.session_uid if scene is not None else 0
    _inspected_rig_keys[key] = keys
    _inspected_rig_keys.move_to_end(key)
    if len(_inspected_rig_keys) > _CACHE_LIMIT:
        _inspected_rig_keys.popitem(last=False)


def _active_list_animation(rig, scene, active_object):
    if rig.animation_data and rig.animation_data.action:
        return rig.animation_data
    mesh = rig if rig.type == "MESH" else active_object
    if mesh is not None and mesh.type == "MESH":
        keys = mesh.data.shape_keys
        if keys and keys.animation_data and keys.animation_data.action:
            return keys.animation_data
    inspected = _inspected_rig_keys.get((rig.session_uid, scene.session_uid if scene else 0))
    if inspected:
        name, mesh_uid, keys_uid = inspected[0]
        mesh = bpy.data.objects.get(name)
        if mesh and mesh.session_uid == mesh_uid and mesh.type == "MESH":
            keys = mesh.data.shape_keys
            if keys and keys.session_uid == keys_uid and keys.animation_data:
                return keys.animation_data
    return None


def cached_rig_action_mask(rig, actions, *, query=None, scene=None, area=None, active_object=None) -> list[bool]:
    """Filter the live Action names using cached rig compatibility."""
    scene = scene if scene is not None else getattr(bpy.context, "scene", None)
    if query is not None:
        watch_history()
        _clip_queries[_query_key(rig, scene, area)] = query.casefold()
        # Native UIList filtering also runs during redraw. Leave scene scans to explicit refresh operations.
        entry = _clip_visibility.get(_visibility_key(rig, actions, scene))
        if entry is None:
            animation = _active_list_animation(rig, scene, active_object)
            active = animation.action if animation else None
            mask = [False] * len(actions)
            if active is None or query.casefold() not in active.name.casefold():
                return mask
            if rig_options(rig).clip_list_filter == "IMPORTED" and CLIP_TYPE_KEY not in active:
                slot = getattr(animation, "action_slot", None)
                if slot is None or get_binding_property(
                    active, slot, CLIP_TYPE_KEY, allow_legacy=False, cached_only=True,
                ) is None:
                    return mask
            # Blender requires one flag per row. Use its native name lookup for the active row.
            if hasattr(actions, "find"):
                index = actions.find(active.name)
                if index >= 0 and actions[index] == active:
                    mask[index] = True
            elif active in actions:
                mask[actions.index(active)] = True
            return mask
    else:
        entry = _visibility_entry(rig, actions, scene)
    return _filter_visibility(
        actions,
        entry,
        rig_options(rig).clip_list_filter,
        clip_list_query(rig, scene, area=area),
    )
