# SPDX-License-Identifier: GPL-3.0-or-later
"""Bridge Unity GameObject.m_IsActive curves to object custom properties."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite

import bpy

from ..core.codec.yaml_bindings import (
    is_binary_activation_value,
    is_valid_binary_activation_track,
    make_activation_float_track,
    normalize_binary_activation_value,
)
from ..core.hierarchy import normalize_unity_path
from ..core.ir import FloatTrack
from ..core.math_utils import snap_near_integer_frames
from ..platform import blend_schema as schema
from ..platform.action_io import (
    action_owns_binding,
    active_action_slot,
    ensure_hierarchy_slot,
    find_action_slot,
    hierarchy_bindings,
    iter_object_bindings,
    keyframe_samples,
    slot_binding_key,
    slot_channelbag,
    set_fcurve_constant_keys,
)
from ..platform.clip_properties import get_clip_property, set_clip_property
from ..platform.i18n_catalog import CONTEXT
from ..platform.rig_inspector import RigInfo, object_unity_name, sibling_unity_names
from .visual_binding import active_driver_channels, slot_fcurves

ACTIVATION_PROP = schema.ACTIVATION_PROP
ACTIVATION_DATA_PATH = f'["{ACTIVATION_PROP}"]'
ACTIVATION_PATHS = schema.ACTIVATION_PATHS
ACTIVATION_TOOLTIP = "Bridge Unity GameObject.m_IsActive tracks to editable timeline keys"
ACTIVATION_OMISSION_WARNING = "Bridged Unity Activation Tracks were omitted because 'Unity Activation Tracks' is disabled."
ACTIVATION_COLLISION_WARNING = "Multiple Unity activation tracks resolved to the same Blender object and were preserved as opaque curves"
ACTIVATION_MISSING_OBJECT = "Missing activation object: {path}"
ACTIVATION_MISSING_CURVE = "Missing activation curve: {path}"
ACTIVATION_CONFLICT = "Conflicting activation ownership: {path}"
ACTIVATION_DRIVER_ERROR = "Activation track '{path}' cannot use Blender drivers"
ACTIVATION_MODIFIER_ERROR = "Activation track '{path}' cannot use F-Curve modifiers"
ACTIVATION_BINARY_ERROR = "Activation track '{path}' must use binary 0/1 keyframes"
ACTIVATION_INTERPOLATION_ERROR = "Activation track '{path}' must use CONSTANT interpolation for binary transitions"
ACTIVATION_WRITE_ERROR = "Activation track {path!r} could not be written as CONSTANT keys"


def _relative_path(obj: bpy.types.Object, ancestor: bpy.types.Object, leaf: str) -> str | None:
    names = [leaf]
    current = obj.parent
    while current is not None and current != ancestor:
        if name := object_unity_name(current):
            names.append(name)
        current = current.parent
    return "/".join(reversed(names)) if current == ancestor else None


def activation_target_objects(
    root: bpy.types.Object, rig: RigInfo, *, scene: bpy.types.Scene | None = None
) -> dict[str, bpy.types.Object]:
    if rig.objects:
        return dict(rig.objects)
    candidates: dict[str, bpy.types.Object] = {"": root}
    leaves = {name: path.rsplit("/", 1)[-1] for name, path in rig.mesh_paths.items()}
    pending = [(root, "")]
    while pending:
        obj, path = pending.pop()
        children = obj.children
        segments = sibling_unity_names(children, resolved=leaves)
        for child in children:
            child_path = normalize_unity_path(f"{path}/{segments[child.name]}")
            candidates[child_path] = child
            pending.append((child, child_path))
    for mesh in rig.meshes.values():
        candidates.setdefault(rig.mesh_paths[mesh.name], mesh)
        if root.parent is not None and (path := _relative_path(mesh, root.parent, leaves[mesh.name])):
            candidates.setdefault(normalize_unity_path(path), mesh)
    return candidates


def resolve_activation_object(
    root: bpy.types.Object,
    rig: RigInfo,
    unity_path: str,
    *,
    candidates: dict[str, bpy.types.Object] | None = None,
    scene: bpy.types.Scene | None = None,
) -> bpy.types.Object | None:
    candidates = activation_target_objects(root, rig, scene=scene) if candidates is None else candidates
    path = normalize_unity_path(unity_path)
    if not path:
        return root
    if (obj := candidates.get(path)) is not None:
        return obj
    for prefix in (f"{root.name}/", f"{rig.unity_armature_name}/", "Armature/"):
        if path.startswith(prefix) and (obj := candidates.get(path.removeprefix(prefix))) is not None:
            return obj
    leaf = path.rsplit("/", 1)[-1]
    matches = {obj for key, obj in candidates.items() if key.rsplit("/", 1)[-1] == leaf or obj.name == leaf}
    return next(iter(matches)) if len(matches) == 1 else None


def read_activation_bindings(action, slot) -> list[dict[str, str]]:
    raw = get_clip_property(action, slot, ACTIVATION_PATHS, [])
    try:
        rows = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError, RecursionError):
        return []
    if not isinstance(rows, list):
        return []
    return [
        {"path": row["path"], "object": row["object"], "slot_key": row.get("slot_key", "")}
        for row in rows
        if isinstance(row, dict)
        and all(isinstance(row.get(key), str) for key in ("path", "object"))
        and isinstance(row.get("slot_key", ""), str)
    ]


def has_recorded_activation_tracks(action, slot) -> bool:
    return bool(read_activation_bindings(action, slot))


def _activation_bindings(action, records, root, rig, scene):
    if not records:
        return
    candidates = activation_target_objects(root, rig, scene=scene)
    objects = {obj.name: obj for obj in candidates.values()}
    by_key, by_name, by_path = {}, {}, {}
    for target, slot, path in iter_object_bindings(action):
        binding = target, slot
        # Native handles are scoped to their Action. Upgraded flat companions
        # can have the same handle as the primary Action's root slot.
        if target == action and (key := slot_binding_key(target, slot)):
            by_key[key] = binding
        by_name[slot.name_display] = binding
        if path is not None:
            by_path[path] = binding
    live = {}
    for obj in objects.values():
        if (slot := active_action_slot(obj)) is not None:
            live.setdefault((obj.animation_data.action, slot), []).append(obj)
    used_slots, used_objects, used_paths = set(), set(), set()
    for record in records:
        key, name, path = record["slot_key"], record["object"], record["path"]
        binding = by_key.get(key) if key else by_name.get(name) or by_path.get(path)
        obj = objects.get(name)
        owners = live.get(binding, ())
        if obj is None and len(owners) == 1:
            obj = owners[0]
        if obj is None and binding:
            obj = objects.get(binding[1].name_display)
        if obj is None:
            obj = resolve_activation_object(root, rig, path, candidates=candidates)
        if not key and binding is None and obj is not None:
            binding = by_name.get(obj.name)
        invalid_slot = key and (binding is None or slot_binding_key(*binding) != key)
        conflicting_owner = len(owners) > 1 or (owners and obj not in owners)
        if not owners and name in by_name and by_name[name] != binding:
            conflicting_owner = True
        duplicate = path in used_paths or binding in used_slots or obj in used_objects
        if invalid_slot or conflicting_owner or duplicate:
            yield record, None, None, ACTIVATION_CONFLICT
        elif obj is None or binding is None:
            yield record, None, None, ACTIVATION_MISSING_OBJECT
        else:
            used_slots.add(binding)
            used_objects.add(obj)
            used_paths.add(path)
            yield record, obj, binding, None


def activation_bound_objects(action, slot, root, rig, *, scene=None) -> dict[str, bpy.types.Object]:
    records = read_activation_bindings(action, slot)
    return {
        record["path"]: obj
        for record, obj, _, error in _activation_bindings(action, records, root, rig, scene) if not error
    }


def _restore_property(obj, had_value, previous) -> None:
    if had_value:
        obj[ACTIVATION_PROP] = previous
    elif ACTIVATION_PROP in obj:
        del obj[ACTIVATION_PROP]


def _detach_previous_activation_children(root, rig, bindings, *, scene=None):
    previous = root.animation_data.action if root.animation_data else None
    if previous is None:
        return
    previous_slot = find_action_slot(previous, root, "OBJECT")
    for prev_obj in activation_bound_objects(previous, previous_slot, root, rig, scene=scene).values():
        if prev_obj != root and prev_obj not in bindings and action_owns_binding(previous, prev_obj):
            bindings[prev_obj] = None


def import_activation_tracks(
    action,
    clip,
    root,
    rig,
    *,
    root_slot,
    root_bag,
    bindings,
    assign,
    rate,
    frame_start,
    consumed_floats,
    transaction=None,
    include_activation_tracks=True,
    scene=None,
) -> set[str]:
    if not include_activation_tracks:
        if assign and root.type == "ARMATURE":
            _detach_previous_activation_children(root, rig, bindings, scene=scene)
        return set()
    candidates = activation_target_objects(root, rig, scene=scene)
    resolved = []
    for track in clip.float_tracks:
        if is_valid_binary_activation_track(track, clip.bindings):
            obj = resolve_activation_object(root, rig, track.path, candidates=candidates, scene=scene)
            if obj is not None:
                resolved.append((track, obj))
    by_object = {}
    for track, obj in resolved:
        by_object.setdefault(obj, []).append(track)
    colliding = {obj for obj, tracks in by_object.items() if len(tracks) > 1}
    if colliding:
        warnings.warn(
            ACTIVATION_COLLISION_WARNING,
            stacklevel=2,
        )
    records = []
    bridged = set()
    for track, obj in resolved:
        if obj in colliding:
            continue
        slot = root_slot if obj == root else bindings.get(obj)
        if obj == root:
            bag = root_bag
        elif slot is not None:
            bag = slot_channelbag(action, slot)
            if bag is None:
                raise ValueError(f"Missing channelbag for activation object {track.path!r}")
        else:
            existing = hierarchy_bindings(action, {"": root, track.path: obj}, root_slot)
            if obj in existing:
                target_action, slot = existing[obj]
                bag = slot_channelbag(target_action, slot)
                if bag is None:
                    raise ValueError(f"Missing channelbag for activation object {track.path!r}")
            else:
                slot, bag = ensure_hierarchy_slot(action, obj, track.path)
        had_value = ACTIVATION_PROP in obj
        previous = obj.get(ACTIVATION_PROP)
        if transaction is not None:
            transaction.callback(_restore_property, obj, had_value, previous)
        try:
            obj[ACTIVATION_PROP] = int(round(normalize_binary_activation_value(track.keyframes[0].value)))
            obj.id_properties_ui(ACTIVATION_PROP).update(
                min=0,
                max=1,
                soft_min=0,
                soft_max=1,
                step=1,
                description="Unity GameObject.m_IsActive (timeline only)",
            )
            raw_frames = [frame_start + key.time * rate for key in track.keyframes]
            frames = snap_near_integer_frames(raw_frames, fps=rate, frame_start=frame_start)
            points = [
                (frame, normalize_binary_activation_value(key.value))
                for frame, key in zip(frames, track.keyframes, strict=True)
            ]
            curve = set_fcurve_constant_keys(bag, ACTIVATION_DATA_PATH, 0, points)
            if any(key.interpolation != "CONSTANT" for key in curve.keyframe_points):
                raise ValueError(ACTIVATION_WRITE_ERROR.format(path=track.path))
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            if transaction is None:
                _restore_property(obj, had_value, previous)
            raise
        if assign and bindings.get(obj) is None:
            bindings[obj] = slot
        consumed_floats.add(id(track))
        bridged.add(track.path)
        records.append(
            {"path": track.path, "object": obj.name, "slot_key": slot_binding_key(action, slot)}
        )
    set_clip_property(action, root_slot, ACTIVATION_PATHS, json.dumps(records) if records else None)
    if assign and root.type == "ARMATURE":
        _detach_previous_activation_children(root, rig, bindings, scene=scene)
    return bridged


def export_activation_tracks(
    action,
    root,
    rig,
    metadata_slot,
    *,
    rate,
    frame_start,
    include_activation_tracks,
    scene=None,
) -> tuple[list[FloatTrack], set[str], list[str]]:
    records = read_activation_bindings(action, metadata_slot)
    if not records or not include_activation_tracks:
        return [], set(), []
    tracks = []
    editable = set()
    blockers = []
    for record, obj, binding, error in _activation_bindings(action, records, root, rig, scene):
        path = record["path"]
        if error:
            blockers.append(bpy.app.translations.pgettext_iface(error, CONTEXT).format(path=path))
            continue
        target_action, target_slot = binding
        drivers = active_driver_channels(obj.animation_data)
        if (ACTIVATION_DATA_PATH, 0) in drivers or any(channel == ACTIVATION_DATA_PATH for channel, _ in drivers):
            raise ValueError(ACTIVATION_DRIVER_ERROR.format(path=path))
        curve = slot_fcurves(target_action, target_slot).get((ACTIVATION_DATA_PATH, 0))
        if curve is not None and any(not modifier.mute for modifier in curve.modifiers):
            raise ValueError(ACTIVATION_MODIFIER_ERROR.format(path=path))
        if curve is None or curve.is_empty or curve.mute:
            blockers.append(bpy.app.translations.pgettext_iface(ACTIVATION_MISSING_CURVE, CONTEXT).format(path=path))
            continue
        samples = sorted(keyframe_samples(curve), key=lambda item: item[0])
        if not samples or any(not isfinite(frame) or not is_binary_activation_value(value) for frame, value, _ in samples):
            raise ValueError(ACTIVATION_BINARY_ERROR.format(path=path))
        for left, right in pairwise(samples):
            if normalize_binary_activation_value(left[1]) != normalize_binary_activation_value(right[1]) and left[2] != "CONSTANT":
                raise ValueError(ACTIVATION_INTERPOLATION_ERROR.format(path=path))
        points = [
            ((frame - frame_start) / rate, normalize_binary_activation_value(value))
            for frame, value, _ in samples
        ]
        tracks.append(make_activation_float_track(path, points))
        editable.add(path)
    return tracks, editable, blockers


@dataclass(frozen=True, slots=True)
class ActivationTrackSummary:
    path: str
    object_name: str
    keyframe_count: int


def summarize_activation_tracks(action, metadata_slot, root, rig, *, scene=None) -> tuple[ActivationTrackSummary, ...]:
    records = read_activation_bindings(action, metadata_slot)
    if not records:
        return ()
    summaries = []
    for record, obj, binding, _ in _activation_bindings(action, records, root, rig, scene):
        curves = slot_fcurves(*binding) if binding is not None else {}
        curve = curves.get((ACTIVATION_DATA_PATH, 0))
        name = obj.name if obj else record["object"]
        summaries.append(ActivationTrackSummary(record["path"], name, len(curve.keyframe_points) if curve else 0))
    return tuple(summaries)
