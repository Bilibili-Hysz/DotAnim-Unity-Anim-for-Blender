# SPDX-License-Identifier: GPL-3.0-or-later
"""Action bindings for both layered and flat Blender Actions."""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, floor, hypot, isfinite
from typing import TYPE_CHECKING, Iterator

import bpy

from ..core.math_utils import BezierPoint
from .rig_inspector import inspect_armature

SUPPORTS_SLOTTED_ACTIONS = hasattr(bpy.types.Action, "slots")
if not SUPPORTS_SLOTTED_ACTIONS:
    # Blender can expose RNA properties on instances and in bl_rna only.
    SUPPORTS_SLOTTED_ACTIONS = 'slots' in getattr(getattr(bpy.types.Action, 'bl_rna', None), 'properties', ())
_LEGACY_KEY_ACTIONS = 'unity_anim_legacy_key_actions'
_LEGACY_SLOT_NAME = 'unity_anim_legacy_slot_name'


@dataclass(frozen=True)
class _LegacyActionSlot:
    target: bpy.types.Action
    target_id_type: str
    name_display: str

    @property
    def identifier(self) -> str:
        return self.name_display


@dataclass(frozen=True)
class _LegacyChannelbag:
    target: bpy.types.Action

    @property
    def fcurves(self):
        return getattr(self.target, 'fcurves')


if TYPE_CHECKING:
    ActionSlot = bpy.types.ActionSlot | _LegacyActionSlot
    Channelbag = bpy.types.ActionChannelbag | _LegacyChannelbag


def supports_slotted_actions() -> bool:
    """Check whether Blender provides native Action slots."""
    return SUPPORTS_SLOTTED_ACTIONS


def action_has_multiple_layers(action: bpy.types.Action | None) -> bool:
    """Check whether a native Action has more than one layer."""
    return bool(SUPPORTS_SLOTTED_ACTIONS and action is not None and len(getattr(action, 'layers', ())) > 1)


def _flat_slot(target, owner_name='') -> _LegacyActionSlot:
    id_type = target.id_root
    if not id_type or id_type == 'UNSPECIFIED':
        id_type = 'OBJECT'
    return _LegacyActionSlot(target, id_type, target.get(_LEGACY_SLOT_NAME, owner_name or target.name))


def iter_action_slots(action: bpy.types.Action) -> Iterator[ActionSlot]:
    """Yield the Action's native slots or its flat Action bindings."""
    if SUPPORTS_SLOTTED_ACTIONS:
        yield from action.slots
    else:
        yield _flat_slot(action)
        for name, target in action.get(_LEGACY_KEY_ACTIONS, {}).items():
            if target is not None:
                yield _LegacyActionSlot(target, 'KEY', name)


def iter_slot_channelbags(action: bpy.types.Action, slot: ActionSlot | None) -> Iterator[Channelbag]:
    """Yield the slot's channelbags in strip order."""
    if action is None or slot is None:
        return
    if not SUPPORTS_SLOTTED_ACTIONS:
        yield _LegacyChannelbag(slot.target)
        return
    for layer in action.layers:
        for strip in layer.strips:
            if strip.type == 'KEYFRAME' and (bag := strip.channelbag(slot)) is not None:
                yield bag


def slot_channelbag(action: bpy.types.Action, slot: ActionSlot | None, *, ensure: bool = False) -> Channelbag | None:
    """Get a populated bag if available, or ensure the base strip's bag for writes."""
    if ensure and SUPPORTS_SLOTTED_ACTIONS:
        return _ensure_keyframe_strip(action).channelbag(slot, ensure=True)
    empty = None
    for bag in iter_slot_channelbags(action, slot):
        if channelbag_fcurves(bag):
            return bag
        empty = bag
    return empty


def channelbag_fcurves(bag: Channelbag):
    """Return the editable F-Curve collection behind a channelbag."""
    return bag.fcurves


def iter_slot_fcurves(action: bpy.types.Action, slot: ActionSlot | None) -> Iterator[bpy.types.FCurve]:
    """Yield all curves for a binding in strip order."""
    for bag in iter_slot_channelbags(action, slot):
        yield from channelbag_fcurves(bag)


def active_action_slot(datablock: bpy.types.ID) -> ActionSlot | None:
    """Return the binding for a datablock's active Action."""
    animation = datablock.animation_data
    if animation is None or animation.action is None:
        return None
    if SUPPORTS_SLOTTED_ACTIONS:
        return animation.action_slot
    return _flat_slot(animation.action, datablock.name)


def set_action_slot(datablock: bpy.types.ID, slot: ActionSlot | None) -> None:
    """Set the active slot, binding its separate Action on flat Blender."""
    animation = datablock.animation_data
    if SUPPORTS_SLOTTED_ACTIONS:
        animation.action_slot = slot
    elif slot is not None:
        animation.action = slot.target


def action_slot_binding_key(datablock: bpy.types.ID) -> tuple | None:
    """Return a cache key tracking the active Action and slot identity."""
    animation = datablock.animation_data
    if animation is None or (active := animation.action) is None:
        return None
    slot = active_action_slot(datablock)
    handle = animation.action_slot_handle if SUPPORTS_SLOTTED_ACTIONS else 0
    return active.session_uid, active.name, handle, slot.name_display if slot else ''


def nla_strip_slot(strip: bpy.types.NlaStrip) -> ActionSlot | None:
    """Resolve the binding for an NLA strip."""
    if SUPPORTS_SLOTTED_ACTIONS:
        return strip.action_slot
    return _flat_slot(strip.action) if strip.action is not None else None


def set_nla_strip_slot(strip: bpy.types.NlaStrip, slot: ActionSlot) -> None:
    """Set a native strip binding or its flat Action."""
    if SUPPORTS_SLOTTED_ACTIONS:
        strip.action_slot = slot
    elif strip.action != slot.target:
        strip.action = slot.target


def set_nla_strip_start(strip: bpy.types.NlaStrip, start: float) -> None:
    """Set the strip start, using the UI setter where Blender provides it."""
    if hasattr(strip, 'frame_start_ui'):
        strip.frame_start_ui = start
    else:
        strip.frame_start = start


def copy_action_with_slot(action: bpy.types.Action, slot: ActionSlot) -> tuple[bpy.types.Action, ActionSlot]:
    """Copy an Action and resolve the corresponding binding on the copy."""
    duplicate = action.copy()
    # Shape companions remain shared when only the primary's curves are edited.
    if not SUPPORTS_SLOTTED_ACTIONS and slot.target == action:
        return duplicate, _flat_slot(duplicate, slot.name_display)
    return duplicate, next(candidate for candidate in iter_action_slots(duplicate)
                           if candidate.identifier == slot.identifier and candidate.target_id_type == slot.target_id_type)


def slotted_msgbus_keys() -> tuple:
    """List the RNA message bus keys that are available only with slots."""
    if SUPPORTS_SLOTTED_ACTIONS:
        return (bpy.types.AnimData, 'action_slot'), (bpy.types.ActionSlot, 'name_display')
    return ()

_BEZIER_ENUMS = ("handle_left_type", "handle_right_type", "interpolation")
_KEY_ENUMS = {
    property_name: {item.identifier: item.value for item in prop.enum_items}
    for property_name in (*_BEZIER_ENUMS, "type")
    if (prop := bpy.types.Keyframe.bl_rna.properties.get(property_name)) is not None
}
_KEY_ENUM_NAMES = {
    property_name: {value: name for name, value in items.items()}
    for property_name, items in _KEY_ENUMS.items() if property_name in _BEZIER_ENUMS
}


def _ensure_keyframe_strip(action: bpy.types.Action) -> bpy.types.ActionKeyframeStrip:
    layer = action.layers[0] if action.layers else action.layers.new("Layer")
    return layer.strips[0] if layer.strips else layer.strips.new(type='KEYFRAME')


def create_slotted_action(name: str) -> bpy.types.Action:
    """Create an Action with a base layer and keyframe strip."""
    action = bpy.data.actions.new(name)
    if SUPPORTS_SLOTTED_ACTIONS:
        _ensure_keyframe_strip(action)
    return action


def ensure_slot_channelbag(
    action: bpy.types.Action, id_type: str, slot_name: str
) -> tuple[ActionSlot, Channelbag]:
    """Return the named typed slot and its channelbag, creating them as needed."""
    if not SUPPORTS_SLOTTED_ACTIONS:
        target = action
        if id_type == 'KEY' and action.id_root != 'KEY':
            if _LEGACY_KEY_ACTIONS not in action:
                action[_LEGACY_KEY_ACTIONS] = {}
            companions = action[_LEGACY_KEY_ACTIONS]
            target = companions.get(slot_name)
            if target is None:
                target = bpy.data.actions.new(f'{action.name} · {slot_name}')
                companions[slot_name] = target
        target.id_root = id_type
        target[_LEGACY_SLOT_NAME] = slot_name
        return _flat_slot(target), _LegacyChannelbag(target)
    slot = next(
        (
            slot for slot in action.slots
            if slot.target_id_type == id_type and slot.name_display == slot_name
        ),
        None,
    )
    if slot is None:
        slot = action.slots.new(id_type=id_type, name=slot_name)
    return slot, slot_channelbag(action, slot, ensure=True)


def write_fcurve_keyframes_bulk(
    channelbag: Channelbag,
    data_path: str,
    index: int,
    points: list[tuple[float, float]],
) -> bpy.types.FCurve:
    """Replace a channel's keyframes with the given (frame, value) points."""
    fcurve = _reset_fcurve(channelbag, data_path, index, len(points))
    if points:
        fcurve.keyframe_points.foreach_set("co", array('f', (coordinate for point in points for coordinate in point)))
    fcurve.update()
    return fcurve


def _reset_fcurve(
    channelbag: Channelbag, data_path: str, index: int, count: int
) -> bpy.types.FCurve:
    fcurve = channelbag.fcurves.find(data_path, index=index)
    if fcurve is None:
        fcurve = channelbag.fcurves.new(data_path, index=index)

    keyframes = fcurve.keyframe_points
    if keyframes:
        keyframes.clear()
    if count:
        keyframes.add(count)
    return fcurve


def write_fcurve_bezier_bulk(
    channelbag: Channelbag, data_path: str, index: int, points: list[BezierPoint], *,
    preserve_duplicate_frames: bool = False, keyframe_types: Sequence[str] | None = None,
) -> bpy.types.FCurve:
    """Replace a channel's keys and Bezier handles with bulk RNA writes."""
    if keyframe_types is not None and len(keyframe_types) != len(points):
        raise ValueError('Each Bezier point needs one keyframe type')
    types = (array('i', (_KEY_ENUMS['type'][kind] for kind in keyframe_types))
             if keyframe_types is not None else None)
    # Aligning a fitted corner rotates one handle and invalidates the fit.
    # Retain alignment only where the original controls share a tangent.
    aligned = set()
    corners = set()
    if keyframe_types is not None:
        for i, point in enumerate(points):
            if point.handle_left_type == point.handle_right_type == 'ALIGNED':
                lx, ly = point.frame - point.handle_left[0], point.value - point.handle_left[1]
                rx, ry = point.handle_right[0] - point.frame, point.handle_right[1] - point.value
                if abs(lx * ry - ly * rx) > 1e-7 * hypot(lx, ly) * hypot(rx, ry) or lx * rx + ly * ry < 0:
                    corners.add(i)
                else:
                    aligned.add(i)
    fcurve = _reset_fcurve(channelbag, data_path, index, len(points))
    keys = fcurve.keyframe_points

    handles = {name: array('f', (value for point in points for value in getattr(point, name)))
               for name in ('handle_left', 'handle_right')}

    def write_handle_types() -> None:
        for name in ('handle_left_type', 'handle_right_type'):
            items = _KEY_ENUMS[name]
            keys.foreach_set(name, array('i', (items['FREE' if i in corners else getattr(point, name)]
                                               for i, point in enumerate(points))))

    def write_points() -> None:
        keys.foreach_set("co", array('f', (value for point in points for value in (point.frame, point.value))))
        write_handle_types()
        interpolation = _KEY_ENUMS['interpolation']
        keys.foreach_set('interpolation', array('i', (interpolation[point.interpolation] for point in points)))
        if types is not None:
            keys.foreach_set('type', types)
        for name, values in handles.items():
            keys.foreach_set(name, values)

    if points:
        write_points()
    fcurve.update()
    # Blender 5.3 update() coalesces keys within 0.01 frames, even distinct
    # keys on opposite sides of a jump. Restore the sorted samples and use
    # the granular handle update, which preserves their sub-frame timing.
    restored = len(keys) < len(points) and (
        preserve_duplicate_frames or all(a.frame < b.frame for a, b in zip(points, points[1:])))
    recalc = getattr(keys, 'handles_recalc', None)
    if restored:
        keys.add(len(points) - len(keys))
        write_points()
        if recalc is None:
            fcurve.update()
    if recalc is not None and (restored or aligned):
        recalc()
    if aligned and len(keys) == len(points):
        # RNA uses float32 controls. If recalculation moves an aligned handle
        # beyond its original float32 coordinates, keep that pair free and exact.
        actual = array('f', [0.]) * (2 * len(points))
        for name, expected in handles.items():
            keys.foreach_get(name, actual)
            for i in aligned:
                offset = 2 * i
                if any(abs(actual[j] - expected[j]) > max(1e-7, abs(expected[j]) * 2e-7)
                       for j in (offset, offset + 1)):
                    corners.add(i)
        changed = aligned & corners
        if changed:
            write_handle_types()
            # Retain Blender's recalculation for auto handles and endpoints.
            for name, expected in handles.items():
                keys.foreach_get(name, actual)
                for i in changed:
                    offset = 2 * i
                    actual[offset:offset + 2] = expected[offset:offset + 2]
                keys.foreach_set(name, actual)
    return fcurve


def read_fcurve_bezier(fcurve: bpy.types.FCurve) -> list[BezierPoint]:
    """Read key coordinates, handles, and modes with bulk RNA reads."""
    keys = fcurve.keyframe_points
    count = len(keys)
    if not count:
        return []
    coordinates = {name: array('f', [0.0]) * (2 * count) for name in ("co", "handle_left", "handle_right")}
    enums = {name: array('i', [0]) * count for name in _KEY_ENUM_NAMES}
    for name, values in (coordinates | enums).items():
        keys.foreach_get(name, values)
    co, left, right = (coordinates[name] for name in ("co", "handle_left", "handle_right"))
    return [BezierPoint(co[offset], co[offset + 1], (left[offset], left[offset + 1]), (right[offset], right[offset + 1]),
                        **{name: _KEY_ENUM_NAMES[name][values[index]] for name, values in enums.items()})
            for index, offset in enumerate(range(0, 2 * count, 2))]


def copy_fcurve_to_channelbag(bag: Channelbag, source: bpy.types.FCurve) -> None:
    """Copy a channel using Blender's native copier when available."""
    curves = channelbag_fcurves(bag)
    if hasattr(curves, 'new_from_fcurve'):
        curves.new_from_fcurve(source)
        return
    points = read_fcurve_bezier(source)
    if source.sampled_points:
        points = [BezierPoint(x, y, (x, y), (x, y), 'LINEAR') for sample in source.sampled_points for x, y in (sample.co,)]
    curve = write_fcurve_bezier_bulk(bag, source.data_path, source.array_index, points)
    curve.extrapolation, curve.mute = source.extrapolation, source.mute
    for key, original in zip(curve.keyframe_points, source.keyframe_points):
        for prop in ('easing', 'back', 'amplitude', 'period', 'type'):
            setattr(key, prop, getattr(original, prop))
    for original in source.modifiers:
        modifier = curve.modifiers.new(original.type)
        for prop in original.bl_rna.properties:
            if not prop.is_readonly and prop.type not in {'POINTER', 'COLLECTION'}:
                setattr(modifier, prop.identifier, getattr(original, prop.identifier))
        if original.type == 'ENVELOPE':
            for point in original.control_points:
                copy = modifier.control_points.add(point.frame)
                copy.min, copy.max = point.min, point.max


def assign_action_slot(datablock: bpy.types.ID, action: bpy.types.Action, slot: ActionSlot) -> None:
    """Bind a typed slot to the datablock's active Action."""
    animation = datablock.animation_data_create()
    if SUPPORTS_SLOTTED_ACTIONS:
        animation.action = action
    set_action_slot(datablock, slot)


def find_action_slot(action: bpy.types.Action, owner: bpy.types.ID, id_type: str) -> ActionSlot | None:
    """Resolve a slot by existing binding, owner name, or a sole OBJECT slot."""
    animation = owner.animation_data
    active = active_action_slot(owner)
    if SUPPORTS_SLOTTED_ACTIONS and active is not None and animation.action == action:
        return active
    slots = [slot for slot in iter_action_slots(action) if slot.target_id_type == id_type]
    if not SUPPORTS_SLOTTED_ACTIONS and active is not None:
        match = next((slot for slot in slots if slot.target == active.target), None)
        if match is not None:
            return match
    if animation is not None:
        if SUPPORTS_SLOTTED_ACTIONS:
            bound = {slot for track in animation.nla_tracks for strip in track.strips
                     if strip.action == action and (slot := nla_strip_slot(strip)) is not None}
        else:
            targets = {strip.action for track in animation.nla_tracks for strip in track.strips}
            bound = {slot for slot in slots if slot.target in targets}
        if len(bound) == 1:
            return next(iter(bound))
    return next((slot for slot in slots if slot.name_display == owner.name),
                slots[0] if id_type == 'OBJECT' and len(slots) == 1 else None)


def push_action_to_nla(
    action: bpy.types.Action, armature_obj: bpy.types.Object, *,
    track_name: str | None = None, strip_start: float | None = None, include_blendshapes: bool = True,
) -> list[bpy.types.NlaStrip]:
    """Move the rig's active bindings for this Action onto synchronized NLA strips."""
    object_slot = find_action_slot(action, armature_obj, 'OBJECT')
    if object_slot is None:
        raise ValueError("The Action has no matching OBJECT slot for the armature")
    owners = (list(dict.fromkeys(mesh.data.shape_keys for mesh in inspect_armature(armature_obj).meshes.values()
                                 if mesh.data.shape_keys is not None)) if include_blendshapes else [])
    bindings = [(armature_obj, object_slot), *((keys, slot) for keys in owners
                if (slot := find_action_slot(action, keys, 'KEY')) is not None)]
    action_start, action_end = action.frame_range
    if not SUPPORTS_SLOTTED_ACTIONS and len(bindings) > 1:
        ranges = [slot.target.frame_range for _, slot in bindings]
        action_start = min(bounds[0] for bounds in ranges)
        action_end = max(bounds[1] for bounds in ranges)
    if action_end <= action_start:
        action_end = action_start + 1
    start = action_start if strip_start is None else strip_start
    if not isfinite(start):
        raise ValueError("NLA strip start must be finite")
    duration = action_end - action_start
    end = start + duration
    strips = []
    created = []
    animations = []
    try:
        for owner, slot in bindings:
            animation = owner.animation_data_create()
            if animation.use_tweak_mode:
                raise ValueError("Exit NLA Tweak Mode before pushing an Action")
            target = action if SUPPORTS_SLOTTED_ACTIONS else slot.target
            animations.append((animation, target))
            tracks = animation.nla_tracks
            track = tracks.get(track_name) if track_name else None
            initial = floor(start)
            if track is not None:
                previous = max((strip.frame_end for strip in track.strips if strip.frame_end <= start), default=start - 1)
                following = min((strip.frame_start for strip in track.strips if strip.frame_start >= end), default=end + 1)
                initial = max(initial, ceil(previous))
                if initial + duration > following or any(strip.frame_start < end and strip.frame_end > start for strip in track.strips):
                    track = None
                    initial = floor(start)
            if track is None:
                track = tracks.new()
                track.name = track_name or action.name
                created.append((tracks, track))
            strip = track.strips.new(action.name, initial, target)
            strips.append((track, strip))
            set_nla_strip_slot(strip, slot)
            strip.action_frame_start = action_start
            strip.action_frame_end = action_end
            set_nla_strip_start(strip, start)
            strip.frame_end = end
            strip.extrapolation = 'NOTHING'
    except (RuntimeError, ValueError):
        for track, strip in reversed(strips):
            track.strips.remove(strip)
        for tracks, track in reversed(created):
            tracks.remove(track)
        raise
    for animation, target in animations:
        if animation.action == target:
            animation.action = None
        animation.use_nla = True
    return [strip for _, strip in strips]


def push_locked_nla_base(context: bpy.types.Context, owner: bpy.types.Object) -> None:
    """Move the active object binding to a new, locked bottom NLA track."""
    animation = owner.animation_data
    action = animation.action
    slot = active_action_slot(owner)
    tracks = animation.nla_tracks
    first, last = action.frame_range
    track = tracks.new()
    try:
        if slot is None or slot.target_id_type != 'OBJECT':
            raise ValueError('The Action has no matching OBJECT slot for the armature')
        track.name = 'Unity_Base'
        strip = track.strips.new(action.name, floor(first), action)
        set_nla_strip_slot(strip, slot)
        strip.action_frame_start = first
        strip.action_frame_end = max(last, first + 1e-5) if last > first else first + 1
        set_nla_strip_start(strip, first)
        strip.frame_end = strip.action_frame_end
        strip.blend_type = 'REPLACE'
        if tracks[0] != track:
            _move_nla_track_to_bottom(context, owner, track)
        track.lock = True
    except (RuntimeError, ValueError):
        tracks.remove(track)
        raise
    animation.action = None
    animation.use_nla = True


def _move_nla_track_to_bottom(context: bpy.types.Context, owner: bpy.types.Object, track: bpy.types.NlaTrack) -> None:
    # RNA can insert after a track. Moving to the first position needs the NLA editor operator.
    areas = context.screen.areas if context.screen else ()
    area = next((area for area in areas if area.type == 'NLA_EDITOR'), None) or context.area
    if area is None:
        area = next((area for area in areas if area.type == 'VIEW_3D'), None)
    if area is None:
        raise RuntimeError('Could not move the Unity base to the bottom of the NLA stack')
    old_type = area.ui_type
    tracks = owner.animation_data.nla_tracks
    selection = [(item, item.select) for item in tracks if item != track]
    object_selection = [(obj, obj.select_get()) for obj in context.selected_objects if obj != owner]
    was_selected = owner.select_get()
    try:
        area.type = 'NLA_EDITOR'
        sheet = area.spaces.active.dopesheet
        filters = (sheet.show_only_selected, sheet.filter_text, sheet.filter_collection)
        try:
            sheet.show_only_selected, sheet.filter_text, sheet.filter_collection = True, '', None
            for obj, _ in object_selection:
                obj.select_set(False)
            owner.select_set(True)
            for item, _ in selection:
                item.select = False
            track.select = True
            region = next((region for region in area.regions if region.type == 'CHANNELS'), None)
            with context.temp_override(area=area, region=region):
                bpy.ops.anim.channels_move(direction='BOTTOM')
            if tracks[0] != track:
                raise RuntimeError('Could not move the Unity base to the bottom of the NLA stack')
        finally:
            sheet.show_only_selected, sheet.filter_text, sheet.filter_collection = filters
    finally:
        for item, selected in selection:
            item.select = selected
        owner.select_set(was_selected)
        for obj, selected in object_selection:
            obj.select_set(selected)
        area.ui_type = old_type


def upsert_neutral_key(bag: Channelbag, path: str, index: int, frame: float, value: float) -> None:
    """Write one neutral key on a tweak curve, retaining its other control points."""
    curve = channelbag_fcurves(bag).find(path, index=index)
    if curve is None:
        point = BezierPoint(frame, value, (frame, value), (frame, value), 'BEZIER', 'AUTO_CLAMPED', 'AUTO_CLAMPED')
        write_fcurve_bezier_bulk(bag, path, index, [point], keyframe_types=('KEYFRAME',))
        return
    key = next((key for key in curve.keyframe_points if key.co.x == frame), None)
    if key is None:
        curve.keyframe_points.insert(frame, value, options={'FAST'})
    else:
        delta = value - key.co.y
        # co_ui moves the handles with the key, when the RNA property exists.
        if hasattr(key, 'co_ui'):
            key.co_ui = (frame, value)
        else:
            key.co.y = value
            key.handle_left.y += delta
            key.handle_right.y += delta
    curve.update()
