# SPDX-License-Identifier: GPL-3.0-or-later
"""Action bindings for both layered and flat Blender Actions."""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from math import hypot
from typing import TYPE_CHECKING, Iterator

import bpy

from ..core.diagnostics import Message
from ..core.math_utils import BezierPoint

SUPPORTS_SLOTTED_ACTIONS = hasattr(bpy.types.Action, "slots")
if not SUPPORTS_SLOTTED_ACTIONS:
    # Blender can expose RNA properties on instances and in bl_rna only.
    SUPPORTS_SLOTTED_ACTIONS = 'slots' in getattr(getattr(bpy.types.Action, 'bl_rna', None), 'properties', ())
_LEGACY_KEY_ACTIONS = 'unity_anim_legacy_key_actions'
LEGACY_SLOT_NAME = 'unity_anim_legacy_slot_name'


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
    return _LegacyActionSlot(target, id_type, target.get(LEGACY_SLOT_NAME, owner_name or target.name))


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


def iter_slot_fcurves(
    action: bpy.types.Action | None, slot: ActionSlot | None,
) -> Iterator[bpy.types.FCurve]:
    """Yield all curves for a binding in strip order."""
    for bag in iter_slot_channelbags(action, slot):
        yield from channelbag_fcurves(bag)


def action_frame_range(action: bpy.types.Action) -> tuple[float, float] | None:
    """Return the frame bounds of populated curves across all the Action's bindings."""
    targets = [action]
    if SUPPORTS_SLOTTED_ACTIONS:
        # Upgraded files can retain separate companion Actions with native slots.
        targets.extend(target for target in action.get(_LEGACY_KEY_ACTIONS, {}).values() if target is not None)
    bounds = None
    for target in targets:
        for slot in iter_action_slots(target):
            for curve in iter_slot_fcurves(target, slot):
                if curve.keyframe_points or curve.sampled_points:
                    start, end = curve.range()
                    bounds = (start, end) if bounds is None else (min(bounds[0], start), max(bounds[1], end))
    return bounds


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


def slot_metadata_owner(action: bpy.types.Action, slot: ActionSlot) -> tuple[bpy.types.Action, str]:
    """Return the Action and stable slot key for per-binding metadata."""
    if SUPPORTS_SLOTTED_ACTIONS:
        return action, str(slot.handle)
    return slot.target, ''


def nla_strip_slot(strip: bpy.types.NlaStrip) -> ActionSlot | None:
    """Resolve the binding for an NLA strip."""
    if SUPPORTS_SLOTTED_ACTIONS:
        return strip.action_slot
    return _flat_slot(strip.action) if strip.action is not None else None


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
        target[LEGACY_SLOT_NAME] = slot_name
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
    # Older fitted Actions can request alignment at a corner. Keep those
    # controls intact, while letting Blender round genuinely aligned handles.
    corners = set()
    if keyframe_types is not None:
        for i, point in enumerate(points):
            if point.handle_left_type != 'ALIGNED' or point.handle_right_type != 'ALIGNED':
                continue
            lx, ly = point.frame - point.handle_left[0], point.value - point.handle_left[1]
            rx, ry = point.handle_right[0] - point.frame, point.handle_right[1] - point.value
            if abs(lx * ry - ly * rx) > 1e-7 * hypot(lx, ly) * hypot(rx, ry) or lx * rx + ly * ry < 0:
                corners.add(i)
    fcurve = _reset_fcurve(channelbag, data_path, index, len(points))
    keys = fcurve.keyframe_points

    handles = {name: array('f', (value for point in points for value in getattr(point, name)))
               for name in ('handle_left', 'handle_right')}

    def write_points() -> None:
        keys.foreach_set("co", array('f', (value for point in points for value in (point.frame, point.value))))
        for name in ('handle_left_type', 'handle_right_type'):
            items = _KEY_ENUMS[name]
            keys.foreach_set(name, array('i', (items['FREE' if i in corners else getattr(point, name)]
                                               for i, point in enumerate(points))))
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
        else:
            recalc()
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


def ensure_armature_pose(armature: bpy.types.Object) -> None:
    """Flush Edit Mode bones and initialize the pose before reading it or binding a slot."""
    if armature.mode == 'EDIT' and hasattr(armature, 'update_from_editmode'):
        armature.update_from_editmode()
    if armature.type == 'ARMATURE' and armature.pose is None:
        # Older Blender releases dereference the pose in the native slot setter.
        bpy.context.view_layer.update()
        if armature.pose is None:
            raise ValueError(Message('The armature pose is unavailable in the active view layer'))


def assign_action_slot(datablock: bpy.types.ID, action: bpy.types.Action, slot: ActionSlot) -> None:
    """Bind a typed slot to the datablock's active Action."""
    if SUPPORTS_SLOTTED_ACTIONS:
        if slot not in action.slots[:]:
            raise ValueError(Message('The Action slot does not belong to the Action'))
        if isinstance(datablock, bpy.types.Object) and datablock.pose is None:
            ensure_armature_pose(datablock)
    animation = datablock.animation_data_create()
    if SUPPORTS_SLOTTED_ACTIONS:
        animation.action = action
        if animation.action != action:
            raise ValueError(Message('The Action could not be assigned to its target'))
        if animation.action_slot == slot:
            return
    set_action_slot(datablock, slot)
    if SUPPORTS_SLOTTED_ACTIONS and animation.action_slot != slot:
        raise ValueError(Message('The Action slot is incompatible with its target'))


def _restore_action_binding(
    owner: bpy.types.ID, action: bpy.types.Action | None, slot: ActionSlot | None,
    last_identifier: str | None,
) -> None:
    animation = owner.animation_data
    if animation.action != action:
        animation.action = action
    if SUPPORTS_SLOTTED_ACTIONS:
        if animation.action_slot != slot:
            set_action_slot(owner, slot)
        animation.last_slot_identifier = last_identifier


def _restore_rotation_mode(target: bpy.types.Object | bpy.types.PoseBone, mode: str) -> None:
    if target.rotation_mode != mode:
        target.rotation_mode = mode


@contextmanager
def suspended_action(owner: bpy.types.ID) -> Iterator[None]:
    """Temporarily detach the active Action while retaining drivers and NLA settings."""
    animation = owner.animation_data
    previous = animation.action
    slot = active_action_slot(owner)
    identifier = getattr(animation, 'last_slot_identifier', None)
    try:
        animation.action = None
        yield
    finally:
        _restore_action_binding(owner, previous, slot, identifier)


@contextmanager
def staged_import_action(
    name: str, armature: bpy.types.Object,
) -> Iterator[tuple[bpy.types.Action, dict[bpy.types.ID, ActionSlot | None], ExitStack]]:
    """Write a new Action before binding it and roll back any partial commit."""
    action = create_slotted_action(name)
    bindings: dict[bpy.types.ID, ActionSlot | None] = {}
    with ExitStack() as rollback:
        rollback.callback(_remove_import_action, action)
        for target in (armature, *armature.pose.bones):
            rollback.callback(_restore_rotation_mode, target, target.rotation_mode)
        yield action, bindings, rollback
        for owner, slot in bindings.items():
            if (animation := owner.animation_data) is None:
                rollback.callback(owner.animation_data_clear)
            else:
                rollback.callback(
                    _restore_action_binding, owner, animation.action, active_action_slot(owner),
                    getattr(animation, 'last_slot_identifier', None),
                )
                previous = animation.action
                if previous is not None and previous.users <= 1 and not previous.use_fake_user:
                    rollback.callback(setattr, previous, 'use_fake_user', False)
                    previous.use_fake_user = True
            if slot is not None:
                assign_action_slot(owner, action, slot)
            elif animation is not None and animation.action is not None:
                animation.action = None
                if animation.action is not None:
                    raise ValueError(Message('The Action could not be cleared from its target'))
                if isinstance(owner, bpy.types.Key):
                    for block in owner.key_blocks:
                        if block == owner.reference_key or block.value == 0.0:
                            continue
                        rollback.callback(setattr, block, 'value', block.value)
                        # Blender clamps assignments to the slider range.
                        for prop, excludes_zero in (('slider_min', block.slider_min > 0),
                                                    ('slider_max', block.slider_max < 0)):
                            if excludes_zero:
                                rollback.callback(setattr, block, prop, getattr(block, prop))
                                setattr(block, prop, 0.0)
                        block.value = 0.0
        rollback.pop_all()


def _remove_import_action(action: bpy.types.Action) -> None:
    companions = list(action.get(_LEGACY_KEY_ACTIONS, {}).values())
    bpy.data.actions.remove(action)
    for companion in companions:
        if companion is not None and not companion.users:
            bpy.data.actions.remove(companion)


def find_action_slot(action: bpy.types.Action, owner: bpy.types.ID, id_type: str) -> ActionSlot | None:
    """Resolve a slot from an existing binding, owner name or compatible unbound channels."""
    animation = owner.animation_data
    active = active_action_slot(owner)
    if (SUPPORTS_SLOTTED_ACTIONS and active is not None and animation.action == action
            and active.target_id_type == id_type):
        return active
    slots = [slot for slot in iter_action_slots(action) if slot.target_id_type == id_type]
    if not SUPPORTS_SLOTTED_ACTIONS and active is not None:
        match = next((slot for slot in slots if slot.target == active.target), None)
        if match is not None:
            return match
    if animation is not None:
        if SUPPORTS_SLOTTED_ACTIONS:
            bound = {slot for track in animation.nla_tracks for strip in track.strips
                     if strip.action == action and (slot := nla_strip_slot(strip)) in slots}
        else:
            targets = {strip.action for track in animation.nla_tracks for strip in track.strips}
            bound = {slot for slot in slots if slot.target in targets}
        if len(bound) == 1:
            return next(iter(bound))
    if SUPPORTS_SLOTTED_ACTIONS and id_type == 'OBJECT':
        slots = [slot for slot in slots if _slot_available_to(slot, owner)]
    named = next((slot for slot in slots if slot.name_display == owner.name), None)
    if named is not None or id_type != 'OBJECT' or len(slots) != 1:
        return named
    slot = slots[0]
    return slot if _slot_paths_resolve(action, slot, owner) else None


def find_legacy_companion_key_action(
    action: bpy.types.Action, keys: bpy.types.Key,
) -> tuple[bpy.types.Action, ActionSlot] | None:
    """Resolve a separate ShapeKey Action retained when Blender upgrades a flat Action."""
    if not SUPPORTS_SLOTTED_ACTIONS:
        return None
    companions = action.get(_LEGACY_KEY_ACTIONS, {})
    if (companion := companions.get(keys.name)) is not None:
        if (slot := find_action_slot(companion, keys, 'KEY')) is not None:
            return companion, slot
        slot = next((slot for slot in companion.slots if slot.target_id_type == 'KEY'), None)
        return (companion, slot) if slot is not None else None
    matches = []
    for name, companion in companions.items():
        if companion is None:
            continue
        if (slot := find_action_slot(companion, keys, 'KEY')) is not None:
            return companion, slot
        if bpy.data.shape_keys.get(name) is None:
            matches.extend(
                (companion, slot) for slot in companion.slots
                if slot.target_id_type == 'KEY' and _slot_available_to(slot, keys)
                and _slot_paths_resolve(companion, slot, keys)
            )
    return matches[0] if len(matches) == 1 else None


def _slot_available_to(slot: ActionSlot, owner: bpy.types.ID) -> bool:
    users = getattr(slot, 'users', None)
    if users is None:
        return True
    bound = users()
    return not bound or owner in bound


def _slot_paths_resolve(action: bpy.types.Action, slot: ActionSlot, owner: bpy.types.ID) -> bool:
    for curve in iter_slot_fcurves(action, slot):
        try:
            owner.path_resolve(curve.data_path)
        except ValueError:
            return False
    return True


def object_slot_for_export(action: bpy.types.Action, owner: bpy.types.Object) -> ActionSlot | None:
    """Reject an Action whose OBJECT slots belong to other targets."""
    slot = find_action_slot(action, owner, 'OBJECT')
    if slot is None and any(binding.target_id_type == 'OBJECT' for binding in iter_action_slots(action)):
        raise ValueError(Message('The Action has no compatible OBJECT slot for the armature'))
    return slot
