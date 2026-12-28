# SPDX-License-Identifier: GPL-3.0-or-later
"""Action bindings for both layered and flat Blender Actions."""

from __future__ import annotations

import re
from array import array
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import chain
from math import ceil, floor, inf
from types import EllipsisType
from typing import TYPE_CHECKING, Protocol

import bpy

from ..core.math_utils import BezierPoint
from . import blend_schema as schema

SUPPORTS_SLOTTED_ACTIONS = hasattr(bpy.types.Action, "slots")
if not SUPPORTS_SLOTTED_ACTIONS:
    # Blender can expose RNA properties on instances and in bl_rna only.
    SUPPORTS_SLOTTED_ACTIONS = "slots" in getattr(getattr(bpy.types.Action, "bl_rna", None), "properties", ())
_LEGACY_OBJECT_ACTIONS = schema.LEGACY_OBJECT_ACTIONS
_HIERARCHY_SLOTS = schema.HIERARCHY_SLOTS
_LEGACY_KEY_ACTIONS = schema.LEGACY_KEY_ACTIONS
_LEGACY_COMPANION_FLAG = schema.LEGACY_COMPANION_FLAG
_KEY_OWNER = schema.KEY_OWNER
_KEY_OWNERS = schema.KEY_OWNERS
LEGACY_SLOT_NAME = schema.LEGACY_SLOT_NAME
_ALL_SLOTS = object()
POSE_CHANNEL_DEFAULTS = {
    "location": (0.0, 0.0, 0.0),
    "rotation_quaternion": (1.0, 0.0, 0.0, 0.0),
    "rotation_euler": (0.0, 0.0, 0.0),
    "rotation_axis_angle": (0.0, 0.0, 1.0, 0.0),
    "scale": (1.0, 1.0, 1.0),
}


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
        return self.target.fcurves


if TYPE_CHECKING:
    ActionSlot = bpy.types.ActionSlot | _LegacyActionSlot


class Channelbag(Protocol):
    @property
    def fcurves(self): ...


def supports_slotted_actions() -> bool:
    """Check whether Blender provides native Action slots."""
    return SUPPORTS_SLOTTED_ACTIONS


def action_has_multiple_layers(action: bpy.types.Action | None) -> bool:
    """Check whether a native Action has more than one layer."""
    return bool(SUPPORTS_SLOTTED_ACTIONS and action is not None and len(getattr(action, "layers", ())) > 1)


def _flat_slot(target, owner_name="", *, owner_type="OBJECT") -> _LegacyActionSlot:
    # Blender 4.2 has no enum item for an unused, untyped Action's zero idroot.
    if target.fcurves or LEGACY_SLOT_NAME in target:
        id_type = target.id_root
    else:
        id_type = "KEY" if target.get(_LEGACY_COMPANION_FLAG) else owner_type
    if not id_type or id_type == "UNSPECIFIED":
        id_type = owner_type
    return _LegacyActionSlot(target, id_type, target.get(LEGACY_SLOT_NAME, owner_name or target.name))


def iter_action_slots(action: bpy.types.Action) -> Iterator[ActionSlot]:
    """Yield the Action's native slots or its flat Action bindings."""
    if SUPPORTS_SLOTTED_ACTIONS:
        yield from action.slots
    else:
        yield _flat_slot(action)
        for name, target in _companion_items(action):
            yield _LegacyActionSlot(target, "KEY", name)
        for name, target in _companion_items(action, _LEGACY_OBJECT_ACTIONS):
            yield _LegacyActionSlot(target, "OBJECT", name)


def iter_slot_channelbags(action: bpy.types.Action, slot: ActionSlot | None) -> Iterator[Channelbag]:
    """Yield the slot's channelbags in strip order."""
    if action is None or slot is None:
        return
    if not SUPPORTS_SLOTTED_ACTIONS:
        yield _LegacyChannelbag(slot.target)
        return
    for layer in action.layers:
        for strip in layer.strips:
            if strip.type == "KEYFRAME" and (bag := strip.channelbag(slot)) is not None:
                yield bag


def slot_channelbag(action: bpy.types.Action | None, slot: ActionSlot | None) -> Channelbag | None:
    """Return the first existing channelbag for a binding."""
    return next(iter_slot_channelbags(action, slot), None)


def channelbag_fcurves(bag: Channelbag):
    """Return the editable F-Curve collection behind a channelbag."""
    return bag.fcurves


def iter_slot_fcurves(
    action: bpy.types.Action | None,
    slot: ActionSlot | None,
) -> Iterator[bpy.types.FCurve]:
    """Yield all curves for a binding in strip order."""
    for bag in iter_slot_channelbags(action, slot):
        yield from channelbag_fcurves(bag)


def _action_bindings(action: bpy.types.Action) -> Iterator[tuple[bpy.types.Action, ActionSlot]]:
    targets = [action]
    if SUPPORTS_SLOTTED_ACTIONS:
        # Upgraded files can retain separate companion Actions with native slots.
        targets.extend(companion_actions(action))
    for target in dict.fromkeys(targets):
        for slot in iter_action_slots(target):
            yield target, slot


def authored_key_count(action: bpy.types.Action) -> int:
    """Count authored keys in every slot, including legacy companion Actions."""
    return sum(
        len(curve.keyframe_points)
        for target, slot in _action_bindings(action)
        for curve in iter_slot_fcurves(target, slot)
    )


def action_frame_range(
    action: bpy.types.Action, *, object_slot=_ALL_SLOTS, key_slots: Collection[ActionSlot] | None = None
) -> tuple[float, float] | None:
    """Return the frame bounds of populated curves, optionally scoped to selected bindings."""
    bounds = None
    for target, slot in _action_bindings(action):
        if slot.target_id_type == "OBJECT" and object_slot is not _ALL_SLOTS and slot != object_slot:
            # A flat binding can have a different display name depending on how it was found.
            if SUPPORTS_SLOTTED_ACTIONS or object_slot is None or slot.target != object_slot.target:
                continue
        if key_slots is not None and slot.target_id_type == "KEY" and slot not in key_slots:
            continue
        for curve in iter_slot_fcurves(target, slot):
            if curve.keyframe_points or curve.sampled_points:
                start, end = curve.range()
                bounds = (start, end) if bounds is None else (min(bounds[0], start), max(bounds[1], end))
    return bounds


def active_action_slot(datablock: bpy.types.ID | None) -> ActionSlot | None:
    """Return the binding for a datablock's active Action."""
    if datablock is None:
        return None
    animation = datablock.animation_data
    if animation is None or animation.action is None:
        return None
    if SUPPORTS_SLOTTED_ACTIONS:
        return animation.action_slot
    return _flat_slot(
        animation.action, datablock.name, owner_type="KEY" if isinstance(datablock, bpy.types.Key) else "OBJECT"
    )


def is_active_action(owner, action, slot) -> bool:
    animation = owner.animation_data
    return bool(
        animation and animation.action == action and (not SUPPORTS_SLOTTED_ACTIONS or animation.action_slot == slot)
    )


def set_action_slot(datablock: bpy.types.ID, slot: ActionSlot | None) -> None:
    """Set the active slot, binding its separate Action on flat Blender."""
    animation = datablock.animation_data
    if SUPPORTS_SLOTTED_ACTIONS:
        animation.action_slot = slot
    elif slot is not None:
        animation.action = slot.target


def slot_binding_key(action, slot) -> str:
    """A native handle survives slot renames. Flat Actions have one binding."""
    return str(slot.handle) if slot is not None and hasattr(action, "slots") else ""


def object_slot_count(action) -> int:
    if not hasattr(action, "slots"):
        return 1
    return sum(slot.target_id_type == "OBJECT" for slot in action.slots)


def _companion_items(action, key=_LEGACY_KEY_ACTIONS):
    companions = action.get(key)
    if callable(items := getattr(companions, "items", None)):
        yield from ((name, target) for name, target in items() if isinstance(target, bpy.types.Action))


def companion_actions(action):
    return tuple(
        target for key in (_LEGACY_KEY_ACTIONS, _LEGACY_OBJECT_ACTIONS) for _, target in _companion_items(action, key)
    )


def is_hierarchy_action(action: bpy.types.Action) -> bool:
    return _HIERARCHY_SLOTS in action


def _is_object_hierarchy_action(action: bpy.types.Action) -> bool:
    return _HIERARCHY_SLOTS in action and "" in action.get(_HIERARCHY_SLOTS, {}).values()


def ensure_hierarchy_slot(action, obj, path):
    """Create one OBJECT binding, keeping flat child Actions owned by the primary clip."""
    target = action
    if path and not SUPPORTS_SLOTTED_ACTIONS:
        if _LEGACY_OBJECT_ACTIONS not in action:
            action[_LEGACY_OBJECT_ACTIONS] = {}
        target = bpy.data.actions.new(f"{action.name} [{path}]")
        action[_LEGACY_OBJECT_ACTIONS][obj.name] = target
        target[_LEGACY_COMPANION_FLAG] = True
    slot, bag = ensure_slot_channelbag(target, "OBJECT", obj.name)
    if _HIERARCHY_SLOTS not in action:
        action[_HIERARCHY_SLOTS] = {}
    key = str(slot.handle) if SUPPORTS_SLOTTED_ACTIONS else obj.name
    action[_HIERARCHY_SLOTS][key] = path
    return slot, bag


def _hierarchy_slot_key(action, target, slot):
    if SUPPORTS_SLOTTED_ACTIONS and target == action:
        return str(slot.handle)
    return target.get(LEGACY_SLOT_NAME)


def iter_object_bindings(action):
    """Yield each OBJECT slot with its owning Action and original hierarchy path."""
    paths = action.get(_HIERARCHY_SLOTS, {})
    for target, slot in _action_bindings(action):
        if slot.target_id_type == "OBJECT":
            bound = target if SUPPORTS_SLOTTED_ACTIONS else slot.target
            key = _hierarchy_slot_key(action, bound, slot)
            yield bound, slot, paths.get(key) if key else None


def hierarchy_bindings(action, objects, root_slot, *, include_live=False):
    """Match actual owners first, then recorded relative paths or named slots, never a lone unrelated slot."""
    bindings = {objects[""]: (action, root_slot)}
    named = {}
    recorded = {}
    for bound, slot, path in iter_object_bindings(action):
        if slot == root_slot:
            continue
        named[slot.name_display] = bound, slot
        if path:
            recorded[path] = bound, slot
    for path, obj in objects.items():
        if not path:
            continue
        binding = recorded.get(path) or named.get(obj.name)
        live = obj.animation_data.action if obj.animation_data else None
        if live is not None and (slot := active_action_slot(obj)) is not None:
            if live == action or (binding and binding[0] == live) or (include_live and not binding):
                binding = live, slot
        if binding:
            bindings[obj] = binding
    return bindings


def hierarchy_slot_paths(action, bindings):
    """Recover the stable import path for each bound object, including flat companions."""
    paths = action.get(_HIERARCHY_SLOTS, {})
    result = {}
    for obj, (target, slot) in bindings.items():
        if slot is None or slot.target_id_type != "OBJECT":
            continue
        key = _hierarchy_slot_key(action, target, slot)
        if key and key in paths:
            result[obj] = paths[key]
    return result


def missing_hierarchy_paths(action, bindings, *, published=(), authored=()):
    """Check slot ownership and the last published paths, including independent child Actions."""
    paths = action.get(_HIERARCHY_SLOTS, {})
    resolved = set()
    for target, slot in bindings.values():
        if slot is not None and slot.target_id_type == "OBJECT":
            resolved.add(_hierarchy_slot_key(action, target, slot))
    missing = {path for key, path in paths.items() if path and key not in resolved}
    missing.update(set(published).difference(authored, {""}))
    return sorted(missing)


def slot_metadata_owner(action: bpy.types.Action, slot: ActionSlot) -> tuple[bpy.types.Action, str]:
    """Return the Action and stable slot key for per-binding metadata."""
    if SUPPORTS_SLOTTED_ACTIONS:
        return action, str(slot.handle)
    return slot.target, ""


def nla_strip_slot(strip: bpy.types.NlaStrip) -> ActionSlot | None:
    """Resolve the binding for an NLA strip."""
    if SUPPORTS_SLOTTED_ACTIONS:
        return strip.action_slot
    return _flat_slot(strip.action) if strip.action is not None else None


_BEZIER_ENUMS = ("handle_left_type", "handle_right_type", "interpolation")
_KEY_ENUMS = {
    property_name: {item.identifier: item.value for item in prop.enum_items}
    for property_name in _BEZIER_ENUMS
    if (prop := bpy.types.Keyframe.bl_rna.properties.get(property_name)) is not None
}
_KEY_ENUM_NAMES = {
    property_name: {value: name for name, value in items.items()} for property_name, items in _KEY_ENUMS.items()
}


def _ensure_keyframe_strip(action: bpy.types.Action) -> bpy.types.ActionKeyframeStrip:
    layer = action.layers[0] if action.layers else action.layers.new("Layer")
    return layer.strips[0] if layer.strips else layer.strips.new(type="KEYFRAME")


def create_slotted_action(name: str) -> bpy.types.Action:
    """Create an Action with a base layer and keyframe strip."""
    action = bpy.data.actions.new(name)
    if SUPPORTS_SLOTTED_ACTIONS:
        _ensure_keyframe_strip(action)
    return action


def ensure_slot_channelbag(action: bpy.types.Action, id_type: str, slot_name: str) -> tuple[ActionSlot, Channelbag]:
    """Return the named typed slot and its channelbag, creating them as needed."""
    if not SUPPORTS_SLOTTED_ACTIONS:
        target = action
        if id_type == "KEY" and _flat_slot(action).target_id_type != "KEY":
            if not callable(getattr(action.get(_LEGACY_KEY_ACTIONS), "items", None)):
                action[_LEGACY_KEY_ACTIONS] = {}
            companions = action[_LEGACY_KEY_ACTIONS]
            target = companions.get(slot_name)
            if not isinstance(target, bpy.types.Action):
                target = bpy.data.actions.new(f"{action.name} · {slot_name}")
                target[_LEGACY_COMPANION_FLAG] = True
                companions[slot_name] = target
        target.id_root = id_type
        target[LEGACY_SLOT_NAME] = slot_name
        return _flat_slot(target), _LegacyChannelbag(target)
    slot = next(
        (slot for slot in action.slots if slot.target_id_type == id_type and slot.name_display == slot_name),
        None,
    )
    if slot is None:
        slot = action.slots.new(id_type=id_type, name=slot_name)
    return slot, _ensure_keyframe_strip(action).channelbag(slot, ensure=True)


def _reset_fcurve(channelbag: Channelbag, data_path: str, index: int, count: int) -> bpy.types.FCurve:
    fcurve = channelbag.fcurves.find(data_path, index=index)
    if fcurve is None:
        fcurve = channelbag.fcurves.new(data_path, index=index)
    elif fcurve.sampled_points:
        raise ValueError(f"Cannot write keyframes to sampled F-Curve {data_path}[{index}]")

    keyframes = fcurve.keyframe_points
    if keyframes:
        keyframes.clear()
    if count:
        keyframes.add(count)
    return fcurve


def keyframe_samples(curve: bpy.types.FCurve) -> Iterator[tuple[float, float, str]]:
    """Read only knot coordinates and interpolation for export scheduling."""
    keys = curve.keyframe_points
    if not keys:
        return
    if not hasattr(keys, "foreach_get"):
        for key in keys:
            yield key.co[0], key.co[1], key.interpolation
        return
    coordinates = array("f", [0.0]) * (2 * len(keys))
    modes = array("i", [0]) * len(keys)
    keys.foreach_get("co", coordinates)
    keys.foreach_get("interpolation", modes)
    names = _KEY_ENUM_NAMES["interpolation"]
    for i, mode in enumerate(modes):
        yield coordinates[2 * i], coordinates[2 * i + 1], names[mode]


def set_fcurve_constant_keys(
    channelbag: Channelbag, data_path: str, index: int, points: Sequence[tuple[float, float]]
) -> bpy.types.FCurve:
    """Replace a scalar F-Curve with exact constant-interpolation keyframes."""
    fcurve = _reset_fcurve(channelbag, data_path, index, len(points))
    keys = fcurve.keyframe_points

    def write_points():
        keys.foreach_set("co", array("f", [value for point in points for value in point]))
        keys.foreach_set("interpolation", array("i", [_KEY_ENUMS["interpolation"]["CONSTANT"]] * len(points)))

    if points:
        write_points()
    fcurve.update()
    if len(keys) < len(points) and all(a[0] < b[0] for a, b in zip(points, points[1:])):
        keys.add(len(points) - len(keys))
        write_points()
        if recalc := getattr(keys, "handles_recalc", None):
            recalc()
    return fcurve


def _set_bezier_points(keys, points: list[BezierPoint]) -> None:
    count = len(points)
    co = array("f", [0.0]) * (2 * count)
    left = array("f", [0.0]) * (2 * count)
    right = array("f", [0.0]) * (2 * count)
    left_types = array("i", [0]) * count
    right_types = array("i", [0]) * count
    interpolation = array("i", [0]) * count
    left_modes = _KEY_ENUMS["handle_left_type"]
    right_modes = _KEY_ENUMS["handle_right_type"]
    modes = _KEY_ENUMS["interpolation"]
    for i, point in enumerate(points):
        offset = 2 * i
        co[offset], co[offset + 1] = point.frame, point.value
        left[offset], left[offset + 1] = point.handle_left
        right[offset], right[offset + 1] = point.handle_right
        left_types[i] = left_modes[point.handle_left_type]
        right_types[i] = right_modes[point.handle_right_type]
        interpolation[i] = modes[point.interpolation]
    keys.foreach_set("co", co)
    keys.foreach_set("handle_left_type", left_types)
    keys.foreach_set("handle_right_type", right_types)
    keys.foreach_set("interpolation", interpolation)
    keys.foreach_set("handle_left", left)
    keys.foreach_set("handle_right", right)


def write_fcurve_bezier_bulk(
    channelbag: Channelbag,
    data_path: str,
    index: int,
    points: list[BezierPoint],
) -> bpy.types.FCurve:
    """Replace a channel's keys and Bezier handles with bulk RNA writes."""
    fcurve = _reset_fcurve(channelbag, data_path, index, len(points))
    keys = fcurve.keyframe_points
    if points:
        _set_bezier_points(keys, points)
    fcurve.update()
    # Blender 5.3 update() coalesces keys within 0.01 frames, even distinct
    # keys on opposite sides of a jump. Restore the sorted samples and use
    # the granular handle update, which preserves their sub-frame timing.
    restored = len(keys) < len(points) and all(a.frame < b.frame for a, b in zip(points[:-1], points[1:], strict=True))
    recalc = getattr(keys, "handles_recalc", None)
    if restored:
        keys.add(len(points) - len(keys))
        _set_bezier_points(keys, points)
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
    coordinates = {name: array("f", [0.0]) * (2 * count) for name in ("co", "handle_left", "handle_right")}
    enums = {name: array("i", [0]) * count for name in _KEY_ENUM_NAMES}
    for name, values in (coordinates | enums).items():
        keys.foreach_get(name, values)
    co, left, right = (coordinates[name] for name in ("co", "handle_left", "handle_right"))
    return [
        BezierPoint(
            co[offset],
            co[offset + 1],
            (left[offset], left[offset + 1]),
            (right[offset], right[offset + 1]),
            **{name: _KEY_ENUM_NAMES[name][values[index]] for name, values in enums.items()},
        )
        for index, offset in enumerate(range(0, 2 * count, 2))
    ]


def ensure_armature_pose(armature: bpy.types.Object) -> None:
    """Flush Edit Mode bones and initialize the pose before reading it or binding a slot."""
    if armature.mode == "EDIT" and hasattr(armature, "update_from_editmode"):
        armature.update_from_editmode()
    if armature.type == "ARMATURE" and armature.pose is None:
        # Older Blender releases dereference the pose in the native slot setter.
        bpy.context.view_layer.update()
        if armature.pose is None:
            raise ValueError("The armature pose is unavailable in the active view layer")


def _recorded_key_owner(action: bpy.types.Action, slot: ActionSlot) -> bpy.types.Key | None:
    target, handle = slot_metadata_owner(action, slot)
    owner = target.get(_KEY_OWNER)
    if SUPPORTS_SLOTTED_ACTIONS:
        owner = target.get(_KEY_OWNERS, {}).get(handle, owner)
    return owner if isinstance(owner, bpy.types.Key) and getattr(owner.user, "shape_keys", None) == owner else None


def record_key_slot_owner(
    keys: bpy.types.Key,
    action: bpy.types.Action,
    slot: ActionSlot,
    *,
    replace_existing: bool = False,
    rollback: ExitStack | None = None,
) -> None:
    """Remember the Key datablock for a binding that survives detachment or a rename."""
    target, handle = slot_metadata_owner(action, slot)
    if slot.target_id_type != "KEY" or not getattr(target, "is_editable", target.library is None):
        return
    owner = _recorded_key_owner(action, slot)
    if owner == keys or (owner is not None and not replace_existing):
        return
    properties, prop = target, _KEY_OWNER
    if SUPPORTS_SLOTTED_ACTIONS:
        if _KEY_OWNERS not in target:
            target[_KEY_OWNERS] = {}
            if rollback is not None:
                rollback.callback(target.__delitem__, _KEY_OWNERS)
        properties, prop = target[_KEY_OWNERS], handle
    if rollback is not None:
        if prop in properties:
            rollback.callback(properties.__setitem__, prop, properties[prop])
        else:
            rollback.callback(properties.__delitem__, prop)
    properties[prop] = keys


def assign_action_slot(
    datablock: bpy.types.ID,
    action: bpy.types.Action,
    slot: ActionSlot,
    *,
    record_owner: bool = True,
    rollback: ExitStack | None = None,
) -> None:
    """Bind a typed slot to the datablock's active Action."""
    if SUPPORTS_SLOTTED_ACTIONS:
        if slot not in action.slots[:]:
            raise ValueError("The Action slot does not belong to the Action")
        if isinstance(datablock, bpy.types.Object) and datablock.pose is None:
            ensure_armature_pose(datablock)
    animation = datablock.animation_data_create()
    if SUPPORTS_SLOTTED_ACTIONS:
        animation.action = action
        if animation.action != action:
            raise ValueError("The Action could not be assigned to its target")
    if not SUPPORTS_SLOTTED_ACTIONS or animation.action_slot != slot:
        set_action_slot(datablock, slot)
    assigned = animation.action_slot == slot if SUPPORTS_SLOTTED_ACTIONS else animation.action == slot.target
    if not assigned:
        raise ValueError("The Action slot is incompatible with its target")
    if record_owner and isinstance(datablock, bpy.types.Key):
        record_key_slot_owner(datablock, action, slot, replace_existing=True, rollback=rollback)


def _restore_action_binding(
    owner: bpy.types.ID,
    action: bpy.types.Action | None,
    slot: ActionSlot | None,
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


def stage_action_binding(owner: bpy.types.ID, rollback: ExitStack, *, protect_previous: bool = False) -> None:
    """Record an active Action binding before changing it in a transaction."""
    if (animation := owner.animation_data) is None:
        rollback.callback(owner.animation_data_clear)
        return
    previous = animation.action
    rollback.callback(
        _restore_action_binding,
        owner,
        previous,
        active_action_slot(owner),
        getattr(animation, "last_slot_identifier", None),
    )
    if (
        protect_previous
        and previous is not None
        and previous.users <= 1
        and not previous.use_fake_user
        and not is_companion_action(previous)
    ):
        rollback.callback(setattr, previous, "use_fake_user", False)
        previous.use_fake_user = True


def clear_action_binding(owner: bpy.types.ID) -> None:
    animation = owner.animation_data
    if animation is not None and animation.action is not None:
        animation.action = None
        if animation.action is not None:
            raise ValueError("The Action could not be cleared from its target")


def assign_action_without_slot(owner: bpy.types.Object, action: bpy.types.Action) -> None:
    """Keep a clip active for export when it has no matching OBJECT slot."""
    animation = owner.animation_data_create()
    animation.action = action
    if animation.action != action:
        raise ValueError("The Action could not be assigned to its target")
    if SUPPORTS_SLOTTED_ACTIONS and animation.action_slot is not None:
        animation.action_slot = None
        if animation.action_slot is not None:
            raise ValueError("The Action slot is incompatible with its target")


def reset_shapekey_values(
    keys: bpy.types.Key,
    *,
    keep: Collection[str] = (),
    respect_locks: bool = False,
    rollback: ExitStack | None = None,
) -> None:
    """Reset unused ShapeKeys within the artist's slider limits."""
    for block in keys.key_blocks:
        if block == keys.reference_key or block.name in keep or (respect_locks and getattr(block, "lock_shape", False)):
            continue
        if rollback is not None:
            rollback.callback(setattr, block, "value", block.value)
        block.value = 0.0


@contextmanager
def suspended_action(owner: bpy.types.ID) -> Iterator[None]:
    """Temporarily detach the active Action while retaining drivers and NLA settings."""
    animation = owner.animation_data
    previous = animation.action
    slot = active_action_slot(owner)
    identifier = getattr(animation, "last_slot_identifier", None)
    try:
        animation.action = None
        yield
    finally:
        _restore_action_binding(owner, previous, slot, identifier)


def staged_import_action(name: str, armature: bpy.types.Object, rollback: ExitStack) -> bpy.types.Action:
    """Stage Action creation and rotation edits on the caller's rollback stack."""
    action = create_slotted_action(name)
    rollback.callback(remove_action_and_unused_companions, action)
    for target in (armature, *(armature.pose.bones if armature.pose else ())):
        rollback.callback(_restore_rotation_mode, target, target.rotation_mode)
    return action


def is_companion_action(action: bpy.types.Action, *, scan: bool = True) -> bool:
    """Recognize tagged companions and, when scanning is allowed, legacy parent references."""
    if action.get(_LEGACY_COMPANION_FLAG):
        return True
    return scan and any(action in companion_actions(other) for other in bpy.data.actions if other != action)


def legacy_companion_action_pointers(actions: Iterable[bpy.types.Action] | None = None) -> set[int]:
    """Collect tagged companions and companion references in one scan."""
    pointers = set()
    for action in bpy.data.actions if actions is None else actions:
        if action.get(_LEGACY_COMPANION_FLAG):
            pointers.add(action.as_pointer())
        pointers.update(target.as_pointer() for target in companion_actions(action) if target != action)
    return pointers


def _nla_strips(strips):
    for strip in strips:
        yield strips, strip
        if strip.type == "META":
            yield from _nla_strips(strip.strips)


def _action_nla_strips(owner: bpy.types.ID):
    if (animation := owner.animation_data) is not None:
        for track in animation.nla_tracks:
            yield from _nla_strips(track.strips)


def _clip_actions(action: bpy.types.Action) -> set[bpy.types.Action]:
    return {action, *companion_actions(action)}


def _action_in_id_properties(values: Iterable, action: bpy.types.Action) -> bool:
    for value in values:
        if isinstance(value, bpy.types.ID):
            if value == action:
                return True
        elif (
            isinstance(value, list)
            and _action_in_id_properties(value, action)
            or hasattr(value, "values")
            and _action_in_id_properties(value.values(), action)
        ):
            return True
    return False


def _has_non_binding_action_reference(owner: bpy.types.ID, action: bpy.types.Action) -> bool:
    animation = owner.animation_data
    if animation is None:
        return True
    local_bindings = int(animation.action == action) + sum(
        strip.action == action for _, strip in _action_nla_strips(owner)
    )
    if not local_bindings or (hasattr(owner, "user_of_id") and owner.user_of_id(action) > local_bindings):
        return True
    if animation.action_tweak_storage == action:
        return True
    for curve in animation.drivers:
        for variable in curve.driver.variables:
            if any(target.id == action for target in variable.targets):
                return True
    if _action_in_id_properties(owner.values(), action):
        return True
    if not isinstance(owner, bpy.types.Object):
        return False
    bones = owner.pose.bones if owner.pose is not None else ()
    return any(
        constraint.type == "ACTION" and constraint.action == action
        for target in (owner, *bones)
        for constraint in target.constraints
    ) or any(_action_in_id_properties(bone.values(), action) for bone in bones)


def other_action_users(
    action: bpy.types.Action,
    armature: bpy.types.Object,
    meshes: Iterable[bpy.types.Object] = (),
    *,
    local_keys: Iterable[bpy.types.Key] = (),
    local_objects: Iterable[bpy.types.Object] = (),
) -> tuple[str, ...]:
    """List datablocks that reference the clip beyond this rig's local bindings."""
    rig_owners = {armature, *local_keys, *local_objects}
    rig_owners.update(keys for mesh in meshes if mesh.data and (keys := mesh.data.shape_keys) is not None)
    targets = _clip_actions(action)
    user_map = bpy.data.user_map(subset=targets)
    names = {
        owner.name
        for target in targets
        for owner in user_map.get(target, ())
        if owner not in targets and (owner not in rig_owners or _has_non_binding_action_reference(owner, target))
    }
    return tuple(sorted(names, key=str.casefold))


_NLA_STRIP_SETTINGS = (
    "action_frame_start",
    "action_frame_end",
    "repeat",
    "scale",
    "mute",
    "blend_type",
    "extrapolation",
    "influence",
    "strip_time",
    "use_auto_blend",
    "use_reverse",
    "use_sync_length",
    "use_animated_time_cyclic",
    "select",
)
_NLA_CURVE_FLAGS = {"influence": "use_animated_influence", "strip_time": "use_animated_time"}
_NLA_CURVE_SETTINGS = ("extrapolation", "mute", "lock", "auto_smoothing", "color_mode", "select", "hide", "is_valid")
_NLA_KEY_SETTINGS = (
    ("easing", "i"),
    ("back", "f"),
    ("amplitude", "f"),
    ("period", "f"),
    ("type", "i"),
    ("select_control_point", "b"),
    ("select_left_handle", "b"),
    ("select_right_handle", "b"),
)
_NLA_MODIFIER_TYPES = {"CYCLES", "FNGENERATOR", "GENERATOR", "LIMITS", "NOISE"}


def _snapshot_nla_modifier(modifier, source="control curve"):
    kind = modifier.type
    unsupported = f"Cannot delete a clip with an unsupported NLA {source} modifier ({kind})"
    if kind not in _NLA_MODIFIER_TYPES:
        # Envelope points need reconstruction. Stepped modifiers shadow the range settings in RNA.
        raise ValueError(unsupported)
    properties = {}
    for prop in modifier.bl_rna.properties:
        name = prop.identifier
        if name in {"rna_type", "type", "is_valid", "active"}:
            continue
        if prop.is_readonly or prop.type not in {"BOOLEAN", "INT", "FLOAT", "STRING", "ENUM"} or name in properties:
            raise ValueError(unsupported)
        value = getattr(modifier, name)
        properties[name] = tuple(value) if getattr(prop, "is_array", False) else value
    return kind, properties


@dataclass
class _NlaCurveSnapshot:
    path: str
    index: int
    settings: dict
    points: list[BezierPoint]
    key_settings: dict[str, array]
    modifiers: list[tuple[str, dict]]
    active_modifier: int | None


def _snapshot_nla_curves(strip):
    snapshots = []
    paths = set()
    for curve in strip.fcurves:
        path = curve.data_path
        if path not in _NLA_CURVE_FLAGS or path in paths or curve.driver or curve.group:
            raise ValueError("Cannot delete a clip with an unsupported NLA control curve")
        paths.add(path)
        if curve.sampled_points:
            raise ValueError("Cannot delete a clip with a sampled NLA control curve")
        keys = curve.keyframe_points
        key_settings = {name: array(kind, [0]) * len(keys) for name, kind in _NLA_KEY_SETTINGS} if keys else {}
        for name, values in key_settings.items():
            keys.foreach_get(name, values)
        settings = {name: getattr(curve, name) for name in _NLA_CURVE_SETTINGS if hasattr(curve, name)}
        settings["color"] = tuple(curve.color)
        modifiers = [_snapshot_nla_modifier(modifier) for modifier in curve.modifiers]
        active = next((index for index, modifier in enumerate(curve.modifiers) if modifier.active), None)
        snapshots.append(
            _NlaCurveSnapshot(
                path, curve.array_index, settings, read_fcurve_bezier(curve), key_settings, modifiers, active
            )
        )
    return snapshots


def _restore_nla_curve(strip, snapshot):
    # Enabling the control creates its F-Curve, even if the original flag was later switched off.
    setattr(strip, _NLA_CURVE_FLAGS[snapshot.path], True)
    curve = next(curve for curve in strip.fcurves if curve.data_path == snapshot.path)
    curve.array_index = snapshot.index
    for name, value in snapshot.settings.items():
        setattr(curve, name, value)
    for kind, properties in snapshot.modifiers:
        modifier = curve.modifiers.new(kind)
        for name, value in properties.items():
            setattr(modifier, name, value)
    if snapshot.modifiers:
        active = snapshot.active_modifier
        curve.modifiers.active = None if active is None else curve.modifiers[active]
    keys = curve.keyframe_points
    keys.clear()
    if snapshot.points:
        keys.add(len(snapshot.points))
        _set_bezier_points(keys, snapshot.points)
        for name, values in snapshot.key_settings.items():
            keys.foreach_set(name, values)


def _set_nla_strip_action(strip, action, slot):
    strip.action = action
    if SUPPORTS_SLOTTED_ACTIONS:
        strip.action_slot = slot


def _restore_nla_strip(strips, name, action, slot, start, end, settings, animated, curves, blends):
    try:
        strip = strips.new(name, floor(start), action)
    except RuntimeError:
        # The original Action length may exceed the free space that the trimmed strip occupied.
        strip = strips.new(name, ceil(max((item.frame_end for item in strips), default=start)), action)
    _set_nla_strip_action(strip, action, slot)
    for key, value in zip(_NLA_STRIP_SETTINGS, settings, strict=True):
        setattr(strip, key, value)
    strip.frame_start_raw, strip.frame_end_raw = start, end
    if not strip.use_auto_blend:
        strip.blend_in, strip.blend_out = blends
    strip.name = name
    for curve in curves:
        _restore_nla_curve(strip, curve)
    for flag, enabled in zip(_NLA_CURVE_FLAGS.values(), animated, strict=True):
        setattr(strip, flag, enabled)


def remove_clip_nla_strips(
    action: bpy.types.Action, owners: Iterable[bpy.types.ID], *, rollback: ExitStack, commit: ExitStack
) -> None:
    """Remove local NLA bindings to the clip and its companions."""
    targets = _clip_actions(action)
    # Validate every modifier before changing any strip.
    bindings = [
        (strips, strip, _snapshot_nla_curves(strip), [_snapshot_nla_modifier(m, "strip") for m in strip.modifiers])
        for owner in owners
        for strips, strip in _action_nla_strips(owner)
        if strip.action in targets
    ]
    for strips, strip, curves, modifiers in bindings:
        slot = nla_strip_slot(strip)
        can_remove = hasattr(strips, "remove")
        if can_remove and not modifiers:
            spec = (
                strips,
                strip.name,
                strip.action,
                slot,
                strip.frame_start,
                strip.frame_end,
                tuple(getattr(strip, key) for key in _NLA_STRIP_SETTINGS),
                tuple(getattr(strip, flag) for flag in _NLA_CURVE_FLAGS.values()),
                curves,
                (strip.blend_in, strip.blend_out),
            )
            strips.remove(strip)
            rollback.callback(_restore_nla_strip, *spec)
        else:
            # RNA cannot recreate strip modifiers or remove children from a Meta strip.
            # Retain the native strip through rollback and remove it on commit when possible.
            target = strip.action
            strip.action = None
            rollback.callback(_set_nla_strip_action, strip, target, slot)
            if can_remove:
                commit.callback(strips.remove, strip)


def action_owns_key_binding(action: bpy.types.Action, keys: bpy.types.Key) -> bool:
    """Check whether a Key is actively bound to this clip or one of its companions."""
    return action_owns_binding(action, keys)


def action_owns_binding(action: bpy.types.Action, owner: bpy.types.ID) -> bool:
    animation = owner.animation_data
    live = animation.action if animation is not None else None
    return live is not None and (live == action or live in companion_actions(action))


def remove_action_and_unused_companions(action: bpy.types.Action) -> None:
    companions = set(companion_actions(action)) - {action}
    bpy.data.actions.remove(action)
    for companion in companions:
        if not companion.users:
            bpy.data.actions.remove(companion)


@dataclass(slots=True)
class SlotBindingIndex:
    owners: dict[tuple[bpy.types.Action, int | None], set[bpy.types.ID]]
    nla: dict[tuple[bpy.types.ID, bpy.types.Action], set[int | None]]


def index_slot_bindings(owners: Iterable[bpy.types.ID] | None = None) -> SlotBindingIndex:
    """Index current and NLA bindings once for a batch of slot lookups."""
    if owners is None:
        owners = chain(bpy.data.objects, bpy.data.shape_keys)
    index = SlotBindingIndex({}, {})
    for owner in owners:
        animation = owner.animation_data
        if (
            animation is not None
            and animation.action is not None
            and (not SUPPORTS_SLOTTED_ACTIONS or animation.action_slot is not None)
        ):
            handle = animation.action_slot.handle if SUPPORTS_SLOTTED_ACTIONS else None
            index.owners.setdefault((animation.action, handle), set()).add(owner)
        for _, strip in _action_nla_strips(owner):
            if (action := strip.action) is None:
                continue
            slot = nla_strip_slot(strip) if SUPPORTS_SLOTTED_ACTIONS else None
            handle = slot.handle if slot is not None else None
            index.nla.setdefault((owner, action), set()).add(handle)
            index.owners.setdefault((action, handle), set()).add(owner)
    return index


def find_action_slot(
    action: bpy.types.Action,
    owner: bpy.types.ID,
    id_type: str,
    *,
    bindings: SlotBindingIndex | None = None,
    slots: Sequence[ActionSlot] | None = None,
) -> ActionSlot | None:
    """Resolve a slot from an existing binding, owner name or compatible unbound channels."""
    animation = owner.animation_data
    slots = [slot for slot in (iter_action_slots(action) if slots is None else slots) if slot.target_id_type == id_type]
    if slots and animation is not None:
        if SUPPORTS_SLOTTED_ACTIONS:
            if animation.action == action and animation.action_slot in slots:
                return animation.action_slot
            if bindings is None:
                bound = {
                    slot
                    for _, strip in _action_nla_strips(owner)
                    if strip.action == action and (slot := nla_strip_slot(strip)) in slots
                }
            else:
                handles = bindings.nla.get((owner, action), ())
                bound = {slot for slot in slots if slot.handle in handles}
        else:
            if (match := next((slot for slot in slots if slot.target == animation.action), None)) is not None:
                return match
            if bindings is None:
                targets = {strip.action for _, strip in _action_nla_strips(owner)}
                bound = {slot for slot in slots if slot.target in targets}
            else:
                bound = {slot for slot in slots if (owner, slot.target) in bindings.nla}
        if len(bound) == 1:
            return next(iter(bound))
        if bound:
            return None
    if id_type == "OBJECT" and owner.type == "ARMATURE" and _is_object_hierarchy_action(action):
        return None
    if id_type == "OBJECT" and owner.type == "ARMATURE" and is_hierarchy_action(action):
        paths = action.get(_HIERARCHY_SLOTS, {})
        slots = [
            slot
            for slot in slots
            if not paths.get(
                str(slot.handle) if SUPPORTS_SLOTTED_ACTIONS else slot.target.get(LEGACY_SLOT_NAME)
            )
        ]
    if id_type in {"OBJECT", "KEY"}:
        slots = [slot for slot in slots if _slot_available_to(action, slot, owner, bindings=bindings)]
    if id_type == "KEY":
        recorded = [(slot, _recorded_key_owner(action, slot)) for slot in slots]
        matches = [slot for slot, keys in recorded if keys == owner]
        if matches:
            return matches[0] if len(matches) == 1 else None
        slots = [slot for slot, keys in recorded if keys is None]
    named = next((slot for slot in slots if slot.name_display == owner.name), None)
    if named is not None and id_type == "OBJECT" and owner.type != "ARMATURE":
        if any(curve.data_path.startswith("pose.bones[") for curve in iter_slot_fcurves(action, named)):
            return None
    if named is not None or id_type != "OBJECT" or len(slots) != 1:
        return named
    slot = slots[0]
    return slot if _slot_paths_resolve(action, slot, owner) else None


def find_legacy_companion_key_action(
    action: bpy.types.Action,
    keys: bpy.types.Key,
    *,
    bindings: SlotBindingIndex | None = None,
) -> tuple[bpy.types.Action, ActionSlot] | None:
    """Resolve a separate ShapeKey Action retained when Blender upgrades a flat Action."""
    if not SUPPORTS_SLOTTED_ACTIONS:
        return None
    companions = dict(_companion_items(action))
    animation = keys.animation_data
    if (
        animation is not None
        and animation.action in companions.values()
        and (live_slot := animation.action_slot) is not None
        and live_slot.target_id_type == "KEY"
    ):
        return animation.action, live_slot
    candidates = []
    for name, companion in companions.items():
        for slot in companion.slots:
            if slot.target_id_type == "KEY" and _slot_available_to(companion, slot, keys, bindings=bindings):
                candidates.append((name, companion, slot, _recorded_key_owner(companion, slot)))
    recorded = [(target, slot) for _, target, slot, owner in candidates if owner == keys]
    if recorded:
        return recorded[0] if len(recorded) == 1 else None
    named = []
    matches = []
    for name, companion, slot, owner in candidates:
        if owner is not None:
            continue
        # A surviving owner name is stronger evidence than matching RNA paths.
        named_owner = bpy.data.shape_keys.get(name) or bpy.data.shape_keys.get(slot.name_display)
        if named_owner == keys:
            named.append((companion, slot))
        elif named_owner is None and _slot_paths_resolve(companion, slot, keys):
            matches.append((companion, slot))
    if named:
        return named[0] if len(named) == 1 else None
    if len(matches) != 1:
        return None
    companion, slot = matches[0]
    # A unique candidate for this Key can still match another Key with the same Smile path.
    for other in bpy.data.shape_keys:
        if other != keys and _slot_available_to(companion, slot, other, bindings=bindings):
            if _slot_paths_resolve(companion, slot, other):
                return None
    return companion, slot


def find_key_action_slot(
    action: bpy.types.Action,
    keys: bpy.types.Key,
    *,
    bindings: SlotBindingIndex | None = None,
) -> tuple[bpy.types.Action, ActionSlot | None]:
    """Resolve the clip's KEY binding, including an upgraded companion Action."""
    slot = find_action_slot(action, keys, "KEY", bindings=bindings)
    if slot is not None:
        return (action if SUPPORTS_SLOTTED_ACTIONS else slot.target), slot
    return find_legacy_companion_key_action(action, keys, bindings=bindings) or (action, None)


def rig_key_action_slots(action, meshes, *, bindings: SlotBindingIndex | None = None) -> set[ActionSlot]:
    """Collect this rig's ShapeKey slots on the clip and its companion Actions."""
    return {
        slot
        for mesh in meshes
        if (keys := mesh.data.shape_keys) is not None
        if (slot := find_key_action_slot(action, keys, bindings=bindings)[1]) is not None
    }


def _shape_curves(
    action: bpy.types.Action,
    keys: bpy.types.Key,
    slot: ActionSlot | None,
) -> Iterator[tuple[str, bpy.types.FCurve]]:
    if slot is None:
        return
    names = {block.path_from_id("value"): block.name for block in keys.key_blocks if block != keys.reference_key}
    for curve in iter_slot_fcurves(action, slot):
        if curve.array_index == 0 and (name := names.get(curve.data_path)) is not None:
            yield name, curve


def action_slot_keys_animated(action: bpy.types.Action, keys: bpy.types.Key, slot: ActionSlot | None) -> set[str]:
    """Return ShapeKeys with populated value curves in a binding."""
    return {name for name, curve in _shape_curves(action, keys, slot) if not curve.is_empty}


def is_modifier_only(curve: bpy.types.FCurve) -> bool:
    """Check for evaluated channels that have no authored keyframes or samples."""
    return (
        not curve.keyframe_points
        and not curve.sampled_points
        and any(modifier.is_valid and not modifier.mute for modifier in curve.modifiers)
    )


def is_curve_muted(curve: bpy.types.FCurve) -> bool:
    return bool(curve.mute or (curve.group is not None and getattr(curve.group, "mute", False)))


def set_shapekey_curves_mute(
    action: bpy.types.Action,
    keys: bpy.types.Key,
    *,
    key_name: str | None = None,
    mute: bool,
) -> int:
    """Set the mute flag of ShapeKey value curves in the clip's KEY binding."""
    target, slot = find_key_action_slot(action, keys)
    targets = {curve for name, curve in _shape_curves(target, keys, slot) if key_name is None or key_name == name}
    updated = 0
    for curve in targets:
        group = curve.group
        if not mute and group is not None and group.mute:
            # Layered Action groups expose an empty legacy channels collection.
            channels = group.channels or (
                channel for channel in iter_slot_fcurves(target, slot) if channel.group == group
            )
            for channel in channels:
                if channel not in targets:
                    channel.mute = True
            group.mute = False
            updated += 1
        if curve.mute != mute:
            curve.mute = mute
            updated += 1
    if updated:
        target.update_tag()
    return updated


@dataclass(frozen=True, slots=True)
class ActionChannelSummary:
    has_root_transform: bool
    bone_channels: dict[str, tuple[str, ...]]
    bone_keyframe_count: int
    shapekeys: tuple[tuple[str, str, int, float, float, bool], ...]


_TRANSFORM_TAGS = {
    "location": "Loc",
    "rotation_euler": "Rot",
    "rotation_quaternion": "Rot",
    "rotation_axis_angle": "Rot",
    "scale": "Scale",
}
_BONE_OWNER = re.compile(r'pose\.bones\["((?:[^"\\]|\\.)+)"\]')
_BONE_PATH = re.compile(_BONE_OWNER.pattern + r"\.(\w+)")


def pose_bone_from_path(path: str) -> str | None:
    """Identify the owner of a bone channel, including custom properties and constraints."""
    match = _BONE_OWNER.match(path)
    return bpy.utils.unescape_identifier(match[1]) if match else None


def action_slot_animated_bone_components(
    action: bpy.types.Action,
    slot: ActionSlot | None,
) -> dict[str, dict[str, set[int]]]:
    """Return the array indices driven by populated, unmuted curves for each bone property."""
    components: dict[str, dict[str, set[int]]] = {}
    for curve in iter_slot_fcurves(action, slot):
        if curve.is_empty or is_curve_muted(curve):
            continue
        match = _BONE_PATH.fullmatch(curve.data_path)
        if match is not None and match[2] in _TRANSFORM_TAGS:
            name = bpy.utils.unescape_identifier(match[1])
            components.setdefault(name, {}).setdefault(match[2], set()).add(curve.array_index)
    return components


def action_channel_signature(
    action: bpy.types.Action,
    *,
    object_slot: ActionSlot | None = None,
    include_key_values: bool = True,
) -> tuple[int, ...]:
    """Track authored edits for an object binding and its faces, or for a single facial binding."""
    if not SUPPORTS_SLOTTED_ACTIONS or is_hierarchy_action(action):
        object_slot = None
    slots, curves, points, muted = 0, 0, 0, 0
    bounds = None
    details = []
    for target, slot in _action_bindings(action):
        if object_slot is not None and slot.target_id_type == "OBJECT" and slot != object_slot:
            continue
        if (
            object_slot is not None
            and object_slot.target_id_type == "KEY"
            and (target != action or slot != object_slot)
        ):
            continue
        slots += 1
        if slot.target_id_type == "KEY":
            owner = _recorded_key_owner(target, slot)
            live = owner.animation_data if owner is not None else None
            assigned = active_action_slot(owner) if live is not None and live.action == target else None
            details.append(
                (
                    slot.name_display,
                    owner.session_uid if owner is not None else None,
                    slot_binding_key(target, assigned),
                )
            )
        for curve in iter_slot_fcurves(target, slot):
            curves += 1
            count = len(curve.keyframe_points)
            sampled = len(curve.sampled_points)
            points += count
            is_muted = is_curve_muted(curve)
            muted += is_muted
            details.append((curve.data_path, curve.array_index, count, sampled, is_muted))
            if include_key_values and (count or sampled):
                start, end = curve.range()
                bounds = (start, end) if bounds is None else (min(bounds[0], start), max(bounds[1], end))
            if include_key_values and (count or sampled or curve.modifiers):
                details.append(curve_key_signature(curve))
    return slots, curves, points, muted, hash((bounds, tuple(details)))


def curve_modifier_state(modifier: bpy.types.bpy_struct) -> tuple:
    """Read the modifier's evaluation settings, including envelope points."""
    values = []
    for prop in modifier.bl_rna.properties:
        name = prop.identifier
        if prop.type == "POINTER" or name in {"active", "show_expanded"}:
            continue
        value = getattr(modifier, name)
        if prop.type == "COLLECTION":
            value = tuple(curve_modifier_state(point) for point in value)
        elif getattr(prop, "is_array", False):
            value = tuple(value)
        elif isinstance(value, set):
            value = tuple(sorted(value))
        values.append((name, value))
    return tuple(values)


def curve_key_signature(curve: bpy.types.FCurve) -> int:
    values = []
    keys = curve.keyframe_points
    for points, properties, kind, width in (
        (curve.sampled_points, ("co",), "f", 2),
        (keys, ("co", "handle_left", "handle_right"), "f", 2),
        (keys, ("interpolation", "easing", "handle_left_type", "handle_right_type"), "i", 1),
        (keys, ("amplitude", "back", "period"), "f", 1),
    ):
        if points:
            buffer = array(kind, [0]) * (width * len(points))
            for prop in properties:
                points.foreach_get(prop, buffer)
                values.append(hash(buffer.tobytes()))
    modifiers = tuple(curve_modifier_state(modifier) for modifier in curve.modifiers)
    return hash((curve.extrapolation, curve.auto_smoothing, tuple(values), modifiers))


def _shape_curve_range(curve: bpy.types.FCurve) -> tuple[float, float]:
    lo, hi = inf, -inf
    for points in (curve.keyframe_points, curve.sampled_points):
        if points:
            coords = array("f", [0.0]) * (2 * len(points))
            points.foreach_get("co", coords)
            values = coords[1::2]
            lo, hi = min(lo, min(values)), max(hi, max(values))
    return lo, hi


def collect_action_channel_summary(
    action: bpy.types.Action,
    armature: bpy.types.Object,
    meshes: Mapping[str, bpy.types.Object],
    *,
    object_slot: ActionSlot | None | EllipsisType = ...,
) -> ActionChannelSummary:
    """Describe populated object, bone and ShapeKey channels for a rig."""
    root = False
    bones: dict[str, set[str]] = {}
    count = 0
    if object_slot is ...:
        object_slot = find_action_slot(action, armature, "OBJECT")
    for curve in iter_slot_fcurves(action, object_slot):
        if curve.is_empty:
            continue
        path = curve.data_path
        if path.removeprefix("delta_") in _TRANSFORM_TAGS:
            root = True
        elif (match := _BONE_PATH.fullmatch(path)) and (tag := _TRANSFORM_TAGS.get(match[2])):
            name = bpy.utils.unescape_identifier(match[1])
            if armature.type == "ARMATURE" and name in armature.data.bones:
                bones.setdefault(name, set()).add(tag)
                count += len(curve.keyframe_points)
    shapes = []
    for mesh_name, mesh in sorted(meshes.items()):
        if (keys := mesh.data.shape_keys) is None:
            continue
        rows: dict[str, tuple[int, float, float, bool]] = {}
        target, slot = find_key_action_slot(action, keys)
        for name, curve in _shape_curves(target, keys, slot):
            if not (curve.keyframe_points or curve.sampled_points):
                continue
            size, lo, hi, muted = rows.get(name, (0, inf, -inf, True))
            minimum, maximum = _shape_curve_range(curve)
            rows[name] = (
                size + len(curve.keyframe_points),
                min(lo, minimum),
                max(hi, maximum),
                muted and is_curve_muted(curve),
            )
        shapes.extend((mesh_name, name, *row) for name, row in sorted(rows.items()))
    return ActionChannelSummary(root, {name: tuple(sorted(tags)) for name, tags in bones.items()}, count, tuple(shapes))


def _slot_available_to(
    action: bpy.types.Action,
    slot: ActionSlot,
    owner: bpy.types.ID,
    *,
    bindings: SlotBindingIndex | None = None,
) -> bool:
    """Check bindings directly to bypass Blender's native slot user cache."""
    target = action if SUPPORTS_SLOTTED_ACTIONS else slot.target
    if bindings is not None:
        owners = bindings.owners.get((target, slot.handle if SUPPORTS_SLOTTED_ACTIONS else None), ())
        return not owners or (len(owners) == 1 and owner in owners)
    if slot.target_id_type == "OBJECT":
        candidates = bpy.data.objects
    elif slot.target_id_type == "KEY":
        candidates = bpy.data.shape_keys
    else:
        return True
    for candidate in candidates:
        if candidate == owner:
            continue
        anim = getattr(candidate, "animation_data", None)
        if anim is None:
            continue
        if anim.action == target and (not SUPPORTS_SLOTTED_ACTIONS or active_action_slot(candidate) == slot):
            return False
        if any(
            strip.action == target and (not SUPPORTS_SLOTTED_ACTIONS or nla_strip_slot(strip) == slot)
            for _, strip in _action_nla_strips(candidate)
        ):
            return False
    return True


def _slot_paths_resolve(action: bpy.types.Action, slot: ActionSlot, owner: bpy.types.ID) -> bool:
    for curve in iter_slot_fcurves(action, slot):
        try:
            owner.path_resolve(curve.data_path)
        except ValueError:
            return False
    return True


def object_slot_for_export(
    action: bpy.types.Action,
    owner: bpy.types.Object,
    *,
    meshes: Iterable[bpy.types.Object] = (),
) -> ActionSlot | None:
    """Reject an Action whose OBJECT slots belong to other targets."""
    slot = find_action_slot(action, owner, "OBJECT")
    if (
        slot is None
        and any(binding.target_id_type == "OBJECT" for binding in iter_action_slots(action))
        and not any(
            find_key_action_slot(action, keys)[1] is not None
            for mesh in meshes
            if (keys := mesh.data.shape_keys) is not None
        )
    ):
        raise ValueError("The Action has no compatible OBJECT slot for the armature")
    return slot
