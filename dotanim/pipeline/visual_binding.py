# SPDX-License-Identifier: GPL-3.0-or-later
"""Temporarily bind Actions for visual sampling and restore the scene."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager

import bpy

from ..platform import edition_hooks
from ..platform.action_io import (
    POSE_CHANNEL_DEFAULTS,
    active_action_slot,
    assign_action_slot,
    is_active_action,
    is_curve_muted,
    is_modifier_only,
    iter_slot_fcurves,
    nla_strip_slot,
    set_action_slot,
    supports_slotted_actions,
    suspended_action,
)

FCurves = dict[tuple[str, int], bpy.types.FCurve]
_OBJECT_CHANNEL_DEFAULTS = {
    **POSE_CHANNEL_DEFAULTS,
    "delta_location": (0.0, 0.0, 0.0),
    "delta_rotation_euler": (0.0, 0.0, 0.0),
    "delta_rotation_quaternion": (1.0, 0.0, 0.0, 0.0),
    "delta_scale": (1.0, 1.0, 1.0),
}


def active_driver_channels(animation: bpy.types.AnimData | None) -> set[tuple[str, int]]:
    if animation is None:
        return set()
    return {(curve.data_path, curve.array_index) for curve in animation.drivers if not curve.mute and curve.is_valid}


def visual_channels(
    animation: bpy.types.AnimData | None,
    authored: Iterable[tuple[str, int]],
) -> set[tuple[str, int]]:
    """Collect authored and driven channels for evaluated sampling."""
    return active_driver_channels(animation).union(authored)


def slot_fcurves(action: bpy.types.Action | None, slot: bpy.types.ActionSlot | None) -> FCurves:
    return {
        (curve.data_path, curve.array_index): curve
        for curve in iter_slot_fcurves(action, slot)
        if (not curve.is_empty or is_modifier_only(curve)) and not is_curve_muted(curve)
    }


@contextmanager
def _active_visual_action(ad, use_nla):
    blend, influence = ad.action_blend_type, ad.action_influence
    try:
        if use_nla and ad.nla_tracks:
            ad.use_nla = False
        if blend != "REPLACE":
            ad.action_blend_type = "REPLACE"
        if influence != 1.0:
            ad.action_influence = 1.0
        yield
    finally:
        if influence != 1.0:
            ad.action_influence = influence
        if blend != "REPLACE":
            ad.action_blend_type = blend
        if use_nla and ad.nla_tracks:
            ad.use_nla = True


def _save_keyed_properties(restore, owner, action, slot):
    # Blender keeps the last evaluated value of channels absent from the restored Action.
    # Save the actual keyed properties, including controller custom properties.
    for path, index in slot_fcurves(action, slot):
        try:
            value = owner.path_resolve(path)
        except ValueError:
            continue  # An Action can contain stale bindings after a bone rename.
        if hasattr(value, "__len__") and not isinstance(value, str):
            if index < len(value):
                restore.callback(value.__setitem__, index, value[index])
        elif path.endswith('"]'):
            base, _, key = path.rpartition('["')
            target = owner.path_resolve(base) if base else owner
            restore.callback(target.__setitem__, bpy.utils.unescape_identifier(key[:-2]), value)
        else:
            base, _, prop = path.rpartition(".")
            target = owner.path_resolve(base) if base else owner
            restore.callback(setattr, target, prop, value)


def _restore_visual_action(owner, ad, previous, previous_slot, last_identifier, use_nla, blend, influence):
    ad.action = previous
    if previous is not None:
        set_action_slot(owner, previous_slot)
    if last_identifier is not None:
        ad.last_slot_identifier = last_identifier
    ad.use_nla = use_nla
    ad.action_blend_type = blend
    ad.action_influence = influence


def _restore_pose(snapshot):
    for owner, channels in snapshot:
        for name, values in channels.items():
            if tuple(getattr(owner, name)) != values:
                setattr(owner, name, values)


def _snapshot_pose(owners):
    return [
        (
            owner,
            {
                name: tuple(getattr(owner, name))
                for name in (_OBJECT_CHANNEL_DEFAULTS if isinstance(owner, bpy.types.Object) else POSE_CHANNEL_DEFAULTS)
            },
        )
        for owner in owners
    ]


def _outgoing_object_channels(owner, action, slot):
    channels = set(slot_fcurves(action, slot))
    animation = owner.animation_data
    if animation and animation.use_nla:
        tracks = animation.nla_tracks
        solo = any(track.is_solo for track in tracks)
        for track in tracks:
            if not track.mute and (track.is_solo or not solo):
                for strip in track.strips:
                    if strip.action is not None and not strip.mute:
                        channels.update(slot_fcurves(strip.action, nla_strip_slot(strip)))
    return channels


def object_delta_channels(owner, *, is_active):
    """Keep static offsets, clearing axes controlled by the outgoing Action or NLA."""
    animation = owner.animation_data
    action = animation.action if animation else None
    outgoing = set() if is_active else _outgoing_object_channels(owner, action, active_action_slot(owner))
    return {
        name: tuple(defaults[i] if (name, i) in outgoing else value for i, value in enumerate(getattr(owner, name)))
        for name, defaults in _OBJECT_CHANNEL_DEFAULTS.items() if name.startswith("delta_")
    }


def _reset_outgoing_object_channels(owner, action, slot):
    for path, index in _outgoing_object_channels(owner, action, slot):
        defaults = _OBJECT_CHANNEL_DEFAULTS.get(path)
        if defaults is not None and 0 <= index < len(defaults):
            getattr(owner, path)[index] = defaults[index]


@contextmanager
def _visual_binding(
    owner: bpy.types.ID,
    action: bpy.types.Action | None,
    slot: bpy.types.ActionSlot | None,
    strips: tuple,
) -> Iterator[None]:
    if slot is None:
        if owner.animation_data is None:
            yield
        else:
            with suspended_action(owner):
                yield
        return
    created = owner.animation_data is None
    ad = owner.animation_data_create()
    previous, previous_slot, use_nla = ad.action, active_action_slot(owner), ad.use_nla
    if is_active_action(owner, action, slot):
        with _active_visual_action(ad, use_nla and not strips):
            yield
        return
    last_identifier = getattr(ad, "last_slot_identifier", None)
    blend = getattr(ad, "action_blend_type", "REPLACE")
    influence = getattr(ad, "action_influence", 1.0)
    is_armature = getattr(owner, "type", None) == "ARMATURE"
    restore = ExitStack()
    try:
        if isinstance(owner, bpy.types.Object):
            owners = (owner, *owner.pose.bones) if is_armature else (owner,)
            restore.callback(_restore_pose, _snapshot_pose(owners))
        _save_keyed_properties(restore, owner, action, slot)
        if is_armature:
            _restore_pose((bone, POSE_CHANNEL_DEFAULTS) for bone in owner.pose.bones)
        if isinstance(owner, bpy.types.Object):
            _reset_outgoing_object_channels(owner, previous, previous_slot)
        ad.use_nla = bool(strips)
        ad.action_blend_type = "REPLACE"
        ad.action_influence = 1.0
        assign_action_slot(owner, action, slot, record_owner=False)
        yield
    finally:
        with restore:
            if created:
                owner.animation_data_clear()
            else:
                _restore_visual_action(owner, ad, previous, previous_slot, last_identifier, use_nla, blend, influence)


@contextmanager
def _object_mode_for_sampling(armature: bpy.types.Object) -> Iterator[None]:
    if armature.mode != "EDIT":
        yield
        return

    context = bpy.context
    objects = context.view_layer.objects
    previous = objects.active

    def set_mode(mode: str) -> None:
        try:
            objects.active = armature
            with context.temp_override(active_object=armature, object=armature):
                bpy.ops.object.mode_set(mode=mode)
        finally:
            objects.active = previous

    armature.update_from_editmode()
    try:
        set_mode("OBJECT")
        yield
    finally:
        if armature.mode != "EDIT":
            set_mode("EDIT")


def _sampling_view_layer(scene: bpy.types.Scene, armature: bpy.types.Object) -> bpy.types.ViewLayer:
    context = bpy.context
    view_layer = context.view_layer if scene == context.scene else None
    if view_layer is None or armature.name not in view_layer.objects:
        # Newly linked prefab objects may still be pending view-layer synchronization.
        if armature.type != "ARMATURE" and armature.name in scene.objects:
            for layer in scene.view_layers:
                layer.update()
        view_layer = next((layer for layer in scene.view_layers if armature.name in layer.objects), None)
    if view_layer is None:
        raise ValueError("The armature pose is unavailable in the active view layer")
    return view_layer


def _restore_shape_values(snapshot):
    for block, value in snapshot:
        if block.value != value:
            block.value = value


def _snapshot_rig_state(restore, view_layer, armature, bindings):
    children = [owner for owner in bindings if isinstance(owner, bpy.types.Object) and owner != armature]
    poses = _snapshot_pose((armature, *children, *(armature.pose.bones if armature.pose else ())))
    key_datablocks = {owner for owner in bindings if isinstance(owner, bpy.types.Key)}
    restore.callback(view_layer.update)
    restore.callback(_restore_pose, poses)
    restore.callback(
        _restore_shape_values, [(block, block.value) for keys in key_datablocks for block in keys.key_blocks]
    )


@contextmanager
def visual_evaluation(
    scene: bpy.types.Scene,
    armature: bpy.types.Object,
    bindings: dict[bpy.types.ID, tuple[bpy.types.Action | None, bpy.types.ActionSlot | None]],
) -> Iterator[bpy.types.Depsgraph]:
    """Bind and sample in a view layer of the selected scene, restoring its time on exit."""
    context = bpy.context
    view_layer = _sampling_view_layer(scene, armature)
    current, subframe = scene.frame_current, scene.frame_subframe
    if any(owner.animation_data and owner.animation_data.use_tweak_mode for owner in bindings):
        raise ValueError("Exit NLA Tweak Mode before visual export.")
    with context.temp_override(scene=scene, view_layer=view_layer), ExitStack() as stack:
        stack.enter_context(_object_mode_for_sampling(armature))
        # ExitStack restores the frame before reapplying live edits overwritten by frame evaluation.
        _snapshot_rig_state(stack, view_layer, armature, bindings)
        stack.callback(scene.frame_set, current, subframe=subframe)
        for owner, (action, slot) in bindings.items():
            strips = edition_hooks.active_combine_strips(owner, action) if slot is not None else ()
            # Keep unbound owners out of single-Action evaluation.
            ad = owner.animation_data
            if slot is None and ad and ad.use_nla and ad.nla_tracks:
                stack.callback(setattr, ad, "use_nla", True)
                ad.use_nla = False
            if supports_slotted_actions():
                # Layered evaluation does not honor ActionGroup.mute.
                layers = [(action, slot)]
                layers.extend((strip.action, edition_hooks.nla_strip_slot(strip)) for strip in strips)
                for layer, layer_slot in layers:
                    for curve in iter_slot_fcurves(layer, layer_slot):
                        if not curve.mute and is_curve_muted(curve):
                            stack.callback(setattr, curve, "mute", False)
                            curve.mute = True
            stack.enter_context(_visual_binding(owner, action, slot, strips))
        yield context.evaluated_depsgraph_get()
