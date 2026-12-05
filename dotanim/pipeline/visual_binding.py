# SPDX-License-Identifier: GPL-3.0-or-later
"""Temporarily bind Actions for visual sampling and restore the scene."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager

import bpy

from ..core.diagnostics import Message
from ..platform.action_io import (
    active_action_slot,
    assign_action_slot,
    is_curve_muted,
    iter_slot_fcurves,
    set_action_slot,
    supports_slotted_actions,
    suspended_action,
)

FCurves = dict[tuple[str, int], bpy.types.FCurve]


def active_driver_channels(animation: bpy.types.AnimData | None) -> set[tuple[str, int]]:
    if animation is None:
        return set()
    return {
        (curve.data_path, curve.array_index)
        for curve in animation.drivers
        if not curve.mute and curve.is_valid
    }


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
        if not curve.is_empty and not is_curve_muted(curve)
    }


@contextmanager
def _visual_binding(
    owner: bpy.types.ID,
    action: bpy.types.Action | None,
    slot: bpy.types.ActionSlot | None,
) -> Iterator[None]:
    if action is None:
        if owner.animation_data is None:
            yield
        else:
            with suspended_action(owner):
                yield
        return
    if slot is None:
        yield
        return
    created = owner.animation_data is None
    ad = owner.animation_data_create()
    previous, previous_slot, use_nla = ad.action, active_action_slot(owner), ad.use_nla
    if previous_slot == slot and (not supports_slotted_actions() or previous == action):
        blend, influence = ad.action_blend_type, ad.action_influence
        try:
            if use_nla and ad.nla_tracks:
                ad.use_nla = False
            if blend != 'REPLACE':
                ad.action_blend_type = 'REPLACE'
            if influence != 1.0:
                ad.action_influence = 1.0
            yield
        finally:
            if influence != 1.0:
                ad.action_influence = influence
            if blend != 'REPLACE':
                ad.action_blend_type = blend
            if use_nla and ad.nla_tracks:
                ad.use_nla = True
        return
    last_identifier = getattr(ad, 'last_slot_identifier', None)
    action_blend_type = getattr(ad, 'action_blend_type', 'REPLACE')
    action_influence = getattr(ad, 'action_influence', 1.0)
    # Blender keeps the last evaluated value of channels absent from the restored Action.
    # Save the actual keyed properties, including controller custom properties.
    restore = ExitStack()
    try:
        for path, index in slot_fcurves(action, slot):
            try:
                value = owner.path_resolve(path)
            except ValueError:
                continue  # An Action can contain stale bindings after a bone rename.
            if hasattr(value, '__len__') and not isinstance(value, str):
                if index < len(value):
                    restore.callback(value.__setitem__, index, value[index])
            elif path.endswith('"]'):
                base, _, key = path.rpartition('["')
                target = owner.path_resolve(base) if base else owner
                restore.callback(target.__setitem__, bpy.utils.unescape_identifier(key[:-2]), value)
            else:
                base, _, prop = path.rpartition('.')
                target = owner.path_resolve(base) if base else owner
                restore.callback(setattr, target, prop, value)
        ad.use_nla = False
        ad.action_blend_type = 'REPLACE'
        ad.action_influence = 1.0
        assign_action_slot(owner, action, slot, record_owner=False)
        yield
    finally:
        with restore:
            if created:
                owner.animation_data_clear()
            else:
                ad.action = previous
                if previous is not None:
                    set_action_slot(owner, previous_slot)
                if last_identifier is not None:
                    ad.last_slot_identifier = last_identifier
                ad.use_nla = use_nla
                ad.action_blend_type = action_blend_type
                ad.action_influence = action_influence


@contextmanager
def _object_mode_for_sampling(armature: bpy.types.Object) -> Iterator[None]:
    if armature.mode != 'EDIT':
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
        set_mode('OBJECT')
        yield
    finally:
        if armature.mode != 'EDIT':
            set_mode('EDIT')


def _sampling_view_layer(scene: bpy.types.Scene, armature: bpy.types.Object) -> bpy.types.ViewLayer:
    context = bpy.context
    view_layer = context.view_layer if scene == context.scene else None
    if view_layer is None or armature.name not in view_layer.objects:
        view_layer = next((layer for layer in scene.view_layers if armature.name in layer.objects), None)
    if view_layer is None:
        raise ValueError(Message('The armature pose is unavailable in the active view layer'))
    return view_layer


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
    if any(
        owner.animation_data and owner.animation_data.use_tweak_mode for owner in bindings
    ):
        raise ValueError(Message('Exit NLA Tweak Mode before visual export.'))
    with context.temp_override(scene=scene, view_layer=view_layer), ExitStack() as stack:
        stack.enter_context(_object_mode_for_sampling(armature))
        stack.callback(scene.frame_set, current, subframe=subframe)
        for owner, (action, slot) in bindings.items():
            # Disable NLA on unbound ShapeKeys during single-action export.
            ad = owner.animation_data
            if slot is None and ad and ad.use_nla and ad.nla_tracks:
                stack.callback(setattr, ad, 'use_nla', True)
                ad.use_nla = False
            if supports_slotted_actions():
                # Layered evaluation does not honor ActionGroup.mute.
                for curve in iter_slot_fcurves(action, slot):
                    if not curve.mute and is_curve_muted(curve):
                        stack.callback(setattr, curve, 'mute', False)
                        curve.mute = True
            stack.enter_context(_visual_binding(owner, action, slot))
        yield context.evaluated_depsgraph_get()
