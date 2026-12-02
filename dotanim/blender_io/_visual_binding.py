# SPDX-License-Identifier: GPL-3.0-or-later
"""Temporarily bind Actions for visual sampling and restore the scene."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

import bpy

from ..core.i18n_catalog import Message
from .action_io import (
    active_action_slot,
    assign_action_slot,
    iter_slot_fcurves,
    set_action_slot,
    supports_slotted_actions,
    suspended_action,
)

_FCurves = dict[tuple[str, int], bpy.types.FCurve]


def _slot_fcurves(action: bpy.types.Action | None, slot: bpy.types.ActionSlot | None) -> _FCurves:
    return {
        (curve.data_path, curve.array_index): curve
        for curve in iter_slot_fcurves(action, slot)
        if not curve.is_empty and not curve.mute
    }


@contextmanager
def _visual_binding(
    owner: bpy.types.ID,
    action: bpy.types.Action | None,
    slot: bpy.types.ActionSlot | None,
    *,
    single_action: bool,
) -> Iterator[None]:
    if action is None:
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
        if not single_action:
            yield
            return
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
        for path, index in _slot_fcurves(action, slot):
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
        assign_action_slot(owner, action, slot)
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
def _visual_evaluation(
    scene: bpy.types.Scene,
    bindings: dict[bpy.types.ID, tuple[bpy.types.Action | None, bpy.types.ActionSlot | None]],
    *,
    frame_range: tuple[float, float] | None,
    single_action: bool,
) -> Iterator[None]:
    current, subframe = scene.frame_current, scene.frame_subframe
    if single_action and any(
        owner.animation_data and owner.animation_data.use_tweak_mode for owner in bindings
    ):
        raise ValueError(Message('Exit NLA Tweak Mode before visual export.'))
    try:
        with ExitStack() as stack:
            for owner, (action, slot) in bindings.items():
                # Disable NLA on unbound ShapeKeys during single-action export.
                ad = owner.animation_data
                if single_action and slot is None and ad and ad.use_nla and ad.nla_tracks:
                    stack.callback(setattr, ad, 'use_nla', True)
                    ad.use_nla = False
                stack.enter_context(_visual_binding(owner, action, slot, single_action=single_action))
            yield
    finally:
        if frame_range is None or frame_range[0] <= current + subframe <= frame_range[1]:
            scene.frame_set(current, subframe=subframe)
        else:
            # Restore the playhead and tag time for the next normal evaluation.
            # frame_set would run handlers and evaluate the scene outside the crop.
            scene.frame_current = current
            scene.frame_subframe = subframe
