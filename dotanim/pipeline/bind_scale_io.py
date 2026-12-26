# SPDX-License-Identifier: GPL-3.0-or-later
"""Armature bind scales and the factors actually used by each Action binding."""

from __future__ import annotations

from collections.abc import Mapping
import json

import bpy

from ..core.bind_scale import BindScaleTable, is_non_unit_bind_scale, is_valid_bind_scale
from ..core.math_utils import Vec3
from ..platform.blend_schema import UNITY_BIND_SCALE_KEY
from ..platform.clip_properties import BIND_SCALE_SNAPSHOT, get_clip_property, set_clip_property
from ..platform.rig_inspector import bone_hierarchy_path, inspect_armature
from ..platform.session_state import watch_history

_counts: dict[int, int] = {}


def clear_bind_scale_cache() -> None:
    _counts.clear()


def cached_bind_scale_count(armature: bpy.types.Object) -> int:
    return _counts.get(armature.data.session_uid, 0)


def _cache_count(armature, count):
    watch_history()
    _counts[armature.data.session_uid] = count


def _bones(armature):
    # Leaving Edit Mode replaces the regular bones with the edited copies.
    return armature.data.edit_bones if armature.mode == "EDIT" else armature.data.bones


def _bone_scale(bone):
    value = bone.get(UNITY_BIND_SCALE_KEY)
    return tuple(map(float, value)) if value is not None and is_valid_bind_scale(value) else None


def read_bone_bind_scale(armature: bpy.types.Object, bone_name: str) -> Vec3 | None:
    bone = _bones(armature).get(bone_name)
    return _bone_scale(bone) if bone else None


def read_rig_bind_scales(armature: bpy.types.Object) -> dict[str, Vec3]:
    if armature.type != "ARMATURE":
        return {}
    scales = {bone.name: scale for bone in _bones(armature) if (scale := _bone_scale(bone))}
    _cache_count(armature, len(scales))
    return scales


def apply_bind_scale_table(armature: bpy.types.Object, table: BindScaleTable, *, clear_existing: bool = False) -> int:
    bones = _bones(armature)
    if armature.mode == "EDIT":
        paths = ((bone.name, bone_hierarchy_path(bone)) for bone in bones)
    else:
        paths = ((info.name, info.path) for info in inspect_armature(armature).bones.values())
    matches = {
        name: scale for name, path in paths
        if (scale := table.resolve(path, name)) and is_non_unit_bind_scale(scale)
    }
    count = len(matches)
    for bone in bones:
        if bone.name in matches:
            bone[UNITY_BIND_SCALE_KEY] = list(map(float, matches[bone.name]))
        elif clear_existing and UNITY_BIND_SCALE_KEY in bone:
            del bone[UNITY_BIND_SCALE_KEY]
        elif not clear_existing and _bone_scale(bone):
            count += 1
    _cache_count(armature, count)
    return len(matches)


def clear_rig_bind_scales(armature: bpy.types.Object) -> int:
    cleared = 0
    for bone in _bones(armature):
        if UNITY_BIND_SCALE_KEY in bone:
            del bone[UNITY_BIND_SCALE_KEY]
            cleared += 1
    _cache_count(armature, 0)
    return cleared


def get_bind_scale_snapshot(action, slot=None) -> dict[str, Vec3]:
    try:
        values = json.loads(get_clip_property(action, slot, BIND_SCALE_SNAPSHOT, "{}"))
    except (TypeError, ValueError, RecursionError):
        return {}
    if not isinstance(values, dict):
        return {}
    return {name: tuple(map(float, scale)) for name, scale in values.items()
            if isinstance(scale, list) and is_valid_bind_scale(scale)}


def set_bind_scale_snapshot(action, scales: Mapping[str, Vec3], slot=None) -> None:
    if not scales and get_clip_property(action, slot, BIND_SCALE_SNAPSHOT) is None:
        return
    value = json.dumps(dict(scales), allow_nan=False, separators=(",", ":")) if scales else None
    set_clip_property(action, slot, BIND_SCALE_SNAPSHOT, value)


def export_bind_scales(action, armature_obj, slot=None) -> dict[str, Vec3]:
    scales = read_rig_bind_scales(armature_obj)
    scales.update(get_bind_scale_snapshot(action, slot))
    return scales
