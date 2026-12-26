# SPDX-License-Identifier: GPL-3.0-or-later
"""Armature bind scales and the factors actually used by each Action binding."""

from __future__ import annotations

from collections.abc import Mapping
import json

import bpy

from ..core.bind_scale import (
    BindScaleTable, compute_bind_rot_offset, has_negative_bind_scale, is_non_unit_bind_scale,
    is_valid_bind_rot_offset, is_valid_bind_scale,
)
from ..core.math_utils import IDENTITY_MAT4, Quat, Vec3, decompose_trs, pose_basis_to_local_transform
from ..platform.blend_schema import UNITY_BIND_ROT_OFFSET_KEY, UNITY_BIND_SCALE_KEY
from ..platform.clip_properties import (
    BIND_ROT_OFFSET_SNAPSHOT, BIND_SCALE_SNAPSHOT, get_clip_property, set_clip_property,
)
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


def _bone_rot_offset(bone) -> Quat | None:
    value = bone.get(UNITY_BIND_ROT_OFFSET_KEY)
    if value is not None and is_valid_bind_rot_offset(value) and has_negative_bind_scale(bone.get(UNITY_BIND_SCALE_KEY)):
        return tuple(map(float, value))
    return None


def read_rig_bind_rot_offsets(armature: bpy.types.Object) -> dict[str, Quat]:
    if armature.type != "ARMATURE":
        return {}
    return {bone.name: offset for bone in _bones(armature) if (offset := _bone_rot_offset(bone))}


def _rest_rotation(bone, rig) -> Quat:
    if rig is None:  # EditBone matrices include any pending edits to the parent.
        rest = tuple(map(tuple, bone.matrix))
        parent = tuple(map(tuple, bone.parent.matrix)) if bone.parent else None
    else:
        info = rig.bones[bone.name]
        rest = info.rest_local
        parent = rig.bones[info.parent_name].rest_local if info.parent_name else None
    relative = pose_basis_to_local_transform(IDENTITY_MAT4, rest, parent)
    return decompose_trs(relative)[1]


def apply_bind_scale_table(armature: bpy.types.Object, table: BindScaleTable, *, clear_existing: bool = False) -> int:
    bones = _bones(armature)
    rig = None if armature.mode == "EDIT" else inspect_armature(armature)
    matches = {}
    offsets = {}
    for bone in bones:
        if rig is not None and bone.name not in rig.bones:
            continue
        path = bone_hierarchy_path(bone) if rig is None else rig.bones[bone.name].path
        scale = table.resolve(path, bone.name)
        if not scale or not is_non_unit_bind_scale(scale):
            continue
        matches[bone.name] = scale
        if not has_negative_bind_scale(scale):
            offsets[bone.name] = None
        elif source := table.resolve_rotation(path, bone.name):
            offsets[bone.name] = compute_bind_rot_offset(source, _rest_rotation(bone, rig))

    count = len(matches)
    for bone in bones:
        if bone.name in matches:
            bone[UNITY_BIND_SCALE_KEY] = list(map(float, matches[bone.name]))
        elif clear_existing and UNITY_BIND_SCALE_KEY in bone:
            del bone[UNITY_BIND_SCALE_KEY]
        elif not clear_existing and _bone_scale(bone):
            count += 1
        if offset := offsets.get(bone.name):
            bone[UNITY_BIND_ROT_OFFSET_KEY] = list(map(float, offset))
        elif (clear_existing or bone.name in offsets) and UNITY_BIND_ROT_OFFSET_KEY in bone:
            del bone[UNITY_BIND_ROT_OFFSET_KEY]
    _cache_count(armature, count)
    return len(matches)


def clear_rig_bind_scales(armature: bpy.types.Object) -> int:
    cleared = 0
    for bone in _bones(armature):
        if UNITY_BIND_SCALE_KEY in bone:
            del bone[UNITY_BIND_SCALE_KEY]
            cleared += 1
        if UNITY_BIND_ROT_OFFSET_KEY in bone:
            del bone[UNITY_BIND_ROT_OFFSET_KEY]
    _cache_count(armature, 0)
    return cleared


def _get_snapshot(action, slot, key, valid):
    try:
        values = json.loads(get_clip_property(action, slot, key, "{}"))
    except (TypeError, ValueError, RecursionError):
        return {}
    if not isinstance(values, dict):
        return {}
    return {name: tuple(map(float, value)) for name, value in values.items()
            if isinstance(value, list) and valid(value)}


def _set_snapshot(action, slot, key, values):
    if not values and get_clip_property(action, slot, key) is None:
        return
    value = json.dumps(dict(values), allow_nan=False, separators=(",", ":")) if values else None
    set_clip_property(action, slot, key, value)


def get_bind_scale_snapshot(action, slot=None) -> dict[str, Vec3]:
    return _get_snapshot(action, slot, BIND_SCALE_SNAPSHOT, is_valid_bind_scale)


def set_bind_scale_snapshot(action, scales: Mapping[str, Vec3], slot=None) -> None:
    _set_snapshot(action, slot, BIND_SCALE_SNAPSHOT, scales)


def get_bind_rot_offset_snapshot(action, slot=None) -> dict[str, Quat]:
    return _get_snapshot(action, slot, BIND_ROT_OFFSET_SNAPSHOT, is_valid_bind_rot_offset)


def set_bind_rot_offset_snapshot(action, offsets: Mapping[str, Quat], slot=None) -> None:
    _set_snapshot(action, slot, BIND_ROT_OFFSET_SNAPSHOT, offsets)


def export_bind_scales(action, armature_obj, slot=None) -> dict[str, Vec3]:
    scales = read_rig_bind_scales(armature_obj)
    scales.update(get_bind_scale_snapshot(action, slot))
    return scales


def export_bind_rot_offsets(action, armature_obj, slot=None) -> dict[str, Quat]:
    offsets = read_rig_bind_rot_offsets(armature_obj)
    offsets.update(get_bind_rot_offset_snapshot(action, slot))
    return offsets
