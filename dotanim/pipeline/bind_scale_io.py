# SPDX-License-Identifier: GPL-3.0-or-later
"""Armature bind scales and the factors actually used by each Action binding."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path

import bpy

from ..core.bind_scale import (
    BindCompensation, BindScaleTable, compute_bind_rot_offset, has_negative_bind_scale, is_non_unit_bind_scale,
    is_valid_bind_rot_offset, is_valid_bind_scale, load_bind_scales_from_file,
)
from ..core.math_utils import IDENTITY_MAT4, Quat, Vec3, decompose_trs, pose_basis_to_local_transform
from ..platform.blend_schema import UNITY_BIND_ROT_OFFSET_KEY, UNITY_BIND_SCALE_COUNT_KEY, UNITY_BIND_SCALE_KEY
from ..platform.clip_properties import (
    BIND_ROT_OFFSET_SNAPSHOT, BIND_SCALE_SNAPSHOT, CLIP_TYPE_KEY, get_clip_property, set_clip_property,
)
from ..platform.rig_inspector import ancestor_unity_prefix, bone_hierarchy_path, inspect_armature
from ..platform.session_state import remember_io_directory, watch_history

_counts: dict[int, int] = {}


@dataclass(frozen=True, slots=True)
class BindScaleApplyResult:
    bind_scale_count: int
    rot_offset_count: int
    non_leaf_negative_bones: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FbxImportResult:
    armatures: tuple[bpy.types.Object, ...]
    bind_scale_count: int = 0
    rot_offset_count: int = 0
    non_leaf_negative_bones: tuple[str, ...] = ()
    capture_error: Exception | None = None


def _fbx_importer():
    version = getattr(getattr(bpy, "app", None), "version", (0, 0, 0))
    # Blender 5's native importer avoids mapping Phong reflection to metallic.
    if isinstance(version, tuple) and version >= (5, 0, 0):
        importers = (("wm", "fbx_import"), ("import_scene", "fbx"))
    else:
        importers = (("import_scene", "fbx"), ("wm", "fbx_import"))
    # An unregistered Blender operator can still expose a proxy that fails on poll().
    for namespace, name in importers:
        try:
            op = getattr(getattr(bpy.ops, namespace), name)
            if op.poll():
                return op
        except (AttributeError, RuntimeError):
            continue
    return None


def fbx_importer_available() -> bool:
    return _fbx_importer() is not None


def fbx_importer_supports_bone_axes() -> bool:
    op = _fbx_importer()
    if op is None:
        return False
    properties = op.get_rna_type().properties
    return "primary_bone_axis" in properties and "secondary_bone_axis" in properties


def import_unity_fbx_file(
    context, path: Path, *, primary_bone_axis: str = "Y", secondary_bone_axis: str = "X", use_anim: bool = False,
) -> FbxImportResult | None:
    op = _fbx_importer()
    if op is None:
        raise RuntimeError("Blender's FBX importer is unavailable")
    options = {
        "filepath": str(path),
        "automatic_bone_orientation": False,
        "ignore_leaf_bones": False,
        "use_anim": use_anim,
        "primary_bone_axis": primary_bone_axis,
        "secondary_bone_axis": secondary_bone_axis,
    }
    properties = op.get_rna_type().properties
    before = {obj.session_uid for obj in bpy.data.objects if obj.type == "ARMATURE"}
    result = op(**{key: value for key, value in options.items() if key in properties})
    if "FINISHED" not in result:
        return None
    remember_io_directory(path.parent)
    armatures = tuple(obj for obj in bpy.data.objects if obj.type == "ARMATURE" and obj.session_uid not in before)
    if not armatures:
        return FbxImportResult(armatures)
    armatures[0].select_set(True)
    context.view_layer.objects.active = armatures[0]
    scales = rotations = 0
    negative_parents = []
    capture_error = None
    try:
        table = load_bind_scales_from_file(path)
        for armature in armatures:
            applied = apply_bind_scale_table_detailed(armature, table)
            scales += applied.bind_scale_count
            rotations += applied.rot_offset_count
            negative_parents.extend(applied.non_leaf_negative_bones)
    except (OSError, ValueError, RuntimeError, OverflowError, TypeError, KeyError) as error:
        capture_error = error
    return FbxImportResult(armatures, scales, rotations, tuple(negative_parents), capture_error)


def clear_bind_scale_cache() -> None:
    _counts.clear()


def cached_bind_scale_count(armature: bpy.types.Object) -> int:
    data = armature.data
    if data.session_uid in _counts:
        return _counts[data.session_uid]
    count = data.get(UNITY_BIND_SCALE_COUNT_KEY, 0)
    return count if type(count) is int and count >= 0 else 0


def _cache_count(armature, count):
    watch_history()
    data = armature.data
    _counts[data.session_uid] = count
    if not data.is_editable:
        return
    stored = data.get(UNITY_BIND_SCALE_COUNT_KEY)
    if count and (type(stored) is not int or stored != count):
        data[UNITY_BIND_SCALE_COUNT_KEY] = count
    elif not count and UNITY_BIND_SCALE_COUNT_KEY in data:
        del data[UNITY_BIND_SCALE_COUNT_KEY]


def _bones(armature):
    # Leaving Edit Mode replaces the regular bones with the edited copies.
    return armature.data.edit_bones if armature.mode == "EDIT" else armature.data.bones


def _bone_scale(bone):
    value = bone.get(UNITY_BIND_SCALE_KEY)
    return tuple(map(float, value)) if value is not None and is_valid_bind_scale(value) else None


def read_bone_bind_scale(armature: bpy.types.Object, bone_name: str) -> Vec3 | None:
    bone = _bones(armature).get(bone_name)
    return _bone_scale(bone) if bone else None


def read_rig_bind_compensation(armature: bpy.types.Object) -> BindCompensation:
    comp = BindCompensation()
    if armature.type != "ARMATURE":
        return comp
    for bone in _bones(armature):
        if scale := _bone_scale(bone):
            comp.scales[bone.name] = scale
            if has_negative_bind_scale(scale):
                offset = bone.get(UNITY_BIND_ROT_OFFSET_KEY)
                if is_valid_bind_rot_offset(offset):
                    comp.rot_offsets[bone.name] = tuple(map(float, offset))
    _cache_count(armature, len(comp.scales))
    return comp


def read_rig_bind_scales(armature: bpy.types.Object) -> dict[str, Vec3]:
    return read_rig_bind_compensation(armature).scales


def read_rig_bind_rot_offsets(armature: bpy.types.Object) -> dict[str, Quat]:
    return read_rig_bind_compensation(armature).rot_offsets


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
    return apply_bind_scale_table_detailed(armature, table, clear_existing=clear_existing).bind_scale_count


def apply_bind_scale_table_detailed(
    armature: bpy.types.Object, table: BindScaleTable, *, clear_existing: bool = False,
) -> BindScaleApplyResult:
    bones = _bones(armature)
    rig = None if armature.mode == "EDIT" else inspect_armature(armature)
    matches = {}
    offsets = {}
    negative_parents = []
    source_names = set(table.by_name) | table.ambiguous_names
    source_names.update(path.rsplit("/", 1)[-1] for path in table.by_path)
    prefix = ancestor_unity_prefix(armature)
    for bone in bones:
        if rig is not None and bone.name not in rig.bones:
            continue
        bone_path = bone_hierarchy_path(bone) if rig is None else rig.bones[bone.name].path
        path = f"{prefix}/{bone_path}"
        scale = table.resolve(path, bone.name)
        if not scale or not is_non_unit_bind_scale(scale):
            continue
        matches[bone.name] = scale
        offsets[bone.name] = None
        if has_negative_bind_scale(scale):
            if any(child.name != f"{bone.name}_end" or child.children or child.name in source_names
                   for child in bone.children):
                negative_parents.append(bone.name)
            if source := table.resolve_rotation(path, bone.name):
                offsets[bone.name] = compute_bind_rot_offset(source, _rest_rotation(bone, rig))

    count = len(matches)
    rotations = 0
    for bone in bones:
        if bone.name in matches:
            bone[UNITY_BIND_SCALE_KEY] = list(map(float, matches[bone.name]))
        elif clear_existing and UNITY_BIND_SCALE_KEY in bone:
            del bone[UNITY_BIND_SCALE_KEY]
        elif not clear_existing and _bone_scale(bone):
            count += 1
        if offset := offsets.get(bone.name):
            bone[UNITY_BIND_ROT_OFFSET_KEY] = list(map(float, offset))
            rotations += 1
        elif (clear_existing or bone.name in offsets) and UNITY_BIND_ROT_OFFSET_KEY in bone:
            del bone[UNITY_BIND_ROT_OFFSET_KEY]
    _cache_count(armature, count)
    return BindScaleApplyResult(len(matches), rotations, tuple(negative_parents))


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
    value = json.dumps(dict(values), allow_nan=False, separators=(",", ":"))
    set_clip_property(action, slot, key, value)


def get_bind_scale_snapshot(action, slot=None) -> dict[str, Vec3]:
    return _get_snapshot(action, slot, BIND_SCALE_SNAPSHOT, is_valid_bind_scale)


def set_bind_scale_snapshot(action, scales: Mapping[str, Vec3], slot=None) -> None:
    _set_snapshot(action, slot, BIND_SCALE_SNAPSHOT, scales)


def get_bind_rot_offset_snapshot(action, slot=None) -> dict[str, Quat]:
    return _get_snapshot(action, slot, BIND_ROT_OFFSET_SNAPSHOT, is_valid_bind_rot_offset)


def set_bind_rot_offset_snapshot(action, offsets: Mapping[str, Quat], slot=None) -> None:
    _set_snapshot(action, slot, BIND_ROT_OFFSET_SNAPSHOT, offsets)


def set_bind_compensation_snapshot(action, comp: BindCompensation, slot=None) -> None:
    set_bind_scale_snapshot(action, comp.scales, slot)
    set_bind_rot_offset_snapshot(action, comp.rot_offsets, slot)


def export_bind_compensation(action, armature_obj, slot=None) -> BindCompensation:
    has_snapshot = any(get_clip_property(action, slot, key) is not None
                       for key in (BIND_SCALE_SNAPSHOT, BIND_ROT_OFFSET_SNAPSHOT))
    if not has_snapshot:
        return read_rig_bind_compensation(armature_obj)
    snapshot = BindCompensation(get_bind_scale_snapshot(action, slot), get_bind_rot_offset_snapshot(action, slot))
    if snapshot.empty or get_clip_property(action, slot, CLIP_TYPE_KEY) is not None:
        return snapshot
    # Manually authored Actions can have partial overrides. A scale override
    # also owns its (possibly absent) rotation offset.
    comp = read_rig_bind_compensation(armature_obj)
    comp.scales.update(snapshot.scales)
    for name in snapshot.scales:
        comp.rot_offsets.pop(name, None)
    comp.rot_offsets.update(snapshot.rot_offsets)
    return comp


def resolve_bind_compensation(armature, scales, rot_offsets, *, action=None, slot=None) -> BindCompensation:
    """Fill only missing legacy channel arguments, respecting explicit empty dictionaries."""
    if scales is not None and rot_offsets is not None:
        return BindCompensation(scales, rot_offsets)
    if action is None:
        comp = read_rig_bind_compensation(armature)
    else:
        comp = export_bind_compensation(action, armature, slot)
    return BindCompensation(
        comp.scales if scales is None else scales,
        comp.rot_offsets if rot_offsets is None else rot_offsets,
    )


def export_bind_scales(action, armature_obj, slot=None) -> dict[str, Vec3]:
    return export_bind_compensation(action, armature_obj, slot).scales


def export_bind_rot_offsets(action, armature_obj, slot=None) -> dict[str, Quat]:
    return export_bind_compensation(action, armature_obj, slot).rot_offsets
