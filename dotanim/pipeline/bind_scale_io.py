# SPDX-License-Identifier: GPL-3.0-or-later
"""Armature bind scales and the factors actually used by each Action binding."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
from pathlib import Path

import bpy

from ..core.bind_scale import (
    BindCompensation, BindScaleTable, BlenderBoneSnapshot, BlenderObjectSnapshot, FbxHierarchy,
    compute_bind_rot_offset, has_negative_bind_scale, is_non_unit_bind_scale, is_valid_bind_rot_offset,
    is_valid_bind_scale, load_fbx_metadata_from_file, match_fbx_unity_names,
)
from ..core.math_utils import IDENTITY_MAT4, Quat, Vec3, decompose_trs, pose_basis_to_local_transform
from ..platform.blend_schema import (
    UNITY_BIND_ROT_OFFSET_KEY, UNITY_BIND_SCALE_COUNT_KEY, UNITY_BIND_SCALE_KEY, UNITY_NAME_COUNT_KEY, UNITY_NAME_KEY,
)
from ..platform.clip_properties import (
    BIND_ROT_OFFSET_SNAPSHOT, BIND_SCALE_SNAPSHOT, CLIP_TYPE_KEY, get_clip_property, set_clip_property,
)
from ..platform.rig_inspector import (
    ancestor_unity_prefix, bone_unity_paths, inspect_armature, mesh_armatures,
)
from ..platform.session_state import remember_io_directory, watch_history

_counts: dict[int, int] = {}
_name_counts: dict[int, int] = {}


@dataclass(frozen=True, slots=True)
class UnityNameApplyResult:
    object_count: int = 0
    bone_count: int = 0
    synthetic_count: int = 0
    ambiguous_count: int = 0


@dataclass(frozen=True, slots=True)
class BindScaleApplyResult:
    bind_scale_count: int
    rot_offset_count: int
    non_leaf_negative_bones: tuple[str, ...]
    unit_scale_count: int = 0

    @property
    def matched_bone_count(self) -> int:
        return self.bind_scale_count + self.unit_scale_count


@dataclass(frozen=True, slots=True)
class FbxImportResult:
    armatures: tuple[bpy.types.Object, ...]
    bind_scale_count: int = 0
    rot_offset_count: int = 0
    non_leaf_negative_bones: tuple[str, ...] = ()
    capture_error: Exception | None = None
    unity_name_object_count: int = 0
    unity_name_bone_count: int = 0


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
    before = {obj.session_uid for obj in bpy.data.objects}
    result = op(**{key: value for key, value in options.items() if key in properties})
    if "FINISHED" not in result:
        return None
    remember_io_directory(path.parent)
    imported_objects = tuple(obj for obj in bpy.data.objects if obj.session_uid not in before)
    if not imported_objects:
        return FbxImportResult(())
    armatures = tuple(obj for obj in imported_objects if obj.type == "ARMATURE")
    if armatures:
        armatures[0].select_set(True)
        context.view_layer.objects.active = armatures[0]
    scales = rotations = 0
    negative_parents = []
    capture_error = None
    names = UnityNameApplyResult()
    try:
        table, hierarchy = load_fbx_metadata_from_file(path)
        names = apply_fbx_unity_names(imported_objects, hierarchy)
        for armature in armatures:
            applied = apply_bind_scale_table_detailed(armature, table)
            scales += applied.bind_scale_count
            rotations += applied.rot_offset_count
            negative_parents.extend(applied.non_leaf_negative_bones)
    except (OSError, ValueError, RuntimeError, OverflowError, TypeError, KeyError) as error:
        capture_error = error
    return FbxImportResult(
        armatures, scales, rotations, tuple(negative_parents), capture_error, names.object_count, names.bone_count,
    )


def clear_bind_scale_cache() -> None:
    _counts.clear()
    clear_unity_name_cache()


def clear_unity_name_cache() -> None:
    _name_counts.clear()


def cached_bind_scale_count(armature: bpy.types.Object) -> int:
    return _cached_count(armature.data, _counts, UNITY_BIND_SCALE_COUNT_KEY)


def cached_unity_name_count(armature: bpy.types.Object) -> int:
    return _cached_count(armature.data, _name_counts, UNITY_NAME_COUNT_KEY)


def _cached_count(data, cache, key):
    if data.session_uid in cache:
        return cache[data.session_uid]
    count = data.get(key, 0) if hasattr(data, "get") else 0
    return count if type(count) is int and count >= 0 else 0


def _cache_count(armature, count, key=UNITY_BIND_SCALE_COUNT_KEY):
    cache = _name_counts if key == UNITY_NAME_COUNT_KEY else _counts
    watch_history()
    data = armature.data
    cache[data.session_uid] = count
    if not data.is_editable:
        return
    stored = data.get(key)
    if count and (type(stored) is not int or stored != count):
        data[key] = count
    elif not count and key in data:
        del data[key]


def _bones(armature):
    # Leaving Edit Mode replaces the regular bones with the edited copies.
    return armature.data.edit_bones if armature.mode == "EDIT" else armature.data.bones


def unity_name_objects(target: bpy.types.Object, *, include_ancestors: bool) -> tuple[bpy.types.Object, ...]:
    group = [target, *target.children_recursive]
    if include_ancestors:
        parent = target.parent
        while parent is not None:
            group.append(parent)
            parent = parent.parent
    arms = {obj for obj in group if obj.type == "ARMATURE"}
    if arms:
        linked = set(group)
        group.extend(obj for obj in bpy.context.scene.objects
                     if obj.type == "MESH" and obj not in linked and arms.intersection(mesh_armatures(obj)))
    return tuple(group)


def _bone_snapshot(bone, editing):
    head = bone.head if editing else bone.head_local
    if bone.parent is None:
        return BlenderBoneSnapshot(bone.name, head=tuple(head))
    parent = bone.parent.matrix if editing else bone.parent.matrix_local
    # Both inputs are in armature space. FBX Lcl Translation uses the parent's axes.
    return BlenderBoneSnapshot(bone.name, bone.parent.name, tuple(head), tuple(parent.inverted_safe() @ head))


def _snapshot(obj):
    bones = ()
    if obj.type == "ARMATURE":
        bones = tuple(_bone_snapshot(bone, obj.mode == "EDIT") for bone in _bones(obj))
    return BlenderObjectSnapshot(
        obj.session_uid, obj.name, obj.type, obj.parent.session_uid if obj.parent else None,
        obj.parent_type, obj.parent_bone, tuple(obj.location), bones,
    )


def set_object_unity_name(obj: bpy.types.Object, name: str | None) -> None:
    if name is not None:
        obj[UNITY_NAME_KEY] = name
    elif UNITY_NAME_KEY in obj:
        del obj[UNITY_NAME_KEY]


def apply_fbx_unity_names(objects: Iterable[bpy.types.Object], hierarchy: FbxHierarchy) -> UnityNameApplyResult:
    objects = tuple(objects)
    matches = match_fbx_unity_names(map(_snapshot, objects), hierarchy)
    object_count = bone_count = synthetic_count = 0
    for obj in objects:
        uid = obj.session_uid
        if uid in matches.matched_object_uids and obj.is_editable:
            name = matches.object_names.get(uid)
            set_object_unity_name(obj, name)
            object_count += name is not None
            synthetic_count += name == ""
        if obj.type != "ARMATURE" or not obj.data.is_editable:
            continue
        count = 0
        for bone in _bones(obj):
            if name := matches.bone_names.get((uid, bone.name)):
                bone[UNITY_NAME_KEY] = name
                bone_count += 1
            elif (uid, bone.name) in matches.matched_bone_keys and UNITY_NAME_KEY in bone:
                del bone[UNITY_NAME_KEY]
            value = bone.get(UNITY_NAME_KEY)
            if isinstance(value, str) and value:
                count += 1
        _cache_count(obj, count, UNITY_NAME_COUNT_KEY)
    return UnityNameApplyResult(object_count, bone_count, synthetic_count, matches.ambiguous_count)


def clear_rig_unity_names(target: bpy.types.Object) -> tuple[int, int]:
    objects = bones = 0
    for obj in unity_name_objects(target, include_ancestors=False):
        if obj.is_editable and UNITY_NAME_KEY in obj:
            set_object_unity_name(obj, None)
            objects += 1
        if obj.type == "ARMATURE" and obj.data.is_editable:
            for bone in _bones(obj):
                if UNITY_NAME_KEY in bone:
                    del bone[UNITY_NAME_KEY]
                    bones += 1
            _cache_count(obj, 0, UNITY_NAME_COUNT_KEY)
    return objects, bones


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
    paths = bone_unity_paths(bones) if rig is None else {name: bone.path for name, bone in rig.bones.items()}
    matches = {}
    unit_matched: set[str] = set()
    offsets = {}
    negative_parents = []
    source_names = set(table.by_name) | table.ambiguous_names
    source_names.update(path.rsplit("/", 1)[-1] for path in table.by_path)
    prefix = ancestor_unity_prefix(armature)
    for bone in bones:
        if bone.name not in paths:
            continue
        path = f"{prefix}/{paths[bone.name]}"
        leaf = path.rsplit("/", 1)[-1]
        scale = table.resolve_source_scale(path, leaf)
        if scale is None or not is_valid_bind_scale(scale):
            continue
        if not is_non_unit_bind_scale(scale):
            unit_matched.add(bone.name)
            continue
        matches[bone.name] = scale
        if has_negative_bind_scale(scale):
            if any(child.name != f"{bone.name}_end" or child.children or child.name in source_names
                   for child in bone.children):
                negative_parents.append(bone.name)
            if source := table.resolve_rotation(path, leaf):
                offsets[bone.name] = compute_bind_rot_offset(source, _rest_rotation(bone, rig))

    if not matches and not unit_matched:
        return BindScaleApplyResult(0, 0, ())

    count = len(matches)
    rotations = 0
    for bone in bones:
        if bone.name in matches:
            bone[UNITY_BIND_SCALE_KEY] = list(map(float, matches[bone.name]))
            if offset := offsets.get(bone.name):
                bone[UNITY_BIND_ROT_OFFSET_KEY] = list(map(float, offset))
                rotations += 1
            elif UNITY_BIND_ROT_OFFSET_KEY in bone:
                del bone[UNITY_BIND_ROT_OFFSET_KEY]
        elif clear_existing and bone.name in unit_matched:
            for key in (UNITY_BIND_SCALE_KEY, UNITY_BIND_ROT_OFFSET_KEY):
                if key in bone:
                    del bone[key]
        elif _bone_scale(bone):
            count += 1
    _cache_count(armature, count)
    return BindScaleApplyResult(len(matches), rotations, tuple(negative_parents), len(unit_matched))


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
