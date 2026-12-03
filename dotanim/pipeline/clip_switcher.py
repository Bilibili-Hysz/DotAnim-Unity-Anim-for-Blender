# SPDX-License-Identifier: GPL-3.0-or-later
"""Switch rig clips and restore neutral or captured poses."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import ExitStack
from math import ceil, floor

import bpy
from mathutils import Matrix

from ..core.diagnostics import Message
from ..platform.action_io import (
    action_frame_range, action_owns_key_binding, action_slot_keys_animated, assign_action_slot,
    assign_action_without_slot, clear_action_binding, ensure_armature_pose, find_key_action_slot,
    object_slot_for_export, remove_action_and_unused_companions, reset_shapekey_values, stage_action_binding,
)
from ..platform.lifecycle import bump_scene_epoch
from ..platform.namespace import rig_options
from ..platform.rig_inspector import inspect_armature
from .clip_inspector import clear_inspector_cache


def _rig_keys(meshes: Iterable[bpy.types.Object]) -> dict[bpy.types.Key, None]:
    return dict.fromkeys(keys for mesh in meshes if (keys := mesh.data.shape_keys) is not None)


def _set_scene_range(scene: bpy.types.Scene, start: int, end: int) -> tuple[int, int]:
    scene.frame_start = start
    scene.frame_end = end
    return scene.frame_start, scene.frame_end


def switch_rig_action(
    armature: bpy.types.Object, target_action: bpy.types.Action, *, scene: bpy.types.Scene | None = None,
    sync_scene_range: bool = False, protect_previous: bool = True,
) -> tuple[int, int] | None:
    """Switch object and ShapeKey bindings as one operation."""
    ensure_armature_pose(armature)
    meshes = inspect_armature(armature).meshes.values()
    slot = object_slot_for_export(target_action, armature, meshes=meshes)
    previous = armature.animation_data.action if armature.animation_data else None
    frame_range = None
    with ExitStack() as rollback:
        stage_action_binding(armature, rollback, protect_previous=protect_previous)
        if slot is None:
            assign_action_without_slot(armature, target_action)
        else:
            assign_action_slot(armature, target_action, slot)
        for keys in _rig_keys(meshes):
            action, key_slot = find_key_action_slot(target_action, keys)
            # An Action shared by the armature and its Keys can lose its last user here.
            stage_action_binding(keys, rollback, protect_previous=(
                protect_previous and previous is not None and keys.animation_data is not None
                and keys.animation_data.action == previous
            ))
            if key_slot is not None:
                assign_action_slot(keys, action, key_slot)
            else:
                clear_action_binding(keys)
            reset_shapekey_values(keys, keep=action_slot_keys_animated(action, keys, key_slot), rollback=rollback)
        if sync_scene_range and scene is not None and (bounds := action_frame_range(target_action)) is not None:
            rollback.callback(_set_scene_range, scene, scene.frame_start, scene.frame_end)
            frame_range = _set_scene_range(scene, floor(bounds[0]), ceil(bounds[1]))
        rollback.pop_all()
    bump_scene_epoch()
    clear_inspector_cache()
    return frame_range


def delete_rig_action(armature: bpy.types.Object, target_action: bpy.types.Action) -> None:
    """Detach the clip from the rig and remove it and its unused companions."""
    keys_to_detach = [keys for keys in _rig_keys(inspect_armature(armature).meshes.values())
                      if action_owns_key_binding(target_action, keys)]
    with ExitStack() as rollback:
        if armature.animation_data and armature.animation_data.action == target_action:
            stage_action_binding(armature, rollback)
            clear_action_binding(armature)
        for keys in keys_to_detach:
            stage_action_binding(keys, rollback)
            clear_action_binding(keys)
            reset_shapekey_values(keys, rollback=rollback)
        remove_action_and_unused_companions(target_action)
        rollback.pop_all()
    bump_scene_epoch()
    clear_inspector_cache()


def reset_rig_neutral(armature: bpy.types.Object) -> None:
    """Reset pose channels and unlocked ShapeKeys to neutral values."""
    ensure_armature_pose(armature)
    meshes = inspect_armature(armature).meshes.values()
    for bone in armature.pose.bones:
        bone.location = (0.0, 0.0, 0.0)
        bone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        bone.rotation_euler = (0.0, 0.0, 0.0)
        bone.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
        bone.scale = (1.0, 1.0, 1.0)
    for keys in _rig_keys(meshes):
        reset_shapekey_values(keys, respect_locks=True)


def preview_tpose_snapshot(armature: bpy.types.Object) -> int:
    """Apply captured armature-space matrices from parents to children."""
    settings = rig_options(armature)
    if settings is None or not settings.tpose_snapshot:
        raise ValueError(Message('No T-pose snapshot is captured on this armature'))
    ensure_armature_pose(armature)
    snapshot = {row.name: Matrix(tuple(row.matrix[i:i + 4] for i in range(0, 16, 4)))
                for row in settings.tpose_snapshot}
    matrices = {}
    count = 0
    for pose in sorted(armature.pose.bones, key=lambda bone: len(bone.parent_recursive)):
        parent = pose.parent
        parent_args = {} if parent is None else {
            'parent_matrix': matrices[parent.name], 'parent_matrix_local': parent.bone.matrix_local,
        }
        if (matrix := snapshot.get(pose.name)) is not None:
            pose.matrix_basis = pose.bone.convert_local_to_pose(matrix, pose.bone.matrix_local, invert=True, **parent_args)
            count += 1
        else:
            matrix = pose.bone.convert_local_to_pose(pose.matrix_basis, pose.bone.matrix_local, **parent_args)
        matrices[pose.name] = matrix
    return count
