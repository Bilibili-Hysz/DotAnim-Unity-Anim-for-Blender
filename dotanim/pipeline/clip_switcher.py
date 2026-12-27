# SPDX-License-Identifier: GPL-3.0-or-later
"""Switch rig clips and restore neutral or captured poses."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import ExitStack, contextmanager, nullcontext
from math import ceil, floor

import bpy
from mathutils import Matrix

from ..platform import edition_hooks
from ..platform.action_io import (
    POSE_CHANNEL_DEFAULTS,
    action_frame_range,
    action_owns_binding,
    action_owns_key_binding,
    action_slot_animated_bone_components,
    action_slot_keys_animated,
    active_action_slot,
    assign_action_slot,
    assign_action_without_slot,
    clear_action_binding,
    ensure_armature_pose,
    find_key_action_slot,
    find_action_slot,
    hierarchy_bindings,
    is_companion_action,
    is_hierarchy_action,
    iter_action_slots,
    object_slot_for_export,
    other_action_users,
    record_key_slot_owner,
    remove_action_and_unused_companions,
    remove_clip_nla_strips,
    reset_shapekey_values,
    stage_action_binding,
    staged_import_action,
    supports_slotted_actions,
)
from ..platform.backup_store import has_backup
from ..platform.namespace import rig_options
from ..platform.rig_inspector import inspect_anim_target, inspect_armature, shared_shape_keys
from ..platform.session_state import bump_cache_revision
from .clip_inspector import clear_inspector_cache, refresh_clip_list_cache
from .activation_tracks import activation_bound_objects
from .clip_metadata import export_clip_type, get_source_path, validate_target


def _reset_pose_channels(armature, animated, rollback=None):
    for bone in armature.pose.bones:
        properties = animated.get(bone.name, {})
        for prop, neutral in POSE_CHANNEL_DEFAULTS.items():
            previous = tuple(getattr(bone, prop))
            keep = properties.get(prop, ())
            target = tuple(previous[i] if i in keep else value for i, value in enumerate(neutral)) if keep else neutral
            if previous != target:
                if rollback is not None:
                    rollback.callback(setattr, bone, prop, previous)
                setattr(bone, prop, target)


def _rig_keys(meshes: Iterable[bpy.types.Object]) -> dict[bpy.types.Key, None]:
    return dict.fromkeys(keys for mesh in meshes if (keys := mesh.data.shape_keys) is not None)


def _owns_shape_keys(action, keys):
    if action_owns_key_binding(action, keys):
        return True
    base = edition_hooks.tweak_base_action(action)
    return base is not None and action_owns_key_binding(base, keys)


def _deletion_keys(meshes, armature, scene, *, force_remove_shared=False) -> tuple[bpy.types.Key, ...]:
    keys = _rig_keys(meshes)
    shared = shared_shape_keys(keys, armature, scene) if not force_remove_shared else set()
    return tuple(key for key in keys if key not in shared)


def other_clip_users(action, armature, meshes, *, scene=None) -> tuple[str, ...]:
    """List clip users outside the rig bindings that deletion can detach locally."""
    if armature.type != "ARMATURE":
        objects = inspect_anim_target(armature, scene=scene).objects.values()
    else:
        rig = inspect_armature(armature, scene=scene)
        slot = find_action_slot(action, armature, "OBJECT")
        objects = activation_bound_objects(action, slot, armature, rig, scene=scene).values()
    return other_action_users(action, armature, local_keys=_deletion_keys(meshes, armature, scene), local_objects=objects)


def _require_no_tweak_mode(owners) -> None:
    if any(owner.animation_data and owner.animation_data.use_tweak_mode for owner in owners):
        raise ValueError("Exit NLA Tweak Mode before changing clips")


@contextmanager
def import_action_bindings(name: str, armature: bpy.types.Object, transaction: ExitStack | None):
    """Keep Action creation, pose edits and binding changes reversible until the file commits."""
    previous = armature.animation_data.action if armature.animation_data else None
    with ExitStack() if transaction is None else nullcontext(transaction) as rollback:
        bindings = {}
        action = staged_import_action(name, armature, rollback)
        yield action, bindings, rollback
        for owner, slot in bindings.items():
            if owner == armature and armature.type == "ARMATURE":
                _reset_pose_channels(armature, action_slot_animated_bone_components(action, slot), rollback)
            reset_keys = (
                isinstance(owner, bpy.types.Key) and previous is not None and _owns_shape_keys(previous, owner)
            )
            if reset_keys and (previous_slot := active_action_slot(owner)) is not None:
                record_key_slot_owner(owner, owner.animation_data.action, previous_slot, rollback=rollback)
            stage_action_binding(owner, rollback, protect_previous=True)
            if slot is None:
                clear_action_binding(owner)
            else:
                assign_action_slot(owner, action, slot, rollback=rollback)
            if reset_keys:
                reset_shapekey_values(owner, keep=action_slot_keys_animated(action, owner, slot), rollback=rollback)
        if transaction is None:
            rollback.pop_all()


def _set_scene_range(scene: bpy.types.Scene, start: int, end: int) -> tuple[int, int]:
    scene.frame_start = start
    scene.frame_end = end
    return scene.frame_start, scene.frame_end


def switch_rig_action(
    armature: bpy.types.Object,
    target_action: bpy.types.Action,
    *,
    scene: bpy.types.Scene | None = None,
    sync_scene_range: bool = False,
    protect_previous: bool = True,
    sync_shapekeys: bool = True,
    meshes: Iterable[bpy.types.Object] | None = None,
) -> tuple[int, int] | None:
    """Switch object and ShapeKey bindings as one operation."""
    objects = {}
    activation_children = {}
    if armature.type == "ARMATURE":
        ensure_armature_pose(armature)
        rig = inspect_armature(armature, scene=scene)
        target_slot = find_action_slot(target_action, armature, "OBJECT")
        activation = activation_bound_objects(target_action, target_slot, armature, rig, scene=scene)
        previous_action = armature.animation_data.action if armature.animation_data else None
        previous_slot = find_action_slot(previous_action, armature, "OBJECT") if previous_action else None
        if previous_action is not None:
            activation.update(activation_bound_objects(previous_action, previous_slot, armature, rig, scene=scene))
        activation_children = activation
    else:
        rig = inspect_anim_target(armature, scene=scene)
        objects = rig.objects
        meshes = rig.meshes.values()
    meshes = tuple(meshes) if meshes is not None else inspect_armature(armature, scene=scene).meshes.values()
    rig_keys = _rig_keys(meshes) if sync_shapekeys else {}
    shared = shared_shape_keys(rig_keys, armature, scene)
    local_keys = tuple(keys for keys in rig_keys if keys not in shared)
    _require_no_tweak_mode((armature, *objects.values(), *activation_children.values(), *local_keys))
    slot = object_slot_for_export(target_action, armature, meshes=meshes)
    is_hierarchy = armature.type != "ARMATURE"
    if is_hierarchy:
        validate_target(armature, export_clip_type(target_action, None, slot=slot))
    previous = armature.animation_data.action if armature.animation_data else None
    frame_range = None
    key_slots = set()
    with ExitStack() as rollback:
        if is_hierarchy:
            children = hierarchy_bindings(target_action, objects, slot)
            for obj in objects.values():
                if obj == armature:
                    continue
                if obj in children:
                    stage_action_binding(obj, rollback, protect_previous=protect_previous)
                    assign_action_slot(obj, *children[obj])
                elif previous and action_owns_binding(previous, obj):
                    stage_action_binding(obj, rollback, protect_previous=protect_previous)
                    clear_action_binding(obj)
        else:
            _reset_pose_channels(armature, action_slot_animated_bone_components(target_action, slot), rollback)
            if activation_children:
                children = hierarchy_bindings(target_action, {"": armature, **activation_children}, slot)
                for obj in activation_children.values():
                    if obj == armature:
                        continue
                    if obj in children:
                        stage_action_binding(obj, rollback, protect_previous=protect_previous)
                        assign_action_slot(obj, *children[obj])
                    elif previous and action_owns_binding(previous, obj):
                        stage_action_binding(obj, rollback, protect_previous=protect_previous)
                        clear_action_binding(obj)
        stage_action_binding(armature, rollback, protect_previous=protect_previous)
        if slot is not None:
            assign_action_slot(armature, target_action, slot)
        elif not supports_slotted_actions() and any(
            binding.target_id_type == "OBJECT" for binding in iter_action_slots(target_action)
        ):
            clear_action_binding(armature)
        else:
            assign_action_without_slot(armature, target_action)
        for keys in local_keys:
            animation = keys.animation_data
            live = animation.action if animation is not None else None
            owns_keys = (
                _owns_shape_keys(previous, keys)
                if previous is not None
                else not supports_slotted_actions() and live is not None and is_companion_action(live)
            )
            if not is_hierarchy and not owns_keys and live is not None:
                continue
            if owns_keys and (previous_slot := active_action_slot(keys)) is not None:
                record_key_slot_owner(keys, live, previous_slot, rollback=rollback)
            action, key_slot = find_key_action_slot(target_action, keys)
            if key_slot is None and (base := edition_hooks.tweak_base_action(target_action)) is not None:
                action, key_slot = find_key_action_slot(base, keys)
            if key_slot is None and not owns_keys:
                continue
            stage_action_binding(keys, rollback, protect_previous=protect_previous)
            if key_slot is not None:
                assign_action_slot(keys, action, key_slot, rollback=rollback)
                key_slots.add(key_slot)
            else:
                clear_action_binding(keys)
            if owns_keys:
                reset_shapekey_values(keys, keep=action_slot_keys_animated(action, keys, key_slot), rollback=rollback)
        if sync_scene_range and scene is not None:
            bounds = action_frame_range(target_action) if is_hierarchy or is_hierarchy_action(target_action) else action_frame_range(
                target_action, object_slot=slot, key_slots=key_slots
            )
            if bounds is not None:
                rollback.callback(_set_scene_range, scene, scene.frame_start, scene.frame_end)
                frame_range = _set_scene_range(scene, floor(bounds[0]), ceil(bounds[1]))
        rollback.pop_all()
    bump_cache_revision()
    clear_inspector_cache()
    has_backup(get_source_path(target_action, slot), use_cache=True)
    refresh_clip_list_cache(armature, scene=scene)
    return frame_range


def delete_rig_action(
    armature: bpy.types.Object,
    target_action: bpy.types.Action,
    *,
    force_remove_shared: bool = False,
    scene: bpy.types.Scene | None = None,
) -> bool:
    """Detach the clip from this rig and return whether its Action was removed."""
    rig = inspect_anim_target(armature, scene=scene)
    meshes = rig.meshes.values()
    local_keys = _deletion_keys(meshes, armature, scene, force_remove_shared=force_remove_shared)
    if armature.type == "ARMATURE":
        slot = find_action_slot(target_action, armature, "OBJECT")
        activation_objects = activation_bound_objects(target_action, slot, armature, rig, scene=scene).values()
        objects = tuple(dict.fromkeys((armature, *activation_objects)))
    else:
        objects = tuple(rig.objects.values()) or (armature,)
    owners = (*objects, *local_keys)
    _require_no_tweak_mode(owners)
    remove = force_remove_shared or not other_action_users(
        target_action, armature, local_keys=local_keys, local_objects=objects
    )
    keys_to_detach = [keys for keys in local_keys if action_owns_key_binding(target_action, keys)]
    commit = ExitStack()
    with ExitStack() as rollback:
        for obj in objects:
            if action_owns_binding(target_action, obj):
                stage_action_binding(obj, rollback)
                clear_action_binding(obj)
        for keys in keys_to_detach:
            stage_action_binding(keys, rollback)
            clear_action_binding(keys)
            reset_shapekey_values(keys, rollback=rollback)
        remove_clip_nla_strips(target_action, owners, rollback=rollback, commit=commit)
        if remove:
            remove_action_and_unused_companions(target_action)
        rollback.pop_all()
    commit.close()
    bump_cache_revision()
    clear_inspector_cache()
    refresh_clip_list_cache(armature, scene=scene)
    return remove


def reset_rig_neutral(armature: bpy.types.Object, *, scene: bpy.types.Scene | None = None) -> None:
    """Reset pose channels and unlocked ShapeKeys to neutral values."""
    ensure_armature_pose(armature)
    meshes = inspect_armature(armature, scene=scene).meshes.values()
    previous = armature.animation_data.action if armature.animation_data else None
    _reset_pose_channels(armature, {})
    rig_keys = _rig_keys(meshes)
    shared = shared_shape_keys(rig_keys, armature, scene)
    for keys in rig_keys:
        animation = keys.animation_data
        if keys in shared or (
            animation is not None
            and animation.action is not None
            and (previous is None or not _owns_shape_keys(previous, keys))
        ):
            continue
        reset_shapekey_values(keys, respect_locks=True)


def _constrained_snapshot_matrix(armature, pose, target, parent_args, view_layer, depsgraph):
    def evaluate(basis):
        pose.matrix_basis = basis
        view_layer.update()
        return armature.evaluated_get(depsgraph).pose.bones[pose.name].matrix.copy()

    def matrix_error(matrix, size):
        return sum((matrix[i][j] - target[i][j]) ** 2 for i in range(size) for j in range(size))

    best_basis = Matrix.Identity(4)
    neutral = best = evaluate(best_basis)
    if (neutral.translation - target.translation).length <= 1e-5 and matrix_error(neutral, 3) <= 1e-8:
        return neutral

    bone = pose.bone
    target_local = bone.convert_local_to_pose(target, bone.matrix_local, invert=True, **parent_args)
    neutral_local = bone.convert_local_to_pose(neutral, bone.matrix_local, invert=True, **parent_args)
    offset = neutral_local.inverted_safe()
    best_error = matrix_error(best, 4)
    for basis in (offset @ target_local, target_local @ offset, target_local):
        evaluated = evaluate(basis)
        if (error := matrix_error(evaluated, 4)) < best_error:
            best, best_basis, best_error = evaluated, basis, error
        if best_error <= 1e-12:
            break
    if basis is not best_basis:
        best = evaluate(best_basis)
    return best


def preview_tpose_snapshot(armature: bpy.types.Object, *, view_layer=None, depsgraph=None) -> int:
    """Apply captured armature-space matrices from parents to children."""
    settings = rig_options(armature)
    if settings is None or not settings.tpose_snapshot:
        raise ValueError("No T-pose snapshot is captured on this armature")
    ensure_armature_pose(armature)
    if view_layer is None:
        view_layer = bpy.context.view_layer
    snapshot = {
        row.name: Matrix(tuple(row.matrix[i : i + 4] for i in range(0, 16, 4))) for row in settings.tpose_snapshot
    }
    matrices = {}
    count = 0
    for pose in sorted(armature.pose.bones, key=lambda bone: len(bone.parent_recursive)):
        parent = pose.parent
        parent_args = (
            {}
            if parent is None
            else {
                "parent_matrix": matrices[parent.name],
                "parent_matrix_local": parent.bone.matrix_local,
            }
        )
        constrained = any(not constraint.mute and constraint.influence > 0.0 for constraint in pose.constraints)
        if constrained and depsgraph is None:
            depsgraph = bpy.context.evaluated_depsgraph_get()
        if (matrix := snapshot.get(pose.name)) is not None:
            if constrained:
                matrix = _constrained_snapshot_matrix(armature, pose, matrix, parent_args, view_layer, depsgraph)
            else:
                pose.matrix_basis = pose.bone.convert_local_to_pose(
                    matrix, pose.bone.matrix_local, invert=True, **parent_args
                )
            count += 1
        elif constrained:
            view_layer.update()
            matrix = armature.evaluated_get(depsgraph).pose.bones[pose.name].matrix.copy()
        else:
            matrix = pose.bone.convert_local_to_pose(pose.matrix_basis, pose.bone.matrix_local, **parent_args)
        matrices[pose.name] = matrix
    return count
