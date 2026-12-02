# SPDX-License-Identifier: GPL-3.0-or-later
"""Read saved avatar metadata and calibrate Blender Humanoid rigs."""

from __future__ import annotations

from typing import cast

import bpy

from ..core.humanoid import (
    HUMAN_BONES,
    HumanDescription,
    HumanLimit,
    HumanoidCalibration,
    SkeletonBonePose,
    auto_map_humanoid_bones,
    calibrate_humanoid_rig,
)
from ..core.diagnostics import Message
from ..core.math_utils import Mat4, Vec3, blender_mat4_to_unity, mat4_inv_trs, mat4_mul, quat_dot
from ..state import rig_profile
from ..platform.namespace import rig_options
from ..platform.rig_inspector import RigInfo, estimate_rig_ground_y_unity


FOOT_LENGTHS_KEY = 'unity_anim_clip_foot_lengths'
LEG_STRETCH_KEY = 'unity_anim_leg_stretch'
ARM_STRETCH_KEY = 'unity_anim_arm_stretch'
AVATAR_DESCRIPTION_KEY = 'unity_anim_clip_avatar_description'


def stored_avatar_description(armature_obj: bpy.types.Object) -> HumanDescription | None:
    settings = rig_options(armature_obj)
    payload = armature_obj.get(AVATAR_DESCRIPTION_KEY)
    if not settings or settings.calibration_source != 'EXTERNAL_AVATAR' or payload is None:
        return None
    data = payload.to_dict()
    # The value constructors validate and freeze IDProperty arrays returned as lists.
    for field, constructor in (('limits', HumanLimit), ('skeleton', SkeletonBonePose)):
        try:
            data[field] = {name: constructor(**values) for name, values in data[field].items()}
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(Message('Invalid stored Avatar {field}: {error}', field=field, error=error)) from error
    return HumanDescription(**data)


def _avatar_description(armature: bpy.types.Object) -> HumanDescription:
    description = stored_avatar_description(armature)
    if description is not None:
        return description
    return HumanDescription(
        limits={
            human: HumanLimit(length=length)
            for human, length in armature.get(FOOT_LENGTHS_KEY, {}).items()
        },
        leg_stretch=armature.get(LEG_STRETCH_KEY, 0.05),
        arm_stretch=armature.get(ARM_STRETCH_KEY, 0.05),
    )


def calibrate_rig(
    rig: RigInfo,
    armature_obj: bpy.types.Object,
    bone_map: dict[str, str] | None,
    description: HumanDescription | None,
    auto_tpose: bool,
) -> tuple[HumanoidCalibration, dict[str, Mat4]]:
    rig_profile.hydrate_rig_profile(armature_obj)
    parents = {name: bone.parent_name for name, bone in rig.bones.items()}
    if description is None:
        description = stored_avatar_description(armature_obj)
    mapping = bone_map if bone_map is not None else rig_profile.get_stored_bone_map(armature_obj)
    if bone_map is None and not mapping:
        deform_bones = {name for name, info in rig.bones.items() if info.use_deform} or None
        mapping = auto_map_humanoid_bones(
            rig.bones, parent_map=parents, human_description=description, deform_bones=deform_bones
        )
    mapping = {
        human: name for human, name in mapping.items() if human in HUMAN_BONES and name in rig.bones
    }
    if "Hips" not in mapping:
        raise ValueError("Humanoid sync requires Hips mapped to an existing rig bone")

    rest = {name: blender_mat4_to_unity(bone.rest_local) for name, bone in rig.bones.items()}
    settings = rig_options(armature_obj)
    snapshot = (
        {
            item.name: blender_mat4_to_unity(tuple(item.matrix[i : i + 4] for i in range(0, 16, 4)))
            for item in settings.tpose_snapshot
        }
        if settings and settings.use_tpose_snapshot
        else None
    )
    if description is None:
        description = _avatar_description(armature_obj)
    has_foot_height = any(
        human in mapping and (limit := description.limits.get(human)) and limit.length > 0.0
        for human in ('LeftFoot', 'RightFoot')
    )
    calibration = calibrate_humanoid_rig(
        rest,
        mapping,
        parent_map=parents,
        auto_tpose=auto_tpose,
        human_description=description,
        ground_y_unity=None if has_foot_height else estimate_rig_ground_y_unity(rig, armature_obj),
        tpose_world_mats_unity=snapshot,
    )
    calibration.has_translation_dof |= bool(settings and settings.has_translation_dof)
    local_rest = {
        name: mat4_mul(mat4_inv_trs(rest[parent]), rest[name])
        if (parent := parents[name])
        else rest[name]
        for name in mapping.values()
    }
    return calibration, local_rest


def transform_position(matrix: Mat4, position: Vec3) -> Vec3:
    """Transform a point without mixing rest scale into the rotation conversion."""
    point = (*position, 1.0)
    return cast(Vec3, tuple(quat_dot(row, point) for row in matrix[:3]))
