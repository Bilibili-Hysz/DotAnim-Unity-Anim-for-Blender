# SPDX-License-Identifier: GPL-3.0-or-later
"""Read saved avatar metadata and calibrate Blender Humanoid rigs."""

from __future__ import annotations

from math import isfinite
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
    rest_upright_alignment,
)
from ..core.humanoid.calibration import rotate_vector
from ..core.math_utils import (
    Mat4,
    Vec3,
    blender_mat4_to_unity,
    mat4_inv_trs,
    mat4_mul,
    quat_conjugate,
    quat_dot,
    unity_pos_to_blender,
)
from ..platform import blend_schema as schema
from ..platform.namespace import rig_options, stored_rig_options
from ..platform.rig_inspector import RigInfo, estimate_mesh_origin_y_unity, estimate_rig_ground_y_unity
from ..state import rig_profile
from .track_codec import mat4_from_bpy

FOOT_LENGTHS_KEY = schema.FOOT_LENGTHS_KEY
LEG_STRETCH_KEY = schema.LEG_STRETCH_KEY
ARM_STRETCH_KEY = schema.ARM_STRETCH_KEY
AVATAR_DESCRIPTION_KEY = schema.AVATAR_DESCRIPTION_KEY
_GROUND_SNAP_HIP_FRACTION = 0.005
_Z_UP_ORIGIN_MAX_ANKLE_HIP_FRACTION = 0.15


class MissingHumanoidHipsError(ValueError):
    """The rig has no valid Hips binding for Humanoid calibration."""


def stored_avatar_description(
    armature_obj: bpy.types.Object, *, include_pending: bool = False
) -> HumanDescription | None:
    payload = armature_obj.get(AVATAR_DESCRIPTION_KEY)
    if payload is None:
        return None
    mode = (
        rig_profile.peek_calibration_source(armature_obj)
        if include_pending
        else getattr(rig_options(armature_obj), "calibration_source", None)
    )
    if mode != "EXTERNAL_AVATAR":
        return None
    data = payload.to_dict()
    # The value constructors validate and freeze IDProperty arrays returned as lists.
    for field, constructor in (("limits", HumanLimit), ("skeleton", SkeletonBonePose)):
        try:
            data[field] = {name: constructor(**values) for name, values in data[field].items()}
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid stored Avatar {field}: {error}") from error
    return HumanDescription(**data)


def _avatar_description(armature: bpy.types.Object) -> HumanDescription:
    return HumanDescription(
        limits={human: HumanLimit(length=length) for human, length in armature.get(FOOT_LENGTHS_KEY, {}).items()},
        leg_stretch=armature.get(LEG_STRETCH_KEY, 0.05),
        arm_stretch=armature.get(ARM_STRETCH_KEY, 0.05),
    )


def calibrate_rig(
    rig: RigInfo,
    armature_obj: bpy.types.Object,
    bone_map: dict[str, str] | None,
    description: HumanDescription | None,
    auto_tpose: bool | None,
    *,
    auto_map_unmapped: bool = True,
    hydrate_profile: bool = True,
) -> tuple[HumanoidCalibration, dict[str, Mat4]]:
    hydrate_profile = hydrate_profile and getattr(armature_obj, "is_editable", armature_obj.library is None)
    if hydrate_profile:
        rig_profile.hydrate_rig_profile(armature_obj)
    parents = {name: bone.parent_name for name, bone in rig.bones.items()}
    if description is None:
        description = stored_avatar_description(armature_obj, include_pending=not hydrate_profile)
    mapping = bone_map
    if mapping is None:
        read_mapping = rig_profile.get_stored_bone_map if hydrate_profile else rig_profile.peek_stored_bone_map
        mapping = read_mapping(armature_obj)
    if bone_map is None and not mapping and auto_map_unmapped:
        deform_bones = {name for name, info in rig.bones.items() if info.use_deform} or None
        mapping = auto_map_humanoid_bones(
            rig.bones, parent_map=parents, human_description=description, deform_bones=deform_bones
        )
    mapping = {human: name for human, name in mapping.items() if human in HUMAN_BONES and name in rig.bones}
    if "Hips" not in mapping:
        raise MissingHumanoidHipsError("Humanoid sync requires Hips mapped to an existing rig bone")

    basis = mat4_from_bpy(rig.humanoid_basis) if rig.humanoid_basis is not None else None
    scale = rig.humanoid_unit_scale
    units: Mat4 = ((scale, 0, 0, 0), (0, scale, 0, 0), (0, 0, scale, 0), (0, 0, 0, 1))
    inverse_units = mat4_inv_trs(units)

    def world_matrix(matrix: Mat4) -> Mat4:
        """Rotate the whole skeleton, scaling distances but not inherited bone axes."""
        if basis is not None:
            matrix = mat4_mul(mat4_mul(basis, matrix), inverse_units)
        return blender_mat4_to_unity(matrix)

    rest = {name: world_matrix(bone.rest_local) for name, bone in rig.bones.items()}
    settings = rig_options(armature_obj) if hydrate_profile else stored_rig_options(armature_obj)
    pending = {} if hydrate_profile else rig_profile.pending_calibration_profile(armature_obj, settings)
    mode = pending.get("calibration_source", getattr(settings, "calibration_source", None))
    if auto_tpose is None:
        auto_tpose = (
            bool(pending.get("auto_tpose", getattr(settings, "auto_tpose", True)))
            if mode == "MANUAL_SNAPSHOT"
            else mode != "AUTO_REST"
        )
    snapshot = None
    if mode == "MANUAL_SNAPSHOT":
        matrices = rig_profile.profile_snapshot(pending)
        if matrices is None and settings:
            matrices = {item.name: item.matrix for item in settings.tpose_snapshot}
        snapshot = {
            name: world_matrix(tuple(matrix[i : i + 4] for i in range(0, 16, 4)))
            for name, matrix in (matrices or {}).items()
        } or None
    auto_virtual = auto_tpose and mode in (None, "AUTO_VIRTUAL")
    if description is None and mode != "AUTO_VIRTUAL":
        description = _avatar_description(armature_obj)
        if auto_virtual and description == HumanDescription():
            description = None
    has_foot_height = description is not None and any(
        human in mapping and (limit := description.limits.get(human)) and limit.length > 0.0
        for human in ("LeftFoot", "RightFoot")
    )
    align_q = None
    if snapshot is None and not (description and description.skeleton):
        align_q = rest_upright_alignment(rest, mapping)
    hips = rest[mapping["Hips"]]
    rest_hip_y = hips[1][3]
    up_blender = (0.0, 0.0, 1.0)
    if align_q is not None:
        up_unity = rotate_vector(quat_conjugate(align_q), (0.0, 1.0, 0.0))
        up_blender = unity_pos_to_blender(up_unity)
        rest_hip_y = rotate_vector(align_q, (hips[0][3], hips[1][3], hips[2][3]))[1]
    ground_y = None
    if not has_foot_height:
        foot_bones = tuple(
            mapping[human] for human in ("LeftFoot", "RightFoot", "LeftToes", "RightToes") if human in mapping
        )
        ground_y = estimate_rig_ground_y_unity(rig, armature_obj, up_axis_blender=up_blender, foot_bones=foot_bones)
    if ground_y is not None and rest_hip_y > 0.0 and abs(ground_y) <= _GROUND_SNAP_HIP_FRACTION * rest_hip_y:
        ground_y = 0.0
    mesh_origin_y = None
    if align_q is None and auto_virtual and description is None and ground_y not in (None, 0.0) and "Head" in mapping:
        allow_z_up = isfinite(rest_hip_y) and rest_hip_y > 0.0 and all(
            foot in mapping and 0.0 < rest[mapping[foot]][1][3] <= _Z_UP_ORIGIN_MAX_ANKLE_HIP_FRACTION * rest_hip_y
            for foot in ("LeftFoot", "RightFoot")
        )
        mesh_origin_y = estimate_mesh_origin_y_unity(
            rig, armature_obj, rest[mapping["Head"]][1][3] - rest_hip_y, allow_z_up=allow_z_up
        )
    calibration = calibrate_humanoid_rig(
        rest,
        mapping,
        parent_map=parents,
        auto_tpose=auto_tpose,
        human_description=description,
        mesh_ground_y_unity=ground_y,
        mesh_origin_y_unity=mesh_origin_y,
        tpose_world_mats_unity=snapshot,
    )
    calibration.has_translation_dof |= bool(
        pending.get("has_translation_dof", getattr(settings, "has_translation_dof", False))
    )
    local_rest = {}
    for name in mapping.values():
        parent = parents[name]
        local = mat4_mul(mat4_inv_trs(rest[parent]), rest[name]) if parent else rest[name]
        local_rest[name] = mat4_mul(local, units) if scale != 1.0 else local
    return calibration, local_rest


def transform_position(matrix: Mat4, position: Vec3) -> Vec3:
    """Map a bone location through its unit-aware rest transform or its inverse on import."""
    point = (*position, 1.0)
    return cast(Vec3, tuple(quat_dot(row, point) for row in matrix[:3]))
