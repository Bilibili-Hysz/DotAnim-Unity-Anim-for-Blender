# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
# The reload branch uses module bindings from the previous import.
# ruff: noqa: F401, F821
"""Pure-Python Unity humanoid schema, Avatar metadata, calibration and frame solving."""

if "human_trait" in locals():
    import importlib

    human_trait = importlib.reload(human_trait)
    body_frame = importlib.reload(body_frame)
    avatar_meta = importlib.reload(avatar_meta)
    bone_mapper = importlib.reload(bone_mapper)
    calibration = importlib.reload(calibration)
    human_template = importlib.reload(human_template)
    ik_goals = importlib.reload(ik_goals)
    muscle_solver = importlib.reload(muscle_solver)
    sampling = importlib.reload(sampling)
    silhouette_layout = importlib.reload(silhouette_layout)
    visual_pose = importlib.reload(visual_pose)
    parallel_twist = importlib.reload(parallel_twist)
else:
    from . import (
        human_trait,
        body_frame,
        avatar_meta,
        bone_mapper,
        calibration,
        human_template,
        ik_goals,
        muscle_solver,
        sampling,
        silhouette_layout,
        visual_pose,
        parallel_twist,
    )

from .avatar_meta import (
    HumanDescription,
    HumanLimit,
    SkeletonBonePose,
    parse_human_description_file,
    parse_human_description_text,
    write_fbx_meta_file,
)
from .body_frame import HUMAN_BONE_DEFAULT_MASS
from .bone_mapper import (
    auto_map_humanoid_bones,
    find_suspicious_bindings,
    is_control_or_helper_bone,
    load_bone_map_preset,
    resolve_template_bones,
    save_bone_map_preset,
    validate_bone_map,
)
from .calibration import (
    BoneCalibration,
    HumanoidCalibration,
    calibrate_humanoid_rig,
    estimate_tpose_world_mats_unity,
    rest_upright_alignment,
)
from .human_template import (
    parse_human_template_file,
    parse_human_template_text,
    write_human_template_file,
)
from .human_trait import (
    BONE_MUSCLES,
    CANONICAL_TPOSE_AXES,
    FINGER_BONES,
    HUMAN_BONE_PARENTS,
    HUMAN_BONES,
    IK_GOALS,
    MUSCLE_BY_INDEX,
    MUSCLE_BY_NAME,
    MUSCLES,
    OPTIONAL_HUMAN_BONES,
    REQUIRED_HUMAN_BONES,
    TDOF_BONES,
    TDOF_CHANNELS,
    MuscleSpec,
    is_humanoid_muscle,
    is_humanoid_root,
)
from .ik_goals import get_ik_goal_tq, ik_goal_tq_to_world, posed_body_rotation
from .muscle_solver import (
    angle_deg_to_muscle,
    bone_local_quat_to_muscles,
    dof_angles_to_muscle_quat,
    muscle_quat_to_dof_angles,
    muscle_to_angle_deg,
    muscles_to_bone_local_quat,
    posed_humanoid_world,
    solve_humanoid_frame_forward,
    solve_humanoid_frame_inverse,
)
from .parallel_twist import (
    ForearmTwistMetrics,
    measure_parallel_twist_error,
    rebalance_parallel_distal_twist,
    resolve_effective_limb_rotations,
)
from .sampling import is_unity_dense_humanoid_track
from .silhouette_layout import (
    HUD_ASPECT_RATIO,
    HUD_FOOTER_TOP,
    HUD_HEADER_BOTTOM,
    HudControlRect,
    SilhouetteEdge,
    SilhouetteNode,
    hit_test_header_control,
    hit_test_silhouette_node,
    hud_header_controls,
    mirror_human_bone_name,
    silhouette_contours,
    silhouette_edges,
    silhouette_nodes,
)
from .visual_pose import (
    compose_visual_chain_quats,
    fold_limb_twist_quats,
    mat3_polar_rotation,
    visual_rotation_quat,
)
