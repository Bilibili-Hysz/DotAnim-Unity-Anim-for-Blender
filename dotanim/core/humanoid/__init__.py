# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Pure-Python Unity humanoid schema, Avatar metadata, calibration and frame solving."""

_needs_reload = "human_trait" in locals()
from . import (  # noqa: E402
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

if _needs_reload:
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

from .avatar_meta import (  # noqa: E402
    HumanDescription, HumanLimit, SkeletonBonePose, parse_human_description_file,
    parse_human_description_text, write_fbx_meta_file,
)
from .body_frame import HUMAN_BONE_DEFAULT_MASS  # noqa: E402
from .bone_mapper import (  # noqa: E402
    auto_map_humanoid_bones,
    find_suspicious_bindings,
    is_control_or_helper_bone,
    load_bone_map_preset,
    resolve_template_bones,
    save_bone_map_preset,
    validate_bone_map,
)
from .calibration import (  # noqa: E402
    BoneCalibration, HumanoidCalibration, calibrate_humanoid_rig, estimate_tpose_world_mats_unity,
)
from .human_template import (  # noqa: E402
    parse_human_template_file, parse_human_template_text, write_human_template_file,
)
from .human_trait import (  # noqa: E402
    BONE_MUSCLES, CANONICAL_TPOSE_AXES, FINGER_BONES, HUMAN_BONE_PARENTS, HUMAN_BONES, IK_GOALS, MUSCLE_BY_INDEX,
    MUSCLE_BY_NAME, MUSCLES, OPTIONAL_HUMAN_BONES, REQUIRED_HUMAN_BONES, TDOF_BONES, TDOF_CHANNELS, MuscleSpec,
    is_humanoid_muscle, is_humanoid_root,
)
from .ik_goals import get_ik_goal_tq, ik_goal_tq_to_world  # noqa: E402
from .muscle_solver import (  # noqa: E402
    angle_deg_to_muscle, bone_local_quat_to_muscles, dof_angles_to_muscle_quat, muscle_quat_to_dof_angles,
    muscle_to_angle_deg, muscles_to_bone_local_quat, posed_humanoid_world, solve_humanoid_frame_forward,
    solve_humanoid_frame_inverse,
)
from .parallel_twist import (  # noqa: E402
    ForearmTwistMetrics,
    measure_parallel_twist_error,
    rebalance_parallel_distal_twist,
    resolve_effective_limb_rotations,
)
from .silhouette_layout import (  # noqa: E402
    HUD_ASPECT_RATIO, HUD_FOOTER_TOP, HUD_HEADER_BOTTOM, HudControlRect, SilhouetteEdge, SilhouetteNode,
    hit_test_header_control, hit_test_silhouette_node, hud_header_controls, mirror_human_bone_name,
    silhouette_contours, silhouette_edges, silhouette_nodes,
)
from .visual_pose import (  # noqa: E402
    compose_visual_chain_quats,
    fold_limb_twist_quats,
    mat3_polar_rotation,
    visual_rotation_quat,
)

__all__ = [
    "find_suspicious_bindings",
    "BONE_MUSCLES",
    "CANONICAL_TPOSE_AXES",
    "FINGER_BONES",
    "HUMAN_BONES",
    "HUMAN_BONE_DEFAULT_MASS",
    "HUMAN_BONE_PARENTS",
    "MUSCLES",
    "MUSCLE_BY_INDEX",
    "MUSCLE_BY_NAME",
    "OPTIONAL_HUMAN_BONES",
    "REQUIRED_HUMAN_BONES",
    "BoneCalibration",
    "HumanDescription",
    "HumanLimit",
    "HumanoidCalibration",
    "MuscleSpec",
    "SkeletonBonePose",
    "angle_deg_to_muscle",
    "auto_map_humanoid_bones",
    "bone_local_quat_to_muscles",
    "calibrate_humanoid_rig",
    "dof_angles_to_muscle_quat",
    "is_control_or_helper_bone",
    "load_bone_map_preset",
    "is_humanoid_muscle",
    "is_humanoid_root",
    "muscle_quat_to_dof_angles",
    "muscle_to_angle_deg",
    "muscles_to_bone_local_quat",
    "parse_human_description_file",
    "parse_human_description_text",
    "save_bone_map_preset",
    "solve_humanoid_frame_forward",
    "solve_humanoid_frame_inverse",
    "validate_bone_map",
    "parse_human_template_file",
    "parse_human_template_text",
    "write_human_template_file",
    "write_fbx_meta_file",
    "estimate_tpose_world_mats_unity",
    "resolve_template_bones",
    "IK_GOALS",
    "TDOF_BONES",
    "TDOF_CHANNELS",
    "get_ik_goal_tq",
    "posed_humanoid_world",
    "ik_goal_tq_to_world",
    "compose_visual_chain_quats",
    "fold_limb_twist_quats",
    "ForearmTwistMetrics",
    "measure_parallel_twist_error",
    "rebalance_parallel_distal_twist",
    "resolve_effective_limb_rotations",
    "mat3_polar_rotation",
    "visual_rotation_quat",
    "HUD_ASPECT_RATIO",
    "HUD_FOOTER_TOP",
    "HUD_HEADER_BOTTOM",
    "HudControlRect",
    "SilhouetteEdge",
    "SilhouetteNode",
    "hit_test_header_control",
    "hit_test_silhouette_node",
    "hud_header_controls",
    "mirror_human_bone_name",
    "silhouette_contours",
    "silhouette_edges",
    "silhouette_nodes",
]
