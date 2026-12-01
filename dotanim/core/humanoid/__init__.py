# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Pure-Python Unity humanoid schema, Avatar metadata, calibration and frame solving."""

from .._edition import EDITION, IS_LITE, IS_PRO
from .avatar_meta import (
    HumanDescription, HumanLimit, SkeletonBonePose, parse_human_description_file,
    parse_human_description_from_unitypackage, parse_human_description_text, write_fbx_meta_file,
)
from .body_frame import HUMAN_BONE_DEFAULT_MASS
from .bone_mapper import (
    auto_map_humanoid_bones, is_control_or_helper_bone, load_bone_map_preset, resolve_template_bones,
    save_bone_map_preset, validate_bone_map,
)
from .calibration import BoneCalibration, HumanoidCalibration, calibrate_humanoid_rig, estimate_tpose_world_mats_unity
from .human_template import parse_human_template_file, parse_human_template_text, write_human_template_file
from .human_trait import (
    BONE_MUSCLES, CANONICAL_TPOSE_AXES, FINGER_BONES, HUMAN_BONE_PARENTS, HUMAN_BONES, IK_GOALS, MUSCLE_BY_INDEX,
    MUSCLE_BY_NAME, MUSCLES, OPTIONAL_HUMAN_BONES, REQUIRED_HUMAN_BONES, TDOF_BONES, TDOF_CHANNELS, MuscleSpec,
    is_humanoid_muscle, is_humanoid_root,
)
from .ik_goals import get_ik_goal_tq, ik_goal_tq_to_world
from .preflight import PreflightIssue, find_suspicious_bindings, validate_rig_preflight
from .muscle_solver import (
    angle_deg_to_muscle, bone_local_quat_to_muscles, dof_angles_to_muscle_quat, muscle_quat_to_dof_angles,
    muscle_to_angle_deg, muscles_to_bone_local_quat, posed_humanoid_world, solve_humanoid_frame_forward,
    solve_humanoid_frame_inverse,
)

__all__ = [
    "EDITION",
    "IS_PRO",
    "IS_LITE",
    "PreflightIssue",
    "find_suspicious_bindings",
    "validate_rig_preflight",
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
    "parse_human_description_from_unitypackage",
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
]

if IS_PRO:
    from .foot_lock import PinInterval, detect_stance_intervals, limb_contact_point, lock_limb_intervals
    from .loop_match import LoopQualityMetrics, apply_loop_pose_closure, evaluate_loop_match
    from .overlay_math import (
        NINE_BONE_DIGEST_KEYS, GroundContactInfo, GroundContactStatus, TPoseDeviationGrade, classify_tpose_deviation,
        compute_nine_bone_digest, detect_shear_or_nonuniform_scale, direction_arrow_segments, evaluate_ground_clearance,
        screen_constant_world_radius, triad_axis_segments, twist_ribbon_tick_segments, unit_octahedron_edges,
        unit_octahedron_triangles, unit_ring_segments,
    )
    from .root_motion import RootMotionResult, project_root_motion
    from .two_bone_ik import TwoBoneIKResult, solve_two_bone_soft_ik
    from .visual_pose import (
        compose_visual_chain_quats, fold_limb_twist_quats, mat3_polar_rotation, rebalance_parallel_distal_twist,
        visual_rotation_quat,
    )
    from .source_rig_spec import RigBoneSpec, RigProportionInput, SourceRigSpec, build_source_rig_spec, source_rig_name
    from .conflict_policy import (ConflictReport, ConstraintDesc, DriverDesc, TargetRigScanSummary,
                                  evaluate_import_conflicts)
    from .muscle_groups import (
        MACRO_MUSCLE_GROUPS, MACRO_VALUE_CLAMP, MUSCLE_TO_MACRO_GROUP, MUSCLE_UI_REGIONS, UNCOVERED_MACRO_MUSCLES,
        MacroGroupMember, anchor_macro_baseline, apply_macro_group_deltas, build_human_description_with_limits,
        evaluate_macro_group, mirror_muscles_lr,
    )
    from .muscle_guard import (
        DEPSGRAPH_DEBOUNCE_SEC, FRAME_DEBOUNCE_SEC, LIVE_MONITOR_INTERVAL_SEC, MuscleInspectorSummary,
        MuscleLimitAlert, SyncDecision, WorkbenchWriteMode, classify_muscle_limits, compute_pose_fingerprint,
        evaluate_sync_trigger, merge_edited_muscles, resolve_workbench_write_mode,
    )
    from .retarget import apply_retargeted_human_pose, retarget_humanoid_pose_frame
    from .silhouette_layout import SilhouetteNode, hit_test_silhouette_node, mirror_human_bone_name, silhouette_edges, silhouette_nodes

    __all__ += [
        "NINE_BONE_DIGEST_KEYS",
        "GroundContactInfo",
        "GroundContactStatus",
        "TPoseDeviationGrade",
        "classify_tpose_deviation",
        "compute_nine_bone_digest",
        "detect_shear_or_nonuniform_scale",
        "direction_arrow_segments",
        "evaluate_ground_clearance",
        "screen_constant_world_radius",
        "triad_axis_segments",
        "twist_ribbon_tick_segments",
        "unit_octahedron_edges",
        "unit_octahedron_triangles",
        "unit_ring_segments",
        "SilhouetteNode",
        "silhouette_nodes",
        "silhouette_edges",
        "hit_test_silhouette_node",
        "mirror_human_bone_name",
        "apply_retargeted_human_pose",
        "retarget_humanoid_pose_frame",
        "MACRO_MUSCLE_GROUPS",
        "MACRO_VALUE_CLAMP",
        "MUSCLE_TO_MACRO_GROUP",
        "MUSCLE_UI_REGIONS",
        "UNCOVERED_MACRO_MUSCLES",
        "MacroGroupMember",
        "apply_macro_group_deltas",
        "anchor_macro_baseline",
        "evaluate_macro_group",
        "build_human_description_with_limits",
        "mirror_muscles_lr",
        "compute_pose_fingerprint",
        "merge_edited_muscles",
        "MuscleLimitAlert",
        "MuscleInspectorSummary",
        "classify_muscle_limits",
        "WorkbenchWriteMode",
        "resolve_workbench_write_mode",
        "SyncDecision",
        "evaluate_sync_trigger",
        "FRAME_DEBOUNCE_SEC",
        "DEPSGRAPH_DEBOUNCE_SEC",
        "LIVE_MONITOR_INTERVAL_SEC",
        "PinInterval",
        "detect_stance_intervals",
        "limb_contact_point",
        "lock_limb_intervals",
        "LoopQualityMetrics",
        "apply_loop_pose_closure",
        "evaluate_loop_match",
        "RootMotionResult",
        "project_root_motion",
        "TwoBoneIKResult",
        "solve_two_bone_soft_ik",
        "compose_visual_chain_quats",
        "fold_limb_twist_quats",
        "mat3_polar_rotation",
        "rebalance_parallel_distal_twist",
        "visual_rotation_quat",
        "RigBoneSpec",
        "RigProportionInput",
        "SourceRigSpec",
        "build_source_rig_spec",
        "source_rig_name",
        "ConflictReport",
        "ConstraintDesc",
        "DriverDesc",
        "TargetRigScanSummary",
        "evaluate_import_conflicts",
    ]
