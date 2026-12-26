# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
# The reload branch uses module bindings from the previous import.
# ruff: noqa: F401, F821
"""Pure-Python building blocks for Unity AnimationClips."""

if "ir" in locals():
    import importlib

    ir = importlib.reload(ir)
    export_plan = importlib.reload(export_plan)
    hierarchy = importlib.reload(hierarchy)
    math_utils = importlib.reload(math_utils)
    evaluator = importlib.reload(evaluator)
    yaml_lexer = importlib.reload(yaml_lexer)
    humanoid = importlib.reload(humanoid)
    codec = importlib.reload(codec)
    bind_scale = importlib.reload(bind_scale)
else:
    from . import (
        ir,
        export_plan,
        hierarchy,
        math_utils,
        evaluator,
        yaml_lexer,
        humanoid,
        codec,
        bind_scale,
    )

from .export_plan import ExportBlocker, ExportPlan, ExportPlanInputs, GroupPlanEntry, build_export_plan
from .hierarchy import HierarchyNode, build_hierarchy_index, normalize_unity_path, resolve_hierarchy_node
from .math_utils import (
    CAMERA_LOCAL_OFFSET_MAT4,
    CAMERA_LOCAL_OFFSET_QUAT,
    blender_local_trs_to_unity,
    unity_local_trs_to_blender,
)
from .ir import (
    AnimClipIR,
    AnimEvent,
    ClipBounds,
    ClipSettings,
    ClipType,
    FloatTrack,
    Keyframe,
    NULL_OBJECT_REF,
    ObjectRef,
    TransformTrack,
)

__all__ = [
    "export_plan",
    "ExportBlocker",
    "ExportPlan",
    "ExportPlanInputs",
    "GroupPlanEntry",
    "build_export_plan",
    "HierarchyNode",
    "build_hierarchy_index",
    "normalize_unity_path",
    "resolve_hierarchy_node",
    "CAMERA_LOCAL_OFFSET_MAT4",
    "CAMERA_LOCAL_OFFSET_QUAT",
    "blender_local_trs_to_unity",
    "unity_local_trs_to_blender",
    "AnimClipIR",
    "AnimEvent",
    "ClipBounds",
    "ClipSettings",
    "ClipType",
    "FloatTrack",
    "Keyframe",
    "NULL_OBJECT_REF",
    "ObjectRef",
    "TransformTrack",
]
