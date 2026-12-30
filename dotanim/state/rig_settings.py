# SPDX-License-Identifier: GPL-3.0-or-later
"""Armature-local properties for DotAnim."""

import bpy

from ..platform.i18n_catalog import CONTEXT
from . import rig_profile

EXPORT_EVALUATION_MODES = (
    (
        "AUTO",
        "Auto",
        "Use F-Curves on clean rigs and evaluate visual motion for constraints and drivers",
    ),
    ("FCURVE", "Direct Keyframes", "Evaluate Action F-Curves directly"),
    (
        "DEPSGRAPH",
        "Baked Visual Pose",
        "Capture final evaluated pose including ARP, Rigify, IK constraints and drivers without modifying the rig",
    ),
)
EXPORT_YAML_VERSIONS = (
    (
        "V7",
        "Unity 2022.3+ (v7)",
        "Write Unity serializedVersion 7 assets without reserialization diff",
    ),
    ("V8", "Unity 6 (v8)", "Write Unity 6 serializedVersion 8 assets with metaData fields"),
    (
        "V6",
        "Unity 2019–2021 (v6 Legacy)",
        "Write legacy serializedVersion 6 assets for older Unity editors",
    ),
    ("AUTO", "Auto (Keep Source)", ""),
)
EXPORT_CLIP_TYPES = (
    ("AUTO", "Auto", "Reuse the imported clip type, or use Generic for a Blender-authored Action"),
    ("HUMANOID", "Humanoid", "Export mapped bone rotations as Unity muscle curves"),
    ("GENERIC", "Generic", "Export as Unity Generic transform curves"),
    ("LEGACY", "Legacy", "Export as Unity Legacy transform curves"),
)
OBJECT_CLIP_TYPES = (EXPORT_CLIP_TYPES[0], EXPORT_CLIP_TYPES[2], EXPORT_CLIP_TYPES[3])
EXPORT_LOOP_MODES = (
    ("AUTO", "Follow Clip Metadata", "Reuse the imported Loop Time value"),
    ("ON", "Loop On", "Enable Loop Time, for example for a walk cycle"),
    ("OFF", "Loop Off", "Disable Loop Time, for example for a jump"),
)
EXPORT_FRAME_RANGE_MODES = (
    ("ACTION", "Action Range", "Export the full Action range"),
    ("SCENE", "Scene Range", "Export the scene start and end frames"),
    ("PREVIEW", "Preview Range", "Export the preview range or fall back to the scene range"),
)
HUD_TAB_ITEMS = (("BODY", "Body", ""), ("HANDS", "Hands", ""), ("FACE", "Face", ""))
HUD_DOCK_ITEMS = (
    ("BOTTOM_LEFT", "Bottom Left", ""),
    ("BOTTOM_RIGHT", "Bottom Right", ""),
    ("TOP_LEFT", "Top Left", ""),
    ("TOP_RIGHT", "Top Right", ""),
)
CLIP_FPS_TOOLTIP = "ON: 1 second at 60 FPS spans 60 frames · OFF: use the scene FPS"
FRAME_RANGE_TOOLTIP = "Fit the scene range to the imported clip, for example frames 1–61"
PREFIX_TOOLTIP = 'ON: "Armature/Hips/Spine" · OFF: "Hips/Spine"'
IK_TOOLTIP = "Include Humanoid hand and foot IK tracks, for example LeftFootT"
TDOF_TOOLTIP = (
    "Export bone shifts for Chest, UpperChest, Neck, Shoulders and UpperLegs "
    "(requires Translate DoF enabled on Unity Avatar)"
)
ZERO_ORIGIN_TOOLTIP = "Shift cropped clip timing to start at 0.0s without moving the character in 3D space"
TRANSFORM_TOOLTIP = "Include transform curves, for example a keyed accessory bone"
BLENDSHAPE_TOOLTIP = "Include facial curves, for example blendShape.Blink"
ACTIVATION_TOOLTIP = "Bridge Unity GameObject.m_IsActive tracks to editable timeline keys"


def _mapping_changed(item: bpy.types.PropertyGroup, _context: bpy.types.Context) -> None:
    rig_profile.mapping_changed(item.id_data)


def _human_bone_changed(item: bpy.types.PropertyGroup, context: bpy.types.Context) -> None:
    item.name = item.human_bone
    _mapping_changed(item, context)


class DOTANIM_PG_pose_matrix(bpy.types.PropertyGroup):
    """One row-major armature-space snapshot or saved preview basis."""

    name: bpy.props.StringProperty(default="")
    matrix: bpy.props.FloatVectorProperty(size=16)


class DOTANIM_PG_bone_mapping_item(bpy.types.PropertyGroup):
    """One editable human-to-rig bone binding."""

    name: bpy.props.StringProperty(default="")
    human_bone: bpy.props.StringProperty(translation_context=CONTEXT, name="Human Bone", update=_human_bone_changed)
    rig_bone: bpy.props.StringProperty(translation_context=CONTEXT, name="Rig Bone", update=_mapping_changed)


class DOTANIM_PG_rig_settings(bpy.types.PropertyGroup):
    """Stored mapping, calibration and clip sync preferences for an armature."""

    bone_mappings: bpy.props.CollectionProperty(type=DOTANIM_PG_bone_mapping_item)
    bone_mapping_index: bpy.props.IntProperty(override={"LIBRARY_OVERRIDABLE"}, min=0)
    bone_mapping_filter: bpy.props.EnumProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Mapping State",
        items=(("ALL", "All", ""), ("MAPPED", "Mapped", ""), ("MISSING", "Missing", ""), ("INVALID", "Invalid", "")),
    )
    bone_region_filter: bpy.props.EnumProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Bone Region",
        default=0,
        items=(("ALL", "All", ""), ("REQUIRED", "Required", ""), ("BODY", "Body", ""), ("HANDS", "Hands", "")),
    )
    hud_tab: bpy.props.EnumProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="2D Map Tab",
        default=0,
        items=HUD_TAB_ITEMS,
    )
    hud_dock_corner: bpy.props.EnumProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Dock Corner",
        default=0,
        items=HUD_DOCK_ITEMS,
    )
    hud_scale: bpy.props.FloatProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Map Scale",
        default=1.0,
        min=0.6,
        max=2.0,
        subtype="FACTOR",
    )
    hud_opacity: bpy.props.FloatProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Map Opacity",
        default=0.86,
        min=0.25,
        max=1.0,
        subtype="FACTOR",
    )
    hud_labels: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT, name="Show Binding Label", default=True,
    )
    clip_list_filter: bpy.props.EnumProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Clip Filter",
        default=0,
        items=(("ALL", "All", ""), ("IMPORTED", "Imported (.anim)", "")),
    )
    clip_list_index: bpy.props.IntProperty(override={"LIBRARY_OVERRIDABLE"}, min=0)
    show_export_advanced: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT, name="Advanced", default=False,
    )
    show_templates: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT, name="Templates & Presets", default=False,
    )
    show_armature_detail: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT, name="Armature", default=False,
    )
    show_blendshape_detail: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT, name="BlendShapes", default=True,
    )
    show_events_detail: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT, name="Events", default=False,
    )
    show_activation_detail: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT, name="Activation", default=False,
    )
    blendshape_filter: bpy.props.StringProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT, name="Search BlendShapes", default="",
    )
    bone_detail_filter: bpy.props.StringProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT, name="Search Bones", default="",
    )
    tpose_snapshot: bpy.props.CollectionProperty(type=DOTANIM_PG_pose_matrix)
    calibration_source: bpy.props.EnumProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Calibration",
        items=rig_profile.CALIBRATION_SOURCES,
        get=rig_profile.calibration_source,
        set=rig_profile.set_calibration_source,
        update=rig_profile.calibration_changed,
    )
    use_tpose_snapshot: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Use Custom T-Pose",
        set=rig_profile.set_use_snapshot,
        get=lambda settings: settings.calibration_source == "MANUAL_SNAPSHOT",
        update=rig_profile.calibration_changed,
    )
    use_clip_fps: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Use Clip FPS",
        default=False,
        description=CLIP_FPS_TOOLTIP,
    )
    include_activation_tracks: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Unity Activation Tracks",
        default=False,
        description=ACTIVATION_TOOLTIP,
    )
    set_frame_range_on_import: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Set Scene Frame Range",
        default=True,
        description=FRAME_RANGE_TOOLTIP,
    )
    include_ik_goals: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Include Humanoid IK Goals",
        default=True,
        description=IK_TOOLTIP,
    )
    rebalance_parallel_twist: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT, name="Rebalance Parallel Twist", default=True,
    )
    has_translation_dof: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Bone Stretch (Translate DoF)",
        default=False,
        description=TDOF_TOOLTIP,
        update=rig_profile.calibration_changed,
    )
    export_evaluation_mode: bpy.props.EnumProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Pose Source",
        items=EXPORT_EVALUATION_MODES,
        default=0,
    )
    export_yaml_version: bpy.props.EnumProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Unity Format",
        items=EXPORT_YAML_VERSIONS,
        default=0,
    )
    export_loop_mode: bpy.props.EnumProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Loop Time",
        items=EXPORT_LOOP_MODES,
        default=0,
    )
    export_frame_range_mode: bpy.props.EnumProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Export Frame Range",
        description="Choose which Blender frames to export",
        items=EXPORT_FRAME_RANGE_MODES,
        default=0,
    )
    export_zero_origin: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Start Clip at 0.0s",
        default=True,
        description=ZERO_ORIGIN_TOOLTIP,
    )
    export_include_extra_transforms: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Include Transform Animation",
        default=True,
        description=TRANSFORM_TOOLTIP,
    )
    export_include_blendshapes: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Include BlendShapes",
        default=True,
        description=BLENDSHAPE_TOOLTIP,
    )
    export_include_armature_prefix: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name='Include Root Path ("Armature/...")',
        default=True,
        description=PREFIX_TOOLTIP,
    )
    auto_tpose: bpy.props.BoolProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Auto T-Pose",
        get=rig_profile.auto_tpose,
        set=rig_profile.set_auto_tpose,
        update=rig_profile.calibration_changed,
        description="Calibrate the rig's rest pose to Unity's neutral T-pose",
    )
    object_clip_type: bpy.props.EnumProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Export Clip Type",
        default=0,
        items=OBJECT_CLIP_TYPES,
    )
    export_clip_type: bpy.props.EnumProperty(
        override={"LIBRARY_OVERRIDABLE"},
        translation_context=CONTEXT,
        name="Export Clip Type",
        default=0,
        items=EXPORT_CLIP_TYPES,
    )


CLASSES = (DOTANIM_PG_bone_mapping_item, DOTANIM_PG_pose_matrix, DOTANIM_PG_rig_settings)
