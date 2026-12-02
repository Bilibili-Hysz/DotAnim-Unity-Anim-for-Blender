# SPDX-License-Identifier: GPL-3.0-or-later
"""Armature-local properties for DotAnim."""

import bpy

from ..platform.i18n import CONTEXT, localized_enum
from . import rig_profile

EXPORT_EVALUATION_MODES = (
    (
        'AUTO',
        'Auto',
        'Use F-Curves on clean rigs and evaluate visual motion for constraints and drivers',
    ),
    ('FCURVE', 'F-Curve Fast Path', 'Evaluate Action F-Curves directly'),
    (
        'DEPSGRAPH',
        'Visual Depsgraph (Read-Only)',
        'Sample the evaluated Action, including constraints, IK and drivers',
    ),
)
EXPORT_YAML_VERSIONS = (
    (
        'V7',
        'Unity 2022.3+ (v7)',
        'Write Unity serializedVersion 7 assets without reserialization diff',
    ),
    ('V8', 'Unity 6 (v8)', 'Write Unity 6 serializedVersion 8 assets with metaData fields'),
    (
        'V6',
        'Legacy 2019-2021 (v6)',
        'Write legacy serializedVersion 6 assets for older Unity editors',
    ),
)


def _choices(*options: str) -> list[tuple[str, str, str]]:
    return [(option, option.replace('_', ' ').title(), '') for option in options]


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
    human_bone: bpy.props.StringProperty(
        translation_context=CONTEXT, name="Human Bone", update=_human_bone_changed
    )
    rig_bone: bpy.props.StringProperty(
        translation_context=CONTEXT, name="Rig Bone", update=_mapping_changed
    )


class DOTANIM_PG_rig_settings(bpy.types.PropertyGroup):
    """Stored mapping, calibration and clip sync preferences for an armature."""

    bone_mappings: bpy.props.CollectionProperty(type=DOTANIM_PG_bone_mapping_item)
    bone_mapping_index: bpy.props.IntProperty(min=0)
    bone_mapping_filter: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name='Mapping State',
        items=localized_enum(_choices('ALL', 'MAPPED', 'MISSING', 'INVALID')),
    )
    tpose_snapshot: bpy.props.CollectionProperty(type=DOTANIM_PG_pose_matrix)
    calibration_source: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name='Calibration',
        items=localized_enum(rig_profile.CALIBRATION_SOURCES),
        get=rig_profile.calibration_source,
        set=rig_profile.set_calibration_source,
        update=rig_profile.calibration_changed,
    )
    use_tpose_snapshot: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name='Use Snapshot',
        set=rig_profile.set_use_snapshot,
        get=lambda settings: settings.calibration_source == 'MANUAL_SNAPSHOT',
        update=rig_profile.calibration_changed,
    )
    use_clip_fps: bpy.props.BoolProperty(translation_context=CONTEXT, name="Use Clip FPS", default=False)
    include_ik_goals: bpy.props.BoolProperty(
        translation_context=CONTEXT, name="Include Humanoid IK Goals", default=True
    )
    has_translation_dof: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Translate DoF",
        default=False,
        description="Export keyed translations on supported Humanoid bones",
        update=rig_profile.calibration_changed,
    )
    export_evaluation_mode: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name='Evaluation',
        items=localized_enum(EXPORT_EVALUATION_MODES),
        default=0,
    )
    export_yaml_version: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name='Unity YAML Version',
        items=localized_enum(EXPORT_YAML_VERSIONS),
        default=0,
    )
    export_include_extra_transforms: bpy.props.BoolProperty(
        translation_context=CONTEXT, name='Include Transform Animation', default=True
    )
    export_include_blendshapes: bpy.props.BoolProperty(
        translation_context=CONTEXT, name='Include BlendShapes', default=True
    )
    export_include_armature_prefix: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name='Include Armature Prefix',
        default=True,
    )
    auto_tpose: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Auto T-Pose",
        get=rig_profile.auto_tpose,
        set=rig_profile.set_auto_tpose,
        update=rig_profile.calibration_changed,
        description="Calibrate the rig's rest pose to Unity's neutral T-pose",
    )
    export_clip_type: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name="Export Clip Type",
        default=0,
        items=localized_enum((
            (
                'AUTO',
                "Auto",
                "Reuse the imported clip type, or use Generic for a Blender-authored Action",
            ),
            ('HUMANOID', "Humanoid", "Export mapped bone rotations as Unity muscle curves"),
            ('GENERIC', "Generic", "Export as Unity Generic transform curves"),
            ('LEGACY', "Legacy", "Export as Unity Legacy transform curves"),
        )),
    )

CLASSES = (DOTANIM_PG_bone_mapping_item, DOTANIM_PG_pose_matrix, DOTANIM_PG_rig_settings)
