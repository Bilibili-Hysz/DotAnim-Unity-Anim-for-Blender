# SPDX-License-Identifier: GPL-3.0-or-later
"""Armature-local properties for DotAnim."""

import bpy

from . import rig_profile as _profile
from .i18n import CONTEXT, localized_enum
from .namespace import RIG_PROPERTY as RIG_PROPERTY
from .rig_profile import (
    CALIBRATION_SOURCES as CALIBRATION_SOURCES,
    PROFILE_KEY as PROFILE_KEY,
    get_stored_bone_map as get_stored_bone_map,
    hydrate_rig_profile as hydrate_rig_profile,
    persist_rig_profile as persist_rig_profile,
    restore_mapping_names as restore_mapping_names,
    restore_rig_profiles as restore_rig_profiles,
    set_bone_binding as set_bone_binding,
    set_stored_bone_map as set_stored_bone_map,
)

_STANDARD_EVALUATION_MODES = (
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
EXPORT_EVALUATION_MODES = _STANDARD_EVALUATION_MODES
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
    _profile._refresh_mapping(item.id_data)


def _calibration_changed(settings: bpy.types.PropertyGroup, context: bpy.types.Context) -> None:
    _profile._calibration_changed(settings, context)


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
        items=localized_enum(CALIBRATION_SOURCES),
        get=_profile._calibration_source,
        set=_profile._set_calibration_source,
        update=_calibration_changed,
    )
    use_tpose_snapshot: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name='Use Snapshot',
        set=_profile._set_use_snapshot,
        get=lambda settings: settings.calibration_source == 'MANUAL_SNAPSHOT',
        update=_calibration_changed,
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
        update=_calibration_changed,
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
        get=_profile._auto_tpose,
        set=_profile._set_auto_tpose,
        update=_calibration_changed,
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

RigSettings = DOTANIM_PG_rig_settings
MappingEntry = DOTANIM_PG_bone_mapping_item
RegisteredRigSettings = RigSettings
CLASSES = (MappingEntry, DOTANIM_PG_pose_matrix, RigSettings)
