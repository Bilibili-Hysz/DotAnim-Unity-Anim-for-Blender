# SPDX-License-Identifier: GPL-3.0-or-later
"""Persist armature mappings and calibration across builds and older files."""

from collections.abc import Iterable
from json import dumps, loads
from math import isfinite

import bpy

from ..core.humanoid import HUMAN_BONES
from .namespace import rig_options

_replacing_mapping = False
_restoring_profile = False
PROFILE_KEY = 'dotanim_rig_profile_v1'
_LEGACY_PROPERTY = 'unity_anim_rig'
_LOADED_PROFILE = '_dotanim_loaded_profile'

CALIBRATION_SOURCES = (
    ('AUTO_REST', 'Rest Pose', 'Use the rig rest pose as Unity T-pose'),
    ('AUTO_VIRTUAL', 'Virtual T-Pose', 'Estimate Unity T-pose from the rig rest pose'),
    ('MANUAL_SNAPSHOT', 'Manual Snapshot', 'Use a captured armature-space T-pose'),
    (
        'EXTERNAL_AVATAR',
        'External Avatar',
        'Use the imported Unity avatar mapping and calibration data',
    ),
)


def _calibration_changed(settings: bpy.types.PropertyGroup, _context: bpy.types.Context) -> None:
    if not _restoring_profile:
        persist_rig_profile(settings.id_data)


def _calibration_source(settings: bpy.types.PropertyGroup) -> int:
    stored = settings.get('calibration_source')
    if stored is not None:
        return stored
    if settings.get('use_tpose_snapshot', False):
        return 2
    return int(bool(settings.get('auto_tpose', True)))


def _auto_tpose(settings: bpy.types.PropertyGroup) -> bool:
    if settings.calibration_source == 'MANUAL_SNAPSHOT':
        return bool(settings.get('snapshot_auto_tpose', settings.get('auto_tpose', True)))
    return settings.calibration_source != 'AUTO_REST'


def _set_calibration_source(settings: bpy.types.PropertyGroup, index: int) -> None:
    if index == 2 and settings.calibration_source != 'MANUAL_SNAPSHOT':
        settings['snapshot_auto_tpose'] = _auto_tpose(settings)
    settings['calibration_source'] = index


def _set_auto_tpose(settings: bpy.types.PropertyGroup, enabled: bool) -> None:
    if settings.calibration_source == 'MANUAL_SNAPSHOT':
        settings['snapshot_auto_tpose'] = enabled
    elif settings.calibration_source != 'EXTERNAL_AVATAR' or not enabled:
        settings.calibration_source = 'AUTO_VIRTUAL' if enabled else 'AUTO_REST'


def _set_use_snapshot(settings: bpy.types.PropertyGroup, enabled: bool) -> None:
    if enabled:
        settings.calibration_source = 'MANUAL_SNAPSHOT'
    elif settings.calibration_source == 'MANUAL_SNAPSHOT':
        settings.calibration_source = 'AUTO_VIRTUAL' if _auto_tpose(settings) else 'AUTO_REST'


def _refresh_mapping(armature: bpy.types.Object) -> None:
    if not _replacing_mapping:
        persist_rig_profile(armature)


def _bone_map(settings: bpy.types.PropertyGroup) -> dict[str, str]:
    return {item.human_bone: item.rig_bone for item in settings.bone_mappings if item.rig_bone}


def persist_rig_profile(armature: bpy.types.Object) -> None:
    """Store portable bone bindings and calibration on the armature object."""
    if _restoring_profile or not getattr(armature, 'is_editable', armature.library is None):
        return
    settings = rig_options(armature)
    profile = dumps(
        {
            'bone_map': _bone_map(settings),
            'calibration_source': settings.calibration_source,
            'auto_tpose': settings.auto_tpose,
            'has_translation_dof': settings.has_translation_dof,
            'tpose_snapshot': {row.name: list(row.matrix) for row in settings.tpose_snapshot},
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    if armature.get(PROFILE_KEY) != profile:
        armature[PROFILE_KEY] = profile
    if settings.get(_LOADED_PROFILE) != profile:
        settings[_LOADED_PROFILE] = profile


def _legacy_profile(armature: bpy.types.Object) -> dict:
    legacy = armature.get(_LEGACY_PROPERTY)
    if not hasattr(legacy, 'get'):
        if not hasattr(bpy.types.Object, _LEGACY_PROPERTY) or not armature.is_property_set(
            _LEGACY_PROPERTY
        ):
            return {}
        legacy = getattr(armature, _LEGACY_PROPERTY)
    mode = legacy.get('calibration_source')
    auto = bool(legacy.get('auto_tpose', True))
    if not isinstance(mode, int) or not 0 <= mode < len(CALIBRATION_SOURCES):
        mode = 2 if legacy.get('use_tpose_snapshot', False) else int(auto)
    return {
        'bone_map': {
            row.get('human_bone', row.get('name', '')): row.get('rig_bone', '')
            for row in legacy.get('bone_mappings', ())
            if hasattr(row, 'get')
        },
        'calibration_source': CALIBRATION_SOURCES[mode][0],
        'auto_tpose': bool(legacy.get('snapshot_auto_tpose', auto)),
        'has_translation_dof': bool(legacy.get('has_translation_dof', False)),
        'tpose_snapshot': {
            row.get('name', ''): list(row.get('matrix', ()))
            for row in legacy.get('tpose_snapshot', ())
            if hasattr(row, 'get')
        },
    }


def hydrate_rig_profile(armature: bpy.types.Object, *, read_legacy_rna: bool = False) -> bool:
    """Initialize the settings from a shared or legacy profile and report whether it loaded."""
    global _restoring_profile
    settings = rig_options(armature)
    if (
        _restoring_profile
        or settings is None
        or not getattr(armature, 'is_editable', armature.library is None)
    ):
        return False
    raw = armature.get(PROFILE_KEY)
    if raw is None and not read_legacy_rna and _LEGACY_PROPERTY not in armature:
        return False
    if raw is not None and raw == settings.get(_LOADED_PROFILE):
        return False
    if len(settings.bone_mappings) and any(row.rig_bone for row in settings.bone_mappings):
        return False
    try:
        profile = loads(raw) if isinstance(raw, str) else None
    except ValueError:
        profile = None
    migrated = not isinstance(profile, dict)
    if migrated:
        profile = _legacy_profile(armature)
    if not profile:
        return False

    _restoring_profile = True
    try:
        mapping = profile.get('bone_map')
        if isinstance(mapping, dict):
            _replace_mapping(
                armature,
                {
                    human: bone
                    for human, bone in mapping.items()
                    if human in HUMAN_BONES and isinstance(bone, str)
                },
            )
        mode = profile.get('calibration_source')
        if any(mode == identifier for identifier, _, _ in CALIBRATION_SOURCES):
            settings.calibration_source = mode
            if mode == 'MANUAL_SNAPSHOT':
                settings.auto_tpose = bool(profile.get('auto_tpose', True))
        settings.has_translation_dof = bool(profile.get('has_translation_dof', False))
        snapshots = profile.get('tpose_snapshot')
        if isinstance(snapshots, dict):
            settings.tpose_snapshot.clear()
            for name, matrix in snapshots.items():
                if (
                    name
                    and isinstance(matrix, list)
                    and len(matrix) == 16
                    and all(isinstance(value, (int, float)) and isfinite(value) for value in matrix)
                ):
                    item = settings.tpose_snapshot.add()
                    item.name, item.matrix = name, matrix
    finally:
        _restoring_profile = False
    if migrated:
        persist_rig_profile(armature)
    else:
        settings[_LOADED_PROFILE] = raw
    return True


def restore_rig_profiles(objects: Iterable[bpy.types.Object]) -> None:
    """Restore saved armatures, including legacy RNA storage in Blender 5.x files."""
    # Blender 5.x separates RNA storage from custom IDProperties. Expose the old
    # RNA name while reading the previous armature property format. Reuse any
    # existing RNA definition of that property.
    temporary_rna = not hasattr(bpy.types.Object, _LEGACY_PROPERTY)
    if temporary_rna:
        from .rig_settings import RegisteredRigSettings

        setattr(
            bpy.types.Object,
            _LEGACY_PROPERTY,
            bpy.props.PointerProperty(type=RegisteredRigSettings),
        )
    try:
        for obj in objects:
            if obj.type == 'ARMATURE' and getattr(obj, 'is_editable', obj.library is None):
                hydrate_rig_profile(obj, read_legacy_rna=True)
                restore_mapping_names(obj)
    finally:
        if temporary_rna:
            delattr(bpy.types.Object, _LEGACY_PROPERTY)


def get_stored_bone_map(armature_obj: bpy.types.Object) -> dict[str, str]:
    """Return the populated mapping rows, hydrating on first use."""
    hydrate_rig_profile(armature_obj)
    settings = rig_options(armature_obj)
    return _bone_map(settings) if settings is not None else {}


def _replace_mapping(armature_obj: bpy.types.Object, bone_map: dict[str, str]) -> None:
    global _replacing_mapping
    rows = rig_options(armature_obj).bone_mappings
    _replacing_mapping = True
    try:
        rows.clear()
        for human in HUMAN_BONES:
            row = rows.add()
            row.human_bone = human
            row.rig_bone = bone_map.get(human, '')
    finally:
        _replacing_mapping = False
    rig_options(armature_obj).bone_mapping_index = 0


def set_stored_bone_map(armature_obj: bpy.types.Object, bone_map: dict[str, str]) -> None:
    """Replace the mapping and initialize all editable HumanBodyBones rows."""
    hydrate_rig_profile(armature_obj)
    _replace_mapping(armature_obj, bone_map)
    _refresh_mapping(armature_obj)


def set_bone_binding(armature_obj: bpy.types.Object, human: str, name: str) -> None:
    """Edit a Humanoid binding, filling any missing canonical rows first."""
    hydrate_rig_profile(armature_obj)
    rows = rig_options(armature_obj).bone_mappings
    row = next((row for row in rows if row.human_bone == human), None)
    if row is None or len(rows) != len(HUMAN_BONES):
        set_stored_bone_map(armature_obj, get_stored_bone_map(armature_obj) | {human: name})
        return
    row.name = human
    row.rig_bone = name


def restore_mapping_names(armature_obj: bpy.types.Object) -> None:
    """Populate collection keys for mappings saved in the previous format."""
    for item in rig_options(armature_obj).bone_mappings:
        if item.name != item.human_bone:
            item.name = item.human_bone
