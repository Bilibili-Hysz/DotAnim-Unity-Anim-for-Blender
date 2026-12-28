# SPDX-License-Identifier: GPL-3.0-or-later
"""Persist armature mappings and calibration in saved Blender files."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from json import dumps

import bpy

from ..core.humanoid import HUMAN_BONES
from ..platform import blend_schema as schema
from ..platform.namespace import RIG_PROPERTY, rig_options, stored_rig_options
from .rig_profile_codec import (
    decode_profile,
    profile_bone_map,
    profile_snapshot,
    validate_utf8_string,
    validate_utf8_strings,
)

MANUAL_SNAPSHOT_MODE = 2
PROFILE_KEY = schema.PROFILE_KEY
_LEGACY_SETTINGS = (schema.LEGACY_RIG, schema.UNITY_RIG)
_LEGACY_PROFILE_KEY = schema.LEGACY_PROFILE_KEY
_LOADED_PROFILE = schema.LOADED_PROFILE

CALIBRATION_SOURCES = (
    ("AUTO_REST", "Rest Pose", "Use the rig rest pose as Unity T-pose"),
    ("AUTO_VIRTUAL", "Virtual T-Pose", "Estimate Unity T-pose from the rig rest pose"),
    ("MANUAL_SNAPSHOT", "Manual Snapshot", "Use a captured armature-space T-pose"),
    (
        "EXTERNAL_AVATAR",
        "External Avatar",
        "Use the imported Unity avatar mapping and calibration data",
    ),
)


class _ReentrancyGuard:
    def __init__(self) -> None:
        self.active = False

    @contextmanager
    def hold(self) -> Iterator[None]:
        previous = self.active
        self.active = True
        try:
            yield
        finally:
            self.active = previous


_replacing_mapping = _ReentrancyGuard()
_restoring_profile = _ReentrancyGuard()


def calibration_changed(settings: bpy.types.PropertyGroup, _context: bpy.types.Context) -> None:
    if not _restoring_profile.active:
        persist_rig_profile(settings.id_data)


def calibration_source(settings: bpy.types.PropertyGroup) -> int:
    stored = settings.get("calibration_source")
    if stored is not None:
        return stored
    if settings.get("use_tpose_snapshot", False):
        return MANUAL_SNAPSHOT_MODE
    return int(bool(settings.get("auto_tpose", True)))


def auto_tpose(settings: bpy.types.PropertyGroup) -> bool:
    if settings.calibration_source == "MANUAL_SNAPSHOT":
        return bool(settings.get("snapshot_auto_tpose", settings.get("auto_tpose", True)))
    return settings.calibration_source != "AUTO_REST"


def set_calibration_source(settings: bpy.types.PropertyGroup, index: int) -> None:
    if index == MANUAL_SNAPSHOT_MODE and settings.calibration_source != "MANUAL_SNAPSHOT":
        settings["snapshot_auto_tpose"] = auto_tpose(settings)
    settings["calibration_source"] = index


def set_auto_tpose(settings: bpy.types.PropertyGroup, enabled: bool) -> None:
    if settings.calibration_source == "MANUAL_SNAPSHOT":
        settings["snapshot_auto_tpose"] = enabled
    elif settings.calibration_source != "EXTERNAL_AVATAR" or not enabled:
        settings.calibration_source = "AUTO_VIRTUAL" if enabled else "AUTO_REST"


def set_use_snapshot(settings: bpy.types.PropertyGroup, enabled: bool) -> None:
    if enabled:
        settings.calibration_source = "MANUAL_SNAPSHOT"
    elif settings.calibration_source == "MANUAL_SNAPSHOT":
        settings.calibration_source = "AUTO_VIRTUAL" if auto_tpose(settings) else "AUTO_REST"


def mapping_changed(armature: bpy.types.Object) -> None:
    if not _replacing_mapping.active:
        persist_rig_profile(armature)


def _bone_map(settings: bpy.types.PropertyGroup) -> dict[str, str]:
    return {item.human_bone: item.rig_bone for item in settings.bone_mappings if item.rig_bone}


def persist_rig_profile(armature: bpy.types.Object) -> None:
    """Store portable bone bindings and calibration on the armature object."""
    if _restoring_profile.active or not getattr(armature, "is_editable", armature.library is None):
        return
    settings = rig_options(armature)
    profile = dumps(
        {
            "bone_map": _bone_map(settings),
            "calibration_source": settings.calibration_source,
            "auto_tpose": settings.auto_tpose,
            "has_translation_dof": settings.has_translation_dof,
            "tpose_snapshot": {row.name: list(row.matrix) for row in settings.tpose_snapshot},
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    if armature.get(PROFILE_KEY) != profile:
        armature[PROFILE_KEY] = profile
    if settings.get(_LOADED_PROFILE) != profile:
        settings[_LOADED_PROFILE] = profile


def _legacy_profile(armature: bpy.types.Object) -> dict:
    legacy = next((value for key in _LEGACY_SETTINGS if hasattr(value := armature.get(key), "get")), None)
    if legacy is None:
        return {}
    mode = legacy.get("calibration_source")
    auto = bool(legacy.get("auto_tpose", True))
    if not isinstance(mode, int) or not 0 <= mode < len(CALIBRATION_SOURCES):
        mode = MANUAL_SNAPSHOT_MODE if legacy.get("use_tpose_snapshot", False) else int(auto)
    return {
        "bone_map": {
            row.get("human_bone", row.get("name", "")): row.get("rig_bone", "")
            for row in legacy.get("bone_mappings", ())
            if hasattr(row, "get")
        },
        "calibration_source": CALIBRATION_SOURCES[mode][0],
        "auto_tpose": bool(legacy.get("snapshot_auto_tpose", auto)),
        "has_translation_dof": bool(legacy.get("has_translation_dof", False)),
        "tpose_snapshot": {
            row.get("name", ""): list(row.get("matrix", ()))
            for row in legacy.get("tpose_snapshot", ())
            if hasattr(row, "get")
        },
    }


def _read_profile(armature: bpy.types.Object, raw: object) -> tuple[dict, bool]:
    profile = decode_profile(raw)
    if profile is not None:
        return profile, False
    return _legacy_profile(armature), True


def _peek_pending_profile(armature: bpy.types.Object, settings: bpy.types.PropertyGroup | None) -> dict:
    if _restoring_profile.active:
        return {}
    raw = armature.get(PROFILE_KEY, armature.get(_LEGACY_PROFILE_KEY))
    if (
        raw is None
        and not any(key in armature for key in _LEGACY_SETTINGS)
        or settings is not None
        and raw is not None
        and raw == settings.get(_LOADED_PROFILE)
    ):
        return {}
    return _read_profile(armature, raw)[0]


def peek_stored_bone_map(armature: bpy.types.Object) -> dict[str, str]:
    """Read the current mapping or a pending saved profile without hydrating RNA."""
    # Blender 4.x allocates IDProperty storage when an unset RNA pointer is read.
    settings = stored_rig_options(armature)
    if settings is not None and (mapping := _bone_map(settings)):
        return mapping
    return profile_bone_map(_peek_pending_profile(armature, settings).get("bone_map"))


def peek_calibration_source(armature: bpy.types.Object) -> str | None:
    """Read the calibration mode that would be used after profile hydration."""
    settings = stored_rig_options(armature)
    mode = pending_calibration_profile(armature, settings).get("calibration_source")
    if any(mode == identifier for identifier, _, _ in CALIBRATION_SOURCES):
        return mode
    return settings.calibration_source if settings is not None else None


def pending_calibration_profile(armature, settings):
    """Read calibration fields awaiting hydration without changing the rig's RNA."""
    return {} if settings and _bone_map(settings) else _peek_pending_profile(armature, settings)


def hydrate_rig_profile(armature: bpy.types.Object) -> bool:
    """Initialize the settings from a shared or legacy profile and report whether it loaded."""
    if _restoring_profile.active or not getattr(armature, "is_editable", armature.library is None):
        return False
    settings = rig_options(armature)
    if settings is None:
        return False
    raw = armature.get(PROFILE_KEY, armature.get(_LEGACY_PROFILE_KEY))
    if raw is None and not any(key in armature for key in _LEGACY_SETTINGS):
        return False
    if raw is not None and raw == settings.get(_LOADED_PROFILE):
        return False
    if len(settings.bone_mappings) and any(row.rig_bone for row in settings.bone_mappings):
        return False
    profile, migrated = _read_profile(armature, raw)
    if not profile:
        return False

    valid_snapshots = profile_snapshot(profile)

    with _restoring_profile.hold():
        mapping = profile.get("bone_map")
        if isinstance(mapping, dict):
            _replace_mapping(armature, profile_bone_map(mapping))
        mode = profile.get("calibration_source")
        if any(mode == identifier for identifier, _, _ in CALIBRATION_SOURCES):
            settings.calibration_source = mode
            if mode == "MANUAL_SNAPSHOT":
                settings.auto_tpose = bool(profile.get("auto_tpose", True))
        settings.has_translation_dof = bool(profile.get("has_translation_dof", False))
        if valid_snapshots is not None:
            settings.tpose_snapshot.clear()
            for name, matrix in valid_snapshots.items():
                item = settings.tpose_snapshot.add()
                item.name, item.matrix = name, matrix
    if migrated or PROFILE_KEY not in armature:
        persist_rig_profile(armature)
    else:
        settings[_LOADED_PROFILE] = raw
    return True


def get_stored_bone_map(armature_obj: bpy.types.Object) -> dict[str, str]:
    """Return the populated mapping rows, hydrating on first use."""
    if not getattr(armature_obj, "is_editable", armature_obj.library is None):
        return peek_stored_bone_map(armature_obj)
    hydrate_rig_profile(armature_obj)
    settings = rig_options(armature_obj)
    return _bone_map(settings) if settings is not None else {}


def _write_mapping_rows(settings: bpy.types.PropertyGroup, bindings: Iterable[tuple[str, str, str]]) -> None:
    rows = settings.bone_mappings
    with _replacing_mapping.hold():
        rows.clear()
        for human, name, bone in bindings:
            row = rows.add()
            row.human_bone = human
            row.name = name
            row.rig_bone = bone


def _replace_mapping(armature_obj: bpy.types.Object, bone_map: dict[str, str]) -> None:
    settings = rig_options(armature_obj)
    _write_mapping_rows(settings, ((human, human, bone_map.get(human, "")) for human in HUMAN_BONES))
    settings.bone_mapping_index = 0


def _mapping_rows(settings: bpy.types.PropertyGroup) -> list[tuple[str, str, str]]:
    return [(row.human_bone, row.name, row.rig_bone) for row in settings.bone_mappings]


def _snapshot_rows(settings: bpy.types.PropertyGroup) -> list[tuple[str, tuple[float, ...]]]:
    return [(row.name, tuple(row.matrix)) for row in settings.tpose_snapshot]


def _detached_properties(owner: bpy.types.bpy_struct, keys: Iterable[str]) -> dict:
    values = {}
    for key in keys:
        if key in owner:
            value = owner[key]
            if hasattr(value, "to_dict"):
                value = value.to_dict()
            elif hasattr(value, "to_list"):
                value = value.to_list()
            values[key] = value
    return values


@contextmanager
def mapping_transaction(armature: bpy.types.Object, *property_keys: str) -> Iterator[None]:
    """Restore the rig profile and Avatar metadata if a mapping import fails."""
    had_settings = armature.is_property_set(RIG_PROPERTY)
    settings = rig_options(armature)
    state_keys = (_LOADED_PROFILE, "calibration_source", "snapshot_auto_tpose")
    object_keys = (PROFILE_KEY, *property_keys)
    state = _detached_properties(settings, state_keys)
    properties = _detached_properties(armature, object_keys)
    rows, index = _mapping_rows(settings), settings.bone_mapping_index
    pose = _snapshot_rows(settings)
    tdof = settings.has_translation_dof, settings.is_property_set("has_translation_dof")
    try:
        yield
    except (OSError, TypeError, ValueError, KeyError, OverflowError, RuntimeError) as error:
        with _restoring_profile.hold():
            if _mapping_rows(settings) != rows:
                _write_mapping_rows(settings, rows)
            if settings.bone_mapping_index != index:
                settings.bone_mapping_index = index
            if _snapshot_rows(settings) != pose:
                settings.tpose_snapshot.clear()
                for name, matrix in pose:
                    row = settings.tpose_snapshot.add()
                    row.name, row.matrix = name, matrix
            if (settings.has_translation_dof, settings.is_property_set("has_translation_dof")) != tdof:
                if tdof[1]:
                    settings.has_translation_dof = tdof[0]
                else:
                    settings.property_unset("has_translation_dof")
            for owner, keys, previous in ((settings, state_keys, state), (armature, object_keys, properties)):
                current = _detached_properties(owner, keys)
                for key in current.keys() - previous.keys():
                    del owner[key]
                for key, value in previous.items():
                    if current.get(key) != value:
                        owner[key] = value
            if not had_settings:
                armature.property_unset(RIG_PROPERTY)
        if isinstance(error, (ValueError, OSError)):
            raise
        raise ValueError(str(error)) from error


def set_stored_bone_map(armature_obj: bpy.types.Object, bone_map: dict[str, str]) -> None:
    """Replace the mapping and initialize all editable HumanBodyBones rows."""
    validate_utf8_strings(bone_map)
    hydrate_rig_profile(armature_obj)
    _replace_mapping(armature_obj, bone_map)
    mapping_changed(armature_obj)


def ensure_mapping_rows(armature: bpy.types.Object) -> None:
    """Materialize editable rows while retaining any saved bindings."""
    hydrate_rig_profile(armature)
    if not rig_options(armature).bone_mappings:
        _replace_mapping(armature, {})


def set_bone_binding(armature_obj: bpy.types.Object, human: str, name: str) -> None:
    """Edit a Humanoid binding, filling any missing canonical rows first."""
    validate_utf8_string(human)
    validate_utf8_string(name)
    hydrate_rig_profile(armature_obj)
    rows = rig_options(armature_obj).bone_mappings
    row = next((row for row in rows if row.human_bone == human), None)
    if row is None or len(rows) != len(HUMAN_BONES):
        set_stored_bone_map(armature_obj, get_stored_bone_map(armature_obj) | {human: name})
        return
    row.name = human
    row.rig_bone = name
