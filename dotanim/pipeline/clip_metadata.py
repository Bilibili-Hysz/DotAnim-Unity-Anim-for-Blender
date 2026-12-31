# SPDX-License-Identifier: GPL-3.0-or-later
"""Persist Unity clip settings, events and unmatched tracks on an Action.

The unity_anim_clip_* IDProperties remain compatible with .blend files since v1.5.0.
Newer data uses dotanim_source_path, dotanim_skipped_sections, dotanim_conflicting_bone_paths,
dotanim_source_fidelity and dotanim_sync_stamp. unity_anim_clip_metadata['schema_version']
versions the payload. Unversioned Actions use schema 0 and acquire defaults on read.
"""

from __future__ import annotations

import json
import logging
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path

import bpy
from idprop.types import IDPropertyArray, IDPropertyGroup

from ..core.codec import DEFAULT_MAX_ANIM_BYTES  # noqa: F401 - public metadata API
from ..core.codec.yaml_bindings import (
    binding_hash,
    binding_key,
    float_clip_binding,
    is_blendshape_float_track,
    is_activation_float_track,
    is_valid_binary_activation_track,
    is_empty_script_ref,
    is_humanoid_float_track,
    script_binding_key,
    transform_clip_bindings,
)
from ..core.codec.yaml_writer import is_valid_object_reference
from ..core.humanoid import TDOF_CHANNELS
from ..core.ir import (
    AnimClipIR,
    AnimEvent,
    ClipBinding,
    ClipBounds,
    ClipSettings,
    ClipType,
    FloatTrack,
    Keyframe,  # noqa: F401 - public metadata API
    TransformTrack,
    is_valid_document_file_id,
    iter_keyframe_channels,
)
from ..core.yaml_lexer import RAW_REFERENCE_FIELDS  # noqa: F401 - public metadata API
from ..platform import blend_schema as schema
from ..platform.action_io import (
    hierarchy_slot_paths, is_hierarchy_action, iter_action_slots, iter_slot_fcurves, missing_hierarchy_paths,
)
from ..platform.backup_store import SyncStamp
from ..platform.clip_properties import (
    BINDING_METADATA,
    CLIP_FRAME_START_KEY,
    CLIP_SAMPLE_RATE_KEY,
    CLIP_TYPE_KEY,
    CONFLICTING_BONE_PATHS,
    EVENTS,
    LEGACY_SKIPPED_SECTIONS_KEY,
    LEGACY_SOURCE_PATH_KEY,
    METADATA,
    PASSTHROUGH_FLOATS,
    PASSTHROUGH_OPAQUE,
    PASSTHROUGH_TRANSFORMS,
    SETTINGS,
    SKIPPED_SECTIONS_KEY,
    SLOT_BINDINGS,
    SLOT_METADATA,
    as_mapping,
    clip_metadata_record,
    ensure_group,
    get_binding_property,
    get_clip_property,
    legacy_clip_properties_allowed,
    metadata_write_handle,
    object_slot_handle,
    set_clip_property,
)
from ..platform.i18n_catalog import CONTEXT
from ..platform.rig_inspector import bone_export_path, resolve_bone_name
from ..platform.session_state import has_multiple_object_slots, mark_action_dirty
from . import passthrough_codec
from .options import ExportBuildContext
from .passthrough_codec import metadata_row


def _ik_goal_attributes() -> frozenset[str]:
    attributes = set()
    for goal in ("LeftFoot", "RightFoot", "LeftHand", "RightHand"):
        attributes.update(f"{goal}T.{axis}" for axis in "xyz")
        attributes.update(f"{goal}Q.{axis}" for axis in "xyzw")
    return frozenset(attributes)


IK_GOAL_ATTRS = _ik_goal_attributes()


# v1.8 stores this IDProperty under the original private field name.
_ZERO_STOP_KEY = "_preserve_" + "zero_stop"


def _settings_row(settings):
    row = metadata_row(settings)
    row[_ZERO_STOP_KEY] = row.pop("explicit_zero_stop")
    return row


SOURCE_PATH_KEY = schema.SOURCE_PATH_KEY
_LOSSY_ORIGINALS = schema.LOSSY_ORIGINALS
SYNC_STAMP_KEY = schema.SYNC_STAMP_KEY
LINKED_ACTION_NAME_KEY = schema.LINKED_ACTION_NAME_KEY
# Quick Re-Export requires explicit confirmation before overwriting a clip tagged with a newer schema.
CLIP_METADATA_SCHEMA_VERSION = schema.BLEND_SCHEMA_BY_KEY[METADATA].schema_version
BLENDSHAPE_TO_UNITY = 100.0
BLENDSHAPE_FROM_UNITY = 1.0 / BLENDSHAPE_TO_UNITY
MOTION_CHANNELS = {"MotionT": "xyz", "MotionQ": "wxyz"}
_MOTION_ATTRIBUTES = frozenset(f"{prefix}.{axis}" for prefix, axes in MOTION_CHANNELS.items() for axis in axes)
TRANSFORM_FLOAT_ATTRS: dict[str, tuple[str, int]] = {
    "m_LocalPosition.x": ("position", 0),
    "m_LocalPosition.y": ("position", 1),
    "m_LocalPosition.z": ("position", 2),
    "m_LocalRotation.x": ("rotation", 0),
    "m_LocalRotation.y": ("rotation", 1),
    "m_LocalRotation.z": ("rotation", 2),
    "m_LocalRotation.w": ("rotation", 3),
    "localEulerAnglesRaw.x": ("euler", 0),
    "localEulerAnglesRaw.y": ("euler", 1),
    "localEulerAnglesRaw.z": ("euler", 2),
    "localEulerAnglesBaked.x": ("euler", 0),
    "localEulerAnglesBaked.y": ("euler", 1),
    "localEulerAnglesBaked.z": ("euler", 2),
    "m_LocalScale.x": ("scale", 0),
    "m_LocalScale.y": ("scale", 1),
    "m_LocalScale.z": ("scale", 2),
}


def validate_target(root: bpy.types.Object, clip_type: ClipType) -> None:
    if getattr(root, "type", "ARMATURE") != "ARMATURE" and clip_type is ClipType.HUMANOID:
        raise ValueError("Humanoid clips require an Armature object")


def is_component_track(track: FloatTrack) -> bool:
    return not (is_blendshape_float_track(track) or (track.class_id == 4 and track.attribute in TRANSFORM_FLOAT_ATTRS))


def _float_binding(track):
    return track.path, track.attribute, track.class_id, script_binding_key(track.script)


def _component_metadata(track, overrides):
    derived = float_clip_binding(track)
    binding = overrides.get(binding_key(derived), derived)
    return (
        derived.is_int_curve or binding.is_int_curve,
        binding.is_serialize_reference_curve,
        binding.metadata,
        binding.custom_type,
    )


def protected_components(
    clip: AnimClipIR,
    *,
    preserved_by: AnimClipIR | None = None,
    editable_activation_paths=(),
) -> tuple[str, ...]:
    """Report Unity-owned curves that would lose their binding or opaque payload."""
    outgoing = {} if preserved_by is None else {_float_binding(t): t for t in preserved_by.float_tracks}
    original_bindings = {binding_key(row): row for row in clip.bindings}
    outgoing_bindings = {} if preserved_by is None else {binding_key(row): row for row in preserved_by.bindings}
    missing = dict.fromkeys(clip.unpreserved_opaque(preserved_by))
    for track in clip.float_tracks:
        if is_activation_float_track(track) and track.path in editable_activation_paths:
            if not is_valid_binary_activation_track(track, clip.bindings):
                missing[track.attribute] = None
                continue
            if preserved_by is None:
                continue
            other = outgoing.get(_float_binding(track))
            if other is not None and is_valid_binary_activation_track(other, preserved_by.bindings):
                continue
            missing[track.attribute] = None
            continue
        if not is_component_track(track) or is_humanoid_float_track(track):
            continue
        other = outgoing.get(_float_binding(track))
        if (
            other is None
            or replace(other, script=track.script, is_int_curve=track.is_int_curve) != track
            or _component_metadata(other, outgoing_bindings) != _component_metadata(track, original_bindings)
        ):
            missing[track.attribute] = None
    return tuple(missing)


# The dotanim_studio_is_* keys protect originals when opening .blend files from other editions.
def is_derived_action(action):
    return (
        schema.BACKUP_SOURCE in action
        or schema.ROOT_PREVIEW_SOURCE in action
        or any(
            action.get(key)
            for key in (
                schema.IS_BACKUP,
                schema.IS_PREVIEW,
                schema.COMPANION_BACKUP,
                schema.COMPANION_PREVIEW,
            )
        )
    )


def _allow_legacy_metadata(action, slot, cached_only):
    # Hierarchy imports have scoped metadata. Avoid scanning descendant slots during panel redraws.
    if cached_only and slot is not None and hasattr(action, "slots") and is_hierarchy_action(action):
        return False
    return not has_multiple_object_slots(action, cached_only=cached_only)


def get_source_path(action: bpy.types.Action, slot=None, *, cached_only=False) -> Path | None:
    allow_legacy = _allow_legacy_metadata(action, slot, cached_only)
    raw = get_binding_property(action, slot, SOURCE_PATH_KEY, allow_legacy=allow_legacy, cached_only=cached_only)
    if raw is None and allow_legacy:
        raw = get_binding_property(action, slot, LEGACY_SOURCE_PATH_KEY, cached_only=cached_only)
    return _anim_source_path(raw)


def _anim_source_path(raw) -> Path | None:
    if isinstance(raw, str) and raw and "\0" not in raw:
        path = Path(bpy.path.abspath(raw) if raw.startswith("//") else raw)
        if path.suffix.casefold() == ".anim":
            return path
    return None


def set_source_path(action: bpy.types.Action, path: Path, slot=None) -> None:
    previous = get_source_path(action, slot)
    if previous != path:
        if previous is not None and (skipped := get_skipped_sections(action, slot)):
            # A clean copy gets its own link. Keep the old path protected across slot changes and reloads.
            original = str(previous.resolve())
            key = sha256(original.encode("utf-8")).hexdigest()[:32]
            ensure_group(action, _LOSSY_ORIGINALS)[key] = {SOURCE_PATH_KEY: original, SKIPPED_SECTIONS_KEY: list(skipped)}
        set_sync_stamp(action, None, slot)
    set_clip_property(action, slot, SOURCE_PATH_KEY, str(path), mirror=True)
    if get_source_path(action, slot) is not None:
        set_linked_action_name(action, action.name, slot)


def get_linked_action_name(action: bpy.types.Action, slot=None) -> str | None:
    name = get_binding_property(action, slot, LINKED_ACTION_NAME_KEY)
    return name if isinstance(name, str) and name else None


def set_linked_action_name(action: bpy.types.Action, name: str | None, slot=None) -> None:
    set_clip_property(action, slot, LINKED_ACTION_NAME_KEY, name, mirror=True)


def is_copied_or_renamed_action(action: bpy.types.Action, slot=None) -> bool:
    linked = get_linked_action_name(action, slot)
    if linked is not None and linked != action.name:
        return True
    source = get_source_path(action, slot)
    if source is None:
        return False
    return any(
        get_source_path(other, other_slot) == source
        for other in bpy.data.actions
        if other != action
        for other_slot in (None, *(s for s in getattr(other, "slots", ()) if s.target_id_type == "OBJECT"))
    )


def _schema_version(meta):
    return schema.normalize_schema_version(as_mapping(meta).get("schema_version"))


def read_clip_metadata_schema_version(action: bpy.types.Action, slot=None) -> int:
    handle = object_slot_handle(action, slot)
    current = _schema_version(clip_metadata_record(action, slot))
    scoped = _schema_version(as_mapping(action.get(SLOT_METADATA)).get(handle))
    return max(current, scoped) if scoped > CLIP_METADATA_SCHEMA_VERSION else current


def ensure_clip_metadata_version(action, slot):
    handle = object_slot_handle(action, slot)
    if scoped_handle := metadata_write_handle(action, handle):
        metadata = ensure_group(ensure_group(action, SLOT_METADATA), scoped_handle)
        if "schema_version" not in metadata:
            metadata["schema_version"] = CLIP_METADATA_SCHEMA_VERSION
    if legacy_clip_properties_allowed(action, handle):
        metadata = ensure_group(action, METADATA)
        if "schema_version" not in metadata:
            metadata["schema_version"] = CLIP_METADATA_SCHEMA_VERSION


def get_sync_stamp(action: bpy.types.Action, slot=None) -> SyncStamp | None:
    data = get_binding_property(action, slot, SYNC_STAMP_KEY)
    data = as_mapping(data)
    try:
        path, digest = data["source_path"], data["sha256"]
        if (
            not isinstance(path, str)
            or not path
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            return None
        return SyncStamp(path, int(data["mtime_ns"]), int(data["size"]), digest)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def set_sync_stamp(action: bpy.types.Action, stamp: SyncStamp | None, slot=None) -> None:
    # Older Blender IDProperties only store 32-bit integers.
    value = (
        None
        if stamp is None
        else dict(
            source_path=stamp.source_path, mtime_ns=str(stamp.mtime_ns), size=str(stamp.size), sha256=stamp.sha256
        )
    )
    set_clip_property(action, slot, SYNC_STAMP_KEY, value, mirror=True)
    if stamp is not None:
        set_linked_action_name(action, action.name, slot)


def set_skipped_sections(action: bpy.types.Action, sections: Iterable[str], slot=None) -> None:
    set_clip_property(action, slot, SKIPPED_SECTIONS_KEY, list(sections) or None, mirror=True)


def get_skipped_sections(action: bpy.types.Action, slot=None) -> tuple[str, ...]:
    skipped = get_binding_property(action, slot, SKIPPED_SECTIONS_KEY)
    if skipped is None and get_binding_property(action, slot, SOURCE_PATH_KEY) is None:
        skipped = get_binding_property(action, slot, LEGACY_SKIPPED_SECTIONS_KEY)
    names = _skipped_sections(skipped)
    _, damaged = _opaque_storage(action, slot)
    return tuple(dict.fromkeys((*names, *damaged)))


def _opaque_storage(action, slot):
    payload = get_clip_property(action, slot, PASSTHROUGH_OPAQUE)
    metadata = clip_metadata_record(action, slot)
    expected = metadata.get("opaque_digest")
    if payload is None and expected is None and "opaque_sections" not in metadata:
        return None, ()
    if isinstance(payload, str) and sha256(payload.encode("utf-8", "surrogatepass")).hexdigest() == expected:
        return payload, ()
    return None, _skipped_sections(metadata.get("opaque_sections")) or (PASSTHROUGH_OPAQUE,)


def _skipped_sections(skipped) -> tuple[str, ...]:
    if skipped is None:
        return ()
    if isinstance(skipped, (tuple, list)) and all(isinstance(value, str) for value in skipped):
        return tuple(skipped)
    return (SKIPPED_SECTIONS_KEY,)


def linked_source_paths(action):
    """Include legacy and unassigned slot links even when the Action has multiple owners."""
    records = as_mapping(action.get(SLOT_BINDINGS)).values()
    for record in (action, *map(as_mapping, records)):
        for key in (SOURCE_PATH_KEY, LEGACY_SOURCE_PATH_KEY):
            if path := _anim_source_path(record.get(key)):
                yield path
    for slot in iter_action_slots(action):
        if path := get_source_path(action, slot):
            yield path


def legacy_lossy_sources(action):
    """Yield Action-wide lossy source links even when slot ownership is ambiguous."""
    for path_key, skipped_key in (
        (SOURCE_PATH_KEY, SKIPPED_SECTIONS_KEY),
        (LEGACY_SOURCE_PATH_KEY, LEGACY_SKIPPED_SECTIONS_KEY),
    ):
        path = _anim_source_path(action.get(path_key))
        if path is not None and (skipped := _skipped_sections(action.get(skipped_key))):
            yield path, skipped


def lossy_sources(action: bpy.types.Action) -> Iterable[tuple[Path, tuple[str, ...]]]:
    """Yield lossy source links from Action-wide and export slot metadata."""
    yield from legacy_lossy_sources(action)
    records = (*as_mapping(action.get(SLOT_BINDINGS)).values(), *as_mapping(action.get(_LOSSY_ORIGINALS)).values())
    for record in records:
        entry = as_mapping(record)
        if (path := _anim_source_path(entry.get(SOURCE_PATH_KEY))) is not None and (
            skipped := _skipped_sections(entry.get(SKIPPED_SECTIONS_KEY))
        ):
            yield path, skipped
    for slot in iter_action_slots(action):
        if (skipped := get_skipped_sections(action, slot)) and (path := get_source_path(action, slot)) is not None:
            yield path, skipped


def _mark_malformed(clip, key):
    if key not in clip.unsupported_sections:
        clip.unsupported_sections += (key,)
        logging.getLogger(__name__).warning("Skipped malformed clip metadata in %s", key)


def _json_rows(action: bpy.types.Action, key: str, slot=None, *, clip=None) -> list[dict]:
    try:
        payload = get_clip_property(action, slot, key, "[]")
        if key in (PASSTHROUGH_FLOATS, PASSTHROUGH_TRANSFORMS):
            rows = passthrough_codec.read_rows(payload)
        else:
            rows = json.loads(payload)
    except (ValueError, TypeError, RecursionError):
        rows = None
    if clip is not None and (not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows)):
        _mark_malformed(clip, key)
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def stored_passthrough_floats(action, slot=None):
    return _json_rows(action, PASSTHROUGH_FLOATS, slot)


def _finite_number(value: object) -> float | None:
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        try:
            return float(value) if isfinite(value) else None
        except OverflowError:
            pass
    return None


def read_clip_sample_rate(action: bpy.types.Action, slot=None) -> float | None:
    """Return the stored clip rate when it describes a valid timebase."""
    rate = _finite_number(get_clip_property(action, slot, CLIP_SAMPLE_RATE_KEY))
    return rate if rate is not None and rate > 0 else None


def read_decoded_root_level(action, slot) -> float:
    """Only new imports record the offset actually removed from the pose."""
    metadata = clip_metadata_record(action, slot)
    if "decoded_root_level" not in metadata:
        return 0.0
    level = _finite_number(metadata["decoded_root_level"])
    settings = as_mapping(get_clip_property(action, slot, SETTINGS))
    if not level or _finite_number(settings.get("level")) is None:
        raise ValueError("Missing or invalid Humanoid root level metadata")
    return level


def _inspector_events(action: bpy.types.Action, slot=None, *, clip=None) -> tuple[AnimEvent, ...]:
    events = []
    defaults = metadata_row(AnimEvent())
    for row in _json_rows(action, EVENTS, slot, clip=clip):
        if _finite_number(row.get("time")) is None:
            if clip is not None:
                _mark_malformed(clip, EVENTS)
            continue
        values = {}
        malformed = bool(row.keys() - defaults.keys())
        for key, default in defaults.items():
            value = row.get(key, default)
            if isinstance(default, float):
                value = _finite_number(value)
            if key == "object_reference_parameter" and not is_valid_object_reference(value):
                malformed = True
            elif type(value) is type(default):
                values[key] = value
            else:
                malformed = True
        if malformed and clip is not None:
            _mark_malformed(clip, EVENTS)
        events.append(AnimEvent(**values))
    return tuple(events)


def read_clip_inspector_meta(
    action: bpy.types.Action,
    slot=None,
) -> tuple[str, float | None, bool, tuple[AnimEvent, ...], tuple[str, ...], tuple[str, ...]]:
    """Read inspector metadata from Actions saved by current or earlier releases."""
    kind = export_clip_type(action, None, slot=slot).value
    settings = as_mapping(get_clip_property(action, slot, SETTINGS))
    loop = settings.get("loop_time")
    transforms = dict.fromkeys(
        row["path"] for row in _json_rows(action, PASSTHROUGH_TRANSFORMS, slot) if isinstance(row.get("path"), str)
    )
    shapes = {}
    for row in _json_rows(action, PASSTHROUGH_FLOATS, slot):
        path, attr = row.get("path"), row.get("attribute")
        script = row.get("script", "{fileID: 0}")
        if not all(isinstance(value, str) for value in (path, attr, script)):
            continue
        class_id = row.get("class_id")
        if is_blendshape_float_track(FloatTrack(path, attr, class_id, script=script)):
            shapes[attr.removeprefix("blendShape.")] = None
        elif class_id == 4 and attr in TRANSFORM_FLOAT_ATTRS and is_empty_script_ref(script):
            transforms[path] = None
    return (
        kind,
        read_clip_sample_rate(action, slot),
        loop in (True, 1),
        _inspector_events(action, slot),
        tuple(shapes),
        tuple(transforms),
    )


def cached_clip_type(action, slot):
    """Read the slot's imported type without walking Action slots on redraw."""
    return get_binding_property(
        action, slot, CLIP_TYPE_KEY, cached_only=True, allow_legacy=_allow_legacy_metadata(action, slot, True),
    )


def export_clip_type(
    action: bpy.types.Action | None,
    settings: bpy.types.PropertyGroup | None,
    *,
    slot=None,
    override: str | None = None,
    cached_only=False,
) -> ClipType:
    """Resolve the rig's clip type override or use the Action's saved type."""
    selection = override if override is not None else getattr(settings, "export_clip_type", "AUTO")
    if selection == "AUTO":
        raw_type = ClipType.GENERIC.value
        if action is not None:
            if cached_only:
                raw_type = cached_clip_type(action, slot)
            else:
                raw_type = get_clip_property(action, slot, CLIP_TYPE_KEY, raw_type)
    else:
        raw_type = selection.lower()
    try:
        return ClipType(raw_type)
    except ValueError:
        return ClipType.GENERIC


def export_origin(action: bpy.types.Action, frame_start: float, slot=None) -> float:
    origin = _finite_number(get_clip_property(action, slot, CLIP_FRAME_START_KEY))
    return frame_start if origin is None else origin


def opaque_bounds_match(action, slot, source, settings):
    """Compare playback bounds independently of keys outside an intentional Unity trim."""
    # Older Actions only kept the imported settings, before export extends the stop for new keys.
    bounds = source["opaque_bounds"] if "opaque_bounds" in source else get_clip_property(action, slot, SETTINGS)
    stored = as_mapping(bounds)
    return (
        settings.start_time == stored.get("start_time")
        and settings.stop_time == stored.get("stop_time")
        and settings.explicit_zero_stop == stored.get(_ZERO_STOP_KEY, False)
    )


def clip_timing_range(action: bpy.types.Action, slot=None) -> tuple[float, float] | None:
    """Recover the source time span of a keyless imported Action."""
    settings = as_mapping(get_clip_property(action, slot, SETTINGS))
    rate = read_clip_sample_rate(action, slot)
    origin = export_origin(action, 1.0, slot)
    if rate is None:
        return None
    times = [settings.get("start_time", 0.0), settings.get("stop_time")]
    times.extend(row.get("time") for row in _json_rows(action, EVENTS, slot))
    times = [value for t in times if (value := _finite_number(t)) is not None]
    return (origin + min(times) * rate, origin + max(times) * rate) if times else None


def store_clip_metadata(
    action: bpy.types.Action,
    clip: AnimClipIR,
    *,
    slot=None,
    rate: float | None = None,
    frame_start: float = 1.0,
    exclude_float_ids: set[int] | None = None,
    passthrough_transforms: list[TransformTrack | FloatTrack] | None = None,
    decoded_root_level: float = 0.0,
    sampled_rotations: dict[str, TransformTrack] | None = None,
) -> None:
    source_max_time = max(
        (key.time for keys in iter_keyframe_channels(clip) for key in keys),
        default=None,
    )
    clip_metadata: dict[str, object] = {
        "schema_version": CLIP_METADATA_SCHEMA_VERSION,
        "wrap_mode": clip.wrap_mode,
        "yaml_version": clip.yaml_version,
        "use_high_quality_curve": clip.use_high_quality_curve,
        "bounds": asdict(clip.bounds),
        "has_motion_float_curves": clip.has_motion_float_curves,
        "motion_infinity": {
            track.attribute: (track.pre_infinity, track.post_infinity)
            for track in clip.float_tracks
            if _is_motion_track(track)
        },
    }
    opaque = clip.opaque_sections
    opaque_payload = passthrough_codec.encode_opaque(opaque) if opaque and not opaque.is_empty else None
    if opaque and not opaque.is_empty:
        clip_metadata["opaque_sections"] = list(opaque.section_names)
    if opaque_payload:
        clip_metadata.update(
            opaque_digest=sha256(opaque_payload.encode()).hexdigest(),
            opaque_rate=float(clip.sample_rate if rate is None else rate), opaque_origin=float(frame_start),
            opaque_bounds={
                "start_time": clip.settings.start_time, "stop_time": clip.settings.stop_time,
                _ZERO_STOP_KEY: clip.settings.explicit_zero_stop,
            },
        )
    if decoded_root_level:
        clip_metadata["decoded_root_level"] = decoded_root_level
    if sampled_rotations:
        payload = json.dumps(sampled_rotations, default=asdict, separators=(",", ":"))
        clip_metadata["sampled_rotations"] = payload
        clip_metadata["sampled_rotations_digest"] = sha256(payload.encode()).hexdigest()
    if is_valid_document_file_id(clip.document_file_id):
        clip_metadata["document_file_id"] = clip.document_file_id
    if flags := clip.object_hide_flags:
        # Blender IDProperties store signed 32-bit integers.
        clip_metadata["object_hide_flags"] = flags if -(2**31) <= flags < 2**31 else str(flags)
    if source_max_time is not None:
        clip_metadata["source_max_time"] = float(source_max_time)
    handle = object_slot_handle(action, slot)
    if scoped_handle := metadata_write_handle(action, handle):
        ensure_group(action, SLOT_METADATA)[scoped_handle] = clip_metadata
    if legacy_clip_properties_allowed(action, handle):
        action[METADATA] = clip_metadata
    set_clip_property(action, slot, CLIP_TYPE_KEY, clip.clip_type.value)
    set_clip_property(action, slot, CLIP_SAMPLE_RATE_KEY, clip.sample_rate if rate is None else rate)
    set_clip_property(action, slot, CLIP_FRAME_START_KEY, frame_start)
    set_clip_property(action, slot, SETTINGS, _settings_row(clip.settings))
    set_clip_property(action, slot, EVENTS, json.dumps([metadata_row(event) for event in clip.events]))
    set_clip_property(
        action,
        slot,
        BINDING_METADATA,
        json.dumps([metadata_row(binding) for binding in clip.bindings]) if clip.bindings else None,
    )
    if exclude_float_ids is None:
        passthrough = [track for track in clip.float_tracks if _default_passthrough(track, clip.clip_type)]
    else:
        passthrough = [track for track in clip.float_tracks if id(track) not in exclude_float_ids]
    # Unclaimed scalar transforms stay in passthrough above, retaining their original Unity binding.
    vectors = [track for track in passthrough_transforms or () if isinstance(track, TransformTrack)]
    has_passthrough = any(track.keyframes for track in passthrough) or _has_transform_keys(vectors)
    if not (clip.events or has_passthrough or opaque) and not any(
        not curve.is_empty for slot in iter_action_slots(action) for curve in iter_slot_fcurves(action, slot)
    ):
        raise ValueError("The clip has no usable curves, events or passthrough tracks")
    skipped = list(clip.overwrite_blockers)
    for key, tracks in ((PASSTHROUGH_FLOATS, passthrough), (PASSTHROUGH_TRANSFORMS, vectors)):
        payload = passthrough_codec.encode_passthrough(tracks) if tracks else None
        if tracks and payload is None:
            skipped.append(key)
            warnings.warn(f"Skipped {key}: passthrough metadata exceeds the storage limit", stacklevel=2)
        set_clip_property(action, slot, key, payload)
    if opaque and not opaque.is_empty and opaque_payload is None:
        skipped.extend(opaque.section_names)
        warnings.warn(
            f"Skipped {', '.join(opaque.section_names)}: opaque passthrough metadata exceeds the storage limit",
            stacklevel=2,
        )
    set_clip_property(action, slot, PASSTHROUGH_OPAQUE, opaque_payload)
    set_skipped_sections(action, dict.fromkeys(skipped), slot)
    action.update_tag()
    mark_action_dirty(action, slot)


def _has_transform_keys(tracks):
    for track in tracks:
        for channels in (track.position, track.rotation, track.euler, track.scale):
            if any(channels or ()):
                return True
    return False


def _default_passthrough(track: FloatTrack, clip_type: ClipType) -> bool:
    if is_blendshape_float_track(track):
        return False
    return not is_humanoid_float_track(track) or (
        clip_type is not ClipType.HUMANOID and track.attribute.startswith(("MotionT.", "MotionQ."))
    )


def _is_motion_track(track: FloatTrack) -> bool:
    return track.attribute in _MOTION_ATTRIBUTES and is_humanoid_float_track(track)


def restore_clip_metadata(
    action: bpy.types.Action,
    clip: AnimClipIR,
    *,
    slot=None,
    rig=None,
    hierarchy_bindings=None,
    planned_fields=None,
    track_owners=None,
    preserve_imported_paths: bool = False,
    include_transforms: bool = True,
    include_blendshapes: bool = True,
    include_ik_goals: bool = True,
    solved_ik_goals: Iterable[str] = (),
    encoded_motion: Iterable[str] = (),
    include_tdof: bool = True,
    goal_source_rate: float | None = None,
    source_fps: float | None = None,
    context: ExportBuildContext | None = None,
) -> None:
    clip.events = list(_inspector_events(action, slot, clip=clip))
    payload, damaged = _opaque_storage(action, slot)
    clip.opaque_sections = None
    if payload:
        try:
            clip.opaque_sections = passthrough_codec.decode_opaque(payload)
        except (TypeError, ValueError, RecursionError, OverflowError):
            damaged = _skipped_sections(clip_metadata_record(action, slot).get("opaque_sections")) or (PASSTHROUGH_OPAQUE,)
    for section in damaged:
        _mark_malformed(clip, section)
    if damaged and context is not None:
        context.opaque_omissions = damaged
    stored_floats = _stored_tracks(action, PASSTHROUGH_FLOATS, slot, clip)
    if track_owners is None:
        track_owners = context.track_owners if context is not None else {}
    path_changes, authored_conflicts = _restore_transforms(
        action, clip, slot, rig, include_transforms, preserve_imported_paths, hierarchy_bindings,
        stored_floats, track_owners, context, planned_fields,
    )
    _restore_floats(
        stored_floats,
        authored_conflicts,
        clip,
        include_transforms,
        include_blendshapes,
        include_ik_goals,
        set(solved_ik_goals),
        include_tdof,
        goal_source_rate,
        source_fps if source_fps is not None else clip.sample_rate,
        context,
    )
    _restore_settings(action, clip, set(encoded_motion), slot)
    _apply_binding_metadata(clip, path_changes)


def extended_stop_time(metadata, stop, latest):
    """Respect intentional source trims until edited keys extend the imported extent."""
    baseline = max(stop, _finite_number(metadata.get("source_max_time")) or stop)
    return latest if latest > baseline + 1e-6 else stop


def append_activation_tracks(action, slot, clip, activation):
    if not activation:
        return
    clip.float_tracks.extend(activation)
    stop = clip.settings.stop_time
    latest = max((track.keyframes[-1].time for track in activation if track.keyframes), default=stop)
    clip.settings.stop_time = extended_stop_time(clip_metadata_record(action, slot), stop, latest)


def stored_sampled_rotations(action, slot):
    """Read optional per-clip tangent provenance. Fall back to the sampled curves on damage."""
    metadata = clip_metadata_record(action, slot)
    payload = metadata.get("sampled_rotations")
    if not isinstance(payload, str) or sha256(payload.encode()).hexdigest() != metadata.get("sampled_rotations_digest"):
        return {}
    try:
        entries = json.loads(payload)
        if isinstance(entries, dict) and all(isinstance(row, dict) for row in entries.values()):
            return {digest: passthrough_codec.stored_track(row, transform=True) for digest, row in entries.items()}
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        pass
    return {}


def _stored_tracks(action, key, slot, clip, *, transform=False):
    try:
        payload = get_clip_property(action, slot, key, "[]")
        tracks, malformed = passthrough_codec.decode_passthrough(payload, transform=transform)
    except (ValueError, TypeError, RecursionError):
        tracks, malformed = [], True
    if malformed:
        _mark_malformed(clip, key)
    return tracks


def _bone_path_aliases(rig, bone):
    return bone.path, bone_export_path(rig, bone, True), f"{rig.armature_name}/{bone.path}", f"Armature/{bone.path}"


def _resolve_imported_paths(paths, rig, *, by_owner=False):
    # Current imports key by Blender name. Only unclaimed keys can be legacy
    # Unity paths, and a full relative path takes priority over stripping a prefix.
    legacy = {path: source for path, source in paths.items() if path not in rig.bones}
    for path, source in tuple(legacy.items()):
        if path not in rig.path_to_bone and "/" in path:
            legacy.setdefault(path.partition("/")[2], source)
    resolved = {}
    for bone in rig.bones.values():
        aliases = _bone_path_aliases(rig, bone)
        source = paths.get(bone.name, legacy.get(bone.path))
        if source is None:
            continue
        if by_owner:
            resolved[bone.name] = (source, source in aliases)
        else:
            for alias in aliases:
                if rig.path_to_bone.get(alias, bone.name) == bone.name:
                    resolved[alias] = (source, source in aliases)
    return resolved


def _read_imported_paths(action, clip, slot):
    bindings = get_clip_property(action, slot, CONFLICTING_BONE_PATHS)
    if bindings is None:
        return {}
    try:
        paths = json.loads(bindings)
        if not isinstance(paths, dict) or not all(isinstance(value, str) for value in paths.values()):
            raise ValueError
    except (ValueError, TypeError, RecursionError):
        if clip is not None:
            _mark_malformed(clip, CONFLICTING_BONE_PATHS)
        return {}
    return paths


def store_exported_transform_bindings(
    action, slot, clip, rig, *, include_armature_prefix, context: ExportBuildContext | None = None
):
    """Store the paths and binding metadata from the published clip."""
    if rig.objects or (context is not None and context.hierarchy_paths):
        paths = context.hierarchy_paths if context is not None else {}
    else:
        paths = _exported_bone_paths(action, slot, clip, rig, include_armature_prefix)
    set_clip_property(action, slot, CONFLICTING_BONE_PATHS, json.dumps(paths) if paths else None)
    set_clip_property(
        action,
        slot,
        BINDING_METADATA,
        json.dumps([metadata_row(binding) for binding in clip.bindings]) if clip.bindings else None,
    )


def _exported_bone_paths(action, slot, clip, rig, include_armature_prefix):
    previous = _resolve_imported_paths(_read_imported_paths(action, None, slot), rig, by_owner=True)
    names = {
        bone_export_path(rig, bone, include_armature_prefix): bone.name
        for bone in rig.bones.values()
    }
    for bone in rig.bones.values():
        for alias in _bone_path_aliases(rig, bone):
            names.setdefault(alias, bone.name)
        if binding := previous.get(bone.name):
            names.setdefault(binding[0], bone.name)
    paths = {}
    # Authored bone tracks precede any unmatched tracks carried over from import.
    for track in clip.transform_tracks:
        if name := names.get(track.path):
            paths.setdefault(name, track.path)
    for name, (source, _) in previous.items():
        paths.setdefault(name, source)
    return paths


def _transform_fields(track):
    fields = {name for name in ("position", "scale", "rotation") if any(getattr(track, name) or ())}
    if any(track.euler or ()):
        fields.add("rotation")
    return fields


def _scalar_transform_field(track):
    if track.class_id == 4 and track.attribute in TRANSFORM_FLOAT_ATTRS:
        field = TRANSFORM_FLOAT_ATTRS[track.attribute][0]
        return "rotation" if field == "euler" else field
    return None


def _blocker_text(template, path):
    message = bpy.app.translations.pgettext_iface(template, CONTEXT)
    return (message if isinstance(message, str) else template).format(path=path)


def _restore_transforms(
    action, clip, slot, rig, include_transforms, preserve_imported_paths, hierarchy_bindings,
    stored_floats, track_owners, context: ExportBuildContext | None = None, planned_fields=None,
):
    stored = _stored_tracks(action, PASSTHROUGH_TRANSFORMS, slot, clip, transform=True)
    occupied = {}
    if include_transforms:
        for track in stored:
            occupied.setdefault(track.path, set()).update(_transform_fields(track))
        for track in stored_floats:
            if field := _scalar_transform_field(track):
                occupied.setdefault(track.path, set()).add(field)
    paths = _read_imported_paths(action, clip, slot)
    original = {}
    if hierarchy_bindings is not None:
        slots = hierarchy_slot_paths(action, hierarchy_bindings)
        if rig is not None:
            original = {path: slots[obj] for path, obj in rig.objects.items() if obj in slots}
        # Check only authored objects here, before adding unbound Unity tracks.
        missing = missing_hierarchy_paths(
            action, hierarchy_bindings, published=paths,
            authored=(original.get(track.path, track.path) for track in clip.transform_tracks),
        )
        if context is not None:
            context.missing_hierarchy_paths = tuple(missing)
        for path in missing:
            _transform_blocker(clip, context, _blocker_text("Missing object: {path}", path))
        paths = {key: (source, True) for key, source in paths.items()}
        for key in original.values():
            paths.setdefault(key, (key, True))
    elif rig is not None:
        paths = _resolve_imported_paths(paths, rig, by_owner=bool(track_owners))
    else:
        paths = {key: (source, False) for key, source in paths.items()}
    path_changes = {}
    authored_conflicts = set()
    by_path = {}
    for track in clip.transform_tracks:
        local_path = track.path
        bone_name = track_owners.get(id(track))
        # A generated prefix can be another bone's exact relative path.
        key = bone_name or original.get(local_path, local_path)
        source, exact = paths.get(key, (local_path, True))
        # Publishing a position channel at this path does not transfer ownership
        # of a previously unmatched scale or rotation channel.
        requested = source if preserve_imported_paths else local_path
        if preserve_imported_paths or not exact or local_path in occupied:
            track.path = source
        elif source != track.path:
            new_path = binding_hash(track.path)
            for binding in transform_clip_bindings((track,)):
                old_binding = replace(binding, path=binding_hash(source))
                path_changes[binding_key(old_binding)] = new_path
        if requested in occupied or track.path in occupied:
            fields = planned_fields[local_path] if planned_fields is not None else _transform_fields(track)
            for path in dict.fromkeys((requested, track.path)):
                if conflicts := fields.intersection(occupied.get(path, ())):
                    _transform_blocker(clip, context, _blocker_text("Conflicting passthrough transform: {path}", path))
                    if path == track.path:
                        authored_conflicts.update((path, field) for field in conflicts)
        if context is not None and (hierarchy_bindings is not None or bone_name):
            context.hierarchy_paths[key] = track.path
        shadowed = (bone_name and not preserve_imported_paths
                    and rig.path_to_bone.get(track.path, bone_name) != bone_name)
        if shadowed or track.path in by_path:
            _transform_blocker(clip, context, _blocker_text("Conflicting authored Unity path: {path}", track.path))
        if track.path in by_path:
            continue
        by_path[track.path] = track
    clip.transform_tracks[:] = by_path.values()
    by_bone = {}
    bone_counts = Counter()
    if (
        rig is not None and hierarchy_bindings is None
        and clip.clip_type is not ClipType.HUMANOID
        and export_clip_type(action, None, slot=slot) is ClipType.HUMANOID
    ):
        bone_counts.update(name for track in stored if (name := resolve_bone_name(rig, track.path)) is not None)
        for track in clip.transform_tracks:
            if bone := track_owners.get(id(track)) or resolve_bone_name(rig, track.path):
                by_bone.setdefault(bone, track)
    for track in stored:
        if not include_transforms:
            continue
        existing = by_path.get(track.path)
        if existing is None and by_bone and (name := resolve_bone_name(rig, track.path)) and bone_counts[name] == 1:
            # Leaf resolution can map distinct imported Unity paths to the same Blender bone.
            # Collapse the canonical relative/prefixed aliases while retaining those conflicting paths.
            if track.path in _bone_path_aliases(rig, rig.bones[name]):
                existing = by_bone.get(name)
        if existing is None:
            clip.transform_tracks.append(track)
            by_path[track.path] = track
            for field in ("position", "scale", "rotation", "euler"):
                if context is not None and any(getattr(track, field) or ()):
                    context.passthrough_sections.append((track, field))
        else:
            _restore_transform_channels(existing, track, context)
    return path_changes, authored_conflicts


def _transform_blocker(clip, context, message):
    if context is None:
        clip.unsupported_sections += (message,)
    else:
        context.add_blocker(message)


def _restore_transform_channels(existing, track, context):
    fields = ("position", "scale")
    if not (any(existing.rotation or ()) or any(existing.euler or ())):
        fields += ("rotation", "euler")
    for field in fields:
        channel = getattr(track, field)
        if any(channel or ()) and not any(getattr(existing, field) or ()):
            setattr(existing, field, channel)
            if context is not None:
                context.passthrough_sections.append((existing, field))
            existing.section_meta[field] = track.curve_meta(field)
            if field == "euler":
                existing.rotation_order = track.rotation_order


def _restore_floats(
    stored_floats,
    authored_conflicts,
    clip,
    include_transforms,
    include_blendshapes,
    include_ik_goals,
    solved_ik_goals,
    include_tdof,
    goal_source_rate,
    source_fps,
    context: ExportBuildContext | None = None,
):
    existing = {_float_binding(t) for t in clip.float_tracks}
    for track in stored_floats:
        key = _float_binding(track)
        if field := _scalar_transform_field(track):
            if not include_transforms or (track.path, field) in authored_conflicts:
                continue
        if is_blendshape_float_track(track):
            if not include_blendshapes:
                continue
            if key in existing:
                label = f"{track.path} ({track.attribute})" if track.path else track.attribute
                _transform_blocker(clip, context, _blocker_text("Conflicting passthrough BlendShape: {path}", label))
                continue
        if is_humanoid_float_track(track):
            if key in existing:
                continue
            if not include_tdof and track.attribute in TDOF_CHANNELS:
                continue
            if track.attribute in IK_GOAL_ATTRS:
                if not include_ik_goals or track.attribute[:-3] in solved_ik_goals:
                    continue
                if goal_source_rate and goal_source_rate != source_fps:
                    factor = goal_source_rate / source_fps
                    for point in track.keyframes:
                        point.time *= factor
                        point.in_slope /= factor
                        point.out_slope /= factor
        if context is not None:
            context.passthrough_sections.append((track, "keyframes"))
        clip.float_tracks.append(track)
    populated = {}
    for track in clip.float_tracks:
        if track.keyframes and populated.setdefault(_float_binding(track), track) != track:
            _mark_malformed(clip, "m_FloatCurves")


def _numeric_vector(value, width):
    if isinstance(value, (list, tuple, IDPropertyArray)) and len(value) == width:
        numbers = tuple(_finite_number(component) for component in value)
        if all(number is not None for number in numbers):
            return numbers
    return None


def _stored_yaml_version(metadata):
    version = metadata.get("yaml_version")
    return int(version) if version in (6, 7, 8) else None


def read_clip_yaml_version(action, slot=None) -> int | None:
    """Read the linked Unity YAML version for this Action slot."""
    return _stored_yaml_version(clip_metadata_record(action, slot))


def set_clip_yaml_version(action: bpy.types.Action, version: int, slot=None) -> None:
    """Store the published Unity YAML version for this Action slot."""
    if version not in (6, 7, 8):
        return
    handle = object_slot_handle(action, slot)
    if scoped_handle := metadata_write_handle(action, handle):
        ensure_group(ensure_group(action, SLOT_METADATA), scoped_handle)["yaml_version"] = version
    if legacy_clip_properties_allowed(action, handle):
        ensure_group(action, METADATA)["yaml_version"] = version


def _restore_clip_fields(clip, metadata):
    if is_valid_document_file_id(file_id := metadata.get("document_file_id")):
        clip.document_file_id = file_id
    if type(wrap := metadata.get("wrap_mode")) is int:
        clip.wrap_mode = wrap
    if type(flags := metadata.get("object_hide_flags")) is int:
        clip.object_hide_flags = flags
    elif isinstance(flags, str):
        try:
            clip.object_hide_flags = int(flags)
        except ValueError:
            _mark_malformed(clip, METADATA)
    if (version := _stored_yaml_version(metadata)) is not None:
        clip.yaml_version = version
    for field in ("use_high_quality_curve", "has_motion_float_curves"):
        if type(value := metadata.get(field)) in (bool, int):
            setattr(clip, field, bool(value))
    bounds = as_mapping(metadata.get("bounds"))
    vectors = [_numeric_vector(bounds.get(name), 3) for name in ("center", "extent")]
    if all(vector is not None for vector in vectors):
        clip.bounds = ClipBounds(*vectors)


def _restore_motion_infinity(clip, metadata, encoded_motion):
    motion_infinity = as_mapping(metadata.get("motion_infinity"))
    for track in clip.float_tracks:
        if not track.keyframes or not _is_motion_track(track):
            continue
        clip.has_motion_float_curves = True
        infinity = motion_infinity.get(track.attribute)
        if (
            track.attribute not in encoded_motion
            and isinstance(infinity, (tuple, list, IDPropertyArray))
            and len(infinity) == 2
            and all(type(value) is int for value in infinity)
        ):
            track.pre_infinity, track.post_infinity = infinity


def _restore_clip_bindings(action, clip, slot):
    bindings = []
    for row in _json_rows(action, BINDING_METADATA, slot, clip=clip):
        try:
            if "script" in row and not is_valid_object_reference(row["script"]):
                raise ValueError
            binding = ClipBinding(**row)
            if (
                not all(
                    type(value) is int
                    for value in (
                        binding.path,
                        binding.attribute,
                        binding.class_id,
                        binding.custom_type,
                        binding.metadata,
                    )
                )
                or type(binding.is_int_curve) is not bool
                or type(binding.is_serialize_reference_curve) is not bool
            ):
                raise ValueError
        except (TypeError, ValueError):
            _mark_malformed(clip, BINDING_METADATA)
        else:
            bindings.append(binding)
    clip.bindings = tuple(bindings)


def _apply_binding_metadata(clip, path_changes):
    clip.bindings = tuple(
        replace(binding, path=path_changes[key]) if (key := binding_key(binding)) in path_changes else binding
        for binding in clip.bindings
    )
    saved = {}
    for binding in clip.bindings:
        if saved.setdefault(binding_key(binding), binding) != binding:
            _mark_malformed(clip, "m_ClipBindingConstant")
    integer_bindings = {binding_key(binding) for binding in clip.bindings if binding.is_int_curve}
    if integer_bindings:
        for track in clip.float_tracks:
            if binding_key(float_clip_binding(track)) in integer_bindings:
                track.is_int_curve = True


def _restore_settings(action: bpy.types.Action, clip: AnimClipIR, encoded_motion: Iterable[str], slot=None) -> None:
    metadata = clip_metadata_record(action, slot)
    _restore_clip_fields(clip, metadata)
    if clip.clip_type is ClipType.HUMANOID:
        _restore_motion_infinity(clip, metadata, encoded_motion)
    _restore_clip_bindings(action, clip, slot)
    raw = get_clip_property(action, slot, SETTINGS, {})
    stored = as_mapping(raw)
    if not isinstance(raw, (Mapping, IDPropertyGroup)):
        _mark_malformed(clip, SETTINGS)
    values = metadata_row(ClipSettings())
    for name, default in values.items():
        key = _ZERO_STOP_KEY if name == "explicit_zero_stop" else name
        value = stored.get(key, default)
        if isinstance(default, float):
            value = _finite_number(value)
        elif isinstance(default, bool) and type(value) in (int, bool) and value in (0, 1):
            value = bool(value)
        if type(value) is type(default) and (
            name != "additive_reference_pose_clip" or is_valid_object_reference(value)
        ):
            values[name] = value
        else:
            _mark_malformed(clip, SETTINGS)
    latest = max(
        (key.time for keys in iter_keyframe_channels(clip) for key in keys),
        default=values["stop_time"],
    )
    values["stop_time"] = extended_stop_time(metadata, values["stop_time"], latest) if "stop_time" in stored else latest
    clip.settings = ClipSettings(**values)
