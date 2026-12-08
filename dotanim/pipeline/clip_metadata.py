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
from collections.abc import Iterable
from dataclasses import asdict
from math import isfinite, isnan
from pathlib import Path

import bpy

from ..core.codec.yaml_bindings import is_blendshape_float_track, is_empty_script_ref, is_humanoid_float_track
from ..core.humanoid import TDOF_CHANNELS
from ..platform.i18n_catalog import CONTEXT
from ..core.ir import (
    AnimClipIR, AnimEvent, ClipBounds, ClipSettings, ClipType, FloatTrack, Keyframe, TransformTrack,
    is_valid_document_file_id, iter_keyframe_channels,
)
from ..core.diagnostics import Message
from ..platform.action_io import iter_action_slots, iter_slot_fcurves, slot_binding_key
from ..platform.lifecycle import has_multiple_object_slots, mark_action_dirty
from ..platform.backup_store import SyncStamp

IK_GOAL_ATTRS: frozenset[str] = frozenset(
    f"{goal}{kind}.{axis}"
    for goal in ("LeftFoot", "RightFoot", "LeftHand", "RightHand")
    for kind, axes in (("T", "xyz"), ("Q", "xyzw"))
    for axis in axes
)

CLIP_TYPE_KEY = "unity_anim_clip_type"
CLIP_SAMPLE_RATE_KEY = "unity_anim_clip_fps"
CLIP_FRAME_START_KEY = "unity_anim_clip_frame_start"
CONFLICTING_BONE_PATHS = 'dotanim_conflicting_bone_paths'
SKIPPED_SECTIONS_KEY = 'dotanim_skipped_sections'
SOURCE_PATH_KEY = 'dotanim_source_path'
SYNC_STAMP_KEY = 'dotanim_sync_stamp'
LINKED_ACTION_NAME_KEY = 'dotanim_linked_action_name'
CLIP_METADATA_SCHEMA_VERSION = 1
_SETTINGS = "unity_anim_clip_settings"
_METADATA = "unity_anim_clip_metadata"
BLENDSHAPE_TO_UNITY = 100.0
BLENDSHAPE_FROM_UNITY = 1.0 / BLENDSHAPE_TO_UNITY
BLENDSHAPE_PATHS = 'unity_anim_clip_blendshape_paths'
MOTION_CHANNELS = {'MotionT': 'xyz', 'MotionQ': 'wxyz'}
MOTION_PATHS = frozenset(f'["unity_anim_{prefix}"]' for prefix in MOTION_CHANNELS)
_MOTION_ATTRIBUTES = frozenset(f'{prefix}.{axis}' for prefix, axes in MOTION_CHANNELS.items() for axis in axes)
_EVENTS = "unity_anim_clip_events"
PASSTHROUGH_FLOATS = "unity_anim_clip_passthrough_floats"
_PASSTHROUGH_TRANSFORMS = "unity_anim_clip_passthrough_transforms"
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


_SLOT_BINDINGS = 'dotanim_slot_bindings'
_SLOT_METADATA = 'dotanim_slot_clip_metadata'


def _binding_value(action, slot, key, *, cached_only=False):
    handle = slot_binding_key(action, slot)
    bindings = action.get(_SLOT_BINDINGS, {})
    if handle and handle in bindings:
        return bindings[handle].get(key)
    if has_multiple_object_slots(action, cached_only=cached_only) or (handle and len(bindings)):
        return None
    return action.get(key)


def _set_binding_value(action, slot, key, value):
    handle = slot_binding_key(action, slot)
    multiple = has_multiple_object_slots(action)
    if not handle and multiple:
        raise ValueError(Message('Select an Action slot'))
    if not handle and hasattr(action, 'slots'):
        handle = next((str(s.handle) for s in action.slots if s.target_id_type == 'OBJECT'), '')
    if handle:
        if _SLOT_BINDINGS not in action:
            action[_SLOT_BINDINGS] = {}
        bindings = action[_SLOT_BINDINGS]
        if handle not in bindings:
            bindings[handle] = {}
        if multiple and key == SKIPPED_SECTIONS_KEY and (legacy := action.get(key)):
            # A slot added to a legacy Action must preserve the other slots' protection.
            for other in action.slots:
                other_handle = slot_binding_key(action, other)
                if other.target_id_type != 'OBJECT' or other_handle == handle:
                    continue
                if other_handle not in bindings:
                    bindings[other_handle] = {}
                if key not in bindings[other_handle]:
                    bindings[other_handle][key] = list(legacy)
        if value is None:
            bindings[handle].pop(key, None)
        else:
            bindings[handle][key] = value
    if multiple or value is None:
        action.pop(key, None)
    else:
        action[key] = value


# The dotanim_studio_is_* keys protect originals when opening .blend files from other editions.
def is_derived_action(action):
    return ('dotanim_backup_source' in action or 'unity_anim_root_preview_source' in action or
            any(action.get(key) for key in ('dotanim_is_backup', 'dotanim_is_preview',
                                             'dotanim_studio_is_backup', 'dotanim_studio_is_preview')))


def get_source_path(action: bpy.types.Action, slot=None, *, cached_only=False) -> Path | None:
    raw = _binding_value(action, slot, SOURCE_PATH_KEY, cached_only=cached_only)
    if isinstance(raw, str) and raw and '\0' not in raw:
        path = Path(raw)
        if path.suffix.casefold() == '.anim':
            return path
    return None


def set_source_path(action: bpy.types.Action, path: Path, slot=None) -> None:
    if get_source_path(action, slot) != path:
        set_sync_stamp(action, None, slot)
    _set_binding_value(action, slot, SOURCE_PATH_KEY, str(path))
    if get_source_path(action, slot) is not None:
        set_linked_action_name(action, action.name, slot)


def get_linked_action_name(action: bpy.types.Action, slot=None) -> str | None:
    name = _binding_value(action, slot, LINKED_ACTION_NAME_KEY)
    return name if isinstance(name, str) and name else None


def set_linked_action_name(action: bpy.types.Action, name: str | None, slot=None) -> None:
    _set_binding_value(action, slot, LINKED_ACTION_NAME_KEY, name)


def is_copied_or_renamed_action(action: bpy.types.Action, slot=None) -> bool:
    linked = get_linked_action_name(action, slot)
    if linked is not None and linked != action.name:
        return True
    source = get_source_path(action, slot)
    if source is None:
        return False
    return any(
        get_source_path(other, other_slot) == source
        for other in bpy.data.actions if other != action
        for other_slot in (None, *(s for s in getattr(other, 'slots', ()) if s.target_id_type == 'OBJECT'))
    )


def _clip_metadata(action, slot):
    handle = slot_binding_key(action, slot)
    metadata = action.get(_SLOT_METADATA, {})
    if has_multiple_object_slots(action):
        return metadata.get(handle, {})
    return action.get(_METADATA, metadata.get(handle, {}))


def _schema_version(meta):
    try:
        return int(meta.get('schema_version', 0)) if hasattr(meta, 'get') else 0
    except (TypeError, ValueError, OverflowError):
        return 0


def read_clip_metadata_schema_version(action: bpy.types.Action, slot=None) -> int:
    current = _schema_version(_clip_metadata(action, slot))
    # A newer writer may only have updated the whole-Action compatibility record.
    legacy = _schema_version(action.get(_METADATA))
    scoped = action.get(_SLOT_METADATA, {}).get(slot_binding_key(action, slot))
    latest = max(legacy, _schema_version(scoped))
    return max(current, latest) if latest > CLIP_METADATA_SCHEMA_VERSION else current


def ensure_clip_metadata_version(action, slot):
    handle = slot_binding_key(action, slot)
    if handle:
        if _SLOT_METADATA not in action:
            action[_SLOT_METADATA] = {}
        metadata = action[_SLOT_METADATA]
        if handle not in metadata:
            existing = _clip_metadata(action, slot)
            metadata[handle] = existing.to_dict() if hasattr(existing, 'to_dict') else dict(existing)
        if 'schema_version' not in metadata[handle]:
            metadata[handle]['schema_version'] = CLIP_METADATA_SCHEMA_VERSION
    if not has_multiple_object_slots(action):
        if _METADATA not in action:
            action[_METADATA] = {}
        if 'schema_version' not in action[_METADATA]:
            action[_METADATA]['schema_version'] = CLIP_METADATA_SCHEMA_VERSION


def get_sync_stamp(action: bpy.types.Action, slot=None) -> SyncStamp | None:
    data = _binding_value(action, slot, SYNC_STAMP_KEY)
    if not hasattr(data, 'get'):
        return None
    try:
        path, digest = data['source_path'], data['sha256']
        if (not isinstance(path, str) or not path or not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)):
            return None
        return SyncStamp(path, int(data['mtime_ns']), int(data['size']), digest)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def set_sync_stamp(action: bpy.types.Action, stamp: SyncStamp | None, slot=None) -> None:
    # Older Blender IDProperties only store 32-bit integers.
    value = None if stamp is None else dict(source_path=stamp.source_path, mtime_ns=str(stamp.mtime_ns),
                                            size=str(stamp.size), sha256=stamp.sha256)
    _set_binding_value(action, slot, SYNC_STAMP_KEY, value)
    if stamp is not None:
        set_linked_action_name(action, action.name, slot)


def set_skipped_sections(action: bpy.types.Action, sections: Iterable[str], slot=None) -> None:
    _set_binding_value(action, slot, SKIPPED_SECTIONS_KEY, list(sections) or None)


def get_skipped_sections(action: bpy.types.Action, slot=None) -> tuple[str, ...]:
    skipped = _binding_value(action, slot, SKIPPED_SECTIONS_KEY)
    if skipped is None and not has_multiple_object_slots(action):
        skipped = action.get(SKIPPED_SECTIONS_KEY)
    return tuple(skipped or ())


def _warn_passthrough(key):
    logging.getLogger(__name__).warning(bpy.app.translations.pgettext_rpt('Skipped malformed passthrough data in {key}', CONTEXT).format(key=key))


def _json_rows(action: bpy.types.Action, key: str, *, warn=False) -> list[dict]:
    try:
        rows = json.loads(action.get(key, '[]'))
    except (ValueError, TypeError, RecursionError):
        rows = None
    if warn and (not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows)):
        _warn_passthrough(key)
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _finite_number(value: object) -> float | None:
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        try:
            return float(value) if isfinite(value) else None
        except OverflowError:
            pass
    return None


def read_clip_sample_rate(action: bpy.types.Action) -> float | None:
    """Return the stored clip rate when it describes a valid timebase."""
    rate = _finite_number(action.get(CLIP_SAMPLE_RATE_KEY))
    return rate if rate is not None and rate > 0 else None


def _inspector_events(action: bpy.types.Action) -> tuple[AnimEvent, ...]:
    events = []
    defaults = asdict(AnimEvent())
    for row in _json_rows(action, _EVENTS):
        if _finite_number(row.get('time')) is None:
            continue
        values = {}
        for key, default in defaults.items():
            value = row.get(key, default)
            if isinstance(default, float):
                value = _finite_number(value)
            if type(value) is type(default):
                values[key] = value
        events.append(AnimEvent(**values))
    return tuple(events)


def read_clip_inspector_meta(
    action: bpy.types.Action,
) -> tuple[str, float | None, bool, tuple[AnimEvent, ...], tuple[str, ...], tuple[str, ...]]:
    """Read inspector metadata from Actions saved by current or earlier releases."""
    kind = export_clip_type(action, None).value
    settings = action.get(_SETTINGS)
    loop = settings.get('loop_time') if hasattr(settings, 'get') else None
    transforms = dict.fromkeys(row['path'] for row in _json_rows(action, _PASSTHROUGH_TRANSFORMS)
                              if isinstance(row.get('path'), str))
    shapes = {}
    for row in _json_rows(action, PASSTHROUGH_FLOATS):
        path, attr = row.get('path'), row.get('attribute')
        script = row.get('script', '{fileID: 0}')
        if not all(isinstance(value, str) for value in (path, attr, script)):
            continue
        class_id = row.get('class_id')
        if is_blendshape_float_track(FloatTrack(path, attr, class_id, script=script)):
            shapes[attr.removeprefix('blendShape.')] = None
        elif class_id == 4 and attr in TRANSFORM_FLOAT_ATTRS and is_empty_script_ref(script):
            transforms[path] = None
    return (
        kind, read_clip_sample_rate(action), loop in (True, 1),
        _inspector_events(action), tuple(shapes), tuple(transforms),
    )


def export_clip_type(
    action: bpy.types.Action | None, settings: bpy.types.PropertyGroup | None,
    *, override: str | None = None,
) -> ClipType:
    """Resolve the rig's clip type override or use the Action's saved type."""
    selection = override if override is not None else getattr(settings, 'export_clip_type', 'AUTO')
    if selection == 'AUTO':
        raw_type = (
            action.get(CLIP_TYPE_KEY, ClipType.GENERIC.value)
            if action is not None
            else ClipType.GENERIC.value
        )
    else:
        raw_type = selection.lower()
    try:
        return ClipType(raw_type)
    except ValueError:
        return ClipType.GENERIC


def export_origin(action: bpy.types.Action, frame_start: float) -> float:
    return float(action.get(CLIP_FRAME_START_KEY, frame_start))


def clip_timing_range(action: bpy.types.Action) -> tuple[float, float] | None:
    """Recover the source time span of a keyless imported Action."""
    settings = action.get(_SETTINGS, {})
    rate = read_clip_sample_rate(action)
    origin = _finite_number(action.get(CLIP_FRAME_START_KEY, 1.0))
    if rate is None or origin is None:
        return None
    times = [settings.get('start_time', 0.0), settings.get('stop_time')] if hasattr(settings, 'get') else [0.0]
    times.extend(row.get('time') for row in _json_rows(action, _EVENTS))
    times = [value for t in times if (value := _finite_number(t)) is not None]
    return (origin + min(times) * rate, origin + max(times) * rate) if times else None


def store_clip_metadata(
    action: bpy.types.Action,
    clip: AnimClipIR,
    *,
    slot=None,
    exclude_float_ids: set[int] | None = None,
    passthrough_transforms: list[TransformTrack | FloatTrack] | None = None,
) -> None:
    source_max_time = max(
        (key.time for keys in iter_keyframe_channels(clip) for key in keys),
        default=None,
    )
    clip_metadata: dict[str, object] = {
        'schema_version': CLIP_METADATA_SCHEMA_VERSION,
        'wrap_mode': clip.wrap_mode,
        'use_high_quality_curve': clip.use_high_quality_curve,
        'bounds': asdict(clip.bounds),
        'has_motion_float_curves': clip.has_motion_float_curves,
        'motion_infinity': {
            track.attribute: (track.pre_infinity, track.post_infinity)
            for track in clip.float_tracks
            if _is_motion_track(track)
        },
    }
    if is_valid_document_file_id(clip.document_file_id):
        clip_metadata['document_file_id'] = clip.document_file_id
    if source_max_time is not None:
        clip_metadata['source_max_time'] = float(source_max_time)
    handle = slot_binding_key(action, slot)
    if handle:
        if _SLOT_METADATA not in action:
            action[_SLOT_METADATA] = {}
        action[_SLOT_METADATA][handle] = clip_metadata
    if not has_multiple_object_slots(action):
        action[_METADATA] = clip_metadata
    action.update_tag()
    mark_action_dirty(action, slot)
    action[_SETTINGS] = asdict(clip.settings)
    action[_EVENTS] = json.dumps([asdict(event) for event in clip.events])
    set_skipped_sections(action, clip.unsupported_sections, slot)
    passthrough = [
        track
        for track in clip.float_tracks
        if (exclude_float_ids is None or id(track) not in exclude_float_ids)
        and (
            exclude_float_ids is not None
            or not is_humanoid_float_track(track)
            or (
                clip.clip_type is not ClipType.HUMANOID
                and track.attribute.startswith(('MotionT.', 'MotionQ.'))
            )
        )
        and (exclude_float_ids is not None or not is_blendshape_float_track(track))
    ]
    # Unclaimed scalar transforms stay in passthrough above, retaining their original Unity binding.
    vectors = [track for track in passthrough_transforms or () if isinstance(track, TransformTrack)]
    has_passthrough = any(track.keyframes for track in passthrough) or any(
        keys for track in vectors
        for channels in (track.position, track.rotation, track.euler, track.scale)
        for keys in (channels or ())
    )
    if not (clip.events or has_passthrough) and not any(
        not curve.is_empty
        for slot in iter_action_slots(action)
        for curve in iter_slot_fcurves(action, slot)
    ):
        raise ValueError(Message('The clip has no usable curves, events or passthrough tracks'))
    if passthrough:
        action[PASSTHROUGH_FLOATS] = json.dumps([asdict(track) for track in passthrough])
    elif PASSTHROUGH_FLOATS in action:
        del action[PASSTHROUGH_FLOATS]
    if vectors:
        action[_PASSTHROUGH_TRANSFORMS] = json.dumps([asdict(track) for track in vectors])
    elif _PASSTHROUGH_TRANSFORMS in action:
        del action[_PASSTHROUGH_TRANSFORMS]


def _is_motion_track(track: FloatTrack) -> bool:
    return track.attribute in _MOTION_ATTRIBUTES and is_humanoid_float_track(track)


def restore_clip_metadata(
    action: bpy.types.Action,
    clip: AnimClipIR,
    *,
    slot=None,
    armature: bpy.types.Object | None = None,
    frame_start: float = 1.0,
    include_transforms: bool = True,
    include_blendshapes: bool = True,
    include_ik_goals: bool = True,
    solved_ik_goals: Iterable[str] = (),
    encoded_motion: Iterable[str] = (),
    reencoded_motion: Iterable[str] = (),
    include_tdof: bool = True,
    goal_source_rate: float | None = None,
) -> None:
    clip.events = list(_inspector_events(action))
    if include_transforms:
        _restore_transforms(action, clip)
    _restore_floats(action, clip, include_transforms, include_blendshapes, include_ik_goals, set(solved_ik_goals),
                    include_tdof, goal_source_rate)
    _restore_settings(action, clip, set(encoded_motion).union(reencoded_motion), slot)


def _stored_keys(rows):
    if not isinstance(rows, list):
        raise ValueError
    keys = []
    for row in rows:
        if not isinstance(row, dict) or not {'time', 'value'} <= row.keys():
            raise ValueError
        for name, value in row.items():
            if name in ('tangent_mode', 'weighted_mode'):
                valid = type(value) is int
            elif name in ('in_slope', 'out_slope'):
                valid = type(value) in (float, int) and not isnan(value)
            else:
                valid = _finite_number(value) is not None
            if not valid:
                raise ValueError
        keys.append(Keyframe(**row))
    return keys


def _stored_track(entry, *, transform):
    if not isinstance(entry.get('path'), str):
        raise ValueError
    if any(type(entry[name]) is not int for name in ('pre_infinity', 'post_infinity', 'rotation_order', 'flags', 'class_id')
           if name in entry):
        raise ValueError
    if not transform:
        if (not isinstance(entry.get('attribute'), str) or 'class_id' not in entry
                or not isinstance(entry.get('script', ''), str) or type(entry.get('is_int_curve', False)) is not bool):
            raise ValueError
        return FloatTrack(**(entry | {'keyframes': _stored_keys(entry['keyframes'])}))
    for name, width in (('position', 3), ('scale', 3), ('euler', 3), ('rotation', 4)):
        if (channels := entry.get(name)) is not None:
            if not isinstance(channels, list) or len(channels) != width:
                raise ValueError
            entry[name] = tuple(_stored_keys(keys) for keys in channels)
    meta = entry.get('section_meta', {})
    if not isinstance(meta, dict) or not all(isinstance(v, list) and len(v) == 3 and all(type(i) is int for i in v)
                                             for v in meta.values()):
        raise ValueError
    entry['section_meta'] = {name: tuple(v) for name, v in meta.items()}
    return TransformTrack(**entry)


def _stored_tracks(action, key, *, transform=False):
    for entry in _json_rows(action, key, warn=True):
        try:
            yield _stored_track(entry, transform=transform)
        except (KeyError, TypeError, ValueError, OverflowError):
            _warn_passthrough(key)


def _restore_transforms(action: bpy.types.Action, clip: AnimClipIR) -> None:
    if bindings := action.get(CONFLICTING_BONE_PATHS):
        try:
            paths = json.loads(bindings)
            if not isinstance(paths, dict) or not all(isinstance(v, str) for v in paths.values()):
                raise ValueError
        except (ValueError, TypeError, RecursionError):
            _warn_passthrough(CONFLICTING_BONE_PATHS)
        else:
            for track in clip.transform_tracks:
                track.path = paths.get(track.path, track.path)
    by_path = {track.path: track for track in clip.transform_tracks}
    for track in _stored_tracks(action, _PASSTHROUGH_TRANSFORMS, transform=True):
        if (existing := by_path.get(track.path)) is None:
            clip.transform_tracks.append(track)
            by_path[track.path] = track
        elif not (existing.scale and any(existing.scale)) and track.scale:
            existing.scale = track.scale
            if 'scale' in track.section_meta:
                existing.section_meta['scale'] = track.section_meta['scale']


def _restore_floats(action, clip, include_transforms, include_blendshapes, include_ik_goals, solved_ik_goals,
                    include_tdof, goal_source_rate):
    def binding(track):
        script = '{fileID: 0}' if is_empty_script_ref(track.script) else track.script
        return track.path, track.attribute, track.class_id, script

    existing = {binding(t) for t in clip.float_tracks}
    for track in _stored_tracks(action, PASSTHROUGH_FLOATS):
        key = binding(track)
        if key in existing or (not include_transforms and track.class_id == 4 and track.attribute in TRANSFORM_FLOAT_ATTRS):
            continue
        if not include_blendshapes and is_blendshape_float_track(track):
            continue
        if is_humanoid_float_track(track):
            if not include_tdof and track.attribute in TDOF_CHANNELS:
                continue
            if track.attribute in IK_GOAL_ATTRS:
                if not include_ik_goals or track.attribute[:-3] in solved_ik_goals:
                    continue
                if goal_source_rate and goal_source_rate != clip.sample_rate:
                    factor = goal_source_rate / clip.sample_rate
                    for point in track.keyframes:
                        point.time *= factor
                        point.in_slope /= factor
                        point.out_slope /= factor
        existing.add(key)
        clip.float_tracks.append(track)


def _restore_settings(action: bpy.types.Action, clip: AnimClipIR, encoded_motion: Iterable[str], slot=None) -> None:
    metadata = _clip_metadata(action, slot)
    if is_valid_document_file_id(file_id := metadata.get('document_file_id')):
        clip.document_file_id = file_id
    clip.wrap_mode = int(metadata.get('wrap_mode', clip.wrap_mode))
    clip.use_high_quality_curve = bool(
        metadata.get('use_high_quality_curve', clip.use_high_quality_curve)
    )
    if bounds := metadata.get('bounds'):
        clip.bounds = ClipBounds(center=tuple(bounds['center']), extent=tuple(bounds['extent']))
    clip.has_motion_float_curves = bool(
        metadata.get('has_motion_float_curves', clip.has_motion_float_curves)
    )
    if clip.clip_type is ClipType.HUMANOID:
        motion_infinity = metadata.get('motion_infinity', {})
        for track in clip.float_tracks:
            if not track.keyframes or not _is_motion_track(track):
                continue
            clip.has_motion_float_curves = True
            infinity = motion_infinity.get(track.attribute)
            if infinity is not None and track.attribute not in encoded_motion:
                track.pre_infinity, track.post_infinity = infinity
    defaults = asdict(ClipSettings())
    stored = action.get(_SETTINGS, {})
    values = {name: type(default)(stored.get(name, default)) for name, default in defaults.items()}
    latest = max(
        (key.time for keys in iter_keyframe_channels(clip) for key in keys),
        default=values['stop_time'],
    )
    baseline = max(values['stop_time'], float(metadata.get('source_max_time', values['stop_time'])))
    if 'stop_time' not in stored or latest > baseline + 1e-6:
        values['stop_time'] = latest
    clip.settings = ClipSettings(**values)
