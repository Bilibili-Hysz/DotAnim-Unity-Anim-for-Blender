# SPDX-License-Identifier: GPL-3.0-or-later
"""Persist Unity clip settings, events and unmatched tracks on an Action.

Keep the unity_anim_* property keys for compatibility with older .blend files.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from math import isfinite
from pathlib import Path

import bpy

from ..core.codec.yaml_bindings import is_blendshape_float_track, is_empty_script_ref, is_humanoid_float_track
from ..core.ir import (
    AnimClipIR, AnimEvent, ClipBounds, ClipSettings, ClipType, FloatTrack, Keyframe, TransformTrack,
    is_valid_document_file_id, iter_keyframe_channels,
)
from ..core.diagnostics import Message
from ..platform.action_io import iter_action_slots, iter_slot_fcurves

IK_GOAL_ATTRS: frozenset[str] = frozenset(
    f"{goal}{kind}.{axis}"
    for goal in ("LeftFoot", "RightFoot", "LeftHand", "RightHand")
    for kind, axes in (("T", "xyz"), ("Q", "xyzw"))
    for axis in axes
)

CLIP_TYPE_KEY = "unity_anim_clip_type"
CLIP_SAMPLE_RATE_KEY = "unity_anim_clip_fps"
CLIP_FRAME_START_KEY = "unity_anim_clip_frame_start"
SOURCE_PATH_KEY = 'dotanim_source_path'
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


def get_source_path(action: bpy.types.Action) -> Path | None:
    raw = action.get(SOURCE_PATH_KEY)
    if isinstance(raw, str) and raw and '\0' not in raw:
        path = Path(raw)
        if path.suffix.casefold() == '.anim':
            return path
    return None


def set_source_path(action: bpy.types.Action, path: Path) -> None:
    action[SOURCE_PATH_KEY] = str(path)


def _json_rows(action: bpy.types.Action, key: str) -> list[dict]:
    try:
        rows = json.loads(action.get(key, '[]'))
    except (ValueError, TypeError, RecursionError):
        return []
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _finite_number(value: object) -> float | None:
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        try:
            return float(value) if isfinite(value) else None
        except OverflowError:
            pass
    return None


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
    rate = _finite_number(action.get(CLIP_SAMPLE_RATE_KEY))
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
        kind, rate if rate and rate > 0 else None, loop in (True, 1),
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


def store_clip_metadata(
    action: bpy.types.Action,
    clip: AnimClipIR,
    *,
    exclude_float_ids: set[int] | None = None,
    passthrough_transforms: list[TransformTrack] | None = None,
) -> None:
    source_max_time = max(
        (key.time for keys in iter_keyframe_channels(clip) for key in keys),
        default=None,
    )
    clip_metadata: dict[str, object] = {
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
    action[_METADATA] = clip_metadata
    action[_SETTINGS] = asdict(clip.settings)
    action[_EVENTS] = json.dumps([asdict(event) for event in clip.events])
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
    has_passthrough = any(track.keyframes for track in passthrough) or any(
        keys for track in (passthrough_transforms or ())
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
    if passthrough_transforms:
        action[_PASSTHROUGH_TRANSFORMS] = json.dumps([asdict(track) for track in passthrough_transforms])
    elif _PASSTHROUGH_TRANSFORMS in action:
        del action[_PASSTHROUGH_TRANSFORMS]


def _is_motion_track(track: FloatTrack) -> bool:
    return track.attribute in _MOTION_ATTRIBUTES and is_humanoid_float_track(track)


def restore_clip_metadata(
    action: bpy.types.Action,
    clip: AnimClipIR,
    *,
    include_transforms: bool = True,
    include_blendshapes: bool = True,
    include_ik_goals: bool = True,
) -> None:
    _restore_events(action, clip)
    if include_transforms:
        _restore_transforms(action, clip)
    _restore_floats(action, clip, include_transforms, include_blendshapes, include_ik_goals)
    _restore_settings(action, clip)


def _restore_events(action: bpy.types.Action, clip: AnimClipIR) -> None:
    clip.events = [AnimEvent(**entry) for entry in json.loads(action.get(_EVENTS, '[]'))]


def _restore_transforms(action: bpy.types.Action, clip: AnimClipIR) -> None:
    if raw_transforms := action.get(_PASSTHROUGH_TRANSFORMS, ''):
        by_path = {track.path: track for track in clip.transform_tracks}
        for entry in json.loads(raw_transforms):
            existing = by_path.get(entry['path'])
            if existing is not None:
                if not (existing.scale and any(existing.scale)) and entry['scale']:
                    existing.scale = tuple([Keyframe(**key) for key in keys] for keys in entry['scale'])
                    stored_meta = entry['section_meta'].get('scale')
                    if stored_meta is not None:
                        existing.section_meta['scale'] = tuple(stored_meta)
                continue
            for field in ('position', 'rotation', 'euler', 'scale'):
                if (channels := entry[field]) is not None:
                    entry[field] = tuple([Keyframe(**key) for key in keys] for keys in channels)
            entry['section_meta'] = {field: tuple(meta) for field, meta in entry['section_meta'].items()}
            track = TransformTrack(**entry)
            clip.transform_tracks.append(track)
            by_path[track.path] = track


def _restore_floats(
    action: bpy.types.Action,
    clip: AnimClipIR,
    include_transforms: bool,
    include_blendshapes: bool,
    include_ik_goals: bool,
) -> None:
    if raw_floats := action.get(PASSTHROUGH_FLOATS, ''):
        def _script_key(script: str) -> str:
            return '{fileID: 0}' if is_empty_script_ref(script) else script

        existing = {
            (t.path, t.attribute, t.class_id, _script_key(t.script)): index
            for index, t in enumerate(clip.float_tracks)
        }
        for entry in json.loads(raw_floats):
            key = (
                entry['path'],
                entry['attribute'],
                entry['class_id'],
                _script_key(entry.get('script', '{fileID: 0}')),
            )
            if not include_transforms and key[2] == 4 and key[1] in TRANSFORM_FLOAT_ATTRS:
                continue
            entry['keyframes'] = [Keyframe(**keyframe) for keyframe in entry.get('keyframes', ())]
            track = FloatTrack(**entry)
            if not include_blendshapes and is_blendshape_float_track(track):
                continue
            if not include_ik_goals and is_humanoid_float_track(track) and track.attribute in IK_GOAL_ATTRS:
                continue
            if key not in existing:
                existing[key] = len(clip.float_tracks)
                clip.float_tracks.append(track)
            elif clip.clip_type is ClipType.HUMANOID and is_humanoid_float_track(track):
                # Preserve authored tracks that the rig could not represent, even if
                # export derives defaults for the same Humanoid binding.
                clip.float_tracks[existing[key]] = track


def _restore_settings(action: bpy.types.Action, clip: AnimClipIR) -> None:
    metadata = action.get(_METADATA, {})
    file_id = metadata.get('document_file_id')
    if is_valid_document_file_id(file_id):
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
            if infinity is not None:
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
