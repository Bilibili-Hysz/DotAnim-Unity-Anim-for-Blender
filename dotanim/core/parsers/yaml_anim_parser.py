# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Streaming reader for the runtime fields of Unity YAML AnimationClips.

Each merged transform path takes its shared curve metadata from the first
transform curve encountered for that path.
"""

from collections.abc import Iterable
from io import StringIO
from math import isfinite
from os import PathLike

from .._yaml_anim import (
    CLIP_FIELDS,
    CURVE_FIELDS,
    EVENT_FIELDS,
    RAW_REFERENCE_FIELDS,
    SETTINGS_FIELDS,
    TRANSFORM_SECTIONS,
    Lines as _Lines,
    mapping as _mapping,
    parse_bool as _bool,
    parse_float,
    parse_string,
    parse_vector as _vector,
    plain_scalar,
    sequence as _sequence,
)
from ..i18n_catalog import Message
from ..ir import AnimClipIR, AnimEvent, ClipSettings, ClipType, FloatTrack, Keyframe, TransformTrack
from .._yaml_bindings import binding_hash, float_binding, is_humanoid_float_track, script_binding_key

_TRACK_FIELDS = {"attribute": "attribute", "classID": "class_id", "flags": "flags"}
_KEY_NUMBERS = ("value", "inSlope", "outSlope", "inWeight", "outWeight")
_TIMING_FIELDS = {"sample_rate", "start_time", "stop_time", "time"}


def _timing_float(text: str, field: str) -> float:
    value = parse_float(text)
    if not isfinite(value):
        raise ValueError(Message('Animation timing must be finite ({field})', field=field))
    return value


def _int(text: str) -> int:
    return int(plain_scalar(text))


def _finite_key_value(value: float) -> float:
    if not isfinite(value):
        raise ValueError(Message('Animation keyframe values must be finite'))
    return value


def _assign(target: AnimClipIR | AnimEvent | ClipSettings | FloatTrack | TransformTrack,
            attribute: str, text: str) -> None:
    current = getattr(target, attribute)
    if attribute in RAW_REFERENCE_FIELDS:
        value = text
    elif isinstance(current, bool):
        value = _bool(text)
    elif isinstance(current, int):
        value = _int(text)
    elif isinstance(current, float):
        value = _timing_float(text, attribute) if attribute in _TIMING_FIELDS else parse_float(text)
    else:
        value = parse_string(text)
    setattr(target, attribute, value)


def _read_keys(lines: _Lines, curve_indent: int, axes: str, components: tuple[list[Keyframe], ...]) -> None:
    for key_indent, first in _sequence(lines, curve_indent):
        fields = dict(_mapping(lines, key_indent, first))
        if "time" not in fields or "value" not in fields:
            raise ValueError("Unity keyframes require time and value")
        time = _timing_float(fields["time"], 'time')
        tangent = _int(fields.get("tangentMode", "0"))
        weighted = _int(fields.get("weightedMode", "0"))
        if not axes:
            value, in_slope, out_slope = (parse_float(fields.get(key, "0")) for key in _KEY_NUMBERS[:3])
            in_weight = parse_float(fields["inWeight"]) if "inWeight" in fields else 1.0 / 3.0
            out_weight = parse_float(fields["outWeight"]) if "outWeight" in fields else 1.0 / 3.0
            components[0].append(Keyframe(
                time, _finite_key_value(value), in_slope, out_slope, tangent, weighted, in_weight, out_weight,
            ))
        else:
            numbers = []
            for index, key in enumerate(_KEY_NUMBERS):
                if key not in fields:
                    values = ((0.0 if index < 3 else 1.0 / 3.0),) * len(axes)
                elif fields[key].startswith("{"):
                    values = _vector(fields[key], axes)
                else:
                    values = (parse_float(fields[key]),) * len(axes)
                numbers.append(values)
            for channel, values in zip(components, zip(*numbers, strict=True), strict=True):
                value, in_slope, out_slope, in_weight, out_weight = values
                channel.append(Keyframe(
                    time, _finite_key_value(value), in_slope, out_slope, tangent, weighted, in_weight, out_weight,
                ))


def _read_tracks(lines: _Lines, indent: int, section: str, clip: AnimClipIR,
                 transforms: dict[str, TransformTrack]) -> None:
    attribute, axes = TRANSFORM_SECTIONS.get(section, ("", ""))
    for item_indent, first in _sequence(lines, indent):
        track = TransformTrack("") if axes else FloatTrack("", "")
        components: tuple[list[Keyframe], ...] = tuple([] for _ in range(len(axes) or 1))
        for key, value in _mapping(lines, item_indent, first):
            if key == "curve" and not plain_scalar(value):
                if lines.current is None or lines.current[0] <= item_indent:
                    continue
                curve_indent = lines.current[0]
                for curve_key, curve_value in _mapping(lines, curve_indent):
                    if curve_key == "m_Curve" and not plain_scalar(curve_value):
                        _read_keys(lines, curve_indent, axes, components)
                    elif curve_key in CURVE_FIELDS:
                        _assign(track, CURVE_FIELDS[curve_key], curve_value)
            elif key == "script" and not plain_scalar(value):
                if lines.current is not None and lines.current[0] > item_indent:
                    entries = [f"{k}: {v}" for k, v in _mapping(lines, lines.current[0])]
                    track.script = "{" + ", ".join(entries) + "}" if entries else "{fileID: 0}"
                else:
                    track.script = "{fileID: 0}"
            elif key == "script":
                track.script = plain_scalar(value) or "{fileID: 0}"
            elif key == "path" or (not axes and key in _TRACK_FIELDS):
                _assign(track, _TRACK_FIELDS.get(key, key), value)
        if isinstance(track, FloatTrack):
            track.keyframes = components[0]
            if not track.script.strip():
                track.script = "{fileID: 0}"
            clip.float_tracks.append(track)
        else:
            merged = transforms.setdefault(track.path, track)
            sec_meta = (track.pre_infinity, track.post_infinity, track.rotation_order)
            if merged is not track:
                if attribute == "euler" and merged.rotation_order != track.rotation_order:
                    prev_base = (merged.pre_infinity, merged.post_infinity, merged.rotation_order)
                    for prev_field in ("position", "rotation", "scale"):
                        if getattr(merged, prev_field) is not None and prev_field not in merged.section_meta:
                            merged.section_meta[prev_field] = prev_base
                    merged.rotation_order = track.rotation_order
                base_meta = (merged.pre_infinity, merged.post_infinity, merged.rotation_order)
                if sec_meta != base_meta:
                    merged.section_meta[attribute] = sec_meta
                else:
                    merged.section_meta.pop(attribute, None)
            setattr(merged, attribute, components)


_BindingKey = tuple[int, int, int, tuple[str, ...]]


def _read_integer_bindings(lines: _Lines, indent: int) -> set[_BindingKey]:
    bindings = set()
    for name, value in _mapping(lines, indent):
        if name != 'genericBindings' or plain_scalar(value):
            continue
        for depth, first in _sequence(lines, indent):
            fields = {}
            for field, scalar in _mapping(lines, depth, first):
                if field == 'script' and not plain_scalar(scalar):
                    if lines.current is not None and lines.current[0] > depth:
                        entries = _mapping(lines, lines.current[0])
                        scalar = '{' + ', '.join(f'{key}: {val}' for key, val in entries) + '}'
                fields[field] = scalar
            if not _bool(fields.get('isIntCurve', '0')) or _bool(fields.get('isPPtrCurve', '0')):
                continue
            if not {'path', 'attribute', 'typeID'}.issubset(fields):
                continue
            bindings.add((
                _int(fields['path']) & 0xFFFFFFFF,
                _int(fields['attribute']) & 0xFFFFFFFF,
                _int(fields['typeID']),
                script_binding_key(fields.get('script', '')),
            ))
    return bindings


def _read_clip(lines: _Lines, indent: int) -> AnimClipIR:
    clip = AnimClipIR("")
    transforms: dict[str, TransformTrack] = {}
    unsupported = []
    integer_bindings: set[_BindingKey] = set()
    legacy = False
    for key, value in _mapping(lines, indent):
        if key in CLIP_FIELDS:
            _assign(clip, CLIP_FIELDS[key], value)
        elif key == "serializedVersion":
            try:
                version = _int(value)
            except ValueError:
                continue
            if version in (6, 7, 8):
                clip.yaml_version = version
        elif key == "m_Legacy":
            legacy = _bool(value)
        elif key in TRANSFORM_SECTIONS or key == "m_FloatCurves":
            if not plain_scalar(value):
                _read_tracks(lines, indent, key, clip, transforms)
        elif key == 'm_ClipBindingConstant' and lines.current and lines.current[0] > indent:
            integer_bindings = _read_integer_bindings(lines, lines.current[0])
        elif key in ("m_PPtrCurves", "m_CompressedRotationCurves"):
            section = plain_scalar(value)
            populated = bool(section and ''.join(section.split()) not in ("[]", "{}"))
            if not section and lines.current is not None:
                depth, content = lines.current
                populated = depth >= indent and (content == '-' or content.startswith('- '))
            if populated and key not in unsupported:
                unsupported.append(key)
        elif key in ("m_Bounds", "m_AnimationClipSettings"):
            if lines.current is None or lines.current[0] <= indent:
                continue
            for field, scalar in _mapping(lines, lines.current[0]):
                if key == "m_Bounds" and field in ("m_Center", "m_Extent"):
                    horizontal, vertical, depth = _vector(scalar, "xyz")
                    setattr(clip.bounds, field[2:].lower(), (horizontal, vertical, depth))
                elif key == "m_AnimationClipSettings" and field in SETTINGS_FIELDS:
                    _assign(clip.settings, SETTINGS_FIELDS[field], scalar)
                    if field == 'm_StopTime':
                        clip.settings._preserve_zero_stop = clip.settings.stop_time == 0.
        elif key == "m_Events" and not plain_scalar(value):
            for event_indent, first in _sequence(lines, indent):
                event = AnimEvent()
                for field, scalar in _mapping(lines, event_indent, first):
                    if field in EVENT_FIELDS:
                        _assign(event, EVENT_FIELDS[field], scalar)
                clip.events.append(event)
    clip.transform_tracks.extend(transforms.values())
    for track in clip.float_tracks:
        attribute, class_id, _ = float_binding(track)
        binding = (binding_hash(track.path), attribute, class_id, script_binding_key(track.script))
        track.is_int_curve = binding in integer_bindings
    clip.unsupported_sections = tuple(unsupported)
    if legacy:
        clip.clip_type = ClipType.LEGACY
    elif any(is_humanoid_float_track(track) for track in clip.float_tracks):
        clip.clip_type = ClipType.HUMANOID
    return clip


def _parse_lines(source: Iterable[str]) -> AnimClipIR:
    lines = _Lines(source)
    while lines.current is not None:
        indent, content = lines.current
        lines.advance()
        if indent == 0 and content.startswith("AnimationClip:"):
            if lines.current is None or lines.current[0] == 0:
                return AnimClipIR("")
            return _read_clip(lines, lines.current[0])
    raise ValueError("No AnimationClip mapping found in Unity YAML")


def parse_anim_text(text: str) -> AnimClipIR:
    """Parse the first AnimationClip document in Unity YAML text."""
    return _parse_lines(StringIO(text.removeprefix("\ufeff"), newline=None))


def parse_anim_file(path: str | PathLike[str]) -> AnimClipIR:
    """Stream a UTF-8 Unity .anim file into the clip IR."""
    with open(path, encoding="utf-8-sig") as source:
        return _parse_lines(source)
