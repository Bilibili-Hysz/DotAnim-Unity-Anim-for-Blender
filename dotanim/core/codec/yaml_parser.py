# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Streaming reader for the runtime fields of Unity YAML AnimationClips.

Each merged transform path takes its shared curve metadata from the first
transform curve encountered for that path.
"""

from collections.abc import Iterable
from io import StringIO
from math import isfinite
from os import PathLike
from pathlib import Path
from warnings import warn

from ..diagnostics import Message
from ..ir import AnimClipIR, AnimEvent, ClipSettings, ClipType, FloatTrack, Keyframe, TransformTrack
from .yaml_bindings import binding_hash, float_binding, is_humanoid_float_track, script_binding_key
from .yaml_lexer import (
    CLIP_FIELDS,
    CURVE_FIELDS,
    EVENT_FIELDS,
    RAW_REFERENCE_FIELDS,
    SETTINGS_FIELDS,
    TRANSFORM_SECTIONS,
    Lines,
    mapping,
    parse_bool,
    parse_float,
    parse_string,
    parse_vector,
    plain_scalar,
    sequence,
)

DEFAULT_MAX_ANIM_BYTES = 256 * 1024 * 1024
_TRACK_FIELDS = {"attribute": "attribute", "classID": "class_id", "flags": "flags"}
_KEY_NUMBERS = ("value", "inSlope", "outSlope", "inWeight", "outWeight")
_HEADER_SCAN_LIMIT = 512 * 1024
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
        value = parse_bool(text)
    elif isinstance(current, int):
        value = _int(text)
    elif isinstance(current, float):
        value = _timing_float(text, attribute) if attribute in _TIMING_FIELDS else parse_float(text)
    else:
        value = parse_string(text)
    setattr(target, attribute, value)


def _read_keys(lines: Lines, curve_indent: int, axes: str, components: tuple[list[Keyframe], ...]) -> None:
    for key_indent, first in sequence(lines, curve_indent):
        fields = dict(mapping(lines, key_indent, first))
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
                    values = parse_vector(fields[key], axes)
                else:
                    values = (parse_float(fields[key]),) * len(axes)
                numbers.append(values)
            for channel, values in zip(components, zip(*numbers, strict=True), strict=True):
                value, in_slope, out_slope, in_weight, out_weight = values
                channel.append(Keyframe(
                    time, _finite_key_value(value), in_slope, out_slope, tangent, weighted, in_weight, out_weight,
                ))


def _read_tracks(lines: Lines, indent: int, section: str, clip: AnimClipIR,
                 transforms: dict[str, TransformTrack]) -> None:
    attribute, axes = TRANSFORM_SECTIONS.get(section, ("", ""))
    for item_indent, first in sequence(lines, indent):
        track = TransformTrack("") if axes else FloatTrack("", "")
        components: tuple[list[Keyframe], ...] = tuple([] for _ in range(len(axes) or 1))
        for key, value in mapping(lines, item_indent, first):
            if key == "curve" and not plain_scalar(value):
                if lines.current is None or lines.current[0] <= item_indent:
                    continue
                curve_indent = lines.current[0]
                for curve_key, curve_value in mapping(lines, curve_indent):
                    if curve_key == "m_Curve" and not plain_scalar(curve_value):
                        _read_keys(lines, curve_indent, axes, components)
                    elif curve_key in CURVE_FIELDS:
                        _assign(track, CURVE_FIELDS[curve_key], curve_value)
            elif key == "script" and not plain_scalar(value):
                if lines.current is not None and lines.current[0] > item_indent:
                    entries = [f"{k}: {v}" for k, v in mapping(lines, lines.current[0])]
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


def _read_integer_bindings(lines: Lines, indent: int) -> set[_BindingKey]:
    bindings = set()
    for name, value in mapping(lines, indent):
        if name != 'genericBindings' or plain_scalar(value):
            continue
        for depth, first in sequence(lines, indent):
            fields = {}
            for field, scalar in mapping(lines, depth, first):
                if field == 'script' and not plain_scalar(scalar):
                    if lines.current is not None and lines.current[0] > depth:
                        entries = mapping(lines, lines.current[0])
                        scalar = '{' + ', '.join(f'{key}: {val}' for key, val in entries) + '}'
                fields[field] = scalar
            if not parse_bool(fields.get('isIntCurve', '0')) or parse_bool(fields.get('isPPtrCurve', '0')):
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


def _read_clip(lines: Lines, indent: int) -> AnimClipIR:
    clip = AnimClipIR("")
    transforms: dict[str, TransformTrack] = {}
    unsupported = []
    integer_bindings: set[_BindingKey] = set()
    legacy = False
    for key, value in mapping(lines, indent):
        if key in CLIP_FIELDS:
            _assign(clip, CLIP_FIELDS[key], value)
        elif key == "serializedVersion":
            try:
                version = _int(value)
            except ValueError as error:
                raise ValueError(Message('Unity AnimationClip serializedVersion must be an integer, got {value!r}',
                                         value=plain_scalar(value))) from error
            if version in (6, 7, 8):
                clip.yaml_version = version
            else:
                warn(
                    Message('Unknown Unity AnimationClip serializedVersion {version}. Defaulting to 7.', version=version),
                    stacklevel=4,
                )
                clip.yaml_version = 7
        elif key == "m_Legacy":
            legacy = parse_bool(value)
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
            for field, scalar in mapping(lines, lines.current[0]):
                if key == "m_Bounds" and field in ("m_Center", "m_Extent"):
                    horizontal, vertical, depth = parse_vector(scalar, "xyz")
                    setattr(clip.bounds, field[2:].lower(), (horizontal, vertical, depth))
                elif key == "m_AnimationClipSettings" and field in SETTINGS_FIELDS:
                    _assign(clip.settings, SETTINGS_FIELDS[field], scalar)
                    if field == 'm_StopTime':
                        clip.settings._preserve_zero_stop = clip.settings.stop_time == 0.
        elif key == "m_Events" and not plain_scalar(value):
            for event_indent, first in sequence(lines, indent):
                event = AnimEvent()
                for field, scalar in mapping(lines, event_indent, first):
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
    lines = Lines(source)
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


def parse_anim_file(path: str | PathLike[str], *, max_bytes: int | None = DEFAULT_MAX_ANIM_BYTES) -> AnimClipIR:
    """Stream a UTF-8 Unity .anim file, with no size check when max_bytes is None."""
    path = Path(path)
    if max_bytes is not None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        size = path.stat().st_size
        if size > max_bytes:
            raise ValueError(Message(
                "AnimationClip file exceeds the size limit ({size} > {limit} bytes)", size=size, limit=max_bytes,
            ))
    with path.open(encoding="utf-8-sig") as source:
        return _parse_lines(source)


def inspect_anim_header(path: str | PathLike[str]) -> tuple[str, str, float | None]:
    """Read a bounded AnimationClip metadata preview without parsing curve keys."""
    path = Path(path)
    with path.open('rb') as source:
        data = source.read(_HEADER_SCAN_LIMIT + 1)
    complete = len(data) <= _HEADER_SCAN_LIMIT
    lines = data[: _HEADER_SCAN_LIMIT].decode('utf-8-sig', errors='replace').splitlines()
    if not complete:
        lines.pop()
    name, rate, legacy, humanoid = path.stem, None, False, False
    in_clip, in_floats = False, False
    field_indent = float_item_indent = float_field_indent = None
    float_entry: dict[str, str | int] | None = None

    def flush_float_entry() -> None:
        nonlocal humanoid, float_entry
        if float_entry is not None:
            track = FloatTrack(
                path=str(float_entry.get('path', '')),
                attribute=str(float_entry.get('attribute', '')),
                class_id=int(float_entry.get('class_id', 0)),
                script=str(float_entry.get('script', '{fileID: 0}')),
            )
            humanoid |= is_humanoid_float_track(track)
            float_entry = None

    for line in lines:
        content = line.lstrip()
        if not content or content.startswith('#'):
            continue
        indent = len(line) - len(content)
        if indent == 0:
            if in_clip:
                complete = True
                break
            in_clip = content.startswith('AnimationClip:')
            continue
        if not in_clip:
            continue
        field_indent = indent if field_indent is None else field_indent
        if indent == field_indent and not content.startswith('-'):
            flush_float_entry()
            key, _, value = content.partition(':')
            value = value.strip()
            in_floats = key == 'm_FloatCurves'
            float_item_indent = float_field_indent = None
            if key == 'm_Name':
                name = parse_string(value)
            elif key == 'm_SampleRate':
                rate = parse_float(value)
            elif key == 'm_Legacy':
                legacy = parse_bool(value)
        elif in_floats:
            if (content == '-' or content.startswith('- ')) and (
                float_item_indent is None or indent == float_item_indent
            ):
                flush_float_entry()
                float_entry = {}
                float_item_indent = indent
                field = content[1:].lstrip()
                float_field_indent = indent + len(content) - len(field) if field else None
                content = field
            elif float_entry is None or indent <= float_item_indent:
                continue
            else:
                if float_field_indent is None:
                    float_field_indent = indent
                if indent != float_field_indent:
                    continue
            key, _, value = content.partition(':')
            value = value.strip()
            if key == 'attribute':
                float_entry['attribute'] = parse_string(value)
            elif key == 'path':
                float_entry['path'] = parse_string(value)
            elif key == 'classID':
                try:
                    float_entry['class_id'] = int(value)
                except ValueError:
                    pass
            elif key == 'script' and value:
                float_entry['script'] = value
    flush_float_entry()
    if not in_clip:
        raise ValueError('No AnimationClip mapping found in Unity YAML')
    if legacy:
        kind = 'Legacy'
    elif humanoid:
        kind = 'Humanoid'
    else:
        kind = 'Generic' if complete else 'Type pending import'
    return name, kind, rate
