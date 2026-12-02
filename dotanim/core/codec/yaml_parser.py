# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Streaming reader for the runtime fields of Unity YAML AnimationClips.

Each merged transform path takes its shared curve metadata from the first
transform curve encountered for that path.
"""

from collections.abc import Iterable
from io import BufferedReader, RawIOBase, StringIO, TextIOWrapper
from math import isfinite, isnan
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
    regular_file_size,
    sequence,
    validate_byte_limit,
)

DEFAULT_MAX_ANIM_BYTES = 256 * 1024 * 1024
_TRACK_FIELDS = {"attribute": "attribute", "classID": "class_id", "flags": "flags"}
_KEY_NUMBERS = ("value", "inSlope", "outSlope", "inWeight", "outWeight")
_HEADER_SCAN_LIMIT = 512 * 1024
_TIMING_FIELDS = {"start_time", "stop_time", "time"}
_REGULAR_FILE_ERROR = 'AnimationClip path must be a regular file'


def _timing_float(text: str, field: str) -> float:
    value = parse_float(text)
    if not isfinite(value):
        raise ValueError(Message('Animation timing must be finite ({field})', field=field))
    return value


def _int(text: str) -> int:
    return int(plain_scalar(text))


def _sample_rate(text: str) -> float:
    rate = parse_float(text)
    if not isfinite(rate) or rate <= 0:
        raise ValueError(Message('Animation sample rate must be a positive finite number'))
    return rate


def _validate_key_numbers(value: float, in_slope: float, out_slope: float, in_weight: float, out_weight: float) -> None:
    # Unity uses infinite slopes for stepped interpolation.
    if (not isfinite(value) or isnan(in_slope) or isnan(out_slope)
            or not isfinite(in_weight) or not isfinite(out_weight)):
        raise ValueError(Message('Animation keyframe values must be finite'))


def _read_reference(text: str, lines: Lines, indent: int) -> str:
    if text.startswith('{'):
        return text  # mapping() already stripped flow comments without changing quoted values.
    scalar = plain_scalar(text)
    if not scalar and lines.current is not None and lines.current[0] > indent:
        entries = [f'{key}: {plain_scalar(value)}' for key, value in mapping(lines, lines.current[0])]
        if entries:
            return '{' + ', '.join(entries) + '}'
    return scalar


def _assign(target: AnimClipIR | AnimEvent | ClipSettings | FloatTrack | TransformTrack,
            attribute: str, text: str, lines: Lines, indent: int) -> None:
    current = getattr(target, attribute)
    if attribute in RAW_REFERENCE_FIELDS:
        value = _read_reference(text, lines, indent)
    elif attribute == 'sample_rate':
        value = _sample_rate(text)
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
            _validate_key_numbers(value, in_slope, out_slope, in_weight, out_weight)
            components[0].append(Keyframe(
                time, value, in_slope, out_slope, tangent, weighted, in_weight, out_weight,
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
                _validate_key_numbers(*values)
                channel.append(Keyframe(
                    time, value, in_slope, out_slope, tangent, weighted, in_weight, out_weight,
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
                        _assign(track, CURVE_FIELDS[curve_key], curve_value, lines, curve_indent)
            elif key == "script":
                track.script = _read_reference(value, lines, item_indent) or "{fileID: 0}"
            elif key == "path" or (not axes and key in _TRACK_FIELDS):
                _assign(track, _TRACK_FIELDS.get(key, key), value, lines, item_indent)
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
                if field == 'script':
                    scalar = _read_reference(scalar, lines, depth)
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
            _assign(clip, CLIP_FIELDS[key], value, lines, indent)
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
            field_indent = lines.current[0]
            for field, scalar in mapping(lines, field_indent):
                if key == "m_Bounds" and field in ("m_Center", "m_Extent"):
                    horizontal, vertical, depth = parse_vector(scalar, "xyz")
                    setattr(clip.bounds, field[2:].lower(), (horizontal, vertical, depth))
                elif key == "m_AnimationClipSettings" and field in SETTINGS_FIELDS:
                    _assign(clip.settings, SETTINGS_FIELDS[field], scalar, lines, field_indent)
                    if field == 'm_StopTime':
                        clip.settings._preserve_zero_stop = clip.settings.stop_time == 0.
        elif key == "m_Events" and not plain_scalar(value):
            for event_indent, first in sequence(lines, indent):
                event = AnimEvent()
                for field, scalar in mapping(lines, event_indent, first):
                    if field in EVENT_FIELDS:
                        _assign(event, EVENT_FIELDS[field], scalar, lines, event_indent)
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


def _check_size(size: int, limit: int) -> None:
    if size > limit:
        raise ValueError(Message(
            'AnimationClip file exceeds the size limit ({size} > {limit} bytes)', size=size, limit=limit,
        ))


class _SizeLimitedReader(RawIOBase):
    def __init__(self, source: RawIOBase, limit: int) -> None:
        self.source = source
        self.limit = limit
        self.size = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: bytearray | memoryview) -> int:
        count = self.source.readinto(memoryview(buffer)[:self.limit - self.size + 1])
        self.size += count
        _check_size(self.size, self.limit)
        return count


def parse_anim_file(path: str | PathLike[str], *, max_bytes: int | None = DEFAULT_MAX_ANIM_BYTES) -> AnimClipIR:
    """Parse a UTF-8 Unity .anim file, with no size limit when max_bytes is None."""
    validate_byte_limit(max_bytes)
    path = Path(path)
    size = regular_file_size(path, error=_REGULAR_FILE_ERROR)
    if max_bytes is None:
        with path.open(encoding='utf-8-sig') as source:
            return _parse_lines(source)
    _check_size(size, max_bytes)
    with path.open('rb', buffering=0) as source:
        content = BufferedReader(_SizeLimitedReader(source, max_bytes))
        with TextIOWrapper(content, encoding='utf-8-sig') as text:
            clip = _parse_lines(text)
            # The first clip may end before EOF. Count the remaining bytes too.
            while content.read(64 * 1024):
                pass
        return clip


def _preview_is_humanoid(lines: Lines, indent: int, *, complete: bool) -> bool:
    humanoid = False
    for depth, first in sequence(lines, indent):
        track = FloatTrack('', '')
        for key, value in mapping(lines, depth, first):
            if key in ('attribute', 'path'):
                setattr(track, key, parse_string(value))
            elif key == 'classID':
                try:
                    track.class_id = _int(value)
                except ValueError:
                    pass
            elif key == 'script':
                track.script = _read_reference(value, lines, depth)
        # A truncated entry may still have path, classID, or script fields outside the scan.
        if complete or lines.current is not None:
            humanoid |= is_humanoid_float_track(track)
    return humanoid


def inspect_anim_header(path: str | PathLike[str]) -> tuple[str, str, float | None]:
    """Read a bounded AnimationClip metadata preview without parsing curve keys."""
    path = Path(path)
    regular_file_size(path, error=_REGULAR_FILE_ERROR)
    with path.open('rb') as source:
        data = source.read(_HEADER_SCAN_LIMIT + 1)
    complete = len(data) <= _HEADER_SCAN_LIMIT
    prefix = data[:_HEADER_SCAN_LIMIT]
    preview_lines = prefix.decode('utf-8-sig', errors='replace').splitlines()
    if not complete and not prefix.endswith((b'\n', b'\r')):
        preview_lines.pop()
    lines = Lines(preview_lines)
    name, rate, legacy, humanoid = path.stem, None, False, False
    legacy_seen = False
    while lines.current is not None:
        if lines.current[0] == 0 and lines.current[1].startswith('AnimationClip:'):
            break
        lines.advance()
    else:
        raise ValueError('No AnimationClip mapping found in Unity YAML')
    lines.advance()
    if lines.current is not None and lines.current[0] > 0:
        indent = lines.current[0]
        for key, value in mapping(lines, indent):
            if key == 'm_Name':
                name = parse_string(value)
            elif key == 'm_SampleRate':
                rate = _sample_rate(value)
            elif key == 'm_Legacy':
                legacy = parse_bool(value)
                legacy_seen = True
            elif key == 'm_FloatCurves' and not plain_scalar(value):
                humanoid |= _preview_is_humanoid(lines, indent, complete=complete)
    complete |= lines.current is not None and lines.current[0] == 0
    if legacy:
        kind = 'Legacy'
    elif humanoid and (complete or legacy_seen):
        kind = 'Humanoid'
    else:
        kind = 'Generic' if complete else 'Type pending import'
    return name, kind, rate
