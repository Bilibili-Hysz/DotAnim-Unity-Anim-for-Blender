# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Streaming reader for the runtime fields of Unity YAML AnimationClips.

Each merged transform path takes its shared curve metadata from the first
transform curve encountered for that path.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from io import BufferedReader, BytesIO, RawIOBase, StringIO, TextIOWrapper
from math import isfinite, isnan
from os import SEEK_END, PathLike, fstat
from pathlib import Path
import re
from stat import S_ISREG
from typing import BinaryIO
from warnings import warn

from ..diagnostics import Message
from ..ir import AnimClipIR, AnimEvent, ClipSettings, ClipType, FloatTrack, Keyframe, TransformTrack
from .yaml_bindings import (
    binding_hash, float_binding, is_blendshape_float_track, is_humanoid_float_track, script_binding_key,
)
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
_PREVIEW_WINDOW = 128 * 1024
_MIDDLE_SCAN_LIMIT = 16 * 1024 * 1024
_MIDDLE_SCAN_WINDOW = 256 * 1024
_MIDDLE_SCAN_OVERLAP = 64
_MIDDLE_SCALAR_WINDOW = 256
_MIDDLE_SETTINGS_WINDOW = 4096
_CLIP_START = re.compile(rb'(?m)^(?:\A\xef\xbb\xbf)?AnimationClip:')
_MIDDLE_FIELD = re.compile(rb'm_(?:SampleRate|AnimationClipSettings|FloatCurves|EditorCurves):')
_UNSUPPORTED_SECTIONS = ("m_PPtrCurves", "m_CompressedRotationCurves")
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
        elif key in _UNSUPPORTED_SECTIONS:
            if _populated_section(value, lines, indent) and key not in unsupported:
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
    documents = 0
    anchor = None
    while lines.current is not None:
        indent, content = lines.current
        lines.advance()
        if indent != 0:
            continue
        if content.startswith('---'):
            documents += 1
            anchor = re.search(r'(?<!\S)&([A-Za-z0-9_-]+)(?=\s|$)', plain_scalar(content))
        elif content.startswith('AnimationClip:'):
            break
        elif documents == 0 and not content.startswith(('%', '...')):
            documents = 1  # The first YAML document may omit its separator.
    else:
        raise ValueError("No AnimationClip mapping found in Unity YAML")

    clip = _read_clip(lines, lines.current[0]) if lines.current and lines.current[0] else AnimClipIR('')
    if anchor is not None:
        clip.document_file_id = anchor[1]
    clip.has_multiple_documents = documents > 1
    while lines.current is not None:
        indent, content = lines.current
        if indent == 0 and content.startswith('---'):
            clip.has_multiple_documents = True
            break
        lines.advance()
    if clip.has_multiple_documents:
        clip.unsupported_sections += ('multiple_yaml_documents',)
    return clip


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


def read_anim_bytes(path: Path, *, max_bytes: int | None):
    """Read a bounded snapshot and metadata from the same file descriptor."""
    validate_byte_limit(max_bytes)
    regular_file_size(path, error=_REGULAR_FILE_ERROR)
    with path.open('rb', buffering=0) as stream:
        info = fstat(stream.fileno())
        if not S_ISREG(info.st_mode):
            raise ValueError(Message(_REGULAR_FILE_ERROR))
        if max_bytes is None:
            return stream.read(), info
        _check_size(info.st_size, max_bytes)
        with BufferedReader(_SizeLimitedReader(stream, max_bytes)) as bounded:
            return bounded.read(), info


def parse_anim_bytes(raw: bytes) -> AnimClipIR:
    with TextIOWrapper(BytesIO(raw), encoding='utf-8-sig') as text:
        return _parse_lines(text)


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


@dataclass(frozen=True, slots=True)
class AnimHeaderPreview:
    """Metadata observed in the file's bounded preview windows."""

    name: str
    clip_type: str
    sample_rate: float | None
    start_time: float | None
    stop_time: float | None
    loop_time: bool | None
    has_bones: bool
    has_blendshapes: bool
    event_count: int
    unsupported_sections: tuple[str, ...]
    complete: bool


def _preview_float_tracks(lines: Lines, indent: int, *, at_eof: bool) -> Iterable[FloatTrack]:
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
        # Later fields can change the binding of a cut-off track.
        if at_eof or lines.current is not None:
            yield track


def _populated_section(value: str, lines: Lines, indent: int) -> bool:
    scalar = plain_scalar(value)
    if scalar:
        return ''.join(scalar.split()) not in ('[]', '{}')
    return bool(lines.current and lines.current[0] >= indent and (
        lines.current[1] == '-' or lines.current[1].startswith('- ')
    ))


def _preview_tail(tail: list[str], indent: int, seen_in_head: set[str]) -> Lines | None:
    # Skip leading entries inside a curve before looking for top-level fields.
    nested = ' ' * (indent + 1)
    for index, line in enumerate(tail):
        if not line.startswith(nested):
            tail = tail[index:]
            break
    else:
        return None
    # A boundary before the first tail field or a repeated top-level key means
    # the window cannot safely supply metadata for the first AnimationClip.
    keys = {key for key, _ in mapping(Lines(tail), indent)}
    return Lines(tail) if keys and keys.isdisjoint(seen_in_head) else None


def _preview_lines(data: bytes, *, at_eof: bool, encoding: str = 'utf-8') -> list[str]:
    lines = data.decode(encoding, errors='replace').splitlines()
    if not at_eof and lines and not data.endswith((b'\n', b'\r')):
        lines.pop()
    return lines


def _preview_document_end(data: bytes, start: int, *, at_eof: bool) -> int:
    while (index := data.find(b'\n---', start)) != -1:
        start = index + 4
        if start == len(data):
            return index if at_eof else len(data)
        if data[start] in b' \t\r\n\v\f-':
            return index
    return len(data)


def _preview_chunk_tracks(chunk: bytes, indent: int) -> Iterable[FloatTrack]:
    clip = _CLIP_START.search(chunk)
    if clip is None:
        return
    end = min(_preview_document_end(chunk, clip.end(), at_eof=False) + 1, len(chunk))
    offset = chunk.find(b'\n' + b' ' * indent + b'm_FloatCurves:', clip.end(), end)
    if offset != -1:
        lines = Lines(_preview_lines(chunk[offset + 1:end], at_eof=False))
        first = next(mapping(lines, indent), None)
        if first and not plain_scalar(first[1]):
            yield from _preview_float_tracks(lines, indent, at_eof=False)


def _preview_middle_fields(source: BinaryIO, chunk: bytes, size: int, indent: int, *,
                           need_rate: bool, need_settings: bool,
                           check_float_curves: bool) -> Iterator[tuple[str, str, Lines]]:
    end = min(size, _PREVIEW_WINDOW + _MIDDLE_SCAN_LIMIT)
    offset = min(len(chunk), end)
    seek_needed = True

    def read_more(count: int) -> bytes:
        nonlocal offset, seek_needed
        count = min(count, end - offset)
        if count <= 0:
            return b''
        if seek_needed:
            source.seek(offset)
            seek_needed = False
        block = source.read(count)
        offset += len(block)
        return block

    prefix = b'\n' + b' ' * indent
    float_marker = b'm_FloatCurves:'
    editor_marker = b'm_EditorCurves:'
    markers: dict[bytes, int] = {}
    if need_rate:
        markers[b'm_SampleRate:'] = _MIDDLE_SCALAR_WINDOW
    if need_settings:
        markers[b'm_AnimationClipSettings:'] = _MIDDLE_SETTINGS_WINDOW
    if check_float_curves:
        markers[float_marker] = _MIDDLE_SCALAR_WINDOW
        markers[editor_marker] = 0

    # Include the line that may have been cut off at the end of the head.
    start = max(0, chunk.rfind(b'\n', 0, _PREVIEW_WINDOW))
    data = chunk[start:offset]
    cursor = 0
    overlap = max(_MIDDLE_SCAN_OVERLAP, len(prefix) + max(map(len, markers)))
    while data and markers:
        document_end = _preview_document_end(data, cursor, at_eof=offset == size)
        match = next((field for field in _MIDDLE_FIELD.finditer(data, cursor + len(prefix), document_end)
                      if field[0] in markers and data.startswith(prefix, field.start() - len(prefix))), None)
        if match is None:
            if document_end < len(data) or not (block := read_more(_MIDDLE_SCAN_WINDOW)):
                return
            overlap_start = max(0, len(data) - overlap)
            data = data[overlap_start:] + block
            cursor = max(0, cursor - overlap_start)
            continue

        position = match.start() - indent
        marker = match[0]
        cursor = match.end()
        width = markers.pop(marker)
        if marker == editor_marker:
            markers.pop(float_marker, None)
            continue

        window_end = position + width
        if width == _MIDDLE_SCALAR_WINDOW and (newline := data.find(b'\n', cursor, window_end)) != -1:
            window_end = newline + 1
        if document_end == len(data) and window_end > len(data):
            continuation = max(cursor, len(data) - 4)
            data += read_more(window_end - len(data))
            document_end = _preview_document_end(data, continuation, at_eof=offset == size)
        window_end = min(window_end, document_end + 1, len(data))
        at_eof = offset == size and window_end == len(data)
        lines = Lines(_preview_lines(data[position:window_end], at_eof=at_eof))
        if field := next(mapping(lines, indent), None):
            key, value = field
            yield key, value, lines


_PreviewTiming = tuple[float | None, float | None, bool | None]


def _preview_settings(lines: Lines, indent: int, timing: _PreviewTiming) -> _PreviewTiming:
    start, stop, loop = timing
    if lines.current and lines.current[0] > indent:
        for field, scalar in mapping(lines, lines.current[0]):
            if field == 'm_StartTime':
                start = _timing_float(scalar, 'start_time')
            elif field == 'm_StopTime':
                stop = _timing_float(scalar, 'stop_time')
            elif field == 'm_LoopTime':
                loop = parse_bool(scalar)
    return start, stop, loop


def inspect_anim_preview(path: str | PathLike[str]) -> AnimHeaderPreview:
    """Read clip facts without decoding curve keys or traversing a large file."""
    path = Path(path)
    regular_file_size(path, error=_REGULAR_FILE_ERROR)
    with path.open('rb') as source:
        if not S_ISREG(fstat(source.fileno()).st_mode):
            raise ValueError(Message(_REGULAR_FILE_ERROR))
        return _read_anim_preview(source, path.stem)


def _read_anim_preview(source: BinaryIO, name: str) -> AnimHeaderPreview:
    chunk = source.read(_HEADER_SCAN_LIMIT + 1)
    complete = len(chunk) <= _HEADER_SCAN_LIMIT
    prefix = chunk if complete else chunk[:_PREVIEW_WINDOW]
    head = Lines(_preview_lines(prefix, at_eof=complete, encoding='utf-8-sig'))
    size = len(chunk)
    tail = None
    if not complete:
        size = source.seek(0, SEEK_END)
        window_size = _PREVIEW_WINDOW + 1
        if size > _PREVIEW_WINDOW:
            source.seek(size - window_size)
            raw = source.read(window_size)
            tail_lines = raw[1:].decode('utf-8', errors='replace').splitlines()
            tail = tail_lines if raw[:1] in (b'\n', b'\r') else tail_lines[1:]

    while head.current is not None:
        if head.current[0] == 0 and head.current[1].startswith('AnimationClip:'):
            break
        head.advance()
    else:
        raise ValueError('No AnimationClip mapping found in Unity YAML')
    head.advance()
    rate = None
    timing: _PreviewTiming = (None, None, None)
    legacy, legacy_seen, humanoid = False, False, False
    transforms, blendshapes, float_curves_empty, event_count = False, False, False, 0
    unsupported: dict[str, None] = {}
    if head.current is not None and head.current[0] > 0:
        indent = head.current[0]
        seen_in_head: set[str] = set()

        def windows() -> Iterator[tuple[Lines, bool]]:
            yield head, complete
            if tail is not None and head.current is None and (lines := _preview_tail(tail, indent, seen_in_head)):
                yield lines, True

        for lines, at_eof in windows():
            for key, value in mapping(lines, indent):
                if lines is head:
                    seen_in_head.add(key)
                if key == 'm_Name':
                    name = parse_string(value)
                elif key == 'm_SampleRate':
                    rate = _sample_rate(value)
                elif key == 'm_Legacy':
                    legacy = parse_bool(value)
                    legacy_seen = True
                elif key in TRANSFORM_SECTIONS:
                    transforms |= _populated_section(value, lines, indent)
                elif key == 'm_FloatCurves' and not plain_scalar(value):
                    for track in _preview_float_tracks(lines, indent, at_eof=at_eof):
                        humanoid |= is_humanoid_float_track(track)
                        blendshapes |= is_blendshape_float_track(track)
                elif key == 'm_Events' and not plain_scalar(value):
                    for depth, first in sequence(lines, indent):
                        event_count += 1
                        for _ in mapping(lines, depth, first):
                            pass
                elif key in _UNSUPPORTED_SECTIONS and _populated_section(value, lines, indent):
                    unsupported[key] = None
                elif key == 'm_AnimationClipSettings':
                    timing = _preview_settings(lines, indent, timing)

        float_in_head = 'm_FloatCurves' in seen_in_head
        curves_in_head = float_in_head or not seen_in_head.isdisjoint(TRANSFORM_SECTIONS)
        if not complete and head.current is None and curves_in_head:
            if float_in_head and not (humanoid or blendshapes or legacy):
                for track in _preview_chunk_tracks(chunk, indent):
                    humanoid = is_humanoid_float_track(track)
                    blendshapes |= is_blendshape_float_track(track)
                    if humanoid:
                        break
            need_settings = timing[:2] == (None, None)
            if rate is None or need_settings:
                check_float_curves = (
                    legacy_seen and transforms and not (legacy or humanoid or blendshapes or float_in_head)
                )
                for key, value, lines in _preview_middle_fields(
                    source, chunk, size, indent, need_rate=rate is None, need_settings=need_settings,
                    check_float_curves=check_float_curves,
                ):
                    if key == 'm_SampleRate':
                        rate = _sample_rate(value)
                    elif key == 'm_AnimationClipSettings':
                        timing = _preview_settings(lines, indent, timing)
                    elif key == 'm_FloatCurves':
                        float_curves_empty = ''.join(plain_scalar(value).split()) == '[]'
                    if rate is not None and timing[:2] != (None, None):
                        break
    if legacy:
        kind = 'Legacy'
    elif humanoid and (complete or legacy_seen):
        kind = 'Humanoid'
    else:
        kind = 'Generic' if complete or float_curves_empty else 'Type pending import'
    return AnimHeaderPreview(
        name, kind, rate, *timing, transforms or humanoid, blendshapes,
        event_count, tuple(unsupported), complete,
    )


def inspect_anim_header(path: str | PathLike[str]) -> tuple[str, str, float | None]:
    """Return the name, clip type, and sample rate from the bounded preview."""
    preview = inspect_anim_preview(path)
    return preview.name, preview.clip_type, preview.sample_rate
