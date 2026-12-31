# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Streaming reader for the runtime fields of Unity YAML AnimationClips.

Each merged transform path takes its shared curve metadata from the first
transform curve encountered for that path.
"""

import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BufferedReader, BytesIO, RawIOBase, TextIOWrapper
from itertools import pairwise
from math import inf, isfinite, isinf, remainder
from os import SEEK_END, PathLike, fstat
from pathlib import Path
from stat import S_ISREG
from typing import BinaryIO, TextIO
from warnings import warn

from ..evaluator import (
    curve_value_range,
    evaluate_curve,
    evaluate_quaternion_channels,
    packed_rotation_samples,
    prepare_curve_evaluator,
)
from ..ir import (
    AnimClipIR,
    AnimEvent,
    ClipBinding,
    ClipSettings,
    ClipType,
    FloatTrack,
    ObjectRef,
    Keyframe,
    TransformTrack,
    OpaqueCurveMeta,
    OpaqueSectionPayload,
)
from ..math_utils import (
    UNITY_ROTATION_ORDERS,
    float32,
    key_weight,
    quat_dot,
    unity_euler_to_quat,
)
from ..yaml_lexer import (
    CLIP_FIELDS,
    CURVE_FIELDS,
    EVENT_FIELDS,
    INFINITY_TOKEN,
    RAW_REFERENCE_FIELDS,
    SETTINGS_FIELDS,
    TRANSFORM_SECTIONS,
    Lines,
    flow_items,
    flow_mapping,
    is_multiline_scalar,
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
from .yaml_bindings import (
    binding_key,
    derived_clip_bindings,
    float_clip_binding,
    is_activation_float_track,
    is_blendshape_float_track,
    is_humanoid_exclusive_float_track,
    is_humanoid_float_track,
    opaque_binding_keys,
    script_binding_key,
    transform_clip_bindings,
)

DEFAULT_MAX_ANIM_BYTES = 256 * 1024 * 1024
_TRACK_FIELDS = {"attribute": "attribute", "classID": "class_id", "flags": "flags"}
_KEY_NUMBERS = ("value", "inSlope", "outSlope", "inWeight", "outWeight")
# Halfway from the largest binary32 value to 2**128, ties round to infinity.
_FLOAT32_OVERFLOW = 2.0**128 - 2.0**103
_HEADER_SCAN_LIMIT = 512 * 1024
_PREVIEW_WINDOW = 128 * 1024
_MIDDLE_SCAN_LIMIT = 16 * 1024 * 1024
_MIDDLE_SCAN_WINDOW = 256 * 1024
_MIDDLE_SCAN_OVERLAP = 64
_MIDDLE_SCALAR_WINDOW = 256
_MIDDLE_SETTINGS_WINDOW = 4096
_CLIP_START = re.compile(rb"(?m)^(?:\A\xef\xbb\xbf)?AnimationClip:")
_HARD_UNSUPPORTED_SECTIONS = ("m_CompressedRotationCurves",)
_PREVIEW_UNSUPPORTED_SECTIONS = ("m_PPtrCurves", "m_IntCurves", "m_ClipBindingConstant", *_HARD_UNSUPPORTED_SECTIONS)
_MIDDLE_FIELD = re.compile(
    rb"m_(?:SampleRate|AnimationClipSettings|ClipBindingConstant|"
    rb"(?:Float|Int|PPtr|CompressedRotation|Rotation|Euler|Position|Scale)Curves):"
)
_EDITOR_SECTIONS = ("m_EditorCurves", "m_EulerEditorCurves")
_BLOCK_SECTIONS = (
    "m_FloatCurves",
    "m_Events",
    "m_ClipBindingConstant",
    "m_Bounds",
    "m_AnimationClipSettings",
    *TRANSFORM_SECTIONS,
)
_EULER_MATCH_DOT = 0.99995
_EDITOR_TRANSFORMS = {
    "m_LocalPosition": ("position", "xyz"),
    "m_LocalRotation": ("rotation", "xyzw"),
    "m_LocalScale": ("scale", "xyz"),
    **{
        name: ("euler", "xyz")
        for name in (
            "localEulerAnglesRaw",
            "localEulerAngles",
            "localEulerAnglesBaked",
            "m_LocalEulerAngles",
            "m_LocalEulerAnglesRaw",
            "m_LocalEulerAnglesBaked",
        )
    },
}
_TRANSFORM_AXES = {
    f"{prefix}.{axis}": (field, index)
    for prefix, (field, axes) in _EDITOR_TRANSFORMS.items()
    for index, axis in enumerate(axes)
}
MAX_TRACKS = 20_000
MAX_KEYFRAMES = 5_000_000
MAX_EVENTS = 50_000
_TIMING_FIELDS = {"start_time", "stop_time", "time"}
_REGULAR_FILE_ERROR = "AnimationClip path must be a regular file"
_BINARY_ANIM_ERROR = (
    "This .anim file appears to be binary rather than Unity YAML. In Unity, set Project Settings > Editor > Asset Serialization Mode to 'Force Text', or duplicate embedded FBX clips with Ctrl+D."
)
_NO_CLIP_ERROR = (
    "No AnimationClip mapping found in Unity YAML. Ensure Unity Asset Serialization Mode is 'Force Text' (or duplicate embedded FBX clips with Ctrl+D)."
)


class _DecodedLimitError(ValueError):
    pass


@dataclass(slots=True)
class _DecodeBudget:
    tracks: int = 0
    keyframes: int = 0
    events: int = 0
    has_unicode_infinity: bool = False

    def take(self, field: str, count: int, limit: int) -> None:
        total = getattr(self, field) + count
        if total > limit:
            raise _DecodedLimitError(f"Animation exceeds the decoded {field} limit ({limit})")
        setattr(self, field, total)


def _timing_float(text: str, field: str) -> float:
    value = parse_float(text)
    if not isfinite(value):
        raise ValueError(f"Animation timing must be finite ({field})")
    return value


def _int(text: str) -> int:
    return int(plain_scalar(text))


def _sample_rate(text: str) -> float:
    rate = parse_float(text)
    if not isfinite(rate) or rate <= 0:
        raise ValueError("Animation sample rate must be a positive finite number")
    return rate


def validate_key_time(time: float) -> float:
    if abs(time) < _FLOAT32_OVERFLOW:
        return time
    raise ValueError("Animation timing must be finite (time)")


def validate_key_numbers(value: float, in_slope: float, out_slope: float, in_weight: float, out_weight: float) -> None:
    # Unity uses infinite slopes for stepped interpolation.
    if not (
        abs(value) < _FLOAT32_OVERFLOW
        and (abs(in_slope) < _FLOAT32_OVERFLOW or abs(in_slope) == inf)
        and (abs(out_slope) < _FLOAT32_OVERFLOW or abs(out_slope) == inf)
        and abs(in_weight) < _FLOAT32_OVERFLOW
        and abs(out_weight) < _FLOAT32_OVERFLOW
    ):
        raise ValueError("Animation keyframe values must be finite")


def _require_step_token(text: str, budget: _DecodeBudget) -> None:
    # float() also returns infinity for overflowing decimal literals like 1e400.
    token = plain_scalar(text)
    if not INFINITY_TOKEN.fullmatch(token):
        raise ValueError("Animation keyframe values must be finite")
    if "∞" in token:
        budget.has_unicode_infinity = True


def _parse_slope(text: str, budget: _DecodeBudget) -> float:
    slope = parse_float(text)
    if isinf(slope):
        _require_step_token(text, budget)
    return slope


def _vector_slopes(text: str, axes: str, budget: _DecodeBudget) -> tuple[float, ...]:
    if not text.startswith("{"):
        return (_parse_slope(text, budget),) * len(axes)
    slopes = parse_vector(text, axes)
    if any(map(isinf, slopes)):
        # Match parse_vector's literal axis names and last-entry precedence.
        tokens = {}
        for entry in plain_scalar(text)[1:-1].split(","):
            axis, _, token = entry.partition(":")
            tokens[axis.strip()] = token
        for axis, slope in zip(axes, slopes, strict=True):
            if isinf(slope):
                _require_step_token(tokens[axis], budget)
    return slopes


def _read_reference(text: str, lines: Lines, indent: int) -> ObjectRef:
    if text.startswith("{"):
        return ObjectRef.parse(text)  # mapping() already stripped flow comments without changing quoted values.
    scalar = plain_scalar(text)
    if not scalar and lines.current is not None and lines.current[0] > indent:
        entries = [f"{key}: {plain_scalar(value)}" for key, value in mapping(lines, lines.current[0])]
        if entries:
            return ObjectRef.parse("{" + ", ".join(entries) + "}")
    return ObjectRef.parse(scalar)


def _assign(
    target: AnimClipIR | AnimEvent | ClipSettings | FloatTrack | TransformTrack,
    attribute: str,
    text: str,
    lines: Lines,
    indent: int,
) -> None:
    current = getattr(target, attribute)
    if attribute in RAW_REFERENCE_FIELDS:
        value = _read_reference(text, lines, indent)
    elif attribute == "sample_rate":
        value = _sample_rate(text)
    elif isinstance(current, bool):
        value = parse_bool(text)
    elif isinstance(current, int):
        value = _int(text)
    elif attribute in _TIMING_FIELDS:
        value = _timing_float(text, attribute)
    elif isinstance(current, float):
        value = parse_float(text)
        if isinstance(target, ClipSettings) and not isfinite(value):
            raise ValueError(f"Animation setting must be finite ({attribute})")
    else:
        value = parse_string(text)
    setattr(target, attribute, value)


def _key_pattern(axes: str) -> re.Pattern[str]:
    decimal = r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
    number = f"({decimal})"

    def field(token: str) -> str:
        if not axes:
            return token
        return r"\{" + ", ".join(f"{axis}: {token}" for axis in axes) + r"\}"

    component = field(number)
    slope = field(f"({decimal}|[+-]?Infinity)")
    default = field(r"0\.3333333333333333")
    # Require a visible dedent. Even after outWeight there might be another
    # field overriding an earlier one, possibly after a comment or blank line.
    return re.compile(
        "      - serializedVersion: 3\n"
        f"        time: {number}\n"
        f"        value: {component}\n"
        f"        inSlope: {slope}\n"
        f"        outSlope: {slope}\n"
        "(?:        tangentMode: 0\n        weightedMode: 0\n"
        f"        inWeight: {default}\n        outWeight: {default}\n"
        "|        tangentMode: (-?[0-9]{1,10})\n        weightedMode: (-?[0-9]{1,10})\n"
        f"        inWeight: {component}\n        outWeight: {component}\n)"
        r"(?= {0,7}[^ #\r\n])"
    )


_KEY_PATTERNS = {axes: _key_pattern(axes) for axes in ("", "xyz", "xyzw")}
_STEP_TOKENS = ("Infinity", "+Infinity", "-Infinity")


def _read_standard_keys(lines: Lines, axes: str, components: tuple[list[Keyframe], ...], budget: _DecodeBudget) -> None:
    rows = lines.match_rows(_KEY_PATTERNS[axes])
    if not axes:
        append = components[0].append
        for row in rows:
            if budget.keyframes >= MAX_KEYFRAMES:
                raise _DecodedLimitError(f"Animation exceeds the decoded keyframes limit ({MAX_KEYFRAMES})")
            budget.keyframes += 1
            value = float(row[2])
            in_slope = float(row[3])
            out_slope = float(row[4])
            if row[5] is None:
                in_weight = out_weight = 1.0 / 3.0
                tangent = weighted = 0
            else:
                in_weight, out_weight = float(row[7]), float(row[8])
                tangent, weighted = int(row[5]), int(row[6])
            # Decimal overflow can also produce inf. Only the literal step tokens qualify.
            if not (
                abs(value) < _FLOAT32_OVERFLOW
                and (abs(in_slope) < _FLOAT32_OVERFLOW or row[3] in _STEP_TOKENS)
                and (abs(out_slope) < _FLOAT32_OVERFLOW or row[4] in _STEP_TOKENS)
                and abs(in_weight) < _FLOAT32_OVERFLOW
                and abs(out_weight) < _FLOAT32_OVERFLOW
            ):
                raise ValueError("Animation keyframe values must be finite")
            time = validate_key_time(float(row[1]))
            append(Keyframe(time, value, in_slope, out_slope, tangent, weighted, in_weight, out_weight))
        return

    width = len(axes)
    # Group 1 is time, then three vectors, two modes, and two weight vectors.
    mode = 2 + 3 * width
    weights = mode + 2
    for row in rows:
        if budget.keyframes + width > MAX_KEYFRAMES:
            raise _DecodedLimitError(f"Animation exceeds the decoded keyframes limit ({MAX_KEYFRAMES})")
        budget.keyframes += width
        time = validate_key_time(float(row[1]))
        default = row[mode] is None
        tangent = 0 if default else int(row[mode])
        weighted = 0 if default else int(row[mode + 1])
        for index, channel in enumerate(components):
            value = float(row[2 + index])
            in_token = row[2 + width + index]
            out_token = row[2 + 2 * width + index]
            in_slope = float(in_token)
            out_slope = float(out_token)
            in_weight = 1.0 / 3.0 if default else float(row[weights + index])
            out_weight = 1.0 / 3.0 if default else float(row[weights + width + index])
            if not (
                abs(value) < _FLOAT32_OVERFLOW
                and (abs(in_slope) < _FLOAT32_OVERFLOW or in_token in _STEP_TOKENS)
                and (abs(out_slope) < _FLOAT32_OVERFLOW or out_token in _STEP_TOKENS)
                and abs(in_weight) < _FLOAT32_OVERFLOW
                and abs(out_weight) < _FLOAT32_OVERFLOW
            ):
                raise ValueError("Animation keyframe values must be finite")
            channel.append(Keyframe(time, value, in_slope, out_slope, tangent, weighted, in_weight, out_weight))


def _read_keys(
    lines: Lines,
    indent: int,
    axes: str,
    components: tuple[list[Keyframe], ...],
    budget: _DecodeBudget,
    *,
    editor: bool = False,
) -> None:
    standard_indent = indent == 6 and lines.current is not None and lines.current[0] == 6
    if standard_indent:
        _read_standard_keys(lines, axes, components, budget)
        if lines.current is None or lines.current[0] != 6:
            return
    for depth, first in sequence(lines, indent):
        budget.take("keyframes", len(components), MAX_KEYFRAMES)
        row = flow_mapping(first) if first.startswith("{") else mapping(lines, depth, first)
        if editor:
            components[0].append(_editor_key(row, budget))
        elif axes:
            _vector_key(dict(row), axes, components, budget)
        else:
            components[0].append(_scalar_key(dict(row), budget))
        if standard_indent:
            _read_standard_keys(lines, axes, components, budget)


def _vector_key(
    fields: dict[str, str], axes: str, components: tuple[list[Keyframe], ...], budget: _DecodeBudget
) -> None:
    if "time" not in fields or "value" not in fields:
        raise ValueError("Unity keyframes require time and value")
    time = validate_key_time(parse_float(fields["time"]))
    tangent = _int(fields.get("tangentMode", "0"))
    weighted = _int(fields.get("weightedMode", "0"))
    numbers = []
    for index, key in enumerate(_KEY_NUMBERS):
        if key not in fields:
            values = ((0.0 if index < 3 else 1.0 / 3.0),) * len(axes)
        elif key in ("inSlope", "outSlope"):
            values = _vector_slopes(fields[key], axes, budget)
        elif fields[key].startswith("{"):
            values = parse_vector(fields[key], axes)
        else:
            values = (parse_float(fields[key]),) * len(axes)
        numbers.append(values)
    for channel, values in zip(components, zip(*numbers, strict=True), strict=True):
        value, in_slope, out_slope, in_weight, out_weight = values
        validate_key_numbers(*values)
        channel.append(Keyframe(time, value, in_slope, out_slope, tangent, weighted, in_weight, out_weight))


def _scalar_key(fields: dict[str, str], budget: _DecodeBudget) -> Keyframe:
    if "time" not in fields or "value" not in fields:
        raise ValueError("Unity keyframes require time and value")
    value = parse_float(fields["value"])
    in_slope = _parse_slope(fields.get("inSlope", "0"), budget)
    out_slope = _parse_slope(fields.get("outSlope", "0"), budget)
    in_weight = parse_float(fields["inWeight"]) if "inWeight" in fields else 1.0 / 3.0
    out_weight = parse_float(fields["outWeight"]) if "outWeight" in fields else 1.0 / 3.0
    validate_key_numbers(value, in_slope, out_slope, in_weight, out_weight)
    return Keyframe(
        validate_key_time(parse_float(fields["time"])),
        value,
        in_slope,
        out_slope,
        _int(fields.get("tangentMode", "0")),
        _int(fields.get("weightedMode", "0")),
        in_weight,
        out_weight,
    )


def _next_flow_value(lines: Lines, indent: int) -> str:
    if lines.current is None or lines.current[0] <= indent:
        return ""
    scalar = plain_scalar(lines.current[1])
    if not scalar.startswith(("{", "[")):
        return ""
    if scalar in ("{", "["):
        lines.advance()
        closing = "}" if scalar == "{" else "]"
        if lines.current is not None and lines.current[0] > indent and plain_scalar(lines.current[1]) == closing:
            return scalar + closing
    return scalar


def _read_track_curve(value, lines, item_indent, track, axes, components, budget, unsupported, section):
    if plain_scalar(value):
        unsupported[section] = None
        return
    if flow := _next_flow_value(lines, item_indent):
        if _unsupported_flow_row(flow):
            unsupported[section] = None
        return
    if lines.current is None or lines.current[0] <= item_indent:
        return
    curve_indent = lines.current[0]
    for curve_key, curve_value in mapping(lines, curve_indent):
        if curve_key == "m_Curve":
            if plain_scalar(curve_value):
                if "".join(plain_scalar(curve_value).split()) != "[]":
                    unsupported[section] = None
                continue
            if flow := _next_flow_value(lines, curve_indent):
                if _unsupported_flow_row(flow):
                    unsupported[section] = None
                continue
            _read_keys(lines, curve_indent, axes, components, budget)
            if any(
                right.time < left.time or (
                    float32(right.time) == float32(left.time) and right.value != left.value
                )
                for keys in components for left, right in pairwise(keys)
            ):
                unsupported[section] = None
        elif curve_key in CURVE_FIELDS:
            _assign(track, CURVE_FIELDS[curve_key], curve_value, lines, curve_indent)


def _merge_transform(track, transforms, attribute, components, section, unsupported):
    merged = transforms.setdefault(track.path, track)
    sec_meta = (track.pre_infinity, track.post_infinity, track.rotation_order)
    previous = getattr(merged, attribute)
    if previous is not None:
        if previous != components or merged.curve_meta(attribute) != sec_meta:
            unsupported[section] = None
        return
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


def _read_tracks(
    lines: Lines,
    indent: int,
    section: str,
    clip: AnimClipIR,
    transforms: dict[str, TransformTrack],
    budget: _DecodeBudget,
    unsupported: dict[str, None],
    preview,
) -> None:
    attribute, axes = TRANSFORM_SECTIONS.get(section, ("", ""))
    for item_indent, first in sequence(lines, indent):
        budget.take("tracks", 1, MAX_TRACKS)
        if _unsupported_flow_row(first):
            unsupported[section] = None
            continue
        track = TransformTrack("") if axes else FloatTrack("", "")
        valid_binding = True
        components: tuple[list[Keyframe], ...] = tuple([] for _ in range(len(axes) or 1))
        for key, value in mapping(lines, item_indent, first):
            if key == "curve":
                _read_track_curve(value, lines, item_indent, track, axes, components, budget, unsupported, section)
            elif key == "script":
                track.script = _read_reference(value, lines, item_indent)
            elif key == "path" or (not axes and key in _TRACK_FIELDS):
                if is_multiline_scalar(value, lines, item_indent):
                    unsupported[section] = None
                    valid_binding = False
                    if preview is not None and key in ("path", "attribute"):
                        setattr(track, key, parse_string(value))
                    continue
                _assign(track, _TRACK_FIELDS.get(key, key), value, lines, item_indent)
        if preview is not None:
            if isinstance(track, FloatTrack):
                preview.observe_float(track)
            elif track.path:
                preview.bone_transforms = True
        # An undecoded path must not redirect a child curve to the root.
        if not valid_binding:
            continue
        if isinstance(track, FloatTrack):
            track.keyframes = components[0]
            clip.float_tracks.append(track)
        else:
            _merge_transform(track, transforms, attribute, components, section, unsupported)


_FloatIdentity = tuple[str, str, int, tuple[str, ...]]
_BINDING_FIELDS = frozenset({
    "serializedVersion", "path", "attribute", "script", "typeID", "classID", "customType",
    "isPPtrCurve", "isIntCurve", "isSerializeReferenceCurve", "metaData",
})


def _binding_id(text: str) -> int:
    number = _int(text)
    if not -(1 << 31) <= number < (1 << 32):
        raise ValueError("Binding ID outside the 32-bit range")
    return number & 0xFFFFFFFF


_OPAQUE_SECTIONS = ("m_PPtrCurves", "m_IntCurves")
_BINDINGS = "m_ClipBindingConstant"


def _sequence_continues(lines: Lines, indent: int) -> bool:
    if not lines.current:
        return False
    depth, content = lines.current
    return depth > indent or (depth == indent and content.startswith("-"))


def _raw_entries(value, lines, indent):
    scalar = plain_scalar(value)
    if scalar:
        if "".join(scalar.split()) != "[]" or _sequence_continues(lines, indent):
            raise ValueError("Expected a Unity block sequence")
        return
    if flow := _next_flow_value(lines, indent):
        if "".join(flow.split()) != "[]":
            raise ValueError("Expected an empty Unity flow sequence")
        lines.advance()
    while lines.current and lines.current[0] >= indent:
        depth, content = lines.current
        if depth == indent and not content.startswith("-"):
            break
        if depth != indent or not (content == "-" or content.startswith("- ")):
            raise ValueError("Unexpected Unity sequence indentation")
        yield lines.take_entry(indent)


def _entry_start(lines, indent):
    if not lines.current or lines.current[0] != indent:
        raise ValueError("Unexpected Unity sequence indentation")
    return next(sequence(lines, indent))


def _entry_fields(raw, indent):
    lines = Lines((raw,))
    depth, first = _entry_start(lines, indent)
    yield from _strict_fields(lines, depth, first)
    if lines.current:
        raise ValueError("Unexpected continuation in Unity row")


def _strict_fields(lines, depth, first=""):
    fields = flow_mapping(first) if first.startswith("{") else mapping(lines, depth, first, strict=True)
    seen = set()
    for key, value in fields:
        if key in seen:
            raise ValueError("Duplicate Unity field")
        seen.add(key)
        if key in ("script", "value") and not plain_scalar(value):
            if not lines.current or lines.current[0] <= depth:
                raise ValueError("Missing reference")
            # ObjectRef.parse checks unknown and duplicate fields before creating a typed identity.
            ref = mapping(lines, lines.current[0], strict=True)
            value = "{" + ", ".join(f"{k}: {plain_scalar(v)}" for k, v in ref) + "}"
        yield key, value


def _binding_row(raw):
    if raw.lstrip()[1:].lstrip().startswith(("{", "[")):
        raise ValueError("Expected a block binding row")
    fields = dict(_entry_fields(raw, 4))
    if fields.keys() - _BINDING_FIELDS or ("typeID" in fields) == ("classID" in fields):
        raise ValueError("Unsupported binding row")
    if plain_scalar(fields.get("serializedVersion", "2")) != "2":
        raise ValueError("Unsupported binding version")
    pptr = parse_bool(fields.get("isPPtrCurve", "0"))
    integer = parse_bool(fields.get("isIntCurve", "0"))
    if (pptr or integer) and "script" not in fields:
        raise ValueError("Missing Unity binding script")
    binding = ClipBinding(
        _binding_id(fields["path"]),
        _binding_id(fields["attribute"]),
        _int(fields["typeID"] if "typeID" in fields else fields["classID"]),
        _int(fields.get("customType", "0")),
        fields.get("script", "{fileID: 0}"),
        integer,
        parse_bool(fields.get("isSerializeReferenceCurve", "0")),
        _int(fields.get("metaData", "0")),
    )
    if not binding.script.is_valid or (pptr and binding.is_int_curve):
        raise ValueError("Invalid Unity binding")
    return binding, pptr, raw if pptr or binding.is_int_curve else ""


def _read_bindings(lines, indent, unsupported, rows, blocks):
    for name, value in mapping(lines, indent, strict=True):
        if name in blocks or name not in {"genericBindings", "pptrCurveMapping"}:
            raise ValueError("Unexpected binding table field")
        blocks[name] = []
        for index, raw in enumerate(_raw_entries(value, lines, indent)):
            if name == "pptrCurveMapping":
                if index >= MAX_KEYFRAMES:
                    raise _DecodedLimitError("Animation exceeds the decoded mapping limit")
                if indent != 4:
                    raise ValueError("Unexpected Unity mapping indentation")
                blocks[name].append(raw)
            else:
                if index >= MAX_TRACKS:
                    raise _DecodedLimitError(f"Animation exceeds the decoded bindings limit ({MAX_TRACKS})")
                try:
                    rows.append(_binding_row(raw))
                except (KeyError, ValueError):
                    unsupported[_BINDINGS] = None


def _flow_sequence(value: str, lines: Lines, indent: int) -> Iterator[str]:
    parts = [value]
    while lines.current and lines.current[0] > indent:
        parts.append(lines.current[1])
        lines.advance()
    yield from flow_items("\n".join(parts), "[")


def _editor_key(fields: Iterable[tuple[str, str]], budget: _DecodeBudget) -> Keyframe:
    scalars = {}
    for field, scalar in fields:
        if field in scalars or not plain_scalar(scalar):
            raise ValueError("Expected a Unity YAML scalar keyframe field")
        scalars[field] = scalar
    return _scalar_key(scalars, budget)


@dataclass(slots=True)
class _EditorCurve(FloatTrack):
    infinity_fields: frozenset[str] = frozenset()


def _read_editor_curve(track: _EditorCurve, value: str, lines: Lines, indent: int, budget: _DecodeBudget) -> None:
    depth = indent
    if plain_scalar(value):
        curve = flow_mapping(value)
    elif lines.current and lines.current[0] > indent:
        depth = lines.current[0]
        curve = mapping(lines, depth)
    else:
        raise ValueError("Expected a Unity YAML curve mapping")
    curve_fields = set()
    for field, scalar in curve:
        if field in curve_fields:
            raise ValueError("Duplicate Unity editor curve field")
        curve_fields.add(field)
        if field == "m_Curve":
            if plain_scalar(scalar):
                for item in _flow_sequence(scalar, lines, depth):
                    budget.take("keyframes", 1, MAX_KEYFRAMES)
                    track.keyframes.append(_editor_key(flow_mapping(item), budget))
            else:
                _read_keys(lines, depth, "", (track.keyframes,), budget, editor=True)
            if not track.keyframes and not plain_scalar(scalar):
                raise ValueError("Expected a Unity YAML keyframe sequence")
        elif field in CURVE_FIELDS:
            _assign(track, CURVE_FIELDS[field], scalar, lines, depth)
        elif field != "serializedVersion" or not scalar:
            raise ValueError("Expected a Unity YAML curve mapping")
    if "m_Curve" not in curve_fields:
        raise ValueError("Unity editor curve is missing m_Curve")
    track.infinity_fields = frozenset(curve_fields & {"m_PreInfinity", "m_PostInfinity"})


def _editor_entry(fields: Iterable[tuple[str, str]], lines: Lines, indent: int, budget: _DecodeBudget) -> _EditorCurve:
    budget.take("tracks", 1, MAX_TRACKS)
    track = _EditorCurve("", "")
    seen = set()
    for key, value in fields:
        if key in seen:
            raise ValueError("Duplicate Unity editor curve field")
        seen.add(key)
        if key == "path" or key in _TRACK_FIELDS:
            if is_multiline_scalar(value, lines, indent):
                raise ValueError("Unsupported multiline Unity editor binding")
            _assign(track, _TRACK_FIELDS.get(key, key), value, lines, indent)
        elif key == "script":
            track.script = _read_reference(value, lines, indent)
        elif key == "curve":
            _read_editor_curve(track, value, lines, indent, budget)
        elif key != "serializedVersion" or not value:
            raise ValueError("Expected a Unity YAML editor curve mapping")
    if not {"path", "attribute", "classID", "curve"}.issubset(seen) or not track.attribute:
        raise ValueError("Unity editor curve is missing its binding or keyframes")
    if any(a.time >= b.time for a, b in pairwise(track.keyframes)):
        raise ValueError("Unity editor keyframes must be in chronological order")
    return track


def _try_editor_entry(fields, lines, depth, budget) -> _EditorCurve | None:
    try:
        return _editor_entry(fields, lines, depth, budget)
    except _DecodedLimitError:
        raise
    except ValueError:
        # Recover at the next sequence item so later tracks still consume budget.
        while lines.current and lines.current[0] >= depth:
            lines.advance()
        return None


def _read_editor_bindings(
    value: str, lines: Lines, indent: int, budget: _DecodeBudget
) -> Iterator[_EditorCurve | None]:
    try:
        if plain_scalar(value):
            if "".join(plain_scalar(value).split()) == "{}":
                return
            for item in _flow_sequence(value, lines, indent):
                yield _try_editor_entry(flow_mapping(item), lines, indent + 1, budget)
        else:
            for depth, first in sequence(lines, indent):
                fields = flow_mapping(first) if first.startswith("{") else mapping(lines, depth, first)
                yield _try_editor_entry(fields, lines, depth, budget)
        if lines.current and lines.current[0] > indent:
            yield None
    except _DecodedLimitError:
        raise
    except ValueError:
        yield None


def _float_identity(track: FloatTrack) -> _FloatIdentity:
    return track.path, track.attribute, track.class_id, script_binding_key(track.script)


def _keys_match(editor_keys: list[Keyframe], runtime_keys: list[Keyframe], *, tol=1e-3) -> bool:
    if not editor_keys or len(editor_keys) != len(runtime_keys):
        return False
    for editor, runtime in zip(editor_keys, runtime_keys, strict=True):
        if abs(editor.time - runtime.time) > 1e-4 or abs(editor.value - runtime.value) > tol:
            return False
        for a, b in ((editor.in_slope, runtime.in_slope), (editor.out_slope, runtime.out_slope)):
            if a != b and not (isfinite(a) and isfinite(b)):
                return False

    # Unity shares the weighted mode across vector components. Compare the
    # resulting motion when a scalar mirror has different tangent data.
    for (el, er), (rl, rr) in zip(pairwise(editor_keys), pairwise(runtime_keys), strict=True):
        if rr.time <= rl.time:
            return False
        if (
            el.time == rl.time and er.time == rr.time
            and el.out_slope == rl.out_slope
            and er.in_slope == rr.in_slope
            and el.weighted_mode == rl.weighted_mode
            and er.weighted_mode == rr.weighted_mode
            and key_weight(el, 2) == key_weight(rl, 2)
            and key_weight(er, 1) == key_weight(rr, 1)
        ):
            continue
        editor_segment, runtime_segment = [el, er], [rl, rr]
        for left, right in {(el.time, er.time), (rl.time, rr.time)}:
            for u in (0, 0.25, 0.5, 0.75, 1):
                time = left + u * (right - left)
                if not abs(evaluate_curve(editor_segment, time) - evaluate_curve(runtime_segment, time)) <= tol:
                    return False
    return True


def _infinity_matches(editor: _EditorCurve, pre: int, post: int) -> bool:
    return ("m_PreInfinity" not in editor.infinity_fields or editor.pre_infinity == pre) and (
        "m_PostInfinity" not in editor.infinity_fields or editor.post_infinity == post
    )


def _baked_euler_angles(curves: list[list[Keyframe]], index: int, time: float, order: int) -> list[float]:
    """Evaluate the closest equivalent Euler branch across two baked knots."""
    left, right = zip(*(keys[index : index + 2] for keys in curves), strict=True)
    middle = "xyz".index(UNITY_ROTATION_ORDERS[order][1].lower())
    deltas = [remainder(b.value - a.value, 360.0) for a, b in zip(left, right, strict=True)]
    # At the middle axis singularity the two outer axes can jump by 180
    # together. The other Euler branch reflects the middle axis and its tangent.
    alternate = [
        remainder((180.0 - b.value if i == middle else b.value + 180.0) - a.value, 360.0)
        for i, (a, b) in enumerate(zip(left, right, strict=True))
    ]
    flip = sum(delta * delta for delta in alternate) < sum(delta * delta for delta in deltas)
    angles = []
    for i, (a, b, delta) in enumerate(zip(left, right, alternate if flip else deltas, strict=True)):
        slope = -b.in_slope if flip and i == middle else b.in_slope
        end = Keyframe(
            b.time, a.value + delta, slope, b.out_slope, b.tangent_mode, b.weighted_mode, b.in_weight, b.out_weight,
        )
        angles.append(evaluate_curve([a, end], time))
    return angles


def _orientation_matches(angles, rotation, order: int) -> bool:
    return (
        all(map(isfinite, angles)) and abs(quat_dot(unity_euler_to_quat(*angles, order), rotation)) >= _EULER_MATCH_DOT
    )


def _euler_samples_match(samples, rotations, channels, order, unwrap, euler_times, curves, baked):
    evaluators = [prepare_curve_evaluator(keys, before, after) for keys, before, after in channels]
    for time, (x, y, z, w) in zip(samples, rotations, strict=True):
        rotation = (w, x, y, z)
        angles = [evaluate(time) for evaluate in evaluators]
        if _orientation_matches(angles, rotation, order):
            continue
        if not unwrap or not euler_times[0] < time < euler_times[-1]:
            return False
        index = bisect_right(euler_times, time) - 1
        if time == euler_times[index]:
            return False
        if _orientation_matches(_baked_euler_angles(curves, index, time, order), rotation, order):
            continue
        # Unity's generated Euler display curves share the quaternion knots, but
        # their cubic interpolation can diverge between knots where the pose turns.
        # Still check every knot and require motion in the runtime segment.
        if not baked:
            return False
        first = bisect_left(samples, euler_times[index])
        last = bisect_left(samples, euler_times[index + 1])
        if all(
            abs(quat_dot(rotations[first], sample)) >= _EULER_MATCH_DOT for sample in rotations[first + 1 : last + 1]
        ):
            return False
    return True


def _euler_matches_rotation(prefix: str, axes: dict[str, _EditorCurve], track: TransformTrack) -> bool:
    if not track.rotation or not all(track.rotation) or prefix == "m_LocalEulerAnglesRaw":
        return False
    order = next(iter(axes.values())).rotation_order
    if not 0 <= order < len(UNITY_ROTATION_ORDERS) or any(curve.rotation_order != order for curve in axes.values()):
        return False
    pre, post, _ = track.curve_meta("rotation")
    if not all(_infinity_matches(curve, pre, post) for curve in axes.values()):
        return False
    if prefix == "localEulerAnglesRaw":
        for curve in axes.values():
            for left, right in pairwise(curve.keyframes):
                low, high = curve_value_range([left, right])
                if high - low >= 360.0 - 1e-3:
                    return False
    channels = [
        (curve.keyframes, curve.pre_infinity, curve.post_infinity) if (curve := axes.get(axis)) else ([], 2, 2)
        for axis in "xyz"
    ]
    euler_times = sorted({key.time for keys, _, _ in channels for key in keys})
    # Unity's baked display curves can wrap at the +/-180 boundary. Unwrap
    # only complete baked triplets sampled at the runtime rotation knots.
    curves = [keys for keys, _, _ in channels]
    unwrap = (
        prefix != "localEulerAnglesRaw"
        and len(axes) == 3
        and all(curve.flags == 0 for curve in axes.values())
        and euler_times == [key.time for key in track.rotation[0]]
        and all(
            [key.time for key in keys] == euler_times and all(abs(key.value) <= 180.0 for key in keys)
            for keys in curves
        )
    )
    baked = (
        unwrap
        and prefix == "localEulerAngles"
        and all([key.time for key in keys] == euler_times for keys in track.rotation[1:])
        and all(not (key.tangent_mode or key.weighted_mode) for keys in curves for key in keys)
    )
    # Float32 display angles can round to opposite sides of the signed seam.
    # Preserve full-turn detection, including near-full turns in authored curves.
    full_turn = 360.0 if baked else 360.0 - 1e-3
    if any(abs(a.value - b.value) >= full_turn for keys in curves for a, b in pairwise(keys)):
        return False
    times = sorted(set(euler_times) | {key.time for keys in track.rotation for key in keys})
    sample_times = set(times)
    for knots in (times, euler_times, *([key.time for key in keys] for keys in curves)):
        sample_times.update(a / 2 + b / 2 for a, b in pairwise(knots))
    # Sample off-center as well so an Euler tangent excursion cannot hide at
    # a midpoint where the incoming and outgoing tangent effects cancel.
    for a, b in pairwise(times):
        sample_times.update((0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b))
    samples = sorted(sample_times)
    rotation = packed_rotation_samples(track.rotation)
    rotations = evaluate_quaternion_channels([(keys, pre, post) for keys in rotation], samples)
    return _euler_samples_match(samples, rotations, channels, order, unwrap, euler_times, curves, baked)


class _EditorMirrors:
    """Release verified mirrors as they arrive, keeping unresolved axes per section."""

    def __init__(self, transforms: dict[str, TransformTrack]):
        self.transforms = transforms
        self.floats: dict[_FloatIdentity, list[FloatTrack]] = {}
        self.indexed = 0
        self.pending: dict[str, list[_EditorCurve]] = {}
        self.failed: set[str] = set()

    def index_floats(self, tracks: list[FloatTrack]) -> None:
        # Repeated runtime sections append to the same clip.
        for index in range(self.indexed, len(tracks)):
            track = tracks[index]
            if track.keyframes:
                self.floats.setdefault(_float_identity(track), []).append(track)
        self.indexed = len(tracks)

    def match(self, editor: _EditorCurve, euler_groups=None) -> bool:
        """Collect quaternion-backed Euler axes only once all scalar bindings are known."""
        keys = editor.keyframes
        candidates = self.floats.get(_float_identity(editor), ())
        if any(
            _infinity_matches(editor, track.pre_infinity, track.post_infinity) and _keys_match(keys, track.keyframes)
            for track in candidates
        ):
            return True
        prefix, _, axis = editor.attribute.rpartition(".")
        transform = _EDITOR_TRANSFORMS.get(prefix) if editor.class_id == 4 else None
        if not transform or len(axis) != 1 or axis not in transform[1] or script_binding_key(editor.script):
            return False
        channel, axes = transform
        track = self.transforms.get(editor.path)
        runtime = getattr(track, channel, None)
        if not keys:
            # Unity emits empty baked placeholders alongside authored Euler curves.
            return prefix == "m_LocalEulerAngles" and any(runtime or ())
        if channel == "euler" and not any(runtime or ()):
            if euler_groups is None or track is None:
                return False
            group = euler_groups.setdefault((editor.path, prefix), {})
            if axis in group:
                return False
            group[axis] = editor
            return True
        if runtime is None:
            return False
        pre, post, _ = track.curve_meta(channel)
        return _infinity_matches(editor, pre, post) and _keys_match(
            keys, runtime[axes.index(axis)], tol=1e-2 if channel == "euler" else 1e-3,
        )

    def record(self, section: str, entries: Iterator[_EditorCurve | None], tracks, unsupported) -> None:
        pending = None
        # Drain even failed sections so later fields and the shared budgets still apply.
        for editor in entries:
            if section in self.failed:
                del editor
                continue
            if pending is None:
                # Reserve the first occurrence's position even if a later duplicate fails.
                unsupported[section] = None
                pending = self.pending.setdefault(section, [])
                self.index_floats(tracks)
            if editor is None:
                self.failed.add(section)
                del self.pending[section]
                pending = None
            elif not self.match(editor):
                # A repeated m_FloatCurves can add a matching candidate even
                # when another track already has this binding identity.
                pending.append(editor)
            del editor

    def finish(self, tracks, unsupported) -> None:
        if not self.pending:
            return
        self.index_floats(tracks)
        for section, editors in self.pending.items():
            groups: dict[tuple[str, str], dict[str, _EditorCurve]] = {}
            if all(self.match(editor, groups) for editor in editors) and all(
                _euler_matches_rotation(prefix, group, self.transforms[path])
                for (path, prefix), group in groups.items()
            ):
                del unsupported[section]


def _unsupported_flow_row(value: str) -> bool:
    scalar = plain_scalar(value)
    return scalar.startswith(("{", "[")) and "".join(scalar.split()) not in ("{}", "[]")


def _skip_block_section(key, value, lines, indent, unsupported):
    """Check continuations before mapping() skips nested lines in either reader."""
    if key not in _BLOCK_SECTIONS:
        return False
    if plain_scalar(value):
        if _sequence_continues(lines, indent):
            unsupported[key] = None
            return True
        return False
    if flow := _next_flow_value(lines, indent):
        if _unsupported_flow_row(flow):
            unsupported[key] = None
        return True
    return False


def _parse_serialized_version(clip: AnimClipIR, value: str, unsupported: dict[str, None]) -> None:
    try:
        version = _int(value)
    except ValueError as error:
        raise ValueError(
            f"Unity AnimationClip serializedVersion must be an integer, got {plain_scalar(value)!r}"
        ) from error
    if version in (6, 7, 8):
        clip.yaml_version = version
    else:
        unsupported["serializedVersion"] = None
        warn(
            f"Unknown Unity AnimationClip serializedVersion {version}. Defaulting to 7.",
            stacklevel=5,
        )
        clip.yaml_version = 7


def _read_bounds_or_settings(key, value, lines, indent, clip, unsupported, preview):
    if plain_scalar(value):
        if _populated_section(value, lines, indent):
            unsupported[key] = None
        return
    if lines.current is None or lines.current[0] <= indent:
        return
    field_indent = lines.current[0]
    for field, scalar in mapping(lines, field_indent):
        if key == "m_Bounds" and field in ("m_Center", "m_Extent"):
            vector = parse_vector(scalar, "xyz")
            if not all(map(isfinite, vector)):
                raise ValueError(f"Animation bounds must be finite ({field})")
            setattr(clip.bounds, field[2:].lower(), vector)
        elif key == "m_AnimationClipSettings" and field in SETTINGS_FIELDS:
            _assign(clip.settings, SETTINGS_FIELDS[field], scalar, lines, field_indent)
            if preview is not None:
                start, stop, loop = preview.timing
                if field == "m_StartTime":
                    start = clip.settings.start_time
                elif field == "m_StopTime":
                    stop = clip.settings.stop_time
                elif field == "m_LoopTime":
                    loop = clip.settings.loop_time
                preview.timing = start, stop, loop
            if field == "m_StopTime":
                clip.settings.explicit_zero_stop = clip.settings.stop_time == 0.0


def _read_events(key, value, lines, indent, clip, budget, unsupported):
    if plain_scalar(value):
        if "".join(plain_scalar(value).split()) != "[]":
            unsupported[key] = None
        return
    for event_indent, first in sequence(lines, indent):
        budget.take("events", 1, MAX_EVENTS)
        if _unsupported_flow_row(first):
            unsupported[key] = None
            continue
        event = AnimEvent()
        for field, scalar in mapping(lines, event_indent, first):
            if field not in EVENT_FIELDS:
                continue
            if EVENT_FIELDS[field] not in RAW_REFERENCE_FIELDS and is_multiline_scalar(scalar, lines, event_indent):
                unsupported[key] = None
                continue
            _assign(event, EVENT_FIELDS[field], scalar, lines, event_indent)
        clip.events.append(event)


_OPAQUE_KEY_FIELDS = {"serializedVersion", "time", *_KEY_NUMBERS, "tangentMode", "weightedMode"}


def _mapping_reference(raw):
    # Unity may wrap a long flow reference across physical lines.
    token = raw.lstrip()[1:].strip()
    if token.startswith("{"):
        ref = ObjectRef.parse(" ".join(plain_scalar(line) for line in token.split("\n")))
    else:
        fields = _entry_fields(raw, 4)
        ref = ObjectRef.parse("{" + ", ".join(f"{k}: {plain_scalar(v)}" for k, v in fields) + "}")
    if not ref.is_valid:
        raise ValueError("Invalid pptrCurveMapping entry")
    return ref


def _opaque_keys(lines, depth, scalar, mapping_refs, budget):
    if plain_scalar(scalar):
        if plain_scalar(scalar) != "[]":
            raise ValueError("Invalid opaque keys")
        return
    count = 0
    for key_depth, first in sequence(lines, depth):
        count += 1
        budget.take("keyframes", 1, MAX_KEYFRAMES)
        fields = dict(_strict_fields(lines, key_depth, first))
        _int(fields.get("serializedVersion", "3"))
        if mapping_refs is None:
            if fields.keys() - _OPAQUE_KEY_FIELDS:
                raise ValueError("Unknown integer key field")
            key = _scalar_key(fields, budget)
            yield key.time, key.value
        else:
            if fields.keys() - {"time", "value", "serializedVersion"}:
                raise ValueError("Unknown PPtr key field")
            value = plain_scalar(fields["value"])
            if value.startswith("{"):
                ref = ObjectRef.parse(value)
                if ref not in mapping_refs[0]:
                    raise ValueError("Unmapped PPtr key")
            else:
                ref = _int(value)
                if not 0 <= ref < mapping_refs[1]:
                    raise ValueError("Invalid PPtr mapping index")
            yield validate_key_time(parse_float(fields["time"])), ref
    if not count:
        raise ValueError("Missing opaque keys")


def _curve_keys(lines, depth, scalar, mapping_refs, budget):
    if plain_scalar(scalar) or (lines.current and lines.current[1].startswith("-")):
        yield from _opaque_keys(lines, depth, scalar, mapping_refs, budget)
        return
    if not lines.current or lines.current[0] <= depth:
        raise ValueError("Missing opaque curve body")
    nested = lines.current[0]
    found = False
    for name, value in _strict_fields(lines, nested):
        if name == "m_Curve":
            found = True
            yield from _opaque_keys(lines, nested, value, mapping_refs, budget)
        elif name in CURVE_FIELDS or name == "serializedVersion":
            _int(value)
        else:
            raise ValueError("Unknown opaque curve metadata")
    if not found:
        raise ValueError("Missing m_Curve")


def _opaque_curve(raw, section, mapping_refs, budget):
    lines = Lines((raw,))
    depth, first = _entry_start(lines, 2)
    fields = {}
    start = end = previous = None
    count = 0
    for name, value in _strict_fields(lines, depth, first):
        fields[name] = value
        if name == "curve":
            for time, sample in _curve_keys(lines, depth, value, mapping_refs, budget):
                if end is None:
                    start = time
                elif time < end or (float32(time) == float32(end) and sample != previous):
                    raise ValueError("Ambiguous opaque key times")
                end, previous = time, sample
                count += 1
        elif name in ("flags", "serializedVersion", "classID"):
            _int(value)
        elif name in ("attribute", "path"):
            if not value.startswith(("'", '"')) and (
                value.startswith(("{", "[", "!", "*", "&", "|", ">")) or re.search(r":(?:\s|$)", plain_scalar(value))
            ):
                raise ValueError("Invalid opaque binding scalar")
            fields[name] = parse_string(value)
            fields[name].encode("utf-8")
        elif name != "script":
            raise ValueError("Unknown opaque curve field")
    script = ObjectRef.parse(fields["script"])
    if lines.current or "curve" not in fields or not fields["attribute"] or not script.is_valid:
        raise ValueError("Invalid opaque curve identity")
    return OpaqueCurveMeta(section, fields["path"], fields["attribute"], _int(fields["classID"]), script, start, end, count)


def _resolve_opaque(clip, blocks, rows, unsupported, budget):
    pptr, integer = _OPAQUE_SECTIONS
    mapping_rows = blocks.get("pptrCurveMapping", [])
    references = set()
    for raw in mapping_rows:
        try:
            references.add(_mapping_reference(raw))
        except ValueError:
            unsupported[_BINDINGS] = None
            break
    curves = {}
    for section in _OPAQUE_SECTIONS:
        if not blocks.get(section):
            continue
        try:
            refs = (references, len(mapping_rows)) if section == pptr else None
            curves[section] = [_opaque_curve(raw, section, refs, budget) for raw in blocks[section]]
        except _DecodedLimitError:
            raise
        except (KeyError, ValueError):
            unsupported[section] = None
            if section == pptr and mapping_rows:
                unsupported[_BINDINGS] = None
    if (mapping_rows or any(flag for _, flag, _ in rows)) and pptr not in curves:
        unsupported[_BINDINGS] = None
    if pptr in curves and not mapping_rows:
        unsupported[_BINDINGS] = None
    if not curves and integer not in unsupported:
        return [binding for binding, flag, _ in rows if not flag]

    # Match by identity, never by table position. Integer-marked float rows remain editable separately.
    regular = {binding_key(row) for row in derived_clip_bindings(clip)}
    by_key = {}
    for index, (binding, _, _) in enumerate(rows):
        by_key.setdefault(binding_key(binding), []).append(index)
    claimed = {}
    identities = set()
    for section, entries in curves.items():
        for curve in entries:
            keys = opaque_binding_keys(curve)
            matches = [i for key in keys for i in by_key.get(key, ())]
            if not identities.isdisjoint(keys) or not regular.isdisjoint(keys):
                unsupported[_BINDINGS] = None
            identities.update(keys)
            if section == integer and not rows:
                continue
            if len(matches) != 1:
                unsupported[_BINDINGS] = None
                continue
            index = matches[0]
            binding, flag, _ = rows[index]
            if flag != (section == pptr) or binding.is_int_curve != (section == integer):
                unsupported[_BINDINGS] = None
                continue
            claimed[index] = curve
    # Only ordinary runtime rows may survive a rejected opaque section in a partial copy.
    remaining = [row for i, (row, flag, _) in enumerate(rows) if not flag and i not in claimed]
    if any(flag and i not in claimed for i, (_, flag, _) in enumerate(rows)) or any(
        binding_key(row) not in regular for row in remaining
    ):
        unsupported[_BINDINGS] = None
    if _BINDINGS in unsupported or any(section in unsupported for section in curves):
        unsupported.update(dict.fromkeys(curves))
        remaining = [row for row in remaining if binding_key(row) in regular]
    elif curves:
        indices = {claimed[i]: n for n, i in enumerate(sorted(claimed))}
        blocks_yaml = (
            "".join(blocks[pptr]) if pptr in curves else "",
            "".join(blocks[integer]) if integer in curves else "", "".join(mapping_rows),
            "".join(rows[i][2] for i in sorted(claimed)),
        )
        digest = sha256()
        size = 0
        for block in blocks_yaml:
            encoded = block.encode("utf-8")
            digest.update(encoded)
            size += len(encoded)
        clip.opaque_sections = OpaqueSectionPayload(
            *blocks_yaml,
            curves=tuple(replace(c, binding_index=indices.get(c)) for group in curves.values() for c in group),
            has_v8_metadata=any(rows[i][0].metadata for i in claimed), source_yaml_version=clip.yaml_version,
            has_serialize_reference_curve=any(rows[i][0].is_serialize_reference_curve for i in claimed),
            raw_sha256=digest.hexdigest(), raw_bytes=size,
        )
    return remaining


def _read_runtime_section(key, value, lines, indent, clip, transforms, budget, unsupported, preview):
    if not plain_scalar(value):
        _read_tracks(lines, indent, key, clip, transforms, budget, unsupported, preview)
    elif "".join(plain_scalar(value).split()) != "[]":
        unsupported[key] = None


def _restore_binding_metadata(clip: AnimClipIR, bindings: list[ClipBinding], unsupported) -> None:
    if not bindings:
        return
    by_key = {}
    counts = Counter()
    for binding in bindings:
        key = binding_key(binding)
        counts[key] += 1
        if by_key.setdefault(key, binding) != binding:
            unsupported["m_ClipBindingConstant"] = None
    defaults = {binding_key(binding): binding.custom_type for binding in transform_clip_bindings(clip.transform_tracks)}
    counts.subtract(defaults.keys())
    for track in clip.float_tracks:
        derived = float_clip_binding(track)
        key = binding_key(derived)
        counts[key] -= 1
        defaults[key] = derived.custom_type
        if original := by_key.get(key):
            track.is_int_curve = original.is_int_curve
    # Each runtime track can account for one row. Preserve standalone tables,
    # but never append unverifiable rows to regenerated runtime bindings.
    if max(counts.values()) > (0 if defaults else 1):
        unsupported["m_ClipBindingConstant"] = None
        if defaults:
            by_key = {key: row for key, row in by_key.items() if key in defaults}
    clip.bindings = tuple(
        binding
        for key, binding in by_key.items()
        if binding.is_int_curve
        or binding.is_serialize_reference_curve
        or binding.metadata
        or binding.custom_type != defaults.get(key)
    )


def _is_bone_transform_axis(track: FloatTrack) -> bool:
    return bool(track.path) and track.class_id == 4 and track.attribute in _TRANSFORM_AXES


def _finish_clip(clip, transforms, bindings, mirrors, unsupported, legacy):
    rotation_paths = {path for path, track in transforms.items() if any(track.rotation or ())}
    euler_paths = {path for path, track in transforms.items() if any(track.euler or ())}
    populated = {}
    scalar_axes = set()
    for track in clip.float_tracks:
        if not track.keyframes:
            continue
        if populated.setdefault(_float_identity(track), track) != track:
            unsupported["m_FloatCurves"] = None
        if track.class_id == 4 and track.attribute in _TRANSFORM_AXES:
            field, index = _TRANSFORM_AXES[track.attribute]
            if field == "rotation":
                rotation_paths.add(track.path)
            elif field == "euler":
                euler_paths.add(track.path)
            axis = (track.path, field, index)
            channels = getattr(transforms.get(track.path), field, None)
            if axis in scalar_axes or (channels and channels[index]):
                unsupported["m_FloatCurves"] = None
            scalar_axes.add(axis)
    if not rotation_paths.isdisjoint(euler_paths):
        unsupported["dual rotation/euler curves"] = None
    _restore_binding_metadata(clip, bindings, unsupported)
    mirrors.finish(clip.float_tracks, unsupported)
    clip.unsupported_sections = tuple(unsupported)
    # Generic clips can carry Animator root motion alongside their skeleton curves.
    has_bone_transforms = any(track.path for track in clip.transform_tracks) or any(
        _is_bone_transform_axis(track) for track in clip.float_tracks
    )
    if legacy:
        clip.clip_type = ClipType.LEGACY
    elif any(is_humanoid_exclusive_float_track(track) for track in clip.float_tracks):
        clip.clip_type = ClipType.HUMANOID
    elif not has_bone_transforms and any(is_humanoid_float_track(track) for track in clip.float_tracks):
        clip.clip_type = ClipType.HUMANOID
    return clip


def _read_clip(lines: Lines, indent: int, *, serialized: bool, preview=None) -> AnimClipIR:
    clip = AnimClipIR("")
    transforms: dict[str, TransformTrack] = {}
    unsupported: dict[str, None] = {}
    mirrors = _EditorMirrors(transforms)
    blocks = {}
    rows = []
    budget = _DecodeBudget()
    legacy = False
    has_sample_rate = False
    for key, value in mapping(lines, indent):
        if _skip_block_section(key, value, lines, indent, unsupported):
            continue
        if preview is not None:
            if key == "m_Name":
                preview.name = parse_string(value)
            elif key == "m_SampleRate":
                preview.rate = _sample_rate(value)
            elif key in TRANSFORM_SECTIONS:
                preview.transforms |= _populated_section(value, lines, indent)
        if key in CLIP_FIELDS:
            if is_multiline_scalar(value, lines, indent):
                unsupported[key] = None
                continue
            _assign(clip, CLIP_FIELDS[key], value, lines, indent)
            if key == "m_SampleRate":
                has_sample_rate = True
        elif key == "serializedVersion":
            serialized = True
            _parse_serialized_version(clip, value, unsupported)
        elif key == "m_Legacy":
            legacy = parse_bool(value)
        elif key in TRANSFORM_SECTIONS or key == "m_FloatCurves":
            _read_runtime_section(key, value, lines, indent, clip, transforms, budget, unsupported, preview)
        elif key in (*_OPAQUE_SECTIONS, _BINDINGS):
            try:
                if key in blocks:
                    raise ValueError("Duplicate section")
                blocks[key] = []
                if key == _BINDINGS:
                    if plain_scalar(value):
                        if _populated_section(value, lines, indent):
                            unsupported[key] = None
                    elif lines.current and lines.current[0] > indent:
                        _read_bindings(lines, lines.current[0], unsupported, rows, blocks)
                else:
                    for raw in _raw_entries(value, lines, indent):
                        budget.take("tracks", 1, MAX_TRACKS)
                        blocks[key].append(raw)
            except _DecodedLimitError:
                raise
            except ValueError:
                unsupported[key] = None
        elif key in _HARD_UNSUPPORTED_SECTIONS:
            if _has_compressed_data(value, lines, indent):
                unsupported[key] = None
        elif key in _EDITOR_SECTIONS:
            entries = _read_editor_bindings(value, lines, indent, budget)
            mirrors.record(key, entries, clip.float_tracks, unsupported)
        elif key in ("m_Bounds", "m_AnimationClipSettings"):
            _read_bounds_or_settings(key, value, lines, indent, clip, unsupported, preview)
        elif key == "m_Events":
            _read_events(key, value, lines, indent, clip, budget, unsupported)
    if preview is not None:
        preview.event_count = budget.events
        preview.legacy = legacy
    # Minimal clips can use the default rate. A serialized clip may have been cut after its curves.
    clip.missing_sample_rate = serialized and not has_sample_rate
    clip.transform_tracks.extend(transforms.values())
    bindings = _resolve_opaque(clip, blocks, rows, unsupported, budget)
    clip.has_unicode_infinity = budget.has_unicode_infinity
    return _finish_clip(clip, transforms, bindings, mirrors, unsupported, legacy)


def _parse_lines(source: str | TextIO, *, preview=None) -> AnimClipIR:
    if isinstance(source, str):
        lines = Lines((source,))
    else:
        lines = Lines(iter(lambda: "".join(source.readlines(64 * 1024)), ""))
    documents = 0
    anchor = None
    serialized = False
    while lines.current is not None:
        indent, content = lines.current
        lines.advance()
        if indent != 0:
            continue
        if content.startswith("---"):
            documents += 1
            serialized = "!u!74" in plain_scalar(content).split()
            anchor = re.search(r"(?<!\S)&([A-Za-z0-9_-]+)(?=\s|$)", plain_scalar(content))
        elif content.startswith("AnimationClip:"):
            break
        elif documents == 0 and not content.startswith(("%", "...")):
            documents = 1  # The first YAML document may omit its separator.
    else:
        raise ValueError(_NO_CLIP_ERROR)

    if lines.current and lines.current[0]:
        clip = _read_clip(lines, lines.current[0], serialized=serialized, preview=preview)
    else:
        clip = AnimClipIR("", missing_sample_rate=serialized)
    if anchor is not None:
        clip.document_file_id = anchor[1]
    clip.has_multiple_documents = documents > 1
    while lines.current is not None:
        indent, content = lines.current
        if indent == 0 and content.startswith("---"):
            clip.has_multiple_documents = True
            break
        lines.advance()
    if clip.has_multiple_documents:
        clip.unsupported_sections += ("multiple_yaml_documents",)
    return clip


def parse_anim_text(text: str) -> AnimClipIR:
    """Parse the first AnimationClip document in Unity YAML text."""
    text = text.removeprefix("\ufeff")
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _parse_lines(text)


class _StreamError(ValueError):
    """An input byte or size violation takes precedence over serialization."""


def _check_size(size: int, limit: int | None) -> None:
    if limit is not None and size > limit:
        raise _StreamError(f"AnimationClip file exceeds the size limit ({size} > {limit} bytes)")


class _SizeLimitedReader(RawIOBase):
    def __init__(self, source: RawIOBase, limit: int | None, *, digest=None) -> None:
        self.digest = digest
        self.source = source
        self.limit = limit
        self.size = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: bytearray | memoryview) -> int:
        view = memoryview(buffer)
        if self.limit is not None:
            view = view[: self.limit - self.size + 1]
        count = self.source.readinto(view)
        _check_size(self.size + count, self.limit)
        chunk = view[:count]
        if b"\x00" in chunk.tobytes():
            raise _StreamError(_BINARY_ANIM_ERROR)
        if self.digest is not None:
            self.digest.update(chunk)
        self.size += count
        return count


@contextmanager
def _bounded_stream(path, max_bytes, digest):
    with path.open("rb", buffering=0) as source:
        info = fstat(source.fileno())
        if not S_ISREG(info.st_mode):
            raise ValueError(_REGULAR_FILE_ERROR)
        reader = _SizeLimitedReader(source, max_bytes, digest=digest)
        with BufferedReader(reader) as content:
            yield content, reader, info


def read_anim_bytes(path: Path, *, max_bytes: int | None):
    """Read a bounded snapshot and metadata from the same file descriptor."""
    validate_byte_limit(max_bytes)
    regular_file_size(path, error=_REGULAR_FILE_ERROR)
    with _bounded_stream(path, max_bytes, None) as (content, _, info):
        _check_size(info.st_size, max_bytes)
        return content.read(), info


def parse_anim_bytes(raw: bytes) -> AnimClipIR:
    if b"\x00" in raw:
        raise ValueError(_BINARY_ANIM_ERROR)
    try:
        with TextIOWrapper(BytesIO(raw), encoding="utf-8-sig") as text:
            return _parse_lines(text)
    except UnicodeDecodeError as error:
        raise ValueError(_BINARY_ANIM_ERROR) from error


def parse_anim_file(path: str | PathLike[str], *, max_bytes: int | None = DEFAULT_MAX_ANIM_BYTES) -> AnimClipIR:
    """Parse a UTF-8 Unity .anim file, with no size limit when max_bytes is None."""
    validate_byte_limit(max_bytes)
    path = Path(path)
    size = regular_file_size(path, error=_REGULAR_FILE_ERROR)
    _check_size(size, max_bytes)
    return _parse_file_stream(path, max_bytes)[0]


def parse_anim_snapshot(path: Path, *, max_bytes: int | None):
    """Parse and fingerprint the same bytes, including any trailing YAML documents."""
    validate_byte_limit(max_bytes)
    _check_size(regular_file_size(path, error=_REGULAR_FILE_ERROR), max_bytes)
    digest = sha256()
    clip, info, size = _parse_file_stream(path, max_bytes, digest=digest)
    return clip, info, size, digest.hexdigest()


def _parse_file_stream(path, max_bytes, *, digest=None):
    with _bounded_stream(path, max_bytes, digest) as (content, reader, info):
        try:
            with TextIOWrapper(content, encoding="utf-8-sig") as text:
                clip = _parse_lines(text)
                while content.read(64 * 1024):
                    pass
                return clip, info, reader.size
        except UnicodeDecodeError as error:
            raise ValueError(_BINARY_ANIM_ERROR) from error


def review_anim_destination(path: Path, *, max_bytes: int | None, digest_only: bool, preserved_by=None):
    """Hash the reviewed stream to EOF, deferring YAML errors until after serialization."""
    validate_byte_limit(max_bytes)
    _check_size(regular_file_size(path, error=_REGULAR_FILE_ERROR), max_bytes)
    digest = sha256()
    error = None
    with _bounded_stream(path, max_bytes, digest) as (content, reader, info):
        _check_size(info.st_size, max_bytes)
        with TextIOWrapper(content, encoding="utf-8-sig") as text:
            if not digest_only:
                try:
                    existing = _parse_lines(text)
                    skipped = existing.overwrite_blockers + existing.unpreserved_opaque(preserved_by)
                except _StreamError:
                    raise
                except UnicodeDecodeError:
                    error = ValueError(_BINARY_ANIM_ERROR)
                except ValueError as failure:
                    # Avoid retaining the parsed tree through the traceback.
                    error = ValueError(str(failure))
                else:
                    if skipped:
                        error = ValueError(f"Cannot overwrite a clip with skipped sections ({', '.join(skipped)})")
            # TextIOWrapper may have read ahead. Those bytes already passed through the digest.
            while content.read(64 * 1024):
                pass
            if reader.size != info.st_size or not _same_file_state(info, fstat(reader.source.fileno())):
                raise ValueError("Animation destination changed during verification")
    return info, digest.digest(), error


def _same_file_state(before, after):
    return all(getattr(before, field) == getattr(after, field) for field in (
        "st_dev", "st_ino", "st_mode", "st_size", "st_mtime_ns",
    ))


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
    has_activation_tracks: bool = False


def _preview_float_tracks(
    lines: Lines, indent: int, unsupported: dict[str, None], *, at_eof: bool
) -> Iterable[FloatTrack]:
    for depth, first in sequence(lines, indent):
        if _unsupported_flow_row(first):
            unsupported["m_FloatCurves"] = None
            continue
        track = FloatTrack("", "")
        for key, value in mapping(lines, depth, first):
            if key in ("attribute", "path"):
                setattr(track, key, parse_string(value))
            elif key == "classID":
                with suppress(ValueError):
                    track.class_id = _int(value)
            elif key == "script":
                track.script = _read_reference(value, lines, depth)
        # Later fields can change the binding of a cut-off track.
        if at_eof or lines.current is not None:
            yield track


def _has_compressed_data(value: str, lines: Lines, indent: int) -> bool:
    # Even a malformed nested mapping must protect the destination from replacement.
    if not plain_scalar(value) and lines.current and lines.current[0] > indent:
        return "".join(_next_flow_value(lines, indent).split()) not in ("[]", "{}")
    return _populated_section(value, lines, indent)


def _populated_section(value: str, lines: Lines, indent: int) -> bool:
    scalar = plain_scalar(value)
    if scalar and _sequence_continues(lines, indent):
        return True
    scalar = scalar or _next_flow_value(lines, indent)
    if scalar:
        return "".join(scalar.split()) not in ("[]", "{}")
    return bool(
        lines.current and lines.current[0] >= indent and (lines.current[1] == "-" or lines.current[1].startswith("- "))
    )


def _preview_tail(tail: list[str], indent: int, seen_in_head: set[str]) -> Lines | None:
    # Skip leading entries inside a curve before looking for top-level fields.
    nested = " " * (indent + 1)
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


def _preview_lines(data: bytes, *, at_eof: bool, encoding: str = "utf-8") -> list[str]:
    lines = data.decode(encoding, errors="replace").splitlines()
    if not at_eof and lines and not data.endswith((b"\n", b"\r")):
        lines.pop()
    return lines


def _preview_document_end(data: bytes, start: int, *, at_eof: bool) -> int:
    while (index := data.find(b"\n---", start)) != -1:
        start = index + 4
        if start == len(data):
            return index if at_eof else len(data)
        if data[start] in b" \t\r\n\v\f-":
            return index
    return len(data)


def _preview_chunk_tracks(chunk: bytes, indent: int, unsupported: dict[str, None]) -> Iterable[FloatTrack]:
    clip = _CLIP_START.search(chunk)
    if clip is None:
        return
    end = min(_preview_document_end(chunk, clip.end(), at_eof=False) + 1, len(chunk))
    offset = chunk.find(b"\n" + b" " * indent + b"m_FloatCurves:", clip.end(), end)
    if offset != -1:
        lines = Lines(_preview_lines(chunk[offset + 1 : end], at_eof=False))
        first = next(mapping(lines, indent), None)
        if first and not plain_scalar(first[1]):
            yield from _preview_float_tracks(lines, indent, unsupported, at_eof=False)


def _preview_middle_fields(
    source: BinaryIO,
    chunk: bytes,
    size: int,
    indent: int,
    markers: dict[bytes, int],
) -> Iterator[tuple[str, str, Lines]]:
    if not markers:
        return
    # Include enough of the tail to classify a block starting at the window boundary.
    end = min(_PREVIEW_WINDOW + _MIDDLE_SCAN_LIMIT, max(len(chunk), size - _PREVIEW_WINDOW + _MIDDLE_SETTINGS_WINDOW))
    offset = min(len(chunk), end)
    seek_needed = True

    def read_more(count: int) -> bytes:
        nonlocal offset, seek_needed
        count = min(count, end - offset)
        if count <= 0:
            return b""
        if seek_needed:
            source.seek(offset)
            seek_needed = False
        block = source.read(count)
        offset += len(block)
        return block

    prefix = b"\n" + b" " * indent
    # Include the line that may have been cut off at the end of the head.
    start = max(0, chunk.rfind(b"\n", 0, _PREVIEW_WINDOW))
    data = chunk[start:offset]
    cursor = 0
    overlap = max(_MIDDLE_SCAN_OVERLAP, len(prefix) + max(map(len, markers)))
    while data and markers:
        document_end = _preview_document_end(data, cursor, at_eof=offset == size)
        match = next(
            (
                field
                for field in _MIDDLE_FIELD.finditer(data, cursor + len(prefix), document_end)
                if field[0] in markers and data.startswith(prefix, field.start() - len(prefix))
            ),
            None,
        )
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
        window_end = position + width
        if marker == b"m_FloatCurves:":
            # Binding fields may follow long key lists. Use all available bytes,
            # including the rest of the initial read when it overlaps the tail.
            window_end = max(window_end, len(data))
        elif width == _MIDDLE_SCALAR_WINDOW and (newline := data.find(b"\n", cursor, window_end)) != -1:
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
            if field == "m_StartTime":
                start = _timing_float(scalar, "start_time")
            elif field == "m_StopTime":
                stop = _timing_float(scalar, "stop_time")
            elif field == "m_LoopTime":
                loop = parse_bool(scalar)
    return start, stop, loop


def inspect_anim_preview(path: str | PathLike[str]) -> AnimHeaderPreview:
    """Read clip facts and check bindings and editor mirrors within the preview window."""
    path = Path(path)
    regular_file_size(path, error=_REGULAR_FILE_ERROR)
    with path.open("rb") as source:
        if not S_ISREG(fstat(source.fileno()).st_mode):
            raise ValueError(_REGULAR_FILE_ERROR)
        return _read_anim_preview(source, path.stem)


@dataclass(slots=True)
class _PreviewState:
    name: str
    complete: bool
    rate: float | None = None
    timing: _PreviewTiming = (None, None, None)
    legacy: bool = False
    legacy_seen: bool = False
    humanoid_exclusive: bool = False
    humanoid_motion: bool = False
    transforms: bool = False
    bone_transforms: bool = False
    blendshapes: bool = False
    activation_tracks: bool = False
    float_curves_empty: bool = False
    event_count: int = 0

    def observe_float(self, track: FloatTrack) -> None:
        if is_humanoid_exclusive_float_track(track):
            self.humanoid_exclusive = True
        elif is_humanoid_float_track(track):
            self.humanoid_motion = True
        elif _is_bone_transform_axis(track):
            self.transforms = self.bone_transforms = True
        elif is_blendshape_float_track(track):
            self.blendshapes = True
        elif is_activation_float_track(track):
            self.activation_tracks = True


def _preview_windows(source: BinaryIO, chunk: bytes, complete: bool):
    if not complete:
        boundary = chunk.rfind(b"\n")
        preview = chunk[:boundary] if boundary != -1 else chunk[: -min(3, len(chunk))]
        try:
            preview.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError(_BINARY_ANIM_ERROR) from error
    prefix = chunk if complete else chunk[:_PREVIEW_WINDOW]
    head = Lines(_preview_lines(prefix, at_eof=complete, encoding="utf-8-sig"))
    size = len(chunk)
    tail = None
    if not complete:
        size = source.seek(0, SEEK_END)
        window_size = _PREVIEW_WINDOW + 1
        if size > _PREVIEW_WINDOW:
            source.seek(size - window_size)
            raw = source.read(window_size)
            if b"\x00" in raw:
                raise ValueError(_BINARY_ANIM_ERROR)
            complete_tail = raw if raw[:1] in (b"\n", b"\r") else raw[raw.find(b"\n") + 1:]
            try:
                complete_tail.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(_BINARY_ANIM_ERROR) from error
            tail_text = complete_tail.decode("utf-8")
            tail = tail_text.splitlines()

    while head.current is not None:
        if head.current[0] == 0 and head.current[1].startswith("AnimationClip:"):
            break
        head.advance()
    else:
        raise ValueError(_NO_CLIP_ERROR)
    head.advance()
    return head, size, tail


def _read_preview_field(
    state: _PreviewState,
    key: str,
    value: str,
    lines: Lines,
    indent: int,
    at_eof: bool,
    unsupported: dict[str, None],
) -> None:
    if _skip_block_section(key, value, lines, indent, unsupported):
        return
    if key == "m_Name":
        state.name = parse_string(value)
    elif key == "m_SampleRate":
        state.rate = _sample_rate(value)
    elif key == "m_Legacy":
        state.legacy = parse_bool(value)
        state.legacy_seen = True
    elif key in TRANSFORM_SECTIONS:
        populated = _populated_section(value, lines, indent)
        state.transforms |= populated
        # Only a complete window can distinguish root-only curves from a cut-off skeleton.
        if populated and state.complete and not state.bone_transforms:
            state.bone_transforms = any(
                field == "path" and parse_string(scalar)
                for depth, first in sequence(lines, indent)
                for field, scalar in mapping(lines, depth, first)
            )
    elif key == "m_FloatCurves":
        if plain_scalar(value):
            if "".join(plain_scalar(value).split()) != "[]":
                unsupported[key] = None
        else:
            for track in _preview_float_tracks(lines, indent, unsupported, at_eof=at_eof):
                state.observe_float(track)
    elif key == "m_Events" and not plain_scalar(value):
        for depth, first in sequence(lines, indent):
            state.event_count += 1
            for _ in mapping(lines, depth, first):
                pass
    elif key in _HARD_UNSUPPORTED_SECTIONS:
        if _has_compressed_data(value, lines, indent):
            unsupported[key] = None
    elif key in _OPAQUE_SECTIONS and _populated_section(value, lines, indent):
        # A partial window cannot verify binding membership. Report only definite failures.
        if plain_scalar(value) or (lines.current and lines.current[1] == "- curve: []"):
            unsupported[key] = None
    elif key == _BINDINGS:
        if plain_scalar(value):
            if _populated_section(value, lines, indent):
                unsupported[key] = None
        elif lines.current and lines.current[0] > indent:
            depth = lines.current[0]
            for name, scalar in mapping(lines, depth):
                if name in {"genericBindings", "pptrCurveMapping"} and plain_scalar(scalar):
                    if _populated_section(scalar, lines, depth):
                        unsupported[key] = None
    elif key == "m_AnimationClipSettings":
        state.timing = _preview_settings(lines, indent, state.timing)


def _scan_preview_middle(
    state: _PreviewState,
    source: BinaryIO,
    chunk: bytes,
    size: int,
    indent: int,
    seen_in_head: set[str],
    head: Lines,
    unsupported: dict[str, None],
) -> None:
    float_in_head = "m_FloatCurves" in seen_in_head
    curves_in_head = float_in_head or not seen_in_head.isdisjoint(TRANSFORM_SECTIONS)
    if state.complete or head.current is not None:
        return
    if float_in_head:
        for track in _preview_chunk_tracks(chunk, indent, unsupported):
            state.observe_float(track)
            if state.activation_tracks and state.blendshapes and (state.humanoid_exclusive or state.legacy):
                break
    markers = {
        (section + ":").encode(): _MIDDLE_SETTINGS_WINDOW
        for section in _PREVIEW_UNSUPPORTED_SECTIONS if section not in unsupported
    }
    if curves_in_head and state.rate is None:
        markers[b"m_SampleRate:"] = _MIDDLE_SCALAR_WINDOW
    if curves_in_head and state.timing[:2] == (None, None):
        markers[b"m_AnimationClipSettings:"] = _MIDDLE_SETTINGS_WINDOW
    if not float_in_head:
        markers[b"m_FloatCurves:"] = _MIDDLE_SCAN_WINDOW
    # RootT/RootQ alone only imply Humanoid when no skeleton accompanies them.
    if not state.transforms and (not float_in_head or state.humanoid_motion):
        for section in TRANSFORM_SECTIONS:
            if section not in seen_in_head:
                markers[(section + ":").encode()] = _MIDDLE_SETTINGS_WINDOW
    for key, value, lines in _preview_middle_fields(source, chunk, size, indent, markers):
        if key == "m_FloatCurves" and state.legacy_seen and state.transforms:
            state.float_curves_empty = "".join(plain_scalar(value).split()) == "[]"
        _read_preview_field(state, key, value, lines, indent, False, unsupported)


def _finish_preview(state: _PreviewState, sections: tuple[str, ...]) -> AnimHeaderPreview:
    complete = state.complete
    has_skeleton = state.bone_transforms if complete else state.transforms
    if state.legacy:
        kind = "Legacy"
    elif (state.humanoid_exclusive or (state.humanoid_motion and not has_skeleton)) and (complete or state.legacy_seen):
        kind = "Humanoid"
    else:
        kind = "Generic" if complete or state.float_curves_empty else "Type pending import"
    return AnimHeaderPreview(
        state.name,
        kind,
        state.rate,
        *state.timing,
        state.transforms or state.humanoid_exclusive or state.humanoid_motion,
        state.blendshapes,
        state.event_count,
        sections,
        complete,
        state.activation_tracks,
    )


def _read_anim_preview(source: BinaryIO, name: str) -> AnimHeaderPreview:
    chunk = source.read(_HEADER_SCAN_LIMIT + 1)
    if b"\x00" in chunk:
        raise ValueError(_BINARY_ANIM_ERROR)
    complete = len(chunk) <= _HEADER_SCAN_LIMIT
    if complete:
        try:
            text = chunk.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError(_BINARY_ANIM_ERROR) from error
        state = _PreviewState(name, True)
        # A malformed runtime curve may still have a readable header.
        with suppress(ValueError):
            clip = _parse_lines(text.replace("\r\n", "\n").replace("\r", "\n"), preview=state)
            return _finish_preview(state, clip.unsupported_sections)
    head, size, tail = _preview_windows(source, chunk, complete)
    state = _PreviewState(name, complete)
    unsupported: dict[str, None] = {}
    if head.current is not None and head.current[0] > 0:
        indent = head.current[0]
        seen_in_head: set[str] = set()
        for key, value in mapping(head, indent):
            seen_in_head.add(key)
            _read_preview_field(state, key, value, head, indent, complete, unsupported)
        if tail is not None and head.current is None and (lines := _preview_tail(tail, indent, seen_in_head)):
            for key, value in mapping(lines, indent):
                _read_preview_field(state, key, value, lines, indent, True, unsupported)
        _scan_preview_middle(state, source, chunk, size, indent, seen_in_head, head, unsupported)
    return _finish_preview(state, tuple(unsupported))


def inspect_anim_header(path: str | PathLike[str]) -> tuple[str, str, float | None]:
    """Return the name, clip type, and sample rate from the bounded preview."""
    preview = inspect_anim_preview(path)
    return preview.name, preview.clip_type, preview.sample_rate
