# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Shared field names and scalar helpers for Unity's YAML subset."""

import re
from collections.abc import Iterable, Iterator
from math import inf, isfinite, nan
from os import PathLike
from pathlib import Path
from stat import S_ISREG

TRANSFORM_SECTIONS = {
    "m_RotationCurves": ("rotation", "xyzw"),
    "m_EulerCurves": ("euler", "xyz"),
    "m_PositionCurves": ("position", "xyz"),
    "m_ScaleCurves": ("scale", "xyz"),
}
CLIP_FIELDS = {
    "m_ObjectHideFlags": "object_hide_flags",
    "m_Name": "name",
    "m_Compressed": "compressed",
    "m_UseHighQualityCurve": "use_high_quality_curve",
    "m_SampleRate": "sample_rate",
    "m_WrapMode": "wrap_mode",
    "m_HasGenericRootTransform": "has_generic_root_transform",
    "m_HasMotionFloatCurves": "has_motion_float_curves",
}
CURVE_FIELDS = {
    "m_PreInfinity": "pre_infinity",
    "m_PostInfinity": "post_infinity",
    "m_RotationOrder": "rotation_order",
}
SETTINGS_FIELDS = {
    "m_AdditiveReferencePoseClip": "additive_reference_pose_clip",
    "m_AdditiveReferencePoseTime": "additive_reference_pose_time",
    "m_StartTime": "start_time",
    "m_StopTime": "stop_time",
    "m_OrientationOffsetY": "orientation_offset_y",
    "m_Level": "level",
    "m_CycleOffset": "cycle_offset",
    "m_HasAdditiveReferencePose": "has_additive_reference_pose",
    "m_LoopTime": "loop_time",
    "m_LoopBlend": "loop_blend",
    "m_LoopBlendOrientation": "loop_blend_orientation",
    "m_LoopBlendPositionY": "loop_blend_position_y",
    "m_LoopBlendPositionXZ": "loop_blend_position_xz",
    "m_KeepOriginalOrientation": "keep_original_orientation",
    "m_KeepOriginalPositionY": "keep_original_position_y",
    "m_KeepOriginalPositionXZ": "keep_original_position_xz",
    "m_HeightFromFeet": "height_from_feet",
    "m_Mirror": "mirror",
}
EVENT_FIELDS = {
    "time": "time",
    "functionName": "function_name",
    "data": "data",
    "objectReferenceParameter": "object_reference_parameter",
    "floatParameter": "float_parameter",
    "intParameter": "int_parameter",
    "messageOptions": "message_options",
}

RAW_REFERENCE_FIELDS = {"additive_reference_pose_clip", "object_reference_parameter", "script"}

_COMMENT = re.compile(r"(?<!\S)#")
_FLOW_TOKEN = re.compile(r"""(?<=[\s{\[,:?])(?:"(?:[^"\\]|\\.)*"|'(?:[^']|'')*')|(?<!\S)#.*|[{}]""")
_FLOW_QUOTED = r"""(?:"(?:[^"\\]|\\.)*"|'(?:[^']|'')*')"""
_QUOTED_KEY = re.compile(rf"({_FLOW_QUOTED})\s*:")
_FLOW_TOKENS = re.compile(rf"{_FLOW_QUOTED}|[\[\]{{}},]")
_FLOW_COMMENTS = re.compile(rf"({_FLOW_QUOTED})|(?<!\S)\#[^\n]*")
_DOUBLE_QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"\s*(?:#.*)?\Z')
_SINGLE_QUOTED = re.compile(r"'((?:[^']|'')*)'\s*(?:#.*)?\Z")
_ESCAPE = re.compile(r"\\(x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|.)")
_ESCAPES = {
    "0": "\0",
    "a": "\a",
    "b": "\b",
    "t": "\t",
    "\t": "\t",
    "n": "\n",
    "v": "\v",
    "f": "\f",
    "r": "\r",
    "e": "\x1b",
    " ": " ",
    '"': '"',
    "/": "/",
    "\\": "\\",
    "N": "\x85",
    "_": "\xa0",
    "L": "\u2028",
    "P": "\u2029",
}
INFINITY_TOKEN = re.compile(r"[+-]?(?:inf(?:inity)?|\.inf|1\.#inf[0-9]*|∞)|−∞", re.IGNORECASE | re.ASCII)
_NAN_TOKENS = frozenset((".nan", "1.#qnan", "-1.#qnan", "1.#ind", "-1.#ind", "1.#snan", "-1.#snan"))
_KEYWORDS = frozenset(
    (
        "y",
        "n",
        "yes",
        "no",
        "true",
        "false",
        "on",
        "off",
        "null",
        "~",
        "inf",
        "infinity",
        "nan",
        ".inf",
        ".nan",
        "+.inf",
    )
)
_NUMBER_OR_DATE = re.compile(
    r"[+]?(?:0(?:x[\da-fA-F_]+|b[01_]+|o[0-7_]+)|"
    r"(?:[0-9][0-9_]*(?::[0-5]?[0-9])*(?:\.[0-9_]*)?|\.[0-9_]+)(?:[eE][+-]?[0-9]+)?)\Z"
    r"|\d{4}-\d{1,2}-\d{1,2}(?:\Z|[Tt \t])"
)
_STRING_ESCAPES = {'"': '\\"', "\\": "\\\\", "\0": "\\0", "\t": "\\t", "\r": "\\r", "\n": "\\n"}


def _decode_escape(match: re.Match[str]) -> str:
    escape = match[1]
    if len(escape) > 1:
        return chr(int(escape[1:], 16))
    if escape not in _ESCAPES:
        raise ValueError(f"Invalid YAML escape: {match[0]!r}")
    return _ESCAPES[escape]


def plain_scalar(text: str) -> str:
    """Trim a plain scalar and its optional whitespace-separated comment."""
    if "#" in text:
        text = _COMMENT.split(text, maxsplit=1)[0]
    return text.strip()


def _flow_line(text: str, depth: int) -> tuple[str, int]:
    for match in _FLOW_TOKEN.finditer(text):
        token = match[0]
        if token.startswith("#"):
            return text[: match.start()].rstrip(), depth
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
    return text, depth


def validate_byte_limit(max_bytes: int | None) -> None:
    if max_bytes is not None and (not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0):
        raise ValueError("max_bytes must be a positive integer")


def regular_file_size(path: Path, *, error: str = "Path must be a regular file") -> int:
    info = path.stat()
    if not S_ISREG(info.st_mode):
        raise ValueError(error)
    return info.st_size


def read_bounded_text(path: str | PathLike[str], *, max_bytes: int | None, encoding: str = "utf-8-sig") -> str:
    """Read a regular text file, enforcing the byte limit before and during the read."""
    validate_byte_limit(max_bytes)
    path = Path(path)
    size = regular_file_size(path)
    if max_bytes is not None and size > max_bytes:
        raise ValueError(f"File exceeds the size limit ({size} > {max_bytes} bytes)")
    with path.open("rb") as source:
        data = source.read() if max_bytes is None else source.read(max_bytes + 1)
    if max_bytes is not None and len(data) > max_bytes:
        raise ValueError(f"File exceeds the size limit ({len(data)} > {max_bytes} bytes)")
    return data.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")


def is_block_scalar(text: str) -> bool:
    """Recognize a YAML block scalar indicator, including indentation and chomping."""
    return re.fullmatch(r"[|>](?:[1-9][-+]?|[-+][1-9]?)?", plain_scalar(text)) is not None


def parse_string(text: str) -> str:
    """Read a single-line Unity YAML string scalar."""
    if text.startswith('"'):
        match = _DOUBLE_QUOTED.fullmatch(text)
        if match:
            return _ESCAPE.sub(_decode_escape, match[1])
    elif text.startswith("'"):
        match = _SINGLE_QUOTED.fullmatch(text)
        if match:
            return match[1].replace("''", "'")
    else:
        return plain_scalar(text)
    raise ValueError(f"Invalid quoted YAML string: {text!r}")


def parse_float(text: str) -> float:
    """Read decimal floats and Unity/YAML spellings for infinity and NaN."""
    text = plain_scalar(text)
    try:
        return float(text)
    except ValueError:
        if INFINITY_TOKEN.fullmatch(text):
            return -inf if text.startswith(("-", "−")) else inf
        if text.lower() in _NAN_TOKENS:
            return nan
        raise


class Lines:
    """One line of lookahead over individual lines or chunks ending on line boundaries."""

    def __init__(self, lines: Iterable[str]) -> None:
        self._chunks = iter(lines)
        self._chunk = ""
        self._start = self._next = 0
        self.current: tuple[int, str] | None = None
        self.advance()

    def advance(self, raw_lines: list[str] | None = None) -> None:
        """Read the next non-comment, non-blank line."""
        while True:
            while self._next >= len(self._chunk):
                chunk = next(self._chunks, None)
                if chunk is None:
                    self.current = None
                    return
                self._chunk = chunk
                self._next = 0
            self._start = self._next
            newline = self._chunk.find("\n", self._start)
            self._next = len(self._chunk) if newline == -1 else newline + 1
            raw = self._chunk[self._start : self._next]
            content = raw.lstrip(" ")
            if content and content[0] not in "#\r\n":
                self.current = (len(raw) - len(content), content.rstrip())
                return
            if raw_lines is not None:
                raw_lines.append(raw)

    def take_entry(self, indent: int) -> str:
        """Capture one sequence item, including trivia and lines crossing chunk boundaries."""
        parts = []
        while self.current and (not parts or self.current[0] > indent):
            parts.append(self._chunk[self._start:self._next])
            self.advance(parts)
        raw = "".join(parts)
        return raw if raw.endswith("\n") else raw + "\n"

    def match_rows(self, pattern: re.Pattern[str]) -> Iterator[re.Match[str]]:
        """Consume complete consecutive rows, leaving the first unmatched line current."""
        if self.current is None:
            return
        start = self._start
        while match := pattern.match(self._chunk, start):
            if match.end() == start:
                break
            start = match.end()
            yield match
        if start != self._start:
            self._next = start
            self.advance()


def is_multiline_scalar(text: str, lines: Lines, indent: int) -> bool:
    """Check a scalar field before mapping skips its indented continuation."""
    return is_block_scalar(text) or (lines.current is not None and lines.current[0] > indent)


def mapping(lines: Lines, indent: int, first: str = "", *, strict=False) -> Iterator[tuple[str, str]]:
    """Yield fields at this depth; callers may consume nested blocks."""
    while first or (lines.current is not None and lines.current[0] >= indent):
        if first:
            content, first = first, ""
        else:
            depth, content = lines.current
            lines.advance()
            if depth != indent or content.startswith("-"):
                if strict:
                    raise ValueError("Unexpected indentation in Unity mapping")
                continue
        if strict and not re.match(r"[A-Za-z0-9_]+ *:(?:\s|$)", content):
            raise ValueError("Malformed Unity mapping field")
        if content.startswith(('"', "'")) and (quoted := _QUOTED_KEY.match(content)):
            key = parse_string(quoted[1])
            value = content[quoted.end() :]
        else:
            key, _, value = content.partition(":")
            key = key.strip()
        value = value.lstrip()
        if value.startswith("{"):
            value, depth = _flow_line(value, 0)
            parts = [value]
            while depth > 0 and lines.current and lines.current[0] > indent:
                content, depth = _flow_line(" " + lines.current[1], depth)
                parts.append(content)
                lines.advance()
            value = "".join(parts)
        yield key, value


def sequence(lines: Lines, parent_indent: int) -> Iterator[tuple[int, str]]:
    """Yield the mapping depth and first field for each sequence item."""
    if lines.current is None:
        return
    indent = lines.current[0]
    while lines.current is not None and lines.current[0] == indent and indent >= parent_indent:
        content = lines.current[1]
        if not (content == "-" or content.startswith("- ")):
            break
        first = content[1:].lstrip()
        lines.advance()
        if first and not first.startswith("#"):
            yield indent + len(content) - len(first), first
        elif lines.current is not None and lines.current[0] > indent:
            yield lines.current[0], ""
        else:
            yield indent + 2, ""


def parse_bool(text: str) -> bool:
    """Read Unity's numeric or YAML boolean."""
    scalar = plain_scalar(text).lower()
    if scalar in ("1", "true", "yes", "y", "on"):
        return True
    if scalar in ("0", "false", "no", "n", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {text!r}")


def flow_items(value: str, opening: str) -> Iterator[str]:
    """Split a Unity flow collection at its outer commas, leaving nested values intact."""
    value = _FLOW_COMMENTS.sub(lambda match: match[1] or "", value).strip() if "#" in value else value.strip()
    if not value.startswith(opening):
        raise ValueError("Expected a Unity YAML flow collection")
    closers = {"[": "]", "{": "}"}
    stack = [closers[opening]]
    start = 1
    for match in _FLOW_TOKENS.finditer(value, start):
        token = match[0]
        if token in closers:
            stack.append(closers[token])
        elif token in ("]", "}"):
            if token != stack.pop():
                break
            if not stack:
                if plain_scalar(value[match.end() :]):
                    break
                if item := value[start : match.start()].strip():
                    yield item
                return
        elif token == "," and len(stack) == 1:
            yield value[start : match.start()].strip()
            start = match.end()
    raise ValueError("Invalid Unity YAML flow collection")


def flow_mapping(value: str) -> Iterator[tuple[str, str]]:
    """Yield fields in a Unity flow mapping."""
    for item in flow_items(value, "{"):
        quoted = re.match(_FLOW_QUOTED, item)
        offset = quoted.end() if quoted else 0
        head, separator, scalar = item[offset:].partition(":")
        key = item[:offset] + head
        if not separator:
            raise ValueError("Expected a Unity YAML mapping entry")
        yield parse_string(key.strip()), scalar.strip()


def parse_vector(text: str, axes: str) -> tuple[float, ...]:
    """Read a Unity inline vector in requested component order."""
    scalar = plain_scalar(text)
    if not (scalar.startswith("{") and scalar.endswith("}")):
        raise ValueError(f"Expected a Unity vector mapping, got {text!r}")
    components = {}
    for entry in scalar[1:-1].split(","):
        axis, _, value = entry.partition(":")
        components[axis.strip()] = parse_float(value)
    try:
        return tuple(components[axis] for axis in axes)
    except KeyError as error:
        raise ValueError(f"Missing {error.args[0]!r} in Unity vector: {text!r}") from error


def format_scalar(value: str | float | int | bool) -> str:
    """Write an unambiguous YAML scalar with lossless float precision."""
    if isinstance(value, str):
        if (
            value
            and value == value.strip()
            and value.isascii()
            and value.isprintable()
            and value[0] not in "-?:,[]{}#&*!|>'\"%@`"
            and value[-1] != ":"
            and not any(token in value for token in ("#", "'", '"', "\\", ": "))
            and value.lower() not in _KEYWORDS
            and not _NUMBER_OR_DATE.match(value)
        ):
            return value
        escaped = []
        for char in value:
            codepoint = ord(char)
            if char in _STRING_ESCAPES:
                escaped.append(_STRING_ESCAPES[char])
            elif 32 <= codepoint < 127:
                escaped.append(char)
            elif codepoint <= 0xFFFF:
                escaped.append(f"\\u{codepoint:04X}")
            else:
                escaped.append(f"\\U{codepoint:08X}")
        return '"' + "".join(escaped) + '"'
    if isinstance(value, int):
        return str(int(value))
    return format_float(value)


def format_float(value: float) -> str:
    """Format a numeric curve component with Unity's zero and infinity spellings."""
    if type(value) is float:
        if value == 0.0:
            return "0"
        if value == 1.0:
            return "1"
        if value == -1.0:
            return "-1"
    elif isinstance(value, int):
        return str(int(value))
    elif value == 0.0:
        return "0"
    if value == 1.0 / 3.0:
        return "0.3333333333333333"
    if isfinite(value):
        return repr(value).removesuffix(".0")
    if value != value:
        return "NaN"
    return "Infinity" if value > 0 else "-Infinity"
