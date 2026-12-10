# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Read Unity ModelImporter humanDescription fields without a general YAML loader."""

import re
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass, field
from hashlib import sha256
from io import StringIO
from math import isfinite
from os import PathLike, fstat
from os import name as os_name
from pathlib import Path
from stat import S_IMODE, S_ISREG
from tempfile import NamedTemporaryFile
from typing import cast
from uuid import uuid4

from ..math_utils import Quat, Vec3
from ..yaml_lexer import (
    Lines,
    flow_items,
    flow_mapping,
    format_scalar,
    mapping,
    parse_bool,
    parse_float,
    parse_string,
    parse_vector,
    plain_scalar,
    read_bounded_text,
    sequence,
)
from .human_trait import HUMAN_BONES, unity_human_bone_name

_ZERO: Vec3 = (0.0, 0.0, 0.0)
_MAX_META_BYTES = 64 * 1024 * 1024
_SETTINGS = {
    "armTwist": "upper_arm_twist",
    "foreArmTwist": "lower_arm_twist",
    "upperLegTwist": "upper_leg_twist",
    "legTwist": "lower_leg_twist",
    "armStretch": "arm_stretch",
    "legStretch": "leg_stretch",
    "feetSpacing": "feet_spacing",
    "upperArmTwist": "upper_arm_twist",
    "lowerArmTwist": "lower_arm_twist",
    "lowerLegTwist": "lower_leg_twist",
}


def _finite_vector(values: Iterable[float], size: int) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"Expected a vector of {size} finite numbers")
    vector = tuple(float(value) for value in values)
    if len(vector) != size or not all(map(isfinite, vector)):
        raise ValueError(f"Expected a vector of {size} finite numbers")
    return vector


def _finite_setting(value: float, field: str) -> float:
    if not isfinite(value):
        raise ValueError(f"Avatar setting {field} must be finite")
    return value


@dataclass(frozen=True, slots=True)
class HumanLimit:
    """Serialized Avatar limit in muscle-frame XYZ order, in degrees."""

    min: Vec3 = _ZERO
    max: Vec3 = _ZERO
    value: Vec3 = _ZERO
    length: float = 0.0
    modified: bool = False

    def __post_init__(self) -> None:
        for name in ("min", "max", "value"):
            object.__setattr__(self, name, _finite_vector(getattr(self, name), 3))
        length = float(self.length)
        if not isfinite(length):
            raise ValueError("Expected a finite HumanLimit length")
        object.__setattr__(self, "length", length)
        object.__setattr__(self, "modified", bool(self.modified))


@dataclass(frozen=True, slots=True)
class SkeletonBonePose:
    """Parent-local TRS, retaining the parentName when the importer supplies it."""

    name: str
    position: Vec3
    rotation: Quat
    scale: Vec3
    parent_name: str | None = None

    def __post_init__(self) -> None:
        for name, size in (("position", 3), ("rotation", 4), ("scale", 3)):
            object.__setattr__(self, name, _finite_vector(getattr(self, name), size))


@dataclass(slots=True)
class HumanDescription:
    """Avatar mapping keyed by HumanBodyBones names and skeleton keyed by rig names."""

    bone_map: dict[str, str] = field(default_factory=dict)
    limits: dict[str, HumanLimit] = field(default_factory=dict)
    skeleton: dict[str, SkeletonBonePose] = field(default_factory=dict)
    upper_arm_twist: float = 0.5
    lower_arm_twist: float = 0.5
    upper_leg_twist: float = 0.5
    lower_leg_twist: float = 0.5
    arm_stretch: float = 0.05
    leg_stretch: float = 0.05
    feet_spacing: float = 0.0
    has_translation_dof: bool = False

    def __post_init__(self) -> None:
        for field_name in set(_SETTINGS.values()):
            _finite_setting(getattr(self, field_name), field_name)


def _vec3(text: str) -> Vec3:
    return cast(Vec3, parse_vector(text, "xyz"))


def _read_limits(entries: Iterable[tuple[str, str]], fields: dict) -> None:
    for name, scalar in entries:
        if name in ("min", "max", "value"):
            fields[name] = _vec3(scalar)
        elif name == "length":
            fields[name] = parse_float(scalar)
        elif name == "modified":
            fields[name] = parse_bool(scalar)


def _read_human(
    entries: Iterable[tuple[str, str]], result: HumanDescription, lines: Lines | None = None, indent: int = 0
) -> None:
    human = rig = ""
    fields = {}
    for key, value in entries:
        if key == "boneName":
            rig = parse_string(value)
        elif key == "humanName":
            human = parse_string(value)
            compact = human.replace(" ", "")
            if compact in HUMAN_BONES:
                human = compact
        elif key == "limit":
            if plain_scalar(value):
                _read_limits(flow_mapping(value), fields)
            elif lines is not None and lines.current and lines.current[0] > indent:
                if lines.current[1].startswith("{"):
                    raise ValueError("Unsupported indented flow-style bone limit in FBX metadata")
                _read_limits(mapping(lines, lines.current[0]), fields)
    if human and rig:
        result.bone_map[human] = rig
        result.limits[human] = HumanLimit(**fields)


def _read_skeleton_bone(entries: Iterable[tuple[str, str]], result: HumanDescription) -> None:
    fields = dict(entries)
    name = parse_string(fields["name"])
    result.skeleton[name] = SkeletonBonePose(
        name,
        _vec3(fields["position"]),
        cast(Quat, parse_vector(fields["rotation"], "wxyz")),
        _vec3(fields["scale"]),
        parse_string(fields.get("parentName", "")) or None,
    )


def _parse_description(block: list[str]) -> HumanDescription:
    if plain_scalar(block[0]) != "humanDescription:":
        raise ValueError("Unsupported flow-style humanDescription in FBX metadata")
    lines = Lines(line for line in block[1:] if not _trivia(line))
    result = HumanDescription()
    if lines.current is None:
        return result
    if lines.current[1].startswith("{"):
        raise ValueError("Unsupported flow-style humanDescription in FBX metadata")
    depth = lines.current[0]
    for key, value in mapping(lines, depth):
        if key in ("human", "skeleton"):
            if plain_scalar(value):
                read_entry = _read_human if key == "human" else _read_skeleton_bone
                for item in flow_items(value, "["):
                    read_entry(flow_mapping(item), result)
            else:
                if lines.current and lines.current[0] > depth and lines.current[1].startswith("["):
                    raise ValueError(f"Unsupported indented flow-style {key} entries in FBX metadata")
                for item_depth, first in sequence(lines, depth):
                    entries = mapping(lines, item_depth, first)
                    if key == "human":
                        _read_human(entries, result, lines, item_depth)
                    else:
                        _read_skeleton_bone(entries, result)
        elif key in _SETTINGS:
            setattr(result, _SETTINGS[key], _finite_setting(parse_float(value), key))
        elif key == "hasTranslationDoF":
            result.has_translation_dof = parse_bool(value)
    return result


def parse_human_description_text(text: str) -> HumanDescription:
    """Parse a humanDescription from UTF-8-decoded .fbx.meta text."""
    block = [line.removesuffix("\n") for line in StringIO(text.removeprefix("\ufeff"), newline=None)]
    depth = 0
    if (importer := _find_mapping_span(block, "ModelImporter", 0)) is not None:
        block = block[importer]
        if plain_scalar(block[0]) != "ModelImporter:":
            raise ValueError("Select an FBX ModelImporter metadata file")
        depth = _field_indent(block, 2)
    if (span := _find_mapping_span(block, "humanDescription", depth)) is None:
        raise ValueError("No humanDescription mapping found in Unity metadata")
    return _parse_description(block[span])


def parse_human_description_file(path: str | PathLike[str]) -> HumanDescription:
    """Read a Unity .fbx.meta file, allowing a UTF-8 BOM."""
    return parse_human_description_text(read_bounded_text(path, max_bytes=_MAX_META_BYTES))


def _format_vector(axes: str, values: Vec3 | Quat) -> str:
    return "{" + ", ".join(f"{axis}: {format_scalar(value)}" for axis, value in zip(axes, values, strict=True)) + "}"


def _new_human_description(source: HumanDescription, indent: int) -> list[str]:
    lines = ["humanDescription:", "  serializedVersion: 3"]
    lines.append("  skeleton:" if source.skeleton else "  skeleton: []")
    for pose in source.skeleton.values():
        lines.extend(
            (
                f"  - name: {format_scalar(pose.name)}",
                f"    parentName: {format_scalar(pose.parent_name or '')}",
                f"    position: {_format_vector('xyz', pose.position)}",
                f"    rotation: {_format_vector('wxyz', pose.rotation)}",
                f"    scale: {_format_vector('xyz', pose.scale)}",
            )
        )
    for key, field_name in _SETTINGS.items():
        if key in {"upperArmTwist", "lowerArmTwist", "lowerLegTwist"}:
            continue  # Read aliases. Unity writes armTwist, foreArmTwist and legTwist.
        lines.append(f"  {key}: {format_scalar(getattr(source, field_name))}")
    return [" " * indent + line for line in lines]


def _trivia(line: str) -> bool:
    return not line.strip() or line.lstrip().startswith("#")


def _find_mapping_span(lines: list[str], key: str, indent: int, start: int = 0) -> slice | None:
    """Locate a Unity mapping field, including its indented or indentless sequence."""
    prefix = " " * indent + key + ":"
    for first in range(start, len(lines)):
        line = lines[first]
        if line.startswith(prefix) and (line == prefix or line[len(prefix)].isspace()):
            break
    else:
        return None
    end = first + 1
    for i in range(end, len(lines)):
        line = lines[i]
        if _trivia(line):
            continue
        content = line.lstrip(" ")
        depth = len(line) - len(content)
        if depth < indent or (depth == indent and not (content == "-" or content.startswith("- "))):
            break
        end = i + 1
    return slice(first, end)


def _field_indent(block: list[str], default: int) -> int:
    return next((len(line) - len(line.lstrip(" ")) for line in block[1:] if not _trivia(line)), default)


# Only a quote at the start of a scalar quotes its hashes. An apostrophe in a
# plain bone name does not quote the comment that follows it.
_QUOTED_FIELD = re.compile(r"""^[^:]*:[ \t]*(?:"(?:\\.|[^"\\])*"|'(?:''|[^'])*')""")
_INLINE_COMMENT = re.compile(r"[ \t]+#.*")


def _set_mapping(lines: list[str], key: str, indent: int, replacement: list[str]) -> slice:
    span = _find_mapping_span(lines, key, indent)
    if span is None:
        span = slice(len(lines), len(lines))
    # Keep comments and empty lines in order, even within the list being regenerated.
    new = iter(replacement)
    result = []
    for line in lines[span]:
        if _trivia(line):
            result.append(line)
            continue
        updated = next(new, None)
        quoted = _QUOTED_FIELD.match(line)
        match = _INLINE_COMMENT.search(line, quoted.end() if quoted else 0)
        comment = match[0] if match else ""
        if updated is not None or comment:
            result.append((updated or "") + comment)
    result.extend(new)
    lines[span] = result
    return slice(span.start, span.start + len(result))


def _human_entries(bone_map: dict[str, str], sources: tuple[HumanDescription, ...], indent: int) -> list[str]:
    prefix = " " * indent
    entries = [prefix + "human:"]
    default_limit = HumanLimit()
    for human in HUMAN_BONES:
        if not (bone := bone_map.get(human)):
            continue
        limit = next(
            (
                source.limits[human]
                for source in sources
                if source.bone_map.get(human) == bone and human in source.limits
            ),
            default_limit,
        )
        entries.extend(
            (
                f"{prefix}- boneName: {format_scalar(bone)}",
                f"{prefix}  humanName: {format_scalar(unity_human_bone_name(human))}",
                prefix + "  limit:",
            )
        )
        for name in ("min", "max", "value"):
            entries.append(f"{prefix}    {name}: {_format_vector('xyz', getattr(limit, name))}")
        entries.extend(
            (f"{prefix}    length: {format_scalar(limit.length)}", f"{prefix}    modified: {int(limit.modified)}")
        )
    return entries if len(entries) > 1 else [prefix + "human: []"]


def _read_meta_source(destination):
    try:
        info = destination.stat()
        if not S_ISREG(info.st_mode):
            raise ValueError("Path must be a regular file")
        if info.st_size > _MAX_META_BYTES:
            raise ValueError(f"File exceeds the size limit ({info.st_size} > {_MAX_META_BYTES} bytes)")
        with destination.open("rb") as stream:
            raw = stream.read(_MAX_META_BYTES + 1)
            info = fstat(stream.fileno())
    except FileNotFoundError:
        return b"", None
    if len(raw) > _MAX_META_BYTES:
        raise ValueError(f"File exceeds the size limit ({len(raw)} > {_MAX_META_BYTES} bytes)")
    return raw, (info.st_size, info.st_mtime_ns, sha256(raw).digest())


def _validate_meta_mapping(payload, field_depth, block, depth, candidate, bone_map, has_translation_dof):
    for key in ("human", "hasTranslationDoF"):
        first = _find_mapping_span(payload, key, field_depth)
        if first is None or _find_mapping_span(payload, key, field_depth, first.stop) is not None:
            raise ValueError(f"Expected exactly one {key} field in humanDescription")
    for key in ("humanDescription", "animationType", "avatarSetup"):
        first = _find_mapping_span(block, key, depth)
        if first is None or _find_mapping_span(block, key, depth, first.stop) is not None:
            raise ValueError(f"Expected exactly one {key} field in ModelImporter")
    check = parse_human_description_text(candidate)
    expected = {human: bone for human, bone in bone_map.items() if human and bone}
    if check.bone_map != expected or check.has_translation_dof != bool(has_translation_dof):
        raise ValueError("Written humanDescription does not match the requested Avatar mapping")


def _commit_meta(destination, candidate, stamp):
    if stamp is None:
        created = False
        try:
            stream = destination.open("x", encoding="utf-8", newline="\n")
            created = True
            with stream as output:
                output.write(candidate)
        except OSError as error:
            if created:
                with suppress(OSError):
                    destination.unlink()
            elif isinstance(error, FileExistsError):
                raise ValueError("The FBX metadata changed on disk; reopen it before exporting") from error
            raise
        return

    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", dir=destination.parent, encoding="utf-8", newline="\n", delete=False
        ) as output:
            temporary = Path(output.name)
            output.write(candidate)
        if os_name != "nt":
            with suppress(OSError):
                temporary.chmod(S_IMODE(destination.stat().st_mode))
        try:
            _, live_stamp = _read_meta_source(destination)
        except (OSError, ValueError) as error:
            raise ValueError("The FBX metadata changed on disk; reopen it before exporting") from error
        if live_stamp != stamp:
            raise ValueError("The FBX metadata changed on disk; reopen it before exporting")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_fbx_meta_file(
    bone_map: dict[str, str],
    path: str | PathLike[str],
    *,
    description: HumanDescription | None = None,
    has_translation_dof: bool = False,
) -> None:
    """Write Humanoid mapping metadata, preserving the target's GUID and other importer settings."""
    unknown = next((human for human in bone_map if human not in HUMAN_BONES), None)
    if unknown is not None:
        raise ValueError(f"Unknown human bone: {unknown!r}")
    destination = Path(path).resolve()
    raw, stamp = _read_meta_source(destination)
    if stamp is None:
        text = f"fileFormatVersion: 2\nguid: {uuid4().hex}\nModelImporter:\n  serializedVersion: 22200\n"
    else:
        text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.removesuffix("\n").split("\n")
    importer = _find_mapping_span(lines, "ModelImporter", 0)
    if importer is None or plain_scalar(lines[importer.start]) != "ModelImporter:":
        raise ValueError("Select an FBX ModelImporter metadata file")
    block = lines[importer]
    depth = _field_indent(block, 2)
    span = _find_mapping_span(block, "humanDescription", depth)
    if span is None:
        source = description or HumanDescription()
        span = _set_mapping(block, "humanDescription", depth, _new_human_description(source, depth))
    else:
        source = _parse_description(block[span])
    sources = (source,) if description is None or description is source else (description, source)
    payload = block[span]
    field_depth = _field_indent(payload, depth + 2)
    prefix = " " * field_depth
    _set_mapping(payload, "human", field_depth, _human_entries(bone_map, sources, field_depth))
    _set_mapping(
        payload, "hasTranslationDoF", field_depth, [f"{prefix}hasTranslationDoF: {int(bool(has_translation_dof))}"]
    )
    block[span] = payload
    _set_mapping(block, "animationType", depth, [" " * depth + "animationType: 3"])
    setup = _find_mapping_span(block, "avatarSetup", depth)
    if setup is None or plain_scalar(block[setup.start].partition(":")[2]) == "0":
        _set_mapping(block, "avatarSetup", depth, [" " * depth + "avatarSetup: 1"])
    lines[importer] = block
    candidate = "\n".join(lines) + "\n"

    _validate_meta_mapping(payload, field_depth, block, depth, candidate, bone_map, has_translation_dof)

    _commit_meta(destination, candidate, stamp)
