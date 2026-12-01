# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Read Unity ModelImporter humanDescription fields without a general YAML loader."""

import re
import tarfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from io import StringIO
from os import PathLike
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import cast
from uuid import uuid4

from .._yaml_anim import Lines, format_scalar, mapping, parse_bool, parse_float, parse_string, parse_vector, plain_scalar, sequence
from ..math_utils import Quat, Vec3
from .human_trait import HUMAN_BONES, unity_human_bone_name

_ZERO: Vec3 = (0., 0., 0.)
_SETTINGS = {
    "armTwist": "upper_arm_twist", "foreArmTwist": "lower_arm_twist", "upperLegTwist": "upper_leg_twist",
    "legTwist": "lower_leg_twist", "armStretch": "arm_stretch", "legStretch": "leg_stretch",
    "feetSpacing": "feet_spacing", "upperArmTwist": "upper_arm_twist", "lowerArmTwist": "lower_arm_twist",
    "lowerLegTwist": "lower_leg_twist",
}


@dataclass(slots=True)
class HumanLimit:
    """Serialized Avatar limit in muscle-frame XYZ order, in degrees."""

    min: Vec3 = _ZERO
    max: Vec3 = _ZERO
    value: Vec3 = _ZERO
    length: float = 0.0
    modified: bool = False


@dataclass(slots=True)
class SkeletonBonePose:
    """Parent-local TRS, retaining the parentName when the importer supplies it."""

    name: str
    position: Vec3
    rotation: Quat
    scale: Vec3
    parent_name: str | None = None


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


def _vec3(text: str) -> Vec3:
    return cast(Vec3, parse_vector(text, "xyz"))


def _read_human(lines: Lines, indent: int, first: str, result: HumanDescription) -> None:
    human = rig = ""
    limit = HumanLimit()
    for key, value in mapping(lines, indent, first):
        if key == "boneName":
            rig = parse_string(value)
        elif key == "humanName":
            human = parse_string(value)
            compact = human.replace(" ", "")
            if compact in HUMAN_BONES:
                human = compact
        elif key == "limit" and lines.current and lines.current[0] > indent:
            for name, scalar in mapping(lines, lines.current[0]):
                if name in ("min", "max", "value"):
                    setattr(limit, name, _vec3(scalar))
                elif name == "length":
                    limit.length = parse_float(scalar)
                elif name == "modified":
                    limit.modified = parse_bool(scalar)
    if human and rig:
        result.bone_map[human] = rig
        result.limits[human] = limit


def _parse(source: Iterable[str]) -> HumanDescription:
    lines = Lines(source)
    result = HumanDescription()
    while lines.current:
        indent, content = lines.current
        lines.advance()
        if plain_scalar(content) != "humanDescription:":
            continue
        if not lines.current or lines.current[0] <= indent:
            return result
        depth = lines.current[0]
        for key, value in mapping(lines, depth):
            if key in ("human", "skeleton") and not plain_scalar(value):
                for item_depth, first in sequence(lines, depth):
                    if key == "human":
                        _read_human(lines, item_depth, first, result)
                    else:
                        fields = dict(mapping(lines, item_depth, first))
                        name = parse_string(fields["name"])
                        result.skeleton[name] = SkeletonBonePose(
                            name, _vec3(fields["position"]), cast(Quat, parse_vector(fields["rotation"], "wxyz")),
                            _vec3(fields["scale"]), parse_string(fields.get("parentName", "")) or None,
                        )
            elif key in _SETTINGS:
                setattr(result, _SETTINGS[key], parse_float(value))
            elif key == "hasTranslationDoF":
                result.has_translation_dof = parse_bool(value)
        return result
    raise ValueError("No humanDescription mapping found in Unity metadata")


def parse_human_description_text(text: str) -> HumanDescription:
    """Parse a humanDescription from UTF-8-decoded .fbx.meta text."""
    return _parse(StringIO(text.removeprefix("\ufeff"), newline=None))


def parse_human_description_file(path: str | PathLike[str]) -> HumanDescription:
    """Read a Unity .fbx.meta file, allowing a UTF-8 BOM."""
    with open(path, encoding="utf-8-sig") as source:
        return _parse(source)


def _format_vector(axes: str, values: Vec3 | Quat) -> str:
    return '{' + ', '.join(f'{axis}: {format_scalar(value)}' for axis, value in zip(axes, values, strict=True)) + '}'


def _new_human_description(source: HumanDescription) -> str:
    lines = ['  humanDescription:', '    serializedVersion: 3']
    lines.append('    skeleton:' if source.skeleton else '    skeleton: []')
    for pose in source.skeleton.values():
        lines.extend((f'    - name: {format_scalar(pose.name)}',
                      f'      parentName: {format_scalar(pose.parent_name or "")}',
                      f'      position: {_format_vector("xyz", pose.position)}',
                      f'      rotation: {_format_vector("wxyz", pose.rotation)}',
                      f'      scale: {_format_vector("xyz", pose.scale)}'))
    for key, field_name in _SETTINGS.items():
        if key in {'upperArmTwist', 'lowerArmTwist', 'lowerLegTwist'}:
            continue  # Read aliases. Unity writes armTwist, foreArmTwist and legTwist.
        lines.append(f'    {key}: {format_scalar(getattr(source, field_name))}')
    return '\n'.join(lines) + '\n'


def write_fbx_meta_file(
    bone_map: dict[str, str], path: str | PathLike[str], *, description: HumanDescription | None = None,
    has_translation_dof: bool = False,
) -> None:
    """Write Humanoid mapping metadata, preserving the target's GUID and other importer settings."""
    destination = Path(path)
    try:
        text = destination.read_text(encoding='utf-8-sig')
    except FileNotFoundError:
        text = f'fileFormatVersion: 2\nguid: {uuid4().hex}\nModelImporter:\n  serializedVersion: 22200\n'
    if not text.endswith('\n'):
        text += '\n'
    importer = re.search(r'^ModelImporter:[ \t]*\n(?:^[ \t]+[^\n]*\n|^\n(?=[ \t]))*', text, re.MULTILINE)
    if not importer:
        raise ValueError('Select an FBX ModelImporter metadata file')
    block = importer[0]
    human_description = re.search(r'^  humanDescription:[^\n]*\n(?:^ {3,}[^\n]*\n)*', block, re.MULTILINE)
    payload = human_description[0] if human_description else ''
    has_block = bool(payload and plain_scalar(payload.splitlines()[0].strip()) == 'humanDescription:')
    source = description or (parse_human_description_text(text) if has_block else HumanDescription())
    if not has_block:
        payload = _new_human_description(source)
    entries = []
    for human in HUMAN_BONES:
        if not (bone := bone_map.get(human)):
            continue
        limit = source.limits.get(human, HumanLimit()) if source.bone_map.get(human) == bone else HumanLimit()
        entries.extend((f'    - boneName: {format_scalar(bone)}\n',
                        f'      humanName: {format_scalar(unity_human_bone_name(human))}\n', '      limit:\n'))
        for field_name in ('min', 'max', 'value'):
            entries.append(f'        {field_name}: {_format_vector("xyz", getattr(limit, field_name))}\n')
        entries.extend((f'        length: {format_scalar(limit.length)}\n', f'        modified: {int(limit.modified)}\n'))
    bindings = '    human:\n' + ''.join(entries) if entries else '    human: []\n'
    pattern = r'^    human:[^\n]*\n(?:^    -[^\n]*\n|^ {5,}[^\n]*\n)*'
    payload, count = re.subn(pattern, lambda _: bindings, payload, count=1, flags=re.MULTILINE)
    if not count:
        payload += bindings
    tdof = f'    hasTranslationDoF: {int(has_translation_dof)}\n'
    payload, count = re.subn(r'^    hasTranslationDoF:[^\n]*\n', tdof, payload, count=1, flags=re.MULTILINE)
    if not count:
        payload += tdof
    if human_description:
        block = block[:human_description.start()] + payload + block[human_description.end():]
    else:
        block += payload
    for key, value in (('animationType', 3), ('avatarSetup', 1)):
        block, count = re.subn(rf'^  {key}:[^\n]*\n', f'  {key}: {value}\n', block, count=1, flags=re.MULTILINE)
        if not count:
            block += f'  {key}: {value}\n'

    temporary = None
    try:
        with NamedTemporaryFile(mode='w', dir=destination.parent, encoding='utf-8', newline='\n', delete=False) as output:
            temporary = Path(output.name)
            output.write(text[:importer.start()] + block + text[importer.end():])
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def parse_human_description_from_unitypackage(
    path: str | PathLike[str], fbx_name: str | None = None,
) -> HumanDescription:
    """Select a humanoid FBX by basename or asset path, without extracting files."""
    paths: dict[str, PurePosixPath] = {}
    metas: dict[str, bytes] = {}
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            guid, _, field_name = member.name.rpartition("/")
            if not member.isfile() or field_name not in ("pathname", "asset.meta"):
                continue
            stream = archive.extractfile(member)
            assert stream is not None
            with stream:
                data = stream.read()
            if field_name == "pathname":
                paths[guid] = PurePosixPath(data.decode("utf-8-sig").strip())
            elif b"humanDescription:" in data:
                metas[guid] = data
    wanted = fbx_name.replace("\\", "/").casefold() if fbx_name else None
    matches = []
    for guid, asset in paths.items():
        if guid not in metas or asset.suffix.lower() != ".fbx":
            continue
        if wanted and wanted not in (asset.name.casefold(), asset.as_posix().casefold()):
            continue
        description = parse_human_description_text(metas[guid].decode("utf-8-sig"))
        if description.bone_map or wanted:
            matches.append(description)
    if not matches:
        raise ValueError(f"No matching humanoid FBX in package: {fbx_name or path}")
    if len(matches) > 1:
        raise ValueError("Multiple matching humanoid FBXs; specify a unique FBX asset path")
    return matches[0]
