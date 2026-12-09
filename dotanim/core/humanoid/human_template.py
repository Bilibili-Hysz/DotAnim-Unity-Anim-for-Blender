# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Read and write Unity HumanTemplate (.ht) bone dictionaries."""

from io import StringIO
from os import PathLike, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..yaml_lexer import (
    Lines,
    format_scalar,
    mapping,
    parse_string,
    plain_scalar,
    read_bounded_text,
)
from .human_trait import HUMAN_BONES, unity_human_bone_name

_MAX_TEMPLATE_BYTES = 16 * 1024 * 1024


def parse_human_template_text(text: str, *, include_unknown: bool = False) -> dict[str, str]:
    """Read the first HumanTemplate and normalize Unity human names to HumanBodyBones keys."""
    lines = Lines(StringIO(text.removeprefix("\ufeff"), newline=None))
    while lines.current:
        depth, content = lines.current
        lines.advance()
        if depth or plain_scalar(content) != "HumanTemplate:" or not lines.current or not lines.current[0]:
            continue
        field_depth = lines.current[0]
        for key, value in mapping(lines, field_depth):
            if key != "m_BoneTemplate":
                continue
            scalar = plain_scalar(value)
            if scalar in ("{}", "[]"):
                return {}
            if scalar:
                raise ValueError("Expected a block dictionary in m_BoneTemplate")
            if not lines.current or lines.current[0] <= field_depth:
                return {}
            result = {}
            for human, rig in mapping(lines, lines.current[0]):
                compact = parse_string(human).replace(" ", "")
                if (compact in HUMAN_BONES or include_unknown) and (name := parse_string(rig)):
                    result[compact] = name
            return result
        break
    raise ValueError("Missing HumanTemplate m_BoneTemplate dictionary")


def parse_human_template_file(path: str | PathLike[str], *, include_unknown: bool = False) -> dict[str, str]:
    """Read a UTF-8 Unity .ht file, including files with a BOM."""
    return parse_human_template_text(
        read_bounded_text(path, max_bytes=_MAX_TEMPLATE_BYTES),
        include_unknown=include_unknown,
    )


def write_human_template_file(
    bone_map: dict[str, str], path: str | PathLike[str], template_name: str = "HumanTemplate"
) -> None:
    """Serialize mappings using Unity HumanTrait names, including spaced finger names."""
    entries = []
    for human in HUMAN_BONES:
        if name := bone_map.get(human):
            label = unity_human_bone_name(human)
            entries.append(f"    {label}: {format_scalar(name)}\n")
    header = (
        "%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n--- !u!1105 &110500000\n"
        f"HumanTemplate:\n  m_ObjectHideFlags: 0\n  m_Name: {format_scalar(template_name)}\n"
    )
    dictionary = "  m_BoneTemplate:\n" + "".join(entries) if entries else "  m_BoneTemplate: {}\n"
    destination = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", dir=destination.parent, encoding="utf-8", newline="\n", delete=False
        ) as output:
            temporary = Path(output.name)
            output.write(header + dictionary)
        replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
