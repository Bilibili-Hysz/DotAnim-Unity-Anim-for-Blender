# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Format dispatch for Unity AnimationClip parsers."""

from os import PathLike
from pathlib import Path

from ..ir import AnimClipIR
from .yaml_anim_parser import parse_anim_file, parse_anim_text

__all__ = ["parse_anim_file", "parse_anim_text", "parse_clip"]


def parse_clip(path: str | PathLike[str]) -> AnimClipIR:
    """Read a supported AnimationClip file by extension."""
    source = Path(path)
    if source.suffix.lower() != ".anim":
        raise ValueError(f"Unsupported AnimationClip extension: {source.suffix!r}")
    return parse_anim_file(source)
