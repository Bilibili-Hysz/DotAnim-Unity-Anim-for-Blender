# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
# The reload branch uses module bindings from the previous import.
# ruff: noqa: F401, F821
"""Read and write Unity AnimationClips."""

from os import PathLike
from pathlib import Path

if "yaml_bindings" in locals():
    import importlib

    yaml_bindings = importlib.reload(yaml_bindings)
    yaml_parser = importlib.reload(yaml_parser)
    yaml_writer = importlib.reload(yaml_writer)
else:
    from . import (
        yaml_bindings,
        yaml_parser,
        yaml_writer,
    )

from ..ir import AnimClipIR
from .yaml_parser import (
    DEFAULT_MAX_ANIM_BYTES,
    AnimHeaderPreview,
    inspect_anim_header,
    inspect_anim_preview,
    parse_anim_bytes,
    parse_anim_file,
    parse_anim_snapshot,
    parse_anim_text,
    read_anim_bytes,
)
from .yaml_writer import write_anim_file, write_anim_stream, write_anim_text

__all__ = [
    "DEFAULT_MAX_ANIM_BYTES",
    "AnimHeaderPreview",
    "inspect_anim_header",
    "inspect_anim_preview",
    "parse_anim_bytes",
    "parse_anim_file",
    "parse_anim_snapshot",
    "parse_anim_text",
    "parse_clip",
    "read_anim_bytes",
    "write_anim_file",
    "write_anim_stream",
    "write_anim_text",
]


def parse_clip(path: str | PathLike[str], *, max_bytes: int | None = DEFAULT_MAX_ANIM_BYTES) -> AnimClipIR:
    """Read a supported AnimationClip file by extension."""
    source = Path(path)
    if source.suffix.lower() != ".anim":
        raise ValueError(f"Unsupported AnimationClip extension: {source.suffix!r}")
    return parse_anim_file(source, max_bytes=max_bytes)
