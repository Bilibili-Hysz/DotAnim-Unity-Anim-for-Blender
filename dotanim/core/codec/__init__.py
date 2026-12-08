# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Read and write Unity AnimationClips."""

from os import PathLike
from pathlib import Path

from ..diagnostics import Message
from ..ir import AnimClipIR
_needs_reload = "yaml_bindings" in locals()
from . import (  # noqa: E402
    yaml_bindings,
    yaml_parser,
    yaml_writer,
)

if _needs_reload:
    import importlib

    yaml_bindings = importlib.reload(yaml_bindings)
    yaml_parser = importlib.reload(yaml_parser)
    yaml_writer = importlib.reload(yaml_writer)

from .yaml_parser import (  # noqa: E402
    DEFAULT_MAX_ANIM_BYTES, AnimHeaderPreview, inspect_anim_header, inspect_anim_preview,
    parse_anim_bytes, parse_anim_file, parse_anim_text, read_anim_bytes,
)
from .yaml_writer import write_anim_file, write_anim_text  # noqa: E402

__all__ = [
    "DEFAULT_MAX_ANIM_BYTES",
    "AnimHeaderPreview",
    "inspect_anim_header",
    "inspect_anim_preview",
    "parse_anim_bytes",
    "parse_anim_file",
    "parse_anim_text",
    "parse_clip",
    "read_anim_bytes",
    "write_anim_file",
    "write_anim_text",
]


def parse_clip(path: str | PathLike[str], *, max_bytes: int | None = DEFAULT_MAX_ANIM_BYTES) -> AnimClipIR:
    """Read a supported AnimationClip file by extension."""
    source = Path(path)
    if source.suffix.lower() != ".anim":
        raise ValueError(Message("Unsupported AnimationClip extension: {suffix!r}", suffix=source.suffix))
    return parse_anim_file(source, max_bytes=max_bytes)
