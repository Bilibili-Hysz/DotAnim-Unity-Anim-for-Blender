# SPDX-License-Identifier: GPL-3.0-or-later
"""Options and results for Unity animation file operations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import bpy

from ..core.codec import DEFAULT_MAX_ANIM_BYTES
from ..core.diagnostics import Message
from ..core.ir import AnimClipIR


@dataclass(frozen=True, slots=True)
class ImportOptions:
    use_clip_fps: bool = False
    frame_start: float = 1.0
    set_frame_range: bool = False
    keep_actions: bool = False
    max_bytes: int | None = DEFAULT_MAX_ANIM_BYTES
    auto_map_unmapped: bool = True


@dataclass(frozen=True, slots=True)
class ExportOptions:
    include_extra_transforms: bool = True
    include_blendshapes: bool = True
    include_armature_prefix: bool = True
    include_ik_goals: bool = True
    evaluation_mode: str = 'AUTO'
    yaml_version: int | None = None
    loop_mode: str = 'AUTO'
    clip_type: str | None = None
    has_translation_dof: bool | None = None
    include_live_shapekeys: bool = True
    frame_range_mode: str = 'ACTION'
    zero_origin: bool = True
    frame_range: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class ImportResult:
    action: bpy.types.Action
    clip: AnimClipIR
    frame_range: tuple[int, int] | None
    warnings: tuple[Message, ...] = ()
    info: tuple[Message, ...] = ()
    bone_count: int = 0
    blendshape_count: int = 0
    event_count: int = 0
    key_count: int = 0


@dataclass(frozen=True, slots=True)
class ExportResult:
    clip: AnimClipIR
    path: Path
    warnings: tuple[Message, ...] = ()
    key_count: int = 0
    backup_saved: bool = False


@dataclass(frozen=True, slots=True)
class BatchExportResult:
    exported: tuple[Path, ...]
    failed: tuple[tuple[str, str | Message], ...]
    warnings: tuple[Message, ...]
