# SPDX-License-Identifier: GPL-3.0-or-later
"""Options and results for Unity animation file operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import bpy

from ..core.ir import AnimClipIR, FloatTrack, TransformTrack
from ..platform.backup_store import configured_max_anim_bytes


@dataclass(slots=True)
class ExportBuildContext:
    """Export-only bookkeeping detached from the Unity clip IR."""

    passthrough_sections: list[tuple[FloatTrack | TransformTrack, str]] = field(default_factory=list)
    hierarchy_paths: dict[str, str] = field(default_factory=dict)
    track_owners: dict[int, str] = field(default_factory=dict)
    export_blockers: list[str] = field(default_factory=list)
    removed_humanoid_mappings: tuple[str, ...] = ()
    missing_hierarchy_paths: tuple[str, ...] = ()
    bridged_activation_paths: set[str] = field(default_factory=set)
    limited_copy: bool = False
    opaque_omissions: tuple[str, ...] = ()

    def add_blocker(self, blocker: str) -> None:
        if blocker not in self.export_blockers:
            self.export_blockers.append(blocker)


@dataclass(frozen=True, slots=True)
class ImportOptions:
    use_clip_fps: bool = False
    frame_start: float = 1.0
    set_frame_range: bool = False
    keep_actions: bool = False
    max_bytes: int | None = field(default_factory=configured_max_anim_bytes)
    auto_map_unmapped: bool = True
    include_activation_tracks: bool = False
    repair_decompiler_slopes: str = "AUTO"


@dataclass(frozen=True, slots=True)
class ExportOptions:
    include_extra_transforms: bool = True
    include_blendshapes: bool = True
    include_armature_prefix: bool = True
    include_ik_goals: bool = True
    evaluation_mode: str = "AUTO"
    yaml_version: int | None = None
    loop_mode: str = "AUTO"
    clip_type: str | None = None
    has_translation_dof: bool | None = None
    include_live_shapekeys: bool = True
    frame_range_mode: str = "ACTION"
    zero_origin: bool = True
    frame_range: tuple[float, float] | None = None
    preserve_imported_paths: bool = False
    include_activation_tracks: bool = False
    rebalance_parallel_twist: bool = True


class BindScaleWarning(UserWarning):
    """A clip needs bind scale capture before reimport."""


@dataclass(frozen=True, slots=True)
class ImportResult:
    action: bpy.types.Action
    clip: AnimClipIR
    frame_range: tuple[int, int] | None
    warnings: tuple[str, ...] = ()
    info: tuple[str, ...] = ()
    bone_count: int = 0
    blendshape_count: int = 0
    event_count: int = 0
    key_count: int = 0
    bind_scale_warning: str = ""
    suggested_armature_uid: int | None = None
    suggested_armature_name: str = ""


@dataclass(frozen=True, slots=True)
class ExportResult:
    clip: AnimClipIR
    path: Path
    warnings: tuple[str, ...] = ()
    key_count: int = 0
    backup_saved: bool = False


@dataclass(frozen=True, slots=True)
class BatchExportResult:
    exported: tuple[Path, ...]
    failed: tuple[tuple[str, str], ...]
    warnings: tuple[str, ...]
