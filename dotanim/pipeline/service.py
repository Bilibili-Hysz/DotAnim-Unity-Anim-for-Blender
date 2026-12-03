# SPDX-License-Identifier: GPL-3.0-or-later
"""Import and export Unity animation files directly against Blender data."""

from __future__ import annotations

import json
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import replace
from math import ceil, floor
from pathlib import Path
import re
import warnings

import bpy

from ..core.codec import parse_clip, write_anim_file
from ..core.codec.yaml_bindings import is_humanoid_float_track
from ..core.diagnostics import Message
from ..core.ir import AnimClipIR, ClipType, iter_keyframe_channels
from ..platform.action_io import action_frame_range, collect_action_channel_summary
from ..platform.lifecycle import bump_scene_epoch
from ..platform.namespace import rig_options
from ..platform.rig_inspector import inspect_armature
from ..state import rig_profile
from .clip_metadata import IK_GOAL_ATTRS, PASSTHROUGH_FLOATS, export_clip_type, get_source_path, set_source_path
from .generic_pipeline import export_generic_clip, import_generic_clip
from .humanoid_pipeline import export_humanoid_clip, import_humanoid_clip
from .options import BatchExportResult, ExportOptions, ExportResult, ImportOptions, ImportResult

_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_FILENAME = re.compile(r'(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])', re.IGNORECASE)


def _unsupported_sections_warning(clip: AnimClipIR, path: Path) -> Message | None:
    if not clip.unsupported_sections:
        return None
    sections = ', '.join(clip.unsupported_sections)
    if not (any(iter_keyframe_channels(clip)) or clip.events):
        raise ValueError(Message('No usable animation after skipping unsupported sections: {sections}',
                                 sections=sections))
    return Message('{name}: Unsupported sections skipped: {sections}', name=path.name, sections=sections)


def _passthrough_goals_info(clip: AnimClipIR, action: bpy.types.Action) -> Message | None:
    tracks = [track for track in clip.float_tracks if track.keyframes]
    if clip.transform_tracks or not tracks or not all(
        is_humanoid_float_track(track) and track.attribute in IK_GOAL_ATTRS for track in tracks
    ):
        return None
    preserved = [entry for entry in json.loads(action.get(PASSTHROUGH_FLOATS, '[]')) if entry['keyframes']]
    if len(preserved) == len(tracks):
        return Message('Preserved {count} IK goal tracks; no skeletal pose curves were authored', count=len(preserved))
    return None


def _import_warnings(captured: list[warnings.WarningMessage]) -> tuple[Message, ...]:
    return tuple(dict.fromkeys(
        entry.message.args[0]
        for entry in captured
        if isinstance(entry.message, UserWarning) and entry.message.args
        and isinstance(entry.message.args[0], Message)
    ))


def import_anim_file(
    path: Path, armature: bpy.types.Object, *, scene_fps: float, options: ImportOptions,
) -> ImportResult:
    """Import one clip. Failures retain any prior messages in ``warnings`` and ``info``."""
    info: tuple[Message, ...] = ()
    frame_range = None
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always', UserWarning)
        try:
            clip = parse_clip(path, max_bytes=options.max_bytes)
            source = path.resolve()
            if (warning := _unsupported_sections_warning(clip, path)) is not None:
                warnings.warn(warning, stacklevel=2)
            rate = clip.sample_rate if options.use_clip_fps else scene_fps
            if options.set_frame_range and clip.settings.stop_time >= clip.settings.start_time:
                frame_range = (floor(options.frame_start + clip.settings.start_time * rate),
                               ceil(options.frame_start + clip.settings.stop_time * rate))
            if clip.clip_type is ClipType.HUMANOID:
                settings = rig_options(armature)
                action = import_humanoid_clip(
                    clip,
                    armature,
                    fps=rate,
                    frame_start=options.frame_start,
                    auto_tpose=getattr(settings, 'auto_tpose', True),
                    has_translation_dof=getattr(settings, 'has_translation_dof', False),
                )
                if (message := _passthrough_goals_info(clip, action)) is not None:
                    info = (message,)
            else:
                action = import_generic_clip(clip, armature, fps=rate, frame_start=options.frame_start)
            if options.keep_actions:
                action.use_fake_user = True
            if options.set_frame_range and (bounds := action_frame_range(action)) is not None:
                start, end = floor(bounds[0]), ceil(bounds[1])
                frame_range = ((start, end) if frame_range is None else
                               (min(start, frame_range[0]), max(end, frame_range[1])))
            set_source_path(action, source)
            bump_scene_epoch()
        except (OSError, ValueError, OverflowError, RuntimeError) as error:
            # Keep the exception type and text used by Blender's diagnostic reporting.
            error.warnings = _import_warnings(captured)
            error.info = info
            raise
    channels = collect_action_channel_summary(action, armature, inspect_armature(armature).meshes)
    return ImportResult(action, clip, frame_range, _import_warnings(captured), info,
                        len(channels.bone_channels), len(channels.shapekeys), len(clip.events))


def _empty_export_warning(clip: AnimClipIR, target: Path) -> Message | None:
    if clip.events or any(iter_keyframe_channels(clip)):
        return None
    try:
        has_content = target.stat().st_size > 0
    except FileNotFoundError:
        has_content = False
    if has_content:
        raise ValueError(Message('The clip has no animation tracks or events. The existing .anim was kept.'))
    return Message('Exported clip contains no animation tracks or events.')


def export_anim_file(
    action: bpy.types.Action, armature: bpy.types.Object, target: Path, *, options: ExportOptions,
) -> ExportResult:
    """Export one Action. Failures retain any prior messages in ``warnings``."""
    rig_profile.hydrate_rig_profile(armature)
    settings = rig_options(armature)
    clip_type = export_clip_type(action, settings, override=options.clip_type)
    warnings: list[Message] = []
    clip_options = dict(
        include_extra_transforms=options.include_extra_transforms,
        include_blendshapes=options.include_blendshapes,
        include_live_shapekeys=options.include_live_shapekeys,
        include_armature_prefix=options.include_armature_prefix,
        evaluation_mode=options.evaluation_mode,
        warn=warnings.append,
    )
    try:
        if clip_type is ClipType.HUMANOID:
            clip = export_humanoid_clip(
                action,
                armature,
                auto_tpose=getattr(settings, 'auto_tpose', True),
                include_ik_goals=options.include_ik_goals,
                translation_dof_override=options.has_translation_dof,
                **clip_options,
            )
        else:
            clip = export_generic_clip(action, armature, clip_type=clip_type, **clip_options)
        if options.loop_mode in {'ON', 'OFF'}:
            clip.settings.loop_time = options.loop_mode == 'ON'
        if (warning := _empty_export_warning(clip, target)) is not None:
            warnings.append(warning)
        write_anim_file(clip, target, yaml_version=options.yaml_version)
        set_source_path(action, target.resolve())
        bump_scene_epoch()
    except (OSError, ValueError, RuntimeError) as error:
        error.warnings = tuple(warnings)
        raise
    return ExportResult(clip, target, tuple(warnings))


def quick_reexport_action(
    action: bpy.types.Action, armature: bpy.types.Object, *, options: ExportOptions,
) -> ExportResult:
    """Export again to the Action's last saved Unity file path."""
    target = get_source_path(action)
    if target is None or target.is_dir() or not target.parent.is_dir():
        raise FileNotFoundError(Message('No previous .anim path is saved on this Action'))
    return export_anim_file(action, armature, target, options=options)


def action_filename_stem(name: str) -> str:
    """Return a usable clip filename stem across supported operating systems."""
    stem = _UNSAFE_FILENAME_CHARS.sub('_', name).strip(' .') or 'Action'
    if _RESERVED_FILENAME.fullmatch(stem.partition('.')[0].rstrip()):
        return f'_{stem}'
    return stem


def _reserve_batch_target(target_dir: Path, stem: str, used: set[str]) -> Path:
    suffix = 1
    while True:
        candidate = stem if suffix == 1 else f'{stem}_{suffix}'
        suffix += 1
        folded = candidate.casefold()
        target = target_dir / f'{candidate}.anim'
        if folded in used or target.exists():
            continue
        try:
            target.touch(exist_ok=False)
        except FileExistsError:
            continue
        used.add(folded)
        return target


def batch_export_actions(
    actions: Iterable[bpy.types.Action], armature: bpy.types.Object, target_dir: Path, *, options: ExportOptions,
) -> BatchExportResult:
    """Export each Action to a unique filename in the chosen directory."""
    try:
        used = {entry.stem.casefold() for entry in target_dir.iterdir() if entry.suffix.casefold() == '.anim'}
    except OSError as error:
        return BatchExportResult((), tuple((action.name, str(error)) for action in actions), ())
    options = replace(options, include_live_shapekeys=False)
    exported, failed, messages = [], [], []
    for action in actions:
        name = action.name
        try:
            target = _reserve_batch_target(target_dir, action_filename_stem(name), used)
            try:
                result = export_anim_file(action, armature, target, options=options)
            finally:
                # The atomic writer replaces this reservation once the clip is ready.
                with suppress(FileNotFoundError):
                    if target.stat().st_size == 0:
                        target.unlink()
        except (OSError, ValueError, RuntimeError) as error:
            failed.append((name, str(error)))
            messages.extend(getattr(error, 'warnings', ()))
        else:
            exported.append(result.path)
            messages.extend(result.warnings)
    return BatchExportResult(tuple(exported), tuple(failed), tuple(messages))
