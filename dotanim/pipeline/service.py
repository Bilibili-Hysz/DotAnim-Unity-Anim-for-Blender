# SPDX-License-Identifier: GPL-3.0-or-later
"""Import and export Unity animation files directly against Blender data."""

from __future__ import annotations

import json
from math import ceil, floor
from pathlib import Path
import warnings

import bpy

from ..core.codec import parse_clip, write_anim_file
from ..core.codec.yaml_bindings import is_humanoid_float_track
from ..core.diagnostics import Message
from ..core.ir import AnimClipIR, ClipType, iter_keyframe_channels
from ..platform.action_io import ensure_armature_pose
from ..platform.namespace import rig_options
from ..state import rig_profile
from .clip_metadata import IK_GOAL_ATTRS, PASSTHROUGH_FLOATS, export_clip_type
from .generic_pipeline import export_generic_clip, import_generic_clip
from .humanoid_pipeline import export_humanoid_clip, import_humanoid_clip
from .options import ExportOptions, ExportResult, ImportOptions, ImportResult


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
            if (warning := _unsupported_sections_warning(clip, path)) is not None:
                warnings.warn(warning, stacklevel=2)
            rate = clip.sample_rate if options.use_clip_fps else scene_fps
            if options.set_frame_range:
                clip_start = floor(options.frame_start + clip.settings.start_time * rate)
                clip_end = ceil(options.frame_start + clip.settings.stop_time * rate)
            if armature.mode == 'EDIT':
                armature.update_from_editmode()
            ensure_armature_pose(armature)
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
            if options.set_frame_range:
                start, end = action.frame_range
                frame_range = (min(floor(start), clip_start), max(ceil(end), clip_end))
        except (OSError, ValueError, OverflowError, RuntimeError) as error:
            # Keep the exception type and text used by Blender's diagnostic reporting.
            error.warnings = _import_warnings(captured)
            error.info = info
            raise
    return ImportResult(action, clip, frame_range, _import_warnings(captured), info)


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
    ensure_armature_pose(armature)
    rig_profile.hydrate_rig_profile(armature)
    settings = rig_options(armature)
    clip_type = export_clip_type(action, settings)
    warnings: list[Message] = []
    clip_options = dict(
        include_extra_transforms=options.include_extra_transforms,
        include_blendshapes=options.include_blendshapes,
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
                has_translation_dof=getattr(settings, 'has_translation_dof', False),
                **clip_options,
            )
        else:
            clip = export_generic_clip(action, armature, clip_type=clip_type, **clip_options)
        if (warning := _empty_export_warning(clip, target)) is not None:
            warnings.append(warning)
        write_anim_file(clip, target, yaml_version=options.yaml_version)
    except (OSError, ValueError, RuntimeError) as error:
        error.warnings = tuple(warnings)
        raise
    return ExportResult(clip, target, tuple(warnings))
