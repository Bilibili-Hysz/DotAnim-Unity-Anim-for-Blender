# SPDX-License-Identifier: GPL-3.0-or-later
"""Import and export Unity animation files directly against Blender data."""

from __future__ import annotations

import copy
import json
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack, suppress
from dataclasses import replace
from itertools import pairwise
from math import ceil, floor, isfinite
from pathlib import Path
import re
from stat import S_ISREG
import warnings

import bpy

from ..core.codec import parse_clip, write_anim_file
from ..core.codec.yaml_bindings import is_humanoid_float_track
from ..core.diagnostics import Message
from ..core.evaluator import evaluate_curve
from ..core.humanoid.human_trait import IK_GOALS
from ..core.ir import AnimClipIR, ClipType, FloatTrack, Keyframe, iter_keyframe_channels
from ..core.math_utils import ensure_quat_continuity, quat_normalize
from ..platform.action_io import action_frame_range, authored_key_count, collect_action_channel_summary
from ..platform.backup_store import capture_sync_stamp, restore_backup, save_rolling_backup
from ..platform.lifecycle import bump_scene_epoch, mark_action_dirty, mark_action_synced
from ..platform.namespace import rig_options
from ..platform.rig_inspector import inspect_armature
from ..state import rig_profile
from .clip_metadata import (
    IK_GOAL_ATTRS, PASSTHROUGH_FLOATS, export_clip_type, export_origin, get_skipped_sections, get_source_path,
    get_sync_stamp, set_source_path, set_sync_stamp,
)
from .generic_pipeline import export_generic_clip, import_generic_clip
from .humanoid_pipeline import export_humanoid_clip, import_humanoid_clip
from .options import BatchExportResult, ExportOptions, ExportResult, ImportOptions, ImportResult

_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_FILENAME = re.compile(r'(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])', re.IGNORECASE)


_MAX_PARSED_CACHE_ENTRIES = 4
_MAX_PARSED_CACHE_BYTES = 32 * 1024 * 1024
_PARSED_CLIP_CACHE: OrderedDict[
    tuple[str, int, int, int | None], tuple[AnimClipIR, tuple[Message, ...]],
] = OrderedDict()


def clear_parsed_clip_cache() -> None:
    """Release parsed clips from the current session."""
    _PARSED_CLIP_CACHE.clear()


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


def _load_clip(path: Path, *, max_bytes: int | None) -> AnimClipIR:
    if path.suffix.lower() != '.anim':
        return parse_clip(path, max_bytes=max_bytes)
    try:
        info = path.stat()
        resolved_path = path.resolve()
    except OSError:
        return parse_clip(path, max_bytes=max_bytes)
    if not S_ISREG(info.st_mode) or not 0 < info.st_size <= _MAX_PARSED_CACHE_BYTES:
        return parse_clip(path, max_bytes=max_bytes)

    key = (str(resolved_path), info.st_mtime_ns, info.st_size, max_bytes)
    cached = _PARSED_CLIP_CACHE.get(key)
    if cached is not None:
        clip, messages = cached
        _PARSED_CLIP_CACHE.move_to_end(key)
        for message in copy.deepcopy(messages):
            warnings.warn(message, stacklevel=2)
    else:
        try:
            with warnings.catch_warnings(record=True) as captured:
                clip = parse_clip(path, max_bytes=max_bytes)
        finally:
            messages = _import_warnings(captured)
            for message in messages:
                warnings.warn(message, stacklevel=2)
        _PARSED_CLIP_CACHE[key] = clip, copy.deepcopy(messages)
        while (len(_PARSED_CLIP_CACHE) > _MAX_PARSED_CACHE_ENTRIES
               or sum(entry[2] for entry in _PARSED_CLIP_CACHE) > _MAX_PARSED_CACHE_BYTES):
            _PARSED_CLIP_CACHE.popitem(last=False)
    # Keyframe fields are scalar. Copy dense channels without recursively visiting every number.
    channels = {id(keys): [replace(key) for key in keys] for keys in iter_keyframe_channels(clip)}
    return copy.deepcopy(clip, channels)


def import_anim_file(
    path: Path, armature: bpy.types.Object, *, scene_fps: float, options: ImportOptions,
) -> ImportResult:
    """Import one clip. Failures retain any prior messages in ``warnings`` and ``info``."""
    info: tuple[Message, ...] = ()
    frame_range = None
    with ExitStack() as rollback, warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always', UserWarning)
        try:
            clip = _load_clip(path, max_bytes=options.max_bytes)
            source = path.resolve()
            if (warning := _unsupported_sections_warning(clip, path)) is not None:
                warnings.warn(warning, stacklevel=2)
            rate = clip.sample_rate if options.use_clip_fps else scene_fps
            if options.set_frame_range and clip.settings.stop_time >= clip.settings.start_time:
                frame_range = (floor(options.frame_start + clip.settings.start_time * rate),
                               ceil(options.frame_start + clip.settings.stop_time * rate))
            import_options = dict(fps=rate, frame_start=options.frame_start, exact_source=True,
                                  rotation_mode='KEEP', transaction=rollback)
            auto_mapping = {}
            if clip.clip_type is ClipType.HUMANOID:
                settings = rig_options(armature)
                action = import_humanoid_clip(
                    clip,
                    armature,
                    auto_map_unmapped=options.auto_map_unmapped, auto_map_out=auto_mapping,
                    auto_tpose=getattr(settings, 'auto_tpose', True),
                    has_translation_dof=getattr(settings, 'has_translation_dof', False),
                    **import_options,
                )
                if (message := _passthrough_goals_info(clip, action)) is not None:
                    info = (message,)
            else:
                action = import_generic_clip(clip, armature, **import_options)
            if options.keep_actions:
                action.use_fake_user = True
            if options.set_frame_range and (bounds := action_frame_range(action)) is not None:
                start, end = floor(bounds[0]), ceil(bounds[1])
                frame_range = ((start, end) if frame_range is None else
                               (min(start, frame_range[0]), max(end, frame_range[1])))
            set_source_path(action, source)
            if auto_mapping and not rig_profile.peek_stored_bone_map(armature):
                rollback.enter_context(rig_profile.mapping_transaction(armature))
                rig_profile.set_stored_bone_map(armature, auto_mapping)
            channels = collect_action_channel_summary(action, armature, inspect_armature(armature).meshes)
            key_count = authored_key_count(action)
            bump_scene_epoch()
            set_sync_stamp(action, capture_sync_stamp(source))
            bpy.context.view_layer.update()
            mark_action_synced(action)
            rollback.pop_all()
        except (OSError, ValueError, OverflowError, RuntimeError) as error:
            # Keep the exception type and text used by Blender's diagnostic reporting.
            error.warnings = _import_warnings(captured)
            error.info = info
            raise
    return ImportResult(action, clip, frame_range, _import_warnings(captured), info,
                        len(channels.bone_channels), len(channels.shapekeys), len(clip.events), key_count)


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


def _resolve_export_frame_range(
    mode: str, scene: bpy.types.Scene, warn: Callable[[Message], None],
) -> tuple[float, float] | None:
    if mode == 'ACTION':
        return None
    if mode == 'PREVIEW':
        if scene.use_preview_range:
            return float(scene.frame_preview_start), float(scene.frame_preview_end)
        warn(Message('Preview Range is disabled. Exporting the Scene Range.'))
    elif mode != 'SCENE':
        raise ValueError(Message('Unknown frame range mode {mode!r}', mode=mode))
    return float(scene.frame_start), float(scene.frame_end)


def _sample_times(t_start: float, t_end: float, rate: float) -> list[float]:
    if t_end - t_start <= 1e-9:
        return [t_start]
    limit = 100_000
    steps = floor(min((t_end - t_start) * rate + 1e-9, limit))
    append_end = t_end - (t_start + steps / rate) > 1e-6
    if steps + 1 + append_end > limit:
        raise ValueError(Message('Animation export exceeds the sampling limit ({count} samples)', count=limit))
    times = [t_start + i / rate for i in range(steps + 1)]
    if append_end:
        times.append(t_end)
    else:
        times[-1] = t_end
    return times


def _linear_sampled_keyframes(out_times: list[float], values: Iterable[float]) -> list[Keyframe]:
    keys = [Keyframe(t, value) for t, value in zip(out_times, values, strict=True)]
    for left, right in pairwise(keys):
        left.out_slope = right.in_slope = (right.value - left.value) / (right.time - left.time)
    return keys


def _sample_quaternion_channels(
    channels: Sequence[tuple[list[Keyframe], int, int]], times: list[float], out_times: list[float],
) -> tuple[list[Keyframe], ...]:
    """Sample XYZW curves with their individual infinity modes, then align in WXYZ space."""
    samples = []
    for t in times:
        x, y, z, w = (evaluate_curve(keys, t, pre, post) if keys else float(i == 3)
                      for i, (keys, pre, post) in enumerate(channels))
        samples.append(quat_normalize((w, x, y, z)))
    aligned = ensure_quat_continuity(samples)
    return tuple(_linear_sampled_keyframes(out_times, (q[i] for q in aligned)) for i in (1, 2, 3, 0))


_HUMANOID_QUATERNIONS = {'RootQ', 'MotionQ', *(f'{goal}Q' for goal in IK_GOALS)}


def _sample_crop_clip_range(clip: AnimClipIR, t_start: float, t_end: float, *, zero_origin: bool) -> None:
    times = _sample_times(t_start, t_end, clip.sample_rate)
    out_times = [0.0 if i == 0 else t - t_start for i, t in enumerate(times)] if zero_origin else times
    for track in clip.transform_tracks:
        for field in ('position', 'euler', 'scale', 'rotation'):
            channels = getattr(track, field)
            if channels is None or (field == 'rotation' and not any(channels)):
                continue
            pre, post, order = track.curve_meta(field)
            if field == 'rotation':
                sampled = _sample_quaternion_channels([(keys, pre, post) for keys in channels], times, out_times)
            else:
                sampled = tuple(_linear_sampled_keyframes(out_times, (evaluate_curve(keys, t, pre, post) for t in times))
                                if keys else [] for keys in channels)
            setattr(track, field, sampled)
            track.section_meta[field] = (2, 2, order)

    groups: dict[str, dict[str, FloatTrack]] = {}
    for track in clip.float_tracks:
        prefix, _, axis = track.attribute.rpartition('.')
        if not track.path and track.class_id == 95 and prefix in _HUMANOID_QUATERNIONS and axis in ('x', 'y', 'z', 'w'):
            groups.setdefault(prefix, {})[axis] = track
            continue
        if not track.keyframes:
            continue
        track.keyframes = _linear_sampled_keyframes(out_times, (
            evaluate_curve(track.keyframes, t, track.pre_infinity, track.post_infinity) for t in times
        ))
        track.pre_infinity = track.post_infinity = 2
    for prefix, group in groups.items():
        if not any(track.keyframes for track in group.values()):
            continue
        # Unity can omit identity components. Normalization can animate those components.
        for axis in 'xyzw':
            if axis not in group:
                group[axis] = FloatTrack('', f'{prefix}.{axis}', 95)
                clip.float_tracks.append(group[axis])
        tracks = [group[axis] for axis in 'xyzw']
        channels = [(track.keyframes, track.pre_infinity, track.post_infinity) for track in tracks]
        for track, keys in zip(tracks, _sample_quaternion_channels(channels, times, out_times), strict=True):
            track.keyframes = keys
            track.pre_infinity = track.post_infinity = 2

    offset = t_start if zero_origin else 0.0
    clip.events = [replace(event, time=min(t_end, max(t_start, event.time)) - offset) for event in clip.events
                   if t_start - 1e-6 <= event.time <= t_end + 1e-6]
    clip.settings.start_time = 0.0 if zero_origin else t_start
    clip.settings.stop_time = max(0.0, t_end - t_start) if zero_origin else t_end


def export_anim_file(
    action: bpy.types.Action, armature: bpy.types.Object, target: Path, *, options: ExportOptions,
    scene: bpy.types.Scene | None = None, _reserved_target: bool = False,
) -> ExportResult:
    """Export one Action. Failures retain any prior messages in ``warnings``."""
    rig_profile.hydrate_rig_profile(armature)
    settings = rig_options(armature)
    clip_type = export_clip_type(action, settings, override=options.clip_type)
    warnings: list[Message] = []
    scene = scene or bpy.context.scene
    clip_options = dict(
        include_extra_transforms=options.include_extra_transforms,
        include_blendshapes=options.include_blendshapes,
        include_live_shapekeys=options.include_live_shapekeys,
        include_armature_prefix=options.include_armature_prefix,
        evaluation_mode=options.evaluation_mode,
        warn=warnings.append,
        scene=scene,
    )
    try:
        frame_range = options.frame_range
        if frame_range is None:
            frame_range = _resolve_export_frame_range(options.frame_range_mode, scene, warnings.append)
        if frame_range is not None:
            first, last = frame_range
            if not (isfinite(first) and isfinite(last) and first <= last):
                raise ValueError(Message('Export frame range must be finite and in chronological order'))
            clip_options['visual_frame_range'] = frame_range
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
        if frame_range is not None:
            origin = export_origin(action, 1.0)
            _sample_crop_clip_range(clip, (first - origin) / clip.sample_rate, (last - origin) / clip.sample_rate,
                                    zero_origin=options.zero_origin)
        if (warning := _empty_export_warning(clip, target)) is not None:
            warnings.append(warning)
        backup = save_rolling_backup(target, max_backups=1) if target.is_file() and not _reserved_target else None
        write_anim_file(clip, target, yaml_version=options.yaml_version)
        resolved = target.resolve()
        set_source_path(action, resolved)
        set_sync_stamp(action, capture_sync_stamp(resolved))
        bpy.context.view_layer.update()
        mark_action_synced(action)
        bump_scene_epoch()
    except (OSError, ValueError, RuntimeError) as error:
        error.warnings = tuple(warnings)
        raise
    key_count = sum(len(keys) for keys in iter_keyframe_channels(clip))
    return ExportResult(clip, target, tuple(warnings), key_count=key_count, backup_saved=backup is not None)


def restore_previous_export(action: bpy.types.Action) -> Path:
    target = get_source_path(action)
    if target is None:
        raise FileNotFoundError(Message('No previous .anim path is saved on this Action'))
    previous = get_sync_stamp(action)
    restored = restore_backup(target)
    set_sync_stamp(action, capture_sync_stamp(target))
    if previous is None or previous.sha256 != restored.sha256:
        mark_action_dirty(action)
    bump_scene_epoch()
    return target


def quick_reexport_action(
    action: bpy.types.Action, armature: bpy.types.Object, *, options: ExportOptions,
    scene: bpy.types.Scene | None = None,
) -> ExportResult:
    """Export again to the Action's last saved Unity file path."""
    if skipped := get_skipped_sections(action):
        raise ValueError(Message(
            'Cannot Quick Re-Export: original clip had skipped sections ({sections}); use Export to save a new file',
            sections=', '.join(skipped),
        ))
    target = get_source_path(action)
    if target is None or target.is_dir() or not target.parent.is_dir():
        raise FileNotFoundError(Message('No previous .anim path is saved on this Action'))
    return export_anim_file(action, armature, target, options=options, scene=scene)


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
    scene: bpy.types.Scene | None = None,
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
                result = export_anim_file(action, armature, target, options=options, scene=scene, _reserved_target=True)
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
