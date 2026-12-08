# SPDX-License-Identifier: GPL-3.0-or-later
"""Import and export Unity animation files directly against Blender data."""

from __future__ import annotations

import copy
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from dataclasses import replace
from itertools import pairwise
from math import ceil, floor, inf, isfinite, ulp
from operator import attrgetter
from pathlib import Path
import re
from stat import S_ISREG
from types import EllipsisType
import warnings

import bpy

from ..core.codec import parse_anim_bytes, parse_anim_file, read_anim_bytes, write_anim_text
from ..core.codec.yaml_bindings import is_humanoid_float_track
from ..core.diagnostics import Message
from ..core.evaluator import CYCLE_INFINITY, evaluate_curve, evaluate_quaternion_channels, stepped_interval
from ..core.humanoid.human_trait import IK_GOALS
from ..core.ir import AnimClipIR, ClipType, FloatTrack, Keyframe, iter_keyframe_channels
from ..platform.action_io import (
    action_frame_range,
    active_action_slot,
    authored_key_count,
    collect_action_channel_summary,
    find_action_slot,
    object_slot_count,
)
from ..platform.backup_store import (
    ExternalConflictError, SyncStamp, capture_sync_stamp, capture_sync_stamp_from_bytes, commit_file_with_backup,
    commit_new_file, has_backup, restore_backup_with_stamp,
)
from ..platform.session_state import (
    approve_export_path, bump_cache_revision, mark_action_dirty, mark_action_synced, refresh_action_sync_status,
)
from ..platform.namespace import rig_options
from ..platform.rig_inspector import inspect_armature
from ..state import rig_profile
from .clip_metadata import (
    IK_GOAL_ATTRS,
    ensure_clip_metadata_version,
    export_clip_type,
    export_origin,
    get_skipped_sections,
    get_source_path,
    CLIP_METADATA_SCHEMA_VERSION,
    get_linked_action_name,
    get_sync_stamp,
    is_copied_or_renamed_action,
    is_derived_action,
    lossy_sources,
    read_clip_metadata_schema_version,
    set_linked_action_name,
    set_skipped_sections,
    set_source_path,
    set_sync_stamp,
    stored_passthrough_floats,
)
from .curve_export import jump_guard_time, repeated_jump_times
from .clip_inspector import refresh_clip_list_cache
from .generic_pipeline import export_generic_clip, import_generic_clip
from .humanoid_pipeline import export_humanoid_clip, import_humanoid_clip
from .options import BatchExportResult, ExportOptions, ExportResult, ImportOptions, ImportResult
from .source_fidelity import inspect_source_fidelity

_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_FILENAME = re.compile(r'(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])', re.IGNORECASE)


_MAX_PARSED_CACHE_ENTRIES = 4
_MAX_PARSED_CACHE_BYTES = 32 * 1024 * 1024
_PARSED_CLIP_CACHE: OrderedDict[
    tuple[str, str, int, int | None], tuple[AnimClipIR, tuple[Message, ...]],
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
    preserved = [entry for entry in stored_passthrough_floats(action) if entry.get('keyframes')]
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


def _load_clip(path: Path, *, max_bytes: int | None):
    if path.suffix.lower() != '.anim':
        raise ValueError(Message('Unsupported AnimationClip extension: {suffix!r}', suffix=path.suffix))
    raw, stat = read_anim_bytes(path, max_bytes=max_bytes)
    stamp = capture_sync_stamp_from_bytes(path, raw, stat)
    if not 0 < len(raw) <= _MAX_PARSED_CACHE_BYTES:
        return parse_anim_bytes(raw), stamp
    key = (stamp.source_path, stamp.sha256, stamp.size, max_bytes)
    cached = _PARSED_CLIP_CACHE.get(key)
    if cached is not None:
        clip, messages = cached
        _PARSED_CLIP_CACHE.move_to_end(key)
        for message in copy.deepcopy(messages):
            warnings.warn(message, stacklevel=2)
    else:
        try:
            with warnings.catch_warnings(record=True) as captured:
                clip = parse_anim_bytes(raw)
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
    return copy.deepcopy(clip, channels), stamp


def import_anim_file(
    path: Path,
    armature: bpy.types.Object,
    *,
    scene_fps: float,
    options: ImportOptions,
    scene: bpy.types.Scene | None = None,
) -> ImportResult:
    """Import one clip. Failures retain any prior messages in ``warnings`` and ``info``."""
    info: tuple[Message, ...] = ()
    frame_range = None
    with ExitStack() as rollback, warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always', UserWarning)
        try:
            clip, stamp = _load_clip(path, max_bytes=options.max_bytes)
            source = path.resolve()
            if (warning := _unsupported_sections_warning(clip, path)) is not None:
                warnings.warn(warning, stacklevel=2)
            rate = clip.sample_rate if options.use_clip_fps else scene_fps
            if options.set_frame_range and clip.settings.stop_time >= clip.settings.start_time:
                frame_range = (floor(options.frame_start + clip.settings.start_time * rate),
                               ceil(options.frame_start + clip.settings.stop_time * rate))
            import_options = dict(fps=rate, frame_start=options.frame_start, exact_source=True,
                                  rotation_mode='KEEP', transaction=rollback, scene=scene)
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
            slot = active_action_slot(armature)
            set_source_path(action, source, slot)
            if auto_mapping and not rig_profile.peek_stored_bone_map(armature):
                rollback.enter_context(rig_profile.mapping_transaction(armature))
                rig_profile.set_stored_bone_map(armature, auto_mapping)
            channels = collect_action_channel_summary(action, armature, inspect_armature(armature, scene=scene).meshes)
            key_count = authored_key_count(action)
            bump_cache_revision()
            set_sync_stamp(action, stamp, slot)
            bpy.context.view_layer.update()
            mark_action_synced(action, slot)
            inspect_source_fidelity(action, slot)
            rollback.pop_all()
        except (OSError, ValueError, OverflowError, RuntimeError) as error:
            # Keep the exception type and text used by Blender's diagnostic reporting.
            error.warnings = _import_warnings(captured)
            error.info = info
            raise
    approve_export_path(action, slot, source)
    has_backup(source, use_cache=True)
    refresh_clip_list_cache(armature, scene=scene)
    return ImportResult(action, clip, frame_range, _import_warnings(captured), info,
                        len(channels.bone_channels), len(channels.shapekeys), len(clip.events), key_count)


def _empty_export_warning(clip: AnimClipIR, target: Path, *, new_file=False) -> Message | None:
    if clip.events or any(iter_keyframe_channels(clip)):
        return None
    try:
        has_content = not new_file and target.stat().st_size > 0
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


_HUMANOID_QUATERNIONS = {'RootQ', 'MotionQ', *(f'{goal}Q' for goal in IK_GOALS)}
_MAX_CROP_KEYS = 1_000_000


def _crop_quaternion(channels, times, out_times, jumps, rate, limit):
    # Allow for floating-point rounding both when projecting jumps and when wrapping probes back into a cycle.
    precision = max((ulp(key.time) for keys, _, _ in channels for key in keys), default=0.0)
    probes = [times[0]]
    for index, time in enumerate(times[1:], 1):
        if time in jumps:
            step = 8 * max(ulp(time), precision)
            probes.append(time - min(step, (time - times[index - 1]) / 2))
            if index < len(times) - 1:
                time += min(step, (times[index + 1] - time) / 2)
        probes.append(time)
    values = iter(evaluate_quaternion_channels(channels, probes))
    samples = [next(values)]
    output = [out_times[0]]
    held = []
    for time, out_time in zip(times[1:], out_times[1:], strict=True):
        value = next(values)
        if time in jumps:
            before, value = value, next(values)
            if any(abs(a - b) > 1e-12 for a, b in zip(before, value, strict=True)):
                if any(abs(a - b) > 1e-12 for a, b in zip(samples[-1], before, strict=True)):
                    guard = jump_guard_time(output[-1], out_time, rate)
                    if guard is not None:
                        output.append(guard)
                        samples.append(before)
                held.append(len(output) - 1)
        output.append(out_time)
        samples.append(value)
        if len(output) > limit:
            raise ValueError(Message('Range export exceeds the limit of {count} output keys', count=_MAX_CROP_KEYS))
    result = tuple(_linear_sampled_keyframes(output, component) for component in zip(*samples, strict=True))
    for keys in result:
        for index in held:
            keys[index].out_slope = keys[index + 1].in_slope = inf
    return result


def _sample_crop_clip_range(clip: AnimClipIR, t_start: float, t_end: float, *, zero_origin: bool) -> None:
    grid = _sample_times(t_start, t_end, clip.sample_rate)
    remaining = _MAX_CROP_KEYS

    def sample(channels, *, quaternion=False):
        nonlocal remaining
        width = len(channels) if quaternion else sum(bool(keys) for keys, _, _ in channels)
        if not width:
            return tuple([] for _ in channels)
        limit = remaining // width
        extra = set()
        jumps = set()
        if len(grid) > limit:
            raise ValueError(Message('Range export exceeds the limit of {count} output keys', count=_MAX_CROP_KEYS))
        for keys, pre, post in channels:
            if not keys:
                continue
            first, last = keys[0].time, keys[-1].time
            for left, right in pairwise(keys):
                if stepped_interval(left, right):
                    extra.update(t for t in (left.time, right.time) if t_start < t < t_end)
                    if quaternion and left.value != right.value:
                        if t_start < right.time <= t_end:
                            jumps.add(right.time)
                        for projected in repeated_jump_times(right.time, first, last, pre, post, t_start, t_end):
                            jumps.add(projected)
                            if len(jumps) > limit:
                                raise ValueError(Message('Range export exceeds the limit of {count} output keys',
                                                         count=_MAX_CROP_KEYS))
                    if len(extra) > limit:
                        raise ValueError(
                            Message("Range export exceeds the limit of {count} output keys", count=_MAX_CROP_KEYS)
                        )
            if quaternion and keys[0].value != keys[-1].value:
                if post in CYCLE_INFINITY and t_start < last < t_end:
                    jumps.add(last)
                if pre in CYCLE_INFINITY and t_start < first <= t_end:
                    jumps.add(first)
                for seam in repeated_jump_times(last, first, last, pre, post, t_start, t_end):
                    jumps.add(seam)
                    if len(jumps) > limit:
                        raise ValueError(Message('Range export exceeds the limit of {count} output keys',
                                                 count=_MAX_CROP_KEYS))
        times = sorted(extra.union(grid, jumps)) if extra or jumps else grid
        if len(times) > limit:
            raise ValueError(Message('Range export exceeds the limit of {count} output keys', count=_MAX_CROP_KEYS))
        out_times = [t - t_start for t in times] if zero_origin else times
        if quaternion:
            result = _crop_quaternion(channels, times, out_times, jumps, clip.sample_rate, limit)
            remaining -= len(result[0]) * width
            return result
        remaining -= len(times) * width
        result = []
        for keys, pre, post in channels:
            sampled = (
                _linear_sampled_keyframes(out_times, (evaluate_curve(keys, t, pre, post) for t in times))
                if keys
                else []
            )
            for i, (left, right) in enumerate(pairwise(sampled)):
                index = bisect_right(keys, times[i], key=attrgetter('time'))
                if 0 < index < len(keys) and stepped_interval(keys[index - 1], keys[index]):
                    left.out_slope = right.in_slope = inf
            result.append(sampled)
        return tuple(result)

    for track in clip.transform_tracks:
        for field in ('position', 'euler', 'scale', 'rotation'):
            channels = getattr(track, field)
            if channels is None or not any(channels):
                continue
            pre, post, order = track.curve_meta(field)
            setattr(track, field, sample([(keys, pre, post) for keys in channels], quaternion=field == 'rotation'))
            track.section_meta[field] = (2, 2, order)

    groups = {}
    for track in clip.float_tracks:
        prefix, _, axis = track.attribute.rpartition('.')
        if is_humanoid_float_track(track) and prefix in _HUMANOID_QUATERNIONS and axis in ('x', 'y', 'z', 'w'):
            groups.setdefault((prefix, track.class_id), {})[axis] = track
        elif track.keyframes:
            track.keyframes, = sample([(track.keyframes, track.pre_infinity, track.post_infinity)])
            track.pre_infinity = track.post_infinity = 2
    for (prefix, class_id), group in groups.items():
        if not any(track.keyframes for track in group.values()):
            continue
        for axis in 'xyzw':
            if axis not in group:
                group[axis] = FloatTrack('', f'{prefix}.{axis}', class_id)
                clip.float_tracks.append(group[axis])
        tracks = [group[axis] for axis in 'xyzw']
        channels = [(track.keyframes, track.pre_infinity, track.post_infinity) for track in tracks]
        for track, keys in zip(tracks, sample(channels, quaternion=True), strict=True):
            track.keyframes = keys
            track.pre_infinity = track.post_infinity = 2

    offset = t_start if zero_origin else 0.0
    clip.events = [replace(event, time=min(t_end, max(t_start, event.time)) - offset) for event in clip.events
                   if t_start - 1e-6 <= event.time <= t_end + 1e-6]
    clip.settings.start_time = 0.0 if zero_origin else t_start
    clip.settings.stop_time = max(0.0, t_end - t_start) if zero_origin else t_end


def export_anim_file(
    action: bpy.types.Action, armature: bpy.types.Object, target: Path, *, options: ExportOptions,
    scene: bpy.types.Scene | None = None, _batch_names: set[str] | None = None,
    require_stamp_match: bool = False, allow_overwrite_conflict: bool = False,
    expected_stamp: SyncStamp | None | EllipsisType = ..., confirm_newer_schema: bool = False,
    update_source_link: bool = True,
) -> ExportResult:
    """Export one Action. Failures retain any prior messages in ``warnings``."""
    _require_editable_action(action)
    rig_profile.hydrate_rig_profile(armature)
    settings = rig_options(armature)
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
    slot = (active_action_slot(armature) if armature.animation_data and armature.animation_data.action == action
            else find_action_slot(action, armature, 'OBJECT'))
    if slot is None and object_slot_count(action) > 1:
        raise ValueError(Message('Select an Action slot'))
    clip_type = export_clip_type(action, settings, slot=slot, override=options.clip_type)
    linked_source = get_source_path(action, slot)
    resolved_target = target.resolve()
    overwrites_source = (
        _batch_names is None and linked_source is not None and resolved_target == linked_source.resolve()
    )
    if _batch_names is None:
        for source, sections in lossy_sources(action):
            if resolved_target == source.resolve():
                _require_lossless_destination(sections)
    future_schema = read_clip_metadata_schema_version(action, slot) > CLIP_METADATA_SCHEMA_VERSION
    if future_schema:
        warning = Message('This Action uses a newer clip metadata version')
        if require_stamp_match and not (confirm_newer_schema or allow_overwrite_conflict):
            raise ExternalConflictError(warning)
        warnings.append(warning)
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
        if clip.unsupported_sections:
            if overwrites_source:
                _require_lossless_destination(clip.unsupported_sections)
            warnings.append(Message('Skipped malformed clip metadata in {key}',
                                    key=', '.join(clip.unsupported_sections)))
        if options.loop_mode in {'ON', 'OFF'}:
            clip.settings.loop_time = options.loop_mode == 'ON'
        if frame_range is not None:
            origin = export_origin(action, 1.0, slot)
            _sample_crop_clip_range(clip, (first - origin) / clip.sample_rate, (last - origin) / clip.sample_rate,
                                    zero_origin=options.zero_origin)
        if (warning := _empty_export_warning(clip, target, new_file=_batch_names is not None)) is not None:
            warnings.append(warning)
        payload = write_anim_text(clip, yaml_version=options.yaml_version).encode('utf-8')
        if _batch_names is None:
            if expected_stamp is ...:
                expected_stamp = get_sync_stamp(action, slot)
            result = commit_file_with_backup(target, payload, expected_stamp=expected_stamp,
                                             require_stamp_match=require_stamp_match,
                                             allow_overwrite_conflict=allow_overwrite_conflict)
        else:
            target, result = commit_new_file(target.parent, target.stem, _batch_names, payload)
        if update_source_link:
            ensure_clip_metadata_version(action, slot)
            set_source_path(action, target.resolve(), slot)
            set_skipped_sections(action, (), slot)
            set_sync_stamp(action, result.stamp, slot)
            bpy.context.view_layer.update()
            mark_action_synced(action, slot)
            bump_cache_revision()
        else:
            refresh_action_sync_status(action, slot)
        inspect_source_fidelity(action, slot)
    except (OSError, ValueError, RuntimeError) as error:
        error.warnings = tuple(warnings)
        raise
    if update_source_link:
        approve_export_path(action, slot, target.resolve())
        has_backup(target, use_cache=True)
    if _batch_names is None:
        refresh_clip_list_cache(armature, scene=scene)
    key_count = sum(len(keys) for keys in iter_keyframe_channels(clip))
    return ExportResult(clip, target, tuple(warnings), key_count=key_count, backup_saved=result.backup is not None)


def _require_lossless_destination(sections):
    raise ValueError(
        Message(
            "Cannot overwrite the linked source with skipped sections ({sections}). Export to a different path.",
            sections=", ".join(sections),
        )
    )


def _require_editable_action(action):
    if action.library is not None or not getattr(action, 'is_editable', True):
        raise ValueError(Message('The Action is read-only; make it local before exporting'))


def resolve_linked_export_path(action, slot=None) -> Path:
    target = get_source_path(action, slot)
    if target is not None:
        target = Path(bpy.path.abspath(str(target))).resolve()
        if target.suffix.casefold() != '.anim' or (target.exists() and not S_ISREG(target.stat().st_mode)):
            raise ValueError(Message('The linked export must resolve to an .anim file'))
        if target.parent.is_dir():
            return target
    raise FileNotFoundError(Message('No previous .anim path is saved on this Action'))


def restore_previous_export(
    action: bpy.types.Action, slot=None, *, backup_id=None, reviewed_path: Path | None = None
) -> Path:
    _require_editable_action(action)
    target = resolve_linked_export_path(action, slot)
    if reviewed_path is not None and reviewed_path != target:
        raise ExternalConflictError(Message('The linked export destination changed; review the path again'))
    previous = get_sync_stamp(action, slot)
    linked_name = get_linked_action_name(action, slot)
    restored, stamp = restore_backup_with_stamp(target, backup_id)
    try:
        restored_skipped = parse_anim_file(target).unsupported_sections
    except (ValueError, OSError):
        restored_skipped = (*get_skipped_sections(action, slot), 'unverified_backup')
    set_skipped_sections(action, dict.fromkeys(restored_skipped), slot)
    set_sync_stamp(action, stamp, slot)
    set_linked_action_name(action, linked_name, slot)
    if previous is None or previous.sha256 != restored.sha256:
        mark_action_dirty(action, slot, clear_baseline=True)
    bump_cache_revision()
    has_backup(target, use_cache=True)
    return target


def quick_reexport_action(
    action: bpy.types.Action, armature: bpy.types.Object, *, options: ExportOptions,
    scene: bpy.types.Scene | None = None, allow_overwrite_conflict: bool = False,
    confirmed_stamp: SyncStamp | None | EllipsisType = ..., reviewed_path: Path | None = None,
) -> ExportResult:
    """Export again to the Action's last saved Unity file path."""
    if is_derived_action(action):
        raise ValueError(Message('Choose the original Action to re-export'))
    slot = find_action_slot(action, armature, 'OBJECT')
    if skipped := get_skipped_sections(action, slot):
        raise ValueError(Message(
            'Cannot Quick Re-Export: original clip had skipped sections ({sections}); use Export to save a new file',
            sections=', '.join(skipped),
        ))
    target = resolve_linked_export_path(action, slot)
    if reviewed_path is not None and reviewed_path != target:
        raise ExternalConflictError(Message('The linked export destination changed; review the path again'))
    if not allow_overwrite_conflict and confirmed_stamp is ... and is_copied_or_renamed_action(action, slot):
        raise ValueError(Message('This Action appears to be a copy or was renamed; confirm before overwriting'))
    # A scripted overwrite captures the current bytes before serialization. A dialog supplies its earlier review.
    if allow_overwrite_conflict and confirmed_stamp is ...:
        confirmed_stamp = capture_sync_stamp(target)
    return export_anim_file(action, armature, target, options=options, scene=scene, require_stamp_match=True,
                            expected_stamp=confirmed_stamp, confirm_newer_schema=confirmed_stamp is not ...)


def action_filename_stem(name: str) -> str:
    """Return a usable clip filename stem across supported operating systems."""
    stem = _UNSAFE_FILENAME_CHARS.sub('_', name).strip(' .') or 'Action'
    if _RESERVED_FILENAME.fullmatch(stem.partition('.')[0].rstrip()):
        return f'_{stem}'
    return stem


def batch_export_actions(
    actions: Iterable[bpy.types.Action], armature: bpy.types.Object, target_dir: Path, *, options: ExportOptions,
    scene: bpy.types.Scene | None = None,
) -> BatchExportResult:
    """Export each Action to a unique filename in the chosen directory."""
    try:
        used = {entry.stem.casefold() for entry in target_dir.iterdir() if entry.suffix.casefold() == '.anim'}
    except OSError as error:
        return BatchExportResult((), tuple((action.name, _batch_error(error)) for action in actions), ())
    options = replace(options, include_live_shapekeys=False)
    exported, failed, messages = [], [], []
    for action in actions:
        name = action.name
        try:
            target = target_dir / f'{action_filename_stem(name)}.anim'
            result = export_anim_file(action, armature, target, options=options, scene=scene, _batch_names=used,
                                      update_source_link=False)
        except (OSError, ValueError, RuntimeError) as error:
            failed.append((name, _batch_error(error)))
            messages.extend(getattr(error, 'warnings', ()))
        else:
            exported.append(result.path)
            messages.extend(result.warnings)
    bump_cache_revision()
    refresh_clip_list_cache(armature, scene=scene)
    return BatchExportResult(tuple(exported), tuple(failed), tuple(messages))


def _batch_error(error: OSError | ValueError | RuntimeError) -> Message | str:
    if len(error.args) == 1 and isinstance(error.args[0], Message):
        return error.args[0]
    return str(error)
