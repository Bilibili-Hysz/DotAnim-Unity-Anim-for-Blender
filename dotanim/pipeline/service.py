# SPDX-License-Identifier: GPL-3.0-or-later
"""Use AnimClipIR between the pure-Python Unity YAML codec and Blender's animation pipelines.
Route conversion through the Humanoid or Generic pipeline, with optional Exact Source snapshot passthrough.
Replace exported files atomically and retain a rolling backup on overwrite.
"""

from __future__ import annotations

import copy
import re
import warnings
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Mapping
from contextlib import ExitStack
from dataclasses import replace
from itertools import pairwise
from math import ceil, floor, inf, isfinite, ulp
from operator import attrgetter
from pathlib import Path
from stat import S_ISREG
from types import EllipsisType

import bpy

from ..core.codec import (
    parse_anim_bytes,
    parse_anim_file,
    parse_anim_snapshot,
    read_anim_bytes,
    write_anim_stream,
)
from ..core.codec.yaml_bindings import (
    crop_activation_track,
    is_activation_float_track,
    is_humanoid_float_track,
)
from ..core.evaluator import (
    CYCLE_INFINITY,
    align_quaternion_keys,
    curve_sample_time,
    inspect_decompiler_sentinel_slopes,
    packed_rotation_samples,
    prepare_curve_evaluator,
    sanitize_decompiler_sentinel_slopes,
    stepped_interval,
)
from ..core.export_plan import INT_CURVE_DOWNGRADE_WARNING, OPAQUE_COPY_WARNING, ExportPlanInputs, build_export_plan
from ..core.humanoid.human_trait import IK_GOALS
from ..core.humanoid.sampling import humanoid_duration, is_unity_dense_humanoid_track, prepare_human_track
from ..core.math_utils import ensure_quat_continuity, float32, quat_normalize
from ..core.ir import AnimClipIR, ClipType, FloatTrack, Keyframe, iter_keyframe_channels
from ..platform import edition_hooks
from ..platform.action_io import (
    action_frame_range,
    active_action_slot,
    authored_key_count,
    collect_action_channel_summary,
    iter_action_slots,
    slot_binding_key,
)
from ..platform.backup_store import (
    ExternalConflictError,
    SyncStamp,
    canonical_path_str,
    capture_sync_stamp,
    capture_sync_stamp_from_bytes,
    commit_file_from_path_with_backup,
    commit_new_file,
    configured_max_anim_bytes,
    has_backup,
    restore_backup_with_stamp,
    temporary_file,
)
from ..platform.rig_inspector import (
    clip_object_paths, find_blender_rename_risks, inspect_anim_target, inspect_armature, resolve_bone_name,
)
from ..platform.session_state import (
    approve_export_path,
    bump_cache_revision,
    mark_action_dirty,
    mark_action_synced,
    refresh_action_sync_status,
)
from ..state import rig_profile
from .clip_inspector import refresh_clip_list_cache
from .activation_tracks import ACTIVATION_OMISSION_WARNING, has_recorded_activation_tracks
from .clip_metadata import (
    CLIP_METADATA_SCHEMA_VERSION,
    IK_GOAL_ATTRS,
    ensure_clip_metadata_version,
    export_clip_type,
    export_origin,
    get_linked_action_name,
    get_skipped_sections,
    get_source_path,
    get_sync_stamp,
    is_copied_or_renamed_action,
    is_derived_action,
    linked_source_paths,
    lossy_sources,
    protected_components,
    read_clip_metadata_schema_version,
    read_clip_yaml_version,
    set_clip_yaml_version,
    set_linked_action_name,
    set_skipped_sections,
    set_source_path,
    set_sync_stamp,
    store_exported_transform_bindings,
    stored_passthrough_floats,
    validate_target,
)
from .curve_export import cycle_boundaries, jump_guard_time, repeated_jump_times
from .curve_infinity import CLAMPED
from .export_planner import (
    ExportBlockedError,
    inspect_export_plan,
    integer_curve_downgrade,
    opaque_invariance_failures,
    preserve_passthrough,
    resolve_export_frame_range,
    resolve_export_slot,
    resolve_export_type,
    shape_limitation,
    verified_clip_bindings,
)
from .generic_pipeline import action_rate, export_generic_clip, import_generic_clip
from .humanoid_pipeline import export_humanoid_clip, import_humanoid_clip, mark_native_export_origin
from .options import (
    BatchExportResult,
    BindScaleWarning,
    ExportBuildContext,
    ExportOptions,
    ExportResult,
    ImportOptions,
    ImportResult,
)
from .source_fidelity import encode_source_snapshot, inspect_source_fidelity

_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_FILENAME = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])", re.IGNORECASE)


_MAX_PARSED_CACHE_ENTRIES = 4
_MAX_PARSED_CACHE_BYTES = 32 * 1024 * 1024
_PARSED_CLIP_CACHE: OrderedDict[
    tuple[str, str, int, int | None],
    tuple[AnimClipIR, tuple[str, ...]],
] = OrderedDict()


def clear_parsed_clip_cache() -> None:
    """Release parsed clips from the current session."""
    _PARSED_CLIP_CACHE.clear()
    encode_source_snapshot.cache_clear()


def _unsupported_sections_warning(clip: AnimClipIR, path: Path) -> str | None:
    if not clip.unsupported_sections:
        return None
    sections = ", ".join(clip.unsupported_sections)
    if not (any(iter_keyframe_channels(clip)) or clip.events):
        raise ValueError(f"No usable animation after skipping unsupported sections: {sections}")
    return f"{path.name}: Unsupported sections skipped: {sections}"


def _passthrough_goals_info(clip: AnimClipIR, action: bpy.types.Action) -> str | None:
    tracks = [track for track in clip.float_tracks if track.keyframes]
    if (
        clip.transform_tracks
        or not tracks
        or not all(is_humanoid_float_track(track) and track.attribute in IK_GOAL_ATTRS for track in tracks)
    ):
        return None
    preserved = [entry for entry in stored_passthrough_floats(action) if entry.get("keyframes")]
    if len(preserved) == len(tracks):
        return f"Preserved {len(preserved)} IK goal tracks; no skeletal pose curves were authored"
    return None


def _import_warnings(captured: list[warnings.WarningMessage]) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            entry.message.args[0]
            for entry in captured
            if isinstance(entry.message, UserWarning) and entry.message.args and isinstance(entry.message.args[0], str)
        )
    )


def _stream_clip(path: Path, max_bytes: int | None):
    clip, stat, size, digest = parse_anim_snapshot(path, max_bytes=max_bytes)
    return clip, SyncStamp(canonical_path_str(path), stat.st_mtime_ns, size, digest)


def _load_clip(path: Path, *, max_bytes: int | None):
    if path.suffix.lower() != ".anim":
        raise ValueError(f"Unsupported AnimationClip extension: {path.suffix!r}")
    if max_bytes is None or path.stat().st_size > _MAX_PARSED_CACHE_BYTES:
        return _stream_clip(path, max_bytes)
    raw, stat = read_anim_bytes(path, max_bytes=max_bytes)
    stamp = capture_sync_stamp_from_bytes(path, raw, stat)
    if not 0 < len(raw) <= _MAX_PARSED_CACHE_BYTES:
        return parse_anim_bytes(raw), stamp
    key = (stamp.source_path, stamp.sha256, stamp.size, max_bytes)
    cached = _PARSED_CLIP_CACHE.get(key)
    if cached is not None:
        clip, messages = cached
        _PARSED_CLIP_CACHE.move_to_end(key)
        for message in messages:
            warnings.warn(message, stacklevel=2)
    else:
        try:
            with warnings.catch_warnings(record=True) as captured:
                clip = parse_anim_bytes(raw)
        finally:
            messages = _import_warnings(captured)
            for message in messages:
                warnings.warn(message, stacklevel=2)
        _PARSED_CLIP_CACHE[key] = clip, messages
        while (
            len(_PARSED_CLIP_CACHE) > _MAX_PARSED_CACHE_ENTRIES
            or sum(entry[2] for entry in _PARSED_CLIP_CACHE) > _MAX_PARSED_CACHE_BYTES
        ):
            _PARSED_CLIP_CACHE.popitem(last=False)
    # Keyframe fields are scalar. Copy dense channels without recursively visiting every number.
    channels = {
        id(keys): [
            Keyframe(k.time, k.value, k.in_slope, k.out_slope, k.tangent_mode, k.weighted_mode, k.in_weight, k.out_weight)
            for k in keys
        ]
        for keys in iter_keyframe_channels(clip)
    }
    return copy.deepcopy(clip, channels), stamp


def _apply_decompiler_slope_policy(clip: AnimClipIR, mode: str) -> AnimClipIR:
    report = inspect_decompiler_sentinel_slopes(clip)
    should_repair = mode == "ALWAYS" or (mode == "AUTO" and clip.has_unicode_infinity)
    if should_repair and (report.has_false_holds or report.initial_key_sentinels):
        clip, report = sanitize_decompiler_sentinel_slopes(clip)
    if not report.partial_rotation_holds or mode == "OFF":
        return clip
    if should_repair:
        message = bpy.app.translations.pgettext_iface(
            "Repaired {intervals} decompiler sentinel ∞ rotation holds across {tracks} track(s) for smooth playback.",
            edition_hooks.I18N_CONTEXT,
        )
    else:
        message = bpy.app.translations.pgettext_iface(
            "Detected {intervals} constant-axis Infinity slopes holding packed rotations; "
            "set Repair Decompiler Slopes to Always if limbs twitch.",
            edition_hooks.I18N_CONTEXT,
        )
    warnings.warn(
        message.format(intervals=report.partial_rotation_holds, tracks=report.affected_rotation_tracks), stacklevel=2
    )
    return clip


class DescendantArmatureHintError(ValueError):
    def __init__(self, candidates):
        self.suggested_armature_uid = candidates[0].session_uid if len(candidates) == 1 else None
        message = bpy.app.translations.pgettext_iface(
            "Humanoid clips require an Armature. Select a child Armature and import again: {names}",
            edition_hooks.I18N_CONTEXT,
        )
        super().__init__(message.format(names=", ".join(obj.name for obj in candidates)))


def _find_descendant_armatures(obj):
    return [child for child in obj.children_recursive if child.type == "ARMATURE"]


def _matching_armatures(candidates, paths, scene):
    matches = []
    for candidate in candidates:
        rig = inspect_armature(candidate, scene=scene)
        if any(resolve_bone_name(rig, path) for path in paths):
            matches.append(candidate)
    return matches


def armature_import_hint(names: str) -> str:
    message = bpy.app.translations.pgettext_iface(
        "Unmatched transforms match bones on a child Armature. Select it and import again: {names}",
        edition_hooks.I18N_CONTEXT,
    )
    return message.format(names=names)


def import_anim_file(
    path: Path,
    armature: bpy.types.Object,
    *,
    scene_fps: float,
    options: ImportOptions,
    scene: bpy.types.Scene | None = None,
) -> ImportResult:
    """Import one clip. Failures retain any prior messages in ``warnings`` and ``info``."""
    info: tuple[str, ...] = ()
    frame_range = None
    suggested = None
    with ExitStack() as rollback, warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", UserWarning)
        try:
            if options.repair_decompiler_slopes not in ("AUTO", "ALWAYS", "OFF"):
                message = bpy.app.translations.pgettext_iface(
                    "Invalid Repair Decompiler Slopes mode", edition_hooks.I18N_CONTEXT
                )
                raise ValueError(message)
            clip, stamp = _load_clip(path, max_bytes=options.max_bytes)
            candidates = _find_descendant_armatures(armature) if armature.type != "ARMATURE" else []
            if candidates and clip.clip_type is ClipType.HUMANOID:
                raise DescendantArmatureHintError(candidates)
            validate_target(armature, clip.clip_type)
            clip = _apply_decompiler_slope_policy(clip, options.repair_decompiler_slopes)
            source = path.resolve()
            if clip.missing_sample_rate:
                warnings.warn("Missing m_SampleRate. The clip may be incomplete. Export to a new file.", stacklevel=2)
            if (warning := _unsupported_sections_warning(clip, path)) is not None:
                warnings.warn(warning, stacklevel=2)
            rate = clip.sample_rate if options.use_clip_fps else scene_fps
            if options.set_frame_range and clip.settings.stop_time >= clip.settings.start_time:
                frame_range = (
                    floor(options.frame_start + clip.settings.start_time * rate),
                    ceil(options.frame_start + clip.settings.stop_time * rate),
                )
            import_options = dict(
                fps=rate,
                frame_start=options.frame_start,
                exact_source=True,
                rotation_mode="KEEP",
                transaction=rollback,
                scene=scene,
                include_activation_tracks=options.include_activation_tracks,
            )
            auto_mapping = {}
            if clip.clip_type is ClipType.HUMANOID:
                action = import_humanoid_clip(
                    clip,
                    armature,
                    auto_map_unmapped=options.auto_map_unmapped,
                    auto_map_out=auto_mapping,
                    auto_tpose=None,
                    **import_options,
                )
                if (message := _passthrough_goals_info(clip, action)) is not None:
                    info = (message,)
            else:
                unmatched = set() if candidates else None
                action = import_generic_clip(clip, armature, unmatched_paths=unmatched, **import_options)
                if unmatched and (matches := _matching_armatures(candidates, unmatched, scene)):
                    warnings.warn(armature_import_hint(", ".join(obj.name for obj in matches)), UserWarning, stacklevel=2)
                    if len(matches) == 1:
                        suggested = matches[0]
            if options.keep_actions:
                action.use_fake_user = True
            if options.set_frame_range and (bounds := action_frame_range(action)) is not None:
                start, end = floor(bounds[0]), ceil(bounds[1])
                frame_range = (
                    (start, end) if frame_range is None else (min(start, frame_range[0]), max(end, frame_range[1]))
                )
            slot = active_action_slot(armature)
            set_source_path(action, source, slot)
            if auto_mapping and not rig_profile.peek_stored_bone_map(armature):
                rollback.enter_context(rig_profile.mapping_transaction(armature))
                rig_profile.set_stored_bone_map(armature, auto_mapping)
            channels = collect_action_channel_summary(action, armature, inspect_anim_target(armature, scene=scene).meshes)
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
    approve_export_path(action, slot, source, rig=armature)
    has_backup(source, use_cache=True)
    refresh_clip_list_cache(armature, scene=scene)
    return ImportResult(
        action,
        clip,
        frame_range,
        _import_warnings(captured),
        info,
        len(channels.bone_channels),
        len(channels.shapekeys),
        len(clip.events),
        key_count,
        bind_scale_warning=next((str(w.message) for w in captured if isinstance(w.message, BindScaleWarning)), ""),
        suggested_armature_uid=suggested.session_uid if suggested else None,
        suggested_armature_name=suggested.name if suggested else "",
    )


def _empty_export_warning(clip: AnimClipIR, target: Path, *, new_file=False) -> str | None:
    if clip.events or clip.opaque_sections or any(iter_keyframe_channels(clip)):
        return None
    try:
        has_content = not new_file and target.stat().st_size > 0
    except FileNotFoundError:
        has_content = False
    if has_content:
        raise ValueError("The clip has no animation tracks or events. The existing .anim was kept.")
    return "Exported clip contains no animation tracks or events."


def _sample_times(t_start: float, t_end: float, rate: float) -> list[float]:
    if t_end - t_start <= 1e-9:
        return [t_start]
    limit = 100_000
    steps = floor(min((t_end - t_start) * rate + 1e-9, limit))
    append_end = t_end - (t_start + steps / rate) > 1e-6
    if steps + 1 + append_end > limit:
        raise ValueError(f"Animation export exceeds the sampling limit ({limit} samples)")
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


_HUMANOID_QUATERNIONS = {"RootQ", "MotionQ", *(f"{goal}Q" for goal in IK_GOALS)}
_MAX_CROP_KEYS = 1_000_000


def _crop_probes(times, jumps, precision):
    # Allow for floating-point rounding both when projecting jumps and when wrapping probes back into a cycle.
    for index, time in enumerate(times):
        if time in jumps:
            # Cross the evaluator's eight-ULP seam tolerance on both sides.
            step = 32 * max(ulp(time), precision)
            if index:
                yield time - min(step, (time - times[index - 1]) / 2)
            if index < len(times) - 1:
                time += min(step, (times[index + 1] - time) / 2)
        yield time


def _crop_samples(values, times, out_times, jumps, rate, limit, quaternion):
    """Plan one guard grid per section, with per-axis step tangents."""
    samples = [next(values)]
    output = [out_times[0]]
    held = []
    for time, out_time in zip(times[1:], out_times[1:], strict=True):
        value = next(values)
        if time in jumps:
            before, value = value, next(values)
            axes = [i for i, (a, b) in enumerate(zip(before, value, strict=True)) if abs(a - b) > 1e-12]
            if axes:
                if quaternion:
                    axes = range(4)
                if any(abs(samples[-1][i] - before[i]) > 1e-12 for i in axes):
                    guard = jump_guard_time(output[-1], out_time, rate)
                    if guard is not None:
                        output.append(guard)
                        samples.append(before)
                held.append((len(output) - 1, axes))
        output.append(out_time)
        samples.append(value)
        _check_crop_limit(len(output), limit)
    result = tuple(_linear_sampled_keyframes(output, component) for component in zip(*samples, strict=True))
    for index, axes in held:
        for axis in axes:
            result[axis][index].out_slope = result[axis][index + 1].in_slope = inf
    return result


def _check_crop_limit(count, limit):
    if not isfinite(count) or count > limit:
        raise ValueError(f"Range export exceeds the limit of {_MAX_CROP_KEYS} output keys")


def _add_repeated_crop_jumps(jumps, time, cycle, check_count):
    for projected in repeated_jump_times(time, *cycle, check_count=check_count):
        jumps.add(projected)
        check_count(len(jumps))


def _crop_knots(channels, t_start, t_end, limit):
    def check_count(count):
        _check_crop_limit(count, limit)

    extra = set()
    jumps = set()
    for keys, pre, post in channels:
        if not keys:
            continue
        first, last = keys[0].time, keys[-1].time
        cycle = first, last, pre, post, t_start, t_end
        for time, mode in cycle_boundaries(*cycle, check_count=check_count):
            if mode in CYCLE_INFINITY and keys[0].value != keys[-1].value:
                if time != last or time < t_end:
                    jumps.add(time)
                    check_count(len(jumps))
            elif time < t_end:
                extra.add(time)
                check_count(len(extra))
        for left, right in pairwise(keys):
            # A visual or mixed-axis bake has already replaced its cycle metadata
            # with clamped keys. Retain its subframe reversals in the final crop.
            if (pre, post) == CLAMPED and t_start < left.time < t_end and left.in_slope * left.out_slope < 0:
                extra.add(left.time)
                check_count(len(extra))
            if not stepped_interval(left, right):
                continue
            extra.update(t for t in (left.time, right.time) if t_start < t < t_end)
            check_count(len(extra))
            if left.value != right.value:
                if t_start <= right.time <= t_end:
                    jumps.add(right.time)
                    check_count(len(jumps))
                _add_repeated_crop_jumps(jumps, right.time, cycle, check_count)
    return extra, jumps


def _crop_scalar(keys, pre, post, probes, precision, dense, rate, default):
    if not keys:
        return (default for _ in probes)
    if dense is not None:
        source = replace(dense, keyframes=keys)
        return map(prepare_human_track(source, rate), probes)
    first, last = keys[0].time, keys[-1].time

    at = prepare_curve_evaluator(keys)

    def sample(time):
        wrapped = curve_sample_time(time, first, last, pre, post)
        if abs(wrapped - first) <= 40 * max(ulp(time), precision):
            return keys[0].value
        return at(wrapped)

    return (sample(time) for time in probes)


def _crop_quaternion(values):
    rotations = (quat_normalize((w, x, y, z)) for x, y, z, w in values)
    return ((x, y, z, w) for w, x, y, z in ensure_quat_continuity(rotations))


def _mark_crop_holds(sampled, keys, pre, post, offset):
    if not keys:
        return
    first, last = keys[0].time, keys[-1].time
    for left, right in pairwise(sampled):
        # A reflected hold runs backwards, so its left knot can belong to the next interval.
        midpoint = offset + (left.time + right.time) / 2
        wrapped = curve_sample_time(midpoint, first, last, pre, post)
        index = bisect_right(keys, wrapped, key=attrgetter("time"))
        if 0 < index < len(keys) and stepped_interval(keys[index - 1], keys[index]):
            left.out_slope = right.in_slope = inf


def _crop_grid_time(grid, extra, jumps, offset):
    # Use serialized seconds as knot identities. Retain exact frame ticks for
    # output and probe the authored jump when the two round to the same tick.
    ticks = {float32(t - offset): t for t in grid}
    for time in sorted(extra):
        ticks.setdefault(float32(time - offset), time)
    events = {float32(t - offset): t for t in sorted(jumps)}
    order = sorted(ticks.keys() | events.keys())
    times = [events[t] if t in events else ticks[t] for t in order]
    out_times = [ticks.get(t, time) - offset for t, time in zip(order, times, strict=True)]
    return times, out_times, set(events.values())


def _crop_transform_tracks(clip, sample, preserved):
    for track in clip.transform_tracks:
        for field in ("position", "euler", "scale", "rotation"):
            channels = getattr(track, field)
            if channels is None or not any(channels) or (id(track), field) in preserved:
                continue
            pre, post, order = track.curve_meta(field)
            if field == "rotation":
                channels = packed_rotation_samples(channels)
            setattr(track, field, sample([(keys, pre, post) for keys in channels], quaternion=field == "rotation"))
            track.section_meta[field] = (2, 2, order)


def _crop_float_tracks(clip, sample, preserved, context, t_start, t_end, offset):
    groups = {}
    for track in clip.float_tracks:
        if (id(track), "keyframes") in preserved:
            continue
        if (
            context is not None
            and is_activation_float_track(track)
            and track.path in context.bridged_activation_paths
        ):
            cropped = crop_activation_track(track, t_start, t_end, offset=offset)
            track.keyframes = cropped.keyframes
            track.pre_infinity = cropped.pre_infinity
            track.post_infinity = cropped.post_infinity
            continue
        prefix, _, axis = track.attribute.rpartition(".")
        if is_humanoid_float_track(track) and prefix in _HUMANOID_QUATERNIONS and axis in ("x", "y", "z", "w"):
            groups.setdefault((prefix, track.class_id), {})[axis] = track
        elif track.keyframes:
            (track.keyframes,) = sample([(track.keyframes, track.pre_infinity, track.post_infinity)])
            track.pre_infinity = track.post_infinity = 2
    for (prefix, class_id), group in groups.items():
        if not any(track.keyframes for track in group.values()):
            continue
        for axis in "xyzw":
            if axis not in group:
                group[axis] = FloatTrack("", f"{prefix}.{axis}", class_id)
                clip.float_tracks.append(group[axis])
        tracks = [group[axis] for axis in "xyzw"]
        channels = [(track.keyframes, track.pre_infinity, track.post_infinity) for track in tracks]
        for track, keys in zip(tracks, sample(channels, quaternion=True), strict=True):
            track.keyframes = keys
            track.pre_infinity = track.post_infinity = 2


def _sample_crop_clip_range(
    clip: AnimClipIR, t_start: float, t_end: float, *, zero_origin: bool, warn=None, context=None
) -> None:
    offset = t_start if zero_origin else 0.0
    dense = {}
    if clip.clip_type is ClipType.HUMANOID and not clip.use_high_quality_curve:
        tracks = [track for track in clip.float_tracks if is_humanoid_float_track(track)]
        duration = humanoid_duration(clip, tracks)
        dense = {
            id(track.keyframes): track for track in tracks
            if is_unity_dense_humanoid_track(track, duration, clip.sample_rate)
        }
    preserved, unsafe = preserve_passthrough(
        context.passthrough_sections if context is not None else (), t_start, t_end, offset
    )
    if unsafe:
        message = f"Cannot losslessly crop Unity-owned tracks ({', '.join(unsafe)})."
        if warn is None:
            inputs = ExportPlanInputs(clip.clip_type, overwriting_source=True, unsupported_sections=tuple(unsafe))
            raise ExportBlockedError(message, build_export_plan(inputs))
        warn(message + " The copy resamples these curves.")
        if context is not None:
            context.limited_copy = True
    grid = _sample_times(t_start, t_end, clip.sample_rate)
    remaining = _MAX_CROP_KEYS

    def sample(channels, *, quaternion=False):
        nonlocal remaining
        width = len(channels)
        limit = remaining // width
        _check_crop_limit(len(grid), limit)
        extra, jumps = _crop_knots(channels, t_start, t_end, limit)
        times, out_times, jumps = _crop_grid_time(grid, extra, jumps, offset)
        _check_crop_limit(len(times), limit)
        precision = max((ulp(key.time) for keys, _, _ in channels for key in keys), default=0.0)
        sources = [keys for keys, _, _ in channels]
        if quaternion:
            sources = align_quaternion_keys(sources, [(pre, post) for _, pre, post in channels])
        components = []
        for i, (keys, pre, post) in enumerate(channels):
            probes = _crop_probes(times, jumps, precision)
            components.append(_crop_scalar(
                sources[i], pre, post, probes, precision, dense.get(id(keys)), clip.sample_rate, float(i == 3)
            ))
        values = zip(*components, strict=True)
        if quaternion:
            values = _crop_quaternion(values)
        result = _crop_samples(values, times, out_times, jumps, clip.sample_rate, limit, quaternion)
        if not quaternion:
            for sampled, channel in zip(result, channels, strict=True):
                _mark_crop_holds(sampled, *channel, offset)
        remaining -= sum(len(keys) for keys in result)
        return result

    _crop_transform_tracks(clip, sample, preserved)
    _crop_float_tracks(clip, sample, preserved, context, t_start, t_end, offset)

    clip.events = [
        replace(event, time=min(t_end, max(t_start, event.time)) - offset)
        for event in clip.events
        if t_start - 1e-6 <= event.time <= t_end + 1e-6
    ]
    clip.settings.start_time = 0.0 if zero_origin else t_start
    clip.settings.stop_time = max(0.0, t_end - t_start) if zero_origin else t_end


def _check_source_paths(action, linked_source, target, batch_names, clip_type):
    # Reserve missing sources too. The batch publisher exclusively creates the first unused name.
    for source, sections in lossy_sources(action):
        path = source.resolve()
        if batch_names is not None and path.parent == target.parent:
            batch_names.add(path.stem.casefold())
        elif path == target:
            _require_lossless_destination(sections, clip_type)
    if batch_names is None and linked_source is not None and linked_source.resolve() == target:
        return True
    sources = {get_source_path(action, binding) for binding in iter_action_slots(action)}
    sources.add(linked_source)
    for source in sources - {None}:
        path = source.resolve()
        if batch_names is not None and path.parent == target.parent:
            batch_names.add(path.stem.casefold())
        elif path == target:
            raise ExternalConflictError("The destination is linked to another Action slot")
    return False


def _inspect_export_target(target, expected, clip_type, *, max_bytes):
    """Bind destination validation to the exact bytes checked again by the atomic publisher."""
    conflict = "The linked file has changed or has no verified baseline"
    try:
        if target.stat().st_size > _MAX_PARSED_CACHE_BYTES:
            destination, live = _stream_clip(target, max_bytes)
        else:
            raw, stat = read_anim_bytes(target, max_bytes=max_bytes)
            live = capture_sync_stamp_from_bytes(target, raw, stat)
            destination = None
    except FileNotFoundError:
        if expected is not ... and expected is not None:
            raise ExternalConflictError(conflict) from None
        return None, None
    if expected is not ... and (
        expected is None or Path(expected.source_path) != Path(live.source_path) or expected.sha256 != live.sha256
    ):
        raise ExternalConflictError(conflict)
    if destination is None:
        destination = parse_anim_bytes(raw)
    if skipped := destination.overwrite_blockers:
        _require_lossless_destination(skipped, clip_type)
    return live, destination


SKIPPED_COPY_WARNING = "The copy omits skipped sections ({sections})."
BINDING_COPY_WARNING = "The copy omits unverified m_ClipBindingConstant rows. Unity may bind curves differently."


def check_copy_loss(action, slot, warnings, *, overwriting, skipped_template=SKIPPED_COPY_WARNING):
    """Return whether a copy would discard source data."""
    invalid = inspect_source_fidelity(action, slot).state == "INVALID"
    if invalid:
        if overwriting:
            raise ValueError("Invalid source snapshot. Export to a new file or explicitly clear the snapshot.")
        warnings.append("Invalid source snapshot. The copy uses resampled curves and loses exact source data.")
    skipped = get_skipped_sections(action, slot)
    limited = invalid or bool(skipped)
    if skipped:
        if overwriting:
            _require_lossless_destination(skipped, export_clip_type(action, None, slot=slot))
        if "m_ClipBindingConstant" in skipped:
            warnings.append(BINDING_COPY_WARNING)
            skipped = tuple(section for section in skipped if section != "m_ClipBindingConstant")
        if "missing m_SampleRate" in skipped:
            warnings.append("Missing m_SampleRate. The copy uses a fallback rate and may lack source data.")
            skipped = tuple(section for section in skipped if section != "missing m_SampleRate")
        if skipped:
            warnings.append(skipped_template.format(sections=", ".join(skipped)))
    return limited


def _build_export_clip(action, armature, slot, clip_type, options, clip_options, warnings, *, overwrites_source, context):
    if has_recorded_activation_tracks(action, slot) and not options.include_activation_tracks:
        warnings.append(ACTIVATION_OMISSION_WARNING)
        context.limited_copy = not overwrites_source
    if options.include_blendshapes and (message := shape_limitation(action, armature, clip_options["scene"], slot)):
        if overwrites_source:
            raise ValueError(message + " Cannot overwrite the destination.")
        warnings.append(message + " The copy omits these curves.")
        context.limited_copy = True
    frame_range = options.frame_range
    if frame_range is None:
        frame_range = resolve_export_frame_range(options.frame_range_mode, clip_options["scene"], warnings.append)
    if frame_range is not None:
        first, last = frame_range
        if not (isfinite(first) and isfinite(last) and first <= last):
            raise ValueError("Export frame range must be finite and in chronological order")
        clip_options["visual_frame_range"] = frame_range
    clip_options["binding_slot"] = slot
    if clip_type is ClipType.HUMANOID:
        clip = export_humanoid_clip(
            action,
            armature,
            auto_tpose=None,
            include_ik_goals=options.include_ik_goals,
            rebalance_parallel_twist=options.rebalance_parallel_twist,
            translation_dof_override=options.has_translation_dof,
            context=context,
            include_activation_tracks=options.include_activation_tracks,
            **clip_options,
        )
    else:
        clip = export_generic_clip(
            action, armature, clip_type=clip_type, context=context,
            include_activation_tracks=options.include_activation_tracks, **clip_options
        )
    # Check the final tracks and binding overrides together, before filtering unmatched rows.
    omitted = opaque_invariance_failures(action, slot, clip, options, frame_range)
    if omitted:
        inputs = ExportPlanInputs(clip_type, overwriting_source=overwrites_source, opaque_omissions=omitted)
        template = bpy.app.translations.pgettext_rpt(OPAQUE_COPY_WARNING, edition_hooks.I18N_CONTEXT)
        warnings.extend(build_export_plan(inputs, opaque_warning_template=template).warnings)
        if overwrites_source:
            _require_lossless_destination(omitted, clip_type, inputs=inputs)
        clip.opaque_sections = None
        context.opaque_omissions = omitted
        context.limited_copy = True
    if clip.bindings:
        verified = verified_clip_bindings(clip)
        if len(verified) != len(clip.bindings):
            if overwrites_source:
                _require_lossless_destination(("m_ClipBindingConstant",), clip_type)
            if BINDING_COPY_WARNING not in warnings:
                warnings.append(BINDING_COPY_WARNING)
            clip.bindings = verified
            context.limited_copy = True
    blockers = tuple(dict.fromkeys((*clip.unsupported_sections, *context.export_blockers)))
    if blockers:
        if overwrites_source:
            # The Humanoid exporter also formats the removed mappings for the error and copy warning.
            unsupported = blockers
            if removed := context.removed_humanoid_mappings:
                mapping_message = f"removed Humanoid bone mappings ({', '.join(removed)})"
                unsupported = tuple(section for section in blockers if section != mapping_message)
            _require_lossless_destination(blockers, clip_type, inputs=ExportPlanInputs(
                clip_type, overwriting_source=True,
                removed_humanoid_mappings=context.removed_humanoid_mappings,
                missing_hierarchy_paths=context.missing_hierarchy_paths,
                unsupported_sections=unsupported,
            ))
        warnings.append(f"The copy has unsupported sections ({', '.join(blockers)}).")
        context.limited_copy = True
    if options.loop_mode in {"ON", "OFF"}:
        clip.settings.loop_time = options.loop_mode == "ON"
    if frame_range is not None:
        origin = export_origin(action, 1.0, slot)
        source_fps = action_rate(action, None, slot=slot, scene=clip_options["scene"])
        _sample_crop_clip_range(
            clip,
            (first - origin) / source_fps,
            (last - origin) / source_fps,
            zero_origin=options.zero_origin,
            warn=None if overwrites_source else warnings.append,
            context=context,
        )
    return clip


def _update_export_link(action, slot, target, stamp, clip, rig, *, include_armature_prefix, context):
    ensure_clip_metadata_version(action, slot)
    set_clip_yaml_version(action, clip.yaml_version, slot)
    mark_native_export_origin(action, slot, target.resolve())
    store_exported_transform_bindings(
        action, slot, clip, rig, include_armature_prefix=include_armature_prefix, context=context
    )
    set_source_path(action, target.resolve(), slot)
    set_skipped_sections(action, (), slot)
    set_sync_stamp(action, stamp, slot)
    bpy.context.view_layer.update()
    mark_action_synced(action, slot)
    bump_cache_revision()


def _check_integer_curve_downgrade(clip, yaml_version, warnings, *, overwrites_source):
    downgrade = integer_curve_downgrade(clip, yaml_version)
    if downgrade:
        warnings.append(INT_CURVE_DOWNGRADE_WARNING)
        if overwrites_source:
            raise ValueError("Cannot overwrite the linked source with Unity YAML v6 because it drops isIntCurve.")
    return downgrade


class PartialCopyConfirmationRequired(ValueError):
    """The requested export would omit source data without confirmation."""


def export_anim_file(
    action: bpy.types.Action,
    armature: bpy.types.Object,
    target: Path,
    *,
    options: ExportOptions,
    scene: bpy.types.Scene | None = None,
    _batch_names: set[str] | None = None,
    require_stamp_match: bool = False,
    allow_overwrite_conflict: bool = False,
    expected_stamp: SyncStamp | None | EllipsisType = ...,
    confirm_newer_schema: bool = False,
    update_source_link: bool = True,
    allow_partial_copy: bool | None = None,
    report_warnings: Callable[[tuple[str, ...]], None] | None = None,
) -> ExportResult:
    """Export one Action. Failures retain any prior messages in ``warnings``."""
    _require_editable_action(action)
    if options.clip_type == "HUMANOID":
        validate_target(armature, ClipType.HUMANOID)
    slot = resolve_export_slot(action, armature, scene=scene)
    warnings: list[str] = []
    context = ExportBuildContext()
    scene = scene or bpy.context.scene
    clip_options = dict(
        include_extra_transforms=options.include_extra_transforms,
        include_blendshapes=options.include_blendshapes,
        include_live_shapekeys=options.include_live_shapekeys,
        include_armature_prefix=options.include_armature_prefix,
        preserve_imported_paths=options.preserve_imported_paths,
        evaluation_mode=options.evaluation_mode,
        warn=warnings.append,
        scene=scene,
    )
    clip_type = resolve_export_type(action, armature, slot, options)
    destination = target.resolve()
    if target.suffix.casefold() != ".anim" or destination.suffix.casefold() != ".anim":
        raise ValueError("The export destination must be an .anim file")
    linked_source = get_source_path(action, slot)
    baseline = get_sync_stamp(action, slot)
    overwrites_source = _check_source_paths(action, linked_source, destination, _batch_names, clip_type)
    strict = overwrites_source or require_stamp_match
    if read_clip_metadata_schema_version(action, slot) > CLIP_METADATA_SCHEMA_VERSION:
        warning = "This Action uses a newer clip metadata version"
        if strict and not (confirm_newer_schema or allow_overwrite_conflict):
            raise ExternalConflictError(warning)
        warnings.append(warning)
    try:
        max_bytes = configured_max_anim_bytes()
        destination_stamp = None
        existing_clip = None
        if _batch_names is None:
            if expected_stamp is ... and strict:
                expected_stamp = baseline
                if overwrites_source and baseline is None:
                    raise ExternalConflictError("The linked file has changed or has no verified baseline")
            destination_stamp, existing_clip = _inspect_export_target(
                destination, expected_stamp, clip_type, max_bytes=max_bytes,
            )
        overwriting = overwrites_source or destination_stamp is not None
        partial_copy = check_copy_loss(action, slot, warnings, overwriting=overwriting)
        clip = _build_export_clip(
            action,
            armature,
            slot,
            clip_type,
            options,
            clip_options,
            warnings,
            overwrites_source=overwriting,
            context=context,
        )
        if existing_clip is not None and (protected := protected_components(
            existing_clip, preserved_by=clip, editable_activation_paths=context.bridged_activation_paths
        )):
            _require_lossless_destination(protected, clip_type, inputs=ExportPlanInputs(
                clip_type, overwriting_source=overwrites_source, protected_components=protected,
            ))
        if (warning := _empty_export_warning(clip, target, new_file=_batch_names is not None)) is not None:
            warnings.append(warning)
        if _check_integer_curve_downgrade(clip, options.yaml_version, warnings, overwrites_source=overwriting):
            partial_copy = True
        if context.limited_copy or context.removed_humanoid_mappings or context.missing_hierarchy_paths:
            partial_copy = True
        if partial_copy:
            update_source_link = False
            # Legacy callers implicitly allow other limited copies. Dropping stored blocks needs explicit consent.
            if allow_partial_copy is False or (allow_partial_copy is None and context.opaque_omissions):
                raise PartialCopyConfirmationRequired("Confirm the partial copy before saving")
        rig = inspect_anim_target(armature, scene=scene)
        warnings.extend(find_blender_rename_risks(armature, rig, clip_object_paths(clip), scene=scene))
        del existing_clip
        with temporary_file(target.parent, prefix=".dotanim_", suffix=".tmp") as payload:
            with payload.open("w", encoding="utf-8", newline="\n") as stream:
                write_anim_stream(clip, stream, yaml_version=options.yaml_version)
            size = payload.stat().st_size
            if max_bytes is not None and size > max_bytes:
                message = bpy.app.translations.pgettext_iface(
                    "Export exceeds the safety limit ({limit} MiB). Raise Max .anim File Size (MiB) in Preferences "
                    "before re-importing, overwriting or restoring this file.", edition_hooks.I18N_CONTEXT,
                )
                warnings.append(message.format(limit=max_bytes // (1024 * 1024)))
            if warnings and report_warnings is not None:
                report_warnings(tuple(warnings))
                report_warnings = None
            if options.yaml_version is not None:
                clip.yaml_version = options.yaml_version
            if _batch_names is None:
                if (
                    target.resolve() != destination
                    or get_source_path(action, slot) != linked_source
                    or get_sync_stamp(action, slot) != baseline
                ):
                    raise ExternalConflictError("The linked export destination changed; review the path again")
                result = commit_file_from_path_with_backup(
                    target,
                    payload,
                    max_bytes=max_bytes,
                    expected_stamp=destination_stamp,
                    require_stamp_match=True,
                )
            else:
                target, result = commit_new_file(target.parent, target.stem, _batch_names, payload)
        if update_source_link:
            _update_export_link(
                action,
                slot,
                target,
                result.stamp,
                clip,
                rig,
                include_armature_prefix=options.include_armature_prefix,
                context=context,
            )
        else:
            refresh_action_sync_status(action, slot)
    except (OSError, ValueError, RuntimeError) as error:
        error.warnings = tuple(warnings)
        if warnings and report_warnings is not None:
            report_warnings(error.warnings)
        raise
    if update_source_link:
        approve_export_path(action, slot, target.resolve(), rig=armature)
        has_backup(target, use_cache=True)
    if _batch_names is None:
        refresh_clip_list_cache(armature, scene=scene)
    key_count = sum(len(keys) for keys in iter_keyframe_channels(clip))
    return ExportResult(clip, target, tuple(warnings), key_count=key_count, backup_saved=result.backup is not None)


def _require_lossless_destination(sections, clip_type=ClipType.GENERIC, *, inputs=None):
    if inputs is None:
        inputs = ExportPlanInputs(clip_type, overwriting_source=True, skipped_sections=tuple(sections))
    raise ExportBlockedError(
        f"Cannot overwrite the linked source with skipped sections ({', '.join(sections)}). Export to a different path.",
        build_export_plan(inputs),
    )


def _require_editable_action(action):
    if action.library is not None or not getattr(action, "is_editable", True):
        raise ValueError("The Action is read-only; make it local before exporting")


def resolve_linked_export_path(action, slot=None) -> Path:
    target = get_source_path(action, slot)
    if target is not None:
        target = Path(bpy.path.abspath(str(target))).resolve()
        if target.suffix.casefold() != ".anim" or (target.exists() and not S_ISREG(target.stat().st_mode)):
            raise ValueError("The linked export must resolve to an .anim file")
        if target.parent.is_dir():
            return target
    raise FileNotFoundError("No previous .anim path is saved on this Action")


def restore_previous_export(
    action: bpy.types.Action,
    slot=None,
    *,
    backup_id=None,
    reviewed_path: Path | None = None,
    reviewed_stamp: SyncStamp | None | EllipsisType = ...,
) -> Path:
    _require_editable_action(action)
    target = resolve_linked_export_path(action, slot)
    if reviewed_path is not None and reviewed_path != target:
        raise ExternalConflictError("The linked export destination changed; review the path again")
    previous = get_sync_stamp(action, slot)
    if reviewed_stamp is ...:
        expected = previous if target.exists() else None
    elif reviewed_path is None:
        raise ExternalConflictError("The linked export destination changed; review the path again")
    else:
        expected = reviewed_stamp
    if expected is None and target.exists():
        raise ExternalConflictError("The linked file has changed or has no verified baseline")
    linked_name = get_linked_action_name(action, slot)
    max_bytes = configured_max_anim_bytes()
    restored, stamp = restore_backup_with_stamp(target, backup_id, expected_stamp=expected, max_bytes=max_bytes)
    try:
        restored_skipped = parse_anim_file(target, max_bytes=max_bytes).overwrite_blockers
    except (ValueError, OSError):
        restored_skipped = (*get_skipped_sections(action, slot), "unverified_backup")
    set_skipped_sections(action, dict.fromkeys(restored_skipped), slot)
    set_sync_stamp(action, stamp, slot)
    set_linked_action_name(action, linked_name, slot)
    if previous is None or previous.sha256 != restored.sha256:
        mark_action_dirty(action, slot, clear_baseline=True)
    bump_cache_revision()
    has_backup(target, use_cache=True)
    return target


def skipped_export_plan(action, slot, skipped):
    """Reject known lossy links before reading a possibly changed destination."""
    clip_type = export_clip_type(action, None, slot=slot)
    return build_export_plan(ExportPlanInputs(clip_type, overwriting_source=True, skipped_sections=skipped))


def quick_reexport_action(
    action: bpy.types.Action,
    armature: bpy.types.Object,
    *,
    options: ExportOptions,
    scene: bpy.types.Scene | None = None,
    allow_overwrite_conflict: bool = False,
    confirmed_stamp: SyncStamp | None | EllipsisType = ...,
    reviewed_path: Path | None = None,
) -> ExportResult:
    """Export again to the Action's last saved Unity file path."""
    if is_derived_action(action):
        raise ValueError("Choose the original Action to re-export")
    slot = resolve_export_slot(action, armature, scene=scene)
    if skipped := get_skipped_sections(action, slot):
        raise ExportBlockedError(
            f"Cannot Quick Re-Export: original clip had skipped sections ({', '.join(skipped)}); "
            "use Export to save a new file",
            skipped_export_plan(action, slot, skipped),
        )
    target = resolve_linked_export_path(action, slot)
    if reviewed_path is not None and reviewed_path != target:
        raise ExternalConflictError("The linked export destination changed; review the path again")
    if not allow_overwrite_conflict and confirmed_stamp is ... and is_copied_or_renamed_action(action, slot):
        raise ValueError("This Action appears to be a copy or was renamed; confirm before overwriting")
    # A scripted overwrite captures the current bytes before serialization. A dialog supplies its earlier review.
    if allow_overwrite_conflict and confirmed_stamp is ...:
        confirmed_stamp = capture_sync_stamp(target, max_bytes=configured_max_anim_bytes())
        if confirmed_stamp is None:
            raise ExternalConflictError("The linked file has changed or has no verified baseline")
    if confirmed_stamp is None and reviewed_path is None:
        raise ExternalConflictError("Confirm the linked export destination for this Blender session")
    if options.yaml_version is None:
        options = replace(options, yaml_version=read_clip_yaml_version(action, slot))
    return export_anim_file(
        action,
        armature,
        target,
        options=replace(options, preserve_imported_paths=True),
        scene=scene,
        require_stamp_match=True,
        expected_stamp=confirmed_stamp,
        confirm_newer_schema=confirmed_stamp is not ...,
    )


def action_filename_stem(name: str) -> str:
    """Return a usable clip filename stem across supported operating systems."""
    stem = _UNSAFE_FILENAME_CHARS.sub("_", name).strip(" .") or "Action"
    if _RESERVED_FILENAME.fullmatch(stem.partition(".")[0].rstrip()):
        return f"_{stem}"
    return stem


def _batch_action_limitations(action, armature, options, scene) -> tuple[tuple[int, str], tuple[str, ...]] | None:
    try:
        plan = inspect_export_plan(action, armature, options=options, scene=scene)
        slot = resolve_export_slot(action, armature, scene=scene)
        binding = action.session_uid, slot_binding_key(action, slot)
    except (OSError, ValueError, RuntimeError, ReferenceError):
        # Leave uninspectable clips unapproved. Export reports any failure for that clip.
        return None
    limited = list(plan.all_blocked_sections)
    # New-file plans report these losses as warnings rather than overwrite blockers.
    if INT_CURVE_DOWNGRADE_WARNING in plan.warnings:
        limited.append("isIntCurve")
    if ACTIVATION_OMISSION_WARNING in plan.warnings:
        limited.append("Unity Activation Tracks")
    if "Invalid source snapshot. Export to a new file or explicitly clear the snapshot." in plan.warnings:
        limited.append("Source snapshot")
    return binding, tuple(dict.fromkeys(limited))


def batch_export_action_limitations(
    actions: Iterable[bpy.types.Action],
    armature: bpy.types.Object,
    options: ExportOptions,
    *,
    scene: bpy.types.Scene | None = None,
) -> dict[tuple[int, str], tuple[str, ...]]:
    """Preview omissions by Action and export slot using only bundled Shape Keys."""
    options = replace(options, include_live_shapekeys=False)
    limitations = {}
    for action in actions:
        preview = _batch_action_limitations(action, armature, options, scene)
        if preview is None:
            continue
        binding, sections = preview
        if sections:
            limitations[binding] = sections
    return limitations


def batch_limitation_summary(limitations: Mapping[tuple[int, str], Collection[str]]) -> tuple[int, tuple[str, ...]]:
    sections = dict.fromkeys(section for clip in limitations.values() for section in clip)
    return len(limitations), tuple(sections)


def batch_export_limitations(
    actions: Iterable[bpy.types.Action],
    armature: bpy.types.Object,
    options: ExportOptions,
    *,
    scene: bpy.types.Scene | None = None,
) -> tuple[int, tuple[str, ...]]:
    limitations = batch_export_action_limitations(actions, armature, options, scene=scene)
    return batch_limitation_summary(limitations)


def batch_export_actions(
    actions: Iterable[bpy.types.Action],
    armature: bpy.types.Object,
    target_dir: Path,
    *,
    options: ExportOptions,
    scene: bpy.types.Scene | None = None,
    allow_partial_copy: bool | None = None,
    approved_limitations: Mapping[tuple[int, str], Collection[str]] | None = None,
    report_warnings: Callable[[tuple[str, ...]], None] | None = None,
    progress: Callable[[int], None] | None = None,
) -> BatchExportResult:
    """Export each Action to a unique filename in the chosen directory."""
    actions = list(actions)
    try:
        used = {entry.stem.casefold() for entry in target_dir.iterdir() if entry.suffix.casefold() == ".anim"}
        directory = target_dir.resolve()
        for action in actions:
            sources = set(linked_source_paths(action))
            sources.update(source for source, _ in lossy_sources(action))
            for source in sources:
                path = source.resolve()
                if path.parent == directory:
                    used.add(path.stem.casefold())
    except (OSError, ValueError, RuntimeError) as error:
        return BatchExportResult((), tuple((action.name, str(error)) for action in actions), ())
    options = replace(options, include_live_shapekeys=False)
    exported, failed, messages = [], [], []
    for index, action in enumerate(actions, 1):
        name = action.name
        try:
            target = target_dir / f"{action_filename_stem(name)}.anim"
            clip_approved = allow_partial_copy
            if allow_partial_copy is True and approved_limitations is not None:
                live = _batch_action_limitations(action, armature, options, scene)
                clip_approved = False
                if live is not None:
                    binding, sections = live
                    clip_approved = set(sections).issubset(approved_limitations.get(binding, ()))
            result = export_anim_file(
                action, armature, target, options=options, scene=scene, _batch_names=used, update_source_link=False,
                allow_partial_copy=clip_approved, report_warnings=report_warnings,
            )
        except (OSError, ValueError, RuntimeError) as error:
            failed.append((name, str(error)))
            messages.extend(getattr(error, "warnings", ()))
        else:
            exported.append(result.path)
            messages.extend(result.warnings)
        if progress is not None:
            progress(index)
    bump_cache_revision()
    refresh_clip_list_cache(armature, scene=scene)
    return BatchExportResult(tuple(exported), tuple(failed), tuple(messages))
