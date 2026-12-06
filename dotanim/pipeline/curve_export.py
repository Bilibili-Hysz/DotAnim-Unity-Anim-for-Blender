# SPDX-License-Identifier: GPL-3.0-or-later
"""Build sampling grids and encode exact Unity curves from Blender Actions."""

from __future__ import annotations

import logging
from bisect import bisect_left
from collections.abc import Callable, Iterable, Sequence, Set
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, floor, isfinite
from struct import pack, unpack

import bpy

from ..core.diagnostics import Message
from ..core.ir import Keyframe
from ..core.math_utils import (
    Quat,
    blender_bezier_to_unity_keyframes,
    split_bezier,
    cubic_bezier_controls,
    ensure_quat_continuity,
    quat_dot,
)
from .curve_import import KeyframeChannels
from .curve_infinity import curve_infinity
from ..platform.action_io import action_has_multiple_layers, read_fcurve_bezier

_MAX_EXPORT_SAMPLES = 100_000


def _check_sample_count(count: float) -> None:
    if not isfinite(count) or count > _MAX_EXPORT_SAMPLES:
        raise ValueError(Message('Animation export exceeds the sampling limit ({count} samples)',
                                 count=_MAX_EXPORT_SAMPLES))


def sample_frames(key_frames: set[float]) -> list[float]:
    """Include integer frames inside the supplied knots, checking the budget before allocation."""
    if not key_frames:
        return []
    if not all(isfinite(frame) for frame in key_frames):
        raise ValueError(Message('Animation timing must be finite ({field})', field='frame'))
    first, last = ceil(min(key_frames)), floor(max(key_frames))
    subframes = sum(frame % 1 != 0 for frame in key_frames)
    _check_sample_count(max(0, last - first + 1) + subframes)
    grid = range(first, last + 1)
    return sorted(key_frames.union(grid))


def quat_to_xyzw(quat: Quat) -> Quat:
    return quat[1], quat[2], quat[3], quat[0]


def curve_frames(curve: bpy.types.FCurve) -> set[float]:
    points = curve.keyframe_points if curve.keyframe_points else curve.sampled_points
    return {point.co[0] for point in points}


def _linear_keys(
    frames: list[float], values: tuple[float, ...], rate: float, start: float
) -> list[Keyframe]:
    slopes = [
        (end_value - value) * rate / (end_frame - frame)
        for ((frame, value), (end_frame, end_value)) in pairwise(zip(frames, values, strict=True))
    ]
    return [
        Keyframe(
            (frame - start) / rate,
            value,
            slopes[index - 1] if index else 0.0,
            slopes[index] if index < len(slopes) else 0.0,
        )
        for index, (frame, value) in enumerate(zip(frames, values, strict=True))
    ]


_MAX_BEZIER_SUBDIV_DEPTH = 7
_MIN_BEZIER_SUBDIV_SPAN = 0.02


def _align_quat(q: Quat, ref: Quat) -> Quat:
    return tuple(-v for v in q) if quat_dot(q, ref) < 0.0 else q


def _needs_quat_split(eval_quat: Callable[[float], Quat], a: float, right_end: float, dt: float) -> bool:
    qa = eval_quat(a)
    q25 = _align_quat(eval_quat(a + 0.25 * dt), qa)
    q33 = _align_quat(eval_quat(a + dt / 3.0), q25)
    q50 = _align_quat(eval_quat(a + 0.5 * dt), q33)
    q66 = _align_quat(eval_quat(a + 2.0 * dt / 3.0), q50)
    q75 = _align_quat(eval_quat(a + 0.75 * dt), q66)
    qb = _align_quat(eval_quat(right_end), q75)
    if any(quat_dot(u, v) < 0.95 for u, v in ((qa, q25), (q25, q50), (q50, q75), (q75, qb))):
        return True
    for ia, i33, i66, ib, i25, i75 in zip(qa, q33, q66, qb, q25, q75, strict=True):
        h1, h2 = cubic_bezier_controls(ia, i33, i66, ib)
        b25 = (27.0 * ia + 27.0 * h1 + 9.0 * h2 + ib) / 64.0
        b75 = (ia + 9.0 * h1 + 27.0 * h2 + 27.0 * ib) / 64.0
        if max(abs(i25 - b25), abs(i75 - b75)) > 5e-5:
            return True
    return False


def _before_jump_frame(a: float, b: float) -> float:
    """Step strictly past Blender's C binary-search snap threshold (~1e-4) before evaluating jumps."""
    return max(0.5 * (a + b), b - max(5e-4, abs(b) * 1e-5))


def _jump_guard_time(start: float, end: float, rate: float) -> float | None:
    """Place the approach key strictly between its neighbors at Unity's time precision."""
    guard = end - min(1e-3 / rate, 0.05 * (end - start))
    end_bytes = pack('<f', end)
    end32, = unpack('<f', end_bytes)
    guard32, = unpack('<f', pack('<f', guard))
    if guard32 == end32:
        # Advance one binary32 value toward negative infinity, including across signed zero.
        bits, = unpack('<I', end_bytes)
        previous = 0x80000001 if end32 == 0 else bits + (1 if end32 < 0 else -1)
        guard32, = unpack('<f', pack('<I', previous))
        guard = guard32
    start32, = unpack('<f', pack('<f', start))
    return guard if start32 < guard32 else None


def _needs_cubic_split(
    curves: list[bpy.types.FCurve],
    a: float,
    b: float,
    jumps: set[float],
    eval_quat: Callable[[float], Quat] | None = None,
) -> bool:
    dt = b - a
    if dt <= _MIN_BEZIER_SUBDIV_SPAN:
        return False
    right_end = _before_jump_frame(a, b) if b in jumps else b
    eff_dt = right_end - a
    if eff_dt <= _MIN_BEZIER_SUBDIV_SPAN:
        return False
    third = eff_dt / 3.0
    quarter = eff_dt / 4.0
    for curve in curves:
        v, one, two, w = (
            curve.evaluate(a),
            curve.evaluate(a + third),
            curve.evaluate(right_end - third),
            curve.evaluate(right_end),
        )
        h1, h2 = cubic_bezier_controls(v, one, two, w)
        tol = 1e-5 * max(1.0, abs(v), abs(w), abs(one), abs(two))
        b25 = (27.0 * v + 27.0 * h1 + 9.0 * h2 + w) / 64.0
        b75 = (v + 9.0 * h1 + 27.0 * h2 + 27.0 * w) / 64.0
        if (
            max(abs(curve.evaluate(a + quarter) - b25), abs(curve.evaluate(right_end - quarter) - b75))
            > tol
        ):
            return True
    return eval_quat is not None and _needs_quat_split(eval_quat, a, right_end, eff_dt)


def _refine_cubic_frames(
    curves: list[bpy.types.FCurve],
    frames: list[float],
    jumps: set[float],
    eval_quat: Callable[[float], Quat] | None = None,
) -> list[float]:
    if len(frames) < 2:
        return frames
    refined = [frames[0]]

    def visit(a: float, b: float, depth: int) -> None:
        if depth < _MAX_BEZIER_SUBDIV_DEPTH and _needs_cubic_split(curves, a, b, jumps, eval_quat):
            mid = 0.5 * (a + b)
            visit(a, mid, depth + 1)
            visit(mid, b, depth + 1)
        else:
            _check_sample_count(len(refined) + 1)
            refined.append(b)

    for a, b in pairwise(frames):
        visit(a, b, 0)
    return refined


@dataclass
class ExportGrid:
    frames: list[float]
    probes: list[float]
    pre_jump_probe: dict[int, int]
    main_len: int

    def visual_subrange(self, first: float, last: float) -> tuple['ExportGrid', list[int]]:
        """Select the sampled probes for a visual track's own cycle interval."""
        left = bisect_left(self.frames, first)
        right = bisect_left(self.frames, last)
        indices = list(range(3 * left, 3 * right + 1))
        main_len = len(indices)
        jumps = {}
        for index, probe in self.pre_jump_probe.items():
            if left <= index < right:
                jumps[index - left] = len(indices)
                indices.append(probe)
        frames = self.frames[left:right + 1]
        return ExportGrid(frames, [self.probes[index] for index in indices], jumps, main_len), indices

    @classmethod
    def from_curves(
        cls,
        curves: Iterable[bpy.types.FCurve],
        *,
        eval_quat: Callable[[float], Quat] | None = None,
        force_cubic: bool = False,
    ) -> 'ExportGrid':
        curves = list(curves)
        frames = sample_frames({f for c in curves for f in curve_frames(c)})
        # Check segment-start keys rather than trailing endpoints so a single final
        # BEZIER key doesn't push an otherwise linear action onto the probe path.
        cubic = force_cubic or any(
            a.interpolation not in {'LINEAR', 'CONSTANT'}
            for c in curves
            for a, _ in pairwise(c.keyframe_points)
        )
        jumps = {
            b.co.x
            for c in curves
            for a, b in pairwise(c.keyframe_points)
            if a.interpolation == 'CONSTANT' and a.co.y != b.co.y
        }
        if cubic:
            frames = _refine_cubic_frames(curves, frames, jumps, eval_quat)
        return cls.from_knots(frames, jumps, cubic=cubic)

    @classmethod
    def from_knots(cls, frames: list[float], jumps: Set[float], *, cubic: bool) -> 'ExportGrid':
        """Build interpolation probes between the supplied sorted output knots."""
        _check_sample_count(len(frames))
        if not all(isfinite(frame) for frame in frames):
            raise ValueError(Message('Animation timing must be finite ({field})', field='frame'))
        probes: list[float] = []
        pre_jump_probe: dict[int, int] = {}
        if len(frames) >= 2 and (cubic or jumps):
            _check_sample_count(3 * (len(frames) - 1) + 1 + len(jumps))
            for a, b in pairwise(frames):
                probes.extend((a, a + (b - a) / 3.0, b - (b - a) / 3.0))
            probes.extend(frames[-1:])
            main_len = len(probes)
            for i, (a, b) in enumerate(pairwise(frames)):
                if b in jumps:
                    pre_jump_probe[i] = len(probes)
                    probes.append(_before_jump_frame(a, b))
            return cls(frames, probes, pre_jump_probe, main_len)
        return cls(frames, frames, pre_jump_probe, len(frames))

    def keys_group(
        self,
        series: Iterable[Sequence[float]],
        rate: float,
        start: float,
    ) -> tuple[list[Keyframe], ...]:
        series_list = list(series)
        if not self.frames:
            return tuple([] for _ in series_list)
        if len(self.frames) == 1 or (self.main_len == len(self.frames) and not self.pre_jump_probe):
            return tuple(_linear_keys(self.frames, values, rate, start) for values in series_list)
        n_comp = len(series_list)
        times = [(self.frames[0] - start) / rate]
        vals = [[values[0]] for values in series_list]
        in_slopes = [[0.0] for _ in range(n_comp)]
        out_slopes = [[0.0] for _ in range(n_comp)]
        for i, (a_f, b_f) in enumerate(pairwise(self.frames)):
            tb = (b_f - start) / rate
            ta = times[-1]
            p_idx = self.pre_jump_probe.get(i)
            tg = None
            if p_idx is not None:
                for values in series_list:
                    v, one, two, w = values[i * 3 : i * 3 + 4]
                    w_pre = values[p_idx]
                    if abs(w - w_pre) > 1e-7 and max(abs(one - v), abs(two - v), abs(w_pre - v)) >= 1e-7:
                        tg = _jump_guard_time(ta, tb, rate)
                        break
            if tg is not None:
                u = (tg - ta) / (tb - ta)
                times.extend((tg, tb))
                fac_l = 3.0 / (tg - ta)
                fac_r = 3.0 / (tb - tg)
                for c, values in enumerate(series_list):
                    v, one, two, w = values[i * 3 : i * 3 + 4]
                    w_pre = values[p_idx]
                    jumps_here = abs(w - w_pre) > 1e-7
                    endpoint = w_pre if jumps_here else w
                    h1, h2 = cubic_bezier_controls(v, one, two, endpoint)
                    third = (b_f - a_f) / 3.0
                    left_seg, right_seg = split_bezier(
                        ((a_f, v), (a_f + third, h1), (b_f - third, h2), (b_f, endpoint)),
                        u,
                    )
                    val_g = left_seg[3][1]
                    out_slopes[c][-1] = (left_seg[1][1] - v) * fac_l
                    vals[c].extend((val_g, w))
                    in_slopes[c].append((val_g - left_seg[2][1]) * fac_l)
                    if jumps_here:
                        in_slopes[c].append(float('inf'))
                        out_slopes[c].extend((float('inf'), 0.0))
                    else:
                        in_slopes[c].append((w - right_seg[2][1]) * fac_r)
                        out_slopes[c].extend(((right_seg[1][1] - val_g) * fac_r, 0.0))
            else:
                times.append(tb)
                fac = 3.0 / (tb - ta)
                for c, values in enumerate(series_list):
                    v, one, two, w = values[i * 3 : i * 3 + 4]
                    w_pre = values[p_idx] if p_idx is not None else w
                    if abs(w - w_pre) > 1e-7:
                        out_slopes[c][-1] = float('inf')
                        vals[c].append(w)
                        in_slopes[c].append(float('inf'))
                        out_slopes[c].append(0.0)
                    else:
                        h1, h2 = cubic_bezier_controls(v, one, two, w)
                        out_slopes[c][-1] = (h1 - v) * fac
                        vals[c].append(w)
                        in_slopes[c].append((w - h2) * fac)
                        out_slopes[c].append(0.0)
        return tuple(
            [
                Keyframe(t, v, ins, outs)
                for t, v, ins, outs in zip(times, vals[c], in_slopes[c], out_slopes[c], strict=True)
            ]
            for c in range(n_comp)
        )

    def align_quaternions(self, rotations: list[Quat]) -> list[Quat]:
        aligned = list(ensure_quat_continuity(rotations[: self.main_len]))
        if not self.pre_jump_probe:
            return aligned
        out = list(aligned)
        for p_idx in range(self.main_len, len(rotations)):
            out.append(rotations[p_idx])
        for i, p_idx in self.pre_jump_probe.items():
            ref = aligned[i * 3 + 2]
            if quat_dot(out[p_idx], ref) < 0.0:
                out[p_idx] = tuple(-v for v in out[p_idx])
        return out


def encode_curve(
    grid: ExportGrid,
    samples: Sequence[tuple[float, ...]],
    rate: float,
    start: float,
    *,
    quaternion: bool = False,
) -> KeyframeChannels:
    """Convert sampled components into Unity keys."""
    if quaternion:
        samples = [quat_to_xyzw(quat) for quat in grid.align_quaternions(list(samples))]
    return grid.keys_group(zip(*samples, strict=True), rate, start)


def encode_scalar(
    grid: ExportGrid,
    values: Sequence[float],
    rate: float,
    start: float,
) -> list[Keyframe]:
    """Convert one sampled component into Unity keys."""
    return grid.keys_group((values,), rate, start)[0]


def encode_vector(
    grid: ExportGrid,
    channels: Sequence[Sequence[float]],
    rate: float,
    start: float,
    *,
    quaternion: bool = False,
) -> KeyframeChannels:
    """Encode component series, synchronizing rotations before export."""
    if quaternion:
        return encode_curve(grid, list(zip(*channels, strict=True)), rate, start, quaternion=True)
    return tuple(encode_scalar(grid, values, rate, start) for values in channels)


def encode_scalar_fcurve(curve: bpy.types.FCurve, rate: float, start: float, scale: float = 1.0,
                         frame_range: tuple[float, float] | None = None, *, bake_modifiers: bool = False) -> list[Keyframe]:
    """Transfer scalar handles, or bake evaluated samples for other Blender representations."""
    transfer = (not any(m.is_valid and not m.mute for m in curve.modifiers) if bake_modifiers
                else curve_infinity(curve) is not None)
    if (curve.keyframe_points and not curve.sampled_points and transfer
            and all(key.interpolation in {'BEZIER', 'LINEAR', 'CONSTANT'} for key in curve.keyframe_points)):
        return blender_bezier_to_unity_keyframes(read_fcurve_bezier(curve), rate, start, scale)
    knots = curve_frames(curve)
    if frame_range is not None:
        first, last = frame_range
        knots = {t for t in knots if first <= t <= last} | {first, last}
    frames = sample_frames(knots)
    values = tuple(curve.evaluate(frame) / scale for frame in frames)
    return _linear_keys(frames, values, rate, start)


def warn_fcurve(
    armature: bpy.types.Object,
    action: bpy.types.Action,
    warn: Callable[[Message], None] | None,
    *, relevant_bones: set[str] | None = None,
) -> None:
    """Report limitations of the direct F-Curve export path."""
    emit_warning = warn or logging.getLogger(__name__).warning
    if any(bone.constraints or bone.is_in_ik_chain for bone in armature.pose.bones
           if relevant_bones is None or bone.name in relevant_bones):
        emit_warning(
            Message(
                'This armature has bone constraints. F-Curve export reads direct bone keyframes only.'
            )
        )
    if action_has_multiple_layers(action):
        emit_warning(Message('Action has multiple layers. F-Curve export reads the primary layer.'))


def strip_knot_frames(strip: bpy.types.NlaStrip, knots: Iterable[float],
                     bounds: tuple[float, float] | None) -> set[float]:
    """Map Action knots through a trimmed, scaled, reversed or repeated NLA strip."""
    first, last = strip.frame_start, strip.frame_end
    if bounds:
        first, last = max(first, bounds[0]), min(last, bounds[1])
    a, b = strip.action_frame_start, strip.action_frame_end
    period = (b - a) * strip.scale
    frames = set()
    if last < first or period <= 0 or strip.use_animated_time:
        return frames
    for knot in knots:
        if a <= knot <= b:
            initial = strip.frame_start + (b - knot if strip.use_reverse else knot - a) * strip.scale
            low = max(0, ceil((first - initial) / period))
            high = min(ceil(strip.repeat) - 1, floor((last - initial) / period))
            _check_sample_count(high - low + 1)
            frames.update(initial + i * period for i in range(low, high + 1))
            _check_sample_count(len(frames))
    return frames


def visual_grid(
    curves: list[bpy.types.FCurve],
    scene: bpy.types.Scene,
    fps: float,
    rate: float,
    *,
    cycle_bounds: Iterable[float] = (),
    extra_frames: Iterable[float] = (),
    extra_jumps: Iterable[float] = (),
    frame_range: tuple[float, float] | None = None,
) -> ExportGrid:
    ranges = [curve.range() for curve in curves if curve.keyframe_points or curve.sampled_points]
    frames = set(extra_frames)
    if frames:
        ranges.append((min(frames), max(frames)))
    if frame_range is not None:
        first, last = frame_range
        frames = {frame for frame in frames if first <= frame <= last}
    elif ranges:
        first = min(start for start, _ in ranges)
        last = max(end for _, end in ranges)
    else:
        first, last = scene.frame_start, scene.frame_end
    intervals = (last - first) * rate / fps
    _check_sample_count(3 * intervals + 1)
    count = ceil(intervals)
    ticks = (first + i * fps / rate for i in range(count))
    jumps = {
        b.co.x
        for fc in curves
        for a, b in pairwise(fc.keyframe_points)
        if first < b.co.x <= last and a.interpolation == 'CONSTANT' and a.co.y != b.co.y
    }
    jumps.update(frame for frame in extra_jumps if first < frame <= last)
    _check_sample_count(len(jumps))
    frames.update(t for curve in curves for t in curve_frames(curve) if first <= t <= last)
    frames.update(t for t in cycle_bounds if first <= t <= last)
    frames.update((first, last, *jumps, *(t for t in ticks if t < last - 1e-8)))
    _check_sample_count(3 * (len(frames) - 1) + 1 + len(jumps))
    frames = sorted(frames)
    probes = [frame for a, b in pairwise(frames) for frame in (a, a + (b - a) / 3.0, b - (b - a) / 3.0)]
    probes.append(last)
    main_len = len(probes)
    pre_jump_probe = {}
    for index, (a, b) in enumerate(pairwise(frames)):
        if b in jumps:
            pre_jump_probe[index] = len(probes)
            probes.append(_before_jump_frame(a, b))
    return ExportGrid(frames, probes, pre_jump_probe, main_len)
