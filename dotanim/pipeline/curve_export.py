# SPDX-License-Identifier: GPL-3.0-or-later
"""Build sampling grids and encode exact Unity curves from Blender Actions."""

from __future__ import annotations

import logging
from bisect import bisect_left
from collections.abc import Callable, Collection, Iterable, Sequence, Set
from dataclasses import dataclass, field
from itertools import groupby, pairwise
from math import ceil, floor, isfinite
from struct import pack, unpack

import bpy

from ..core.evaluator import CONSTANT_INFINITY, CYCLE_INFINITY, LOOP, PING_PONG, PING_PONG_INFINITY
from ..core.ir import Keyframe
from ..core.math_utils import (
    Quat,
    blender_bezier_to_unity_keyframes,
    cubic_bezier_controls,
    ensure_quat_continuity,
    float32,
    quat_dot,
)
from ..platform.action_io import (
    action_frame_range,
    action_has_multiple_layers,
    is_modifier_only,
    read_fcurve_bezier,
)
from .clip_metadata import clip_timing_range
from .curve_import import KeyframeChannels
from .curve_infinity import CLAMPED, curve_infinity

_MAX_EXPORT_SAMPLES = 100_000


def check_sample_count(count: float) -> None:
    """Reject sample counts outside the export budget before allocating the grid."""
    if not isfinite(count) or count > _MAX_EXPORT_SAMPLES:
        raise ValueError(f"Animation export exceeds the sampling limit ({_MAX_EXPORT_SAMPLES} samples)")


def sample_frames(key_frames: set[float], *, rate: float | None = None, start: float = 1.0) -> list[float]:
    """Include integer frames inside the supplied knots, checking the budget before allocation."""
    if not key_frames:
        return []
    if not all(isfinite(frame) for frame in key_frames):
        raise ValueError("Animation timing must be finite (frame)")
    first, last = ceil(min(key_frames)), floor(max(key_frames))
    subframes = sum(frame % 1 != 0 for frame in key_frames)
    check_sample_count(max(0, last - first + 1) + subframes)
    grid: Iterable[float] = range(first, last + 1)
    if rate is not None and subframes:
        grid = _additional_ticks(grid, key_frames, rate, start)
    return sorted(key_frames.union(grid))


def _additional_ticks(ticks: Iterable[float], knots: set[float], rate: float, start: float) -> Iterable[float]:
    # A subframe key and the adjacent sampling tick can serialize to the same
    # Unity second. Keep the authored knot and never merge two authored keys.
    occupied = {float32((frame - start) / rate) for frame in knots}
    return (tick for tick in ticks if float32((tick - start) / rate) not in occupied)


def quat_to_xyzw(quat: Quat) -> Quat:
    return quat[1], quat[2], quat[3], quat[0]


def curve_frames(curve: bpy.types.FCurve) -> set[float]:
    points = curve.keyframe_points if curve.keyframe_points else curve.sampled_points
    return {point.co[0] for point in points}


def _cycle_indices(cycle_start, cycle_end, pre, post, first, last, check_count):
    """Visit only exterior copies touching the range. Copy zero is the source."""
    span = cycle_end - cycle_start
    if span <= 0 or (pre, post) == CLAMPED:
        return
    check_count((last - first) / span)
    earliest = floor((first - cycle_start) / span) - 1
    latest = ceil((last - cycle_start) / span)
    if pre in CYCLE_INFINITY or pre in PING_PONG_INFINITY:
        for cycle in range(earliest, min(0, latest + 1)):
            yield cycle, pre
    if post in CYCLE_INFINITY or post in PING_PONG_INFINITY:
        for cycle in range(max(1, earliest), latest + 1):
            yield cycle, post


def cycle_boundaries(cycle_start, cycle_end, pre, post, first, last, *, check_count=check_sample_count):
    """Include the edge of each exterior copy facing the source interval."""
    span = cycle_end - cycle_start
    for cycle, mode in _cycle_indices(cycle_start, cycle_end, pre, post, first, last, check_count):
        if cycle < 0:
            time = cycle_start + (cycle + 1) * span
        else:
            time = cycle_end + (cycle - 1) * span
        if first <= time <= last:
            yield time, mode


def projected_jumps(time, cycle_start, cycle_end, pre, post, first, last, *, check_count=check_sample_count):
    """Yield the time and direction of each exterior copy of a source knot."""
    span = cycle_end - cycle_start
    for cycle, mode in _cycle_indices(cycle_start, cycle_end, pre, post, first, last, check_count):
        reflected = mode in PING_PONG_INFINITY and cycle % 2 == 1
        source = cycle_start + (cycle_end - time) if reflected else time
        projected = source + cycle * span
        if first <= projected <= last:
            yield projected, reflected


def repeated_jump_times(time, cycle_start, cycle_end, pre, post, first, last, *, check_count=check_sample_count):
    """Project an authored jump onto repeated and reflected cycles in [first, last]."""
    for projected, _ in projected_jumps(
        time, cycle_start, cycle_end, pre, post, first, last, check_count=check_count
    ):
        yield projected


def _linear_keys(frames: list[float], values: tuple[float, ...], rate: float, start: float) -> list[Keyframe]:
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
    return max(0.5 * (a + b), min(b - 5e-4, _previous_float32(b)))


def humanoid_sample_frames(
    frames: list[float],
    rate: float,
    start: float,
    *,
    curves: Collection[bpy.types.FCurve] = (),
    jumps: Set[float] = frozenset(),
    cubic: bool = False,
) -> list[float]:
    """Collapse redundant knots only where Unity sees the same clip-relative second."""
    def unity_time(frame):
        try:
            time = float32((frame - start) / rate)
        except OverflowError:
            time = float("inf")
        if not isfinite(time):
            raise ValueError(f"Humanoid frame {frame} exceeds Unity's time range. Check the clip start and frame rate.")
        return time

    collisions = []
    for _, group in groupby(frames, unity_time):
        run = tuple(group)
        if len(run) > 1:
            collisions.append(run)
    if not collisions:
        return frames

    def conflict(run, reason):
        raise ValueError(
            f"Humanoid frames {run[0]} and {run[-1]} share a Unity float32 time ({reason}). "
            "Separate the keys or move the clip start closer to them."
        )

    # Visual samples already share probes with other tracks and cannot be re-fitted here.
    if not curves:
        conflict(collisions[0], "visual sampling")
    removed = set()
    for run in collisions:
        if not jumps.isdisjoint(run):
            conflict(run, "step key")
        # Keep the first sample, except at the exact end of the clip.
        removed.update(run[:-1] if run[-1] == frames[-1] else run[1:])

    def check_values(run, values):
        # Use the cubic fit's absolute value tolerance only after a time collision.
        if values and (not all(map(isfinite, values)) or max(values) - min(values) > 1e-5):
            conflict(run, "different curve values")

    for curve in curves:
        # Blender can snap evaluations to a neighbor. Also compare the actual authored keys.
        points = curve.keyframe_points or curve.sampled_points
        authored = {point.co[0]: point.co[1] for point in points}
        for run in collisions:
            check_values(run, [authored[f] for f in run if f in authored])
            values = [curve.evaluate(f) for f in run]
            # Equal endpoints can still enclose motion at the original cubic probes.
            if cubic or jumps:
                for a, b in pairwise(run):
                    third = (b - a) / 3.0
                    values.extend((curve.evaluate(a + third), curve.evaluate(b - third)))
            check_values(run, values)
    return [frame for frame in frames if frame not in removed]


_MIN_NORMAL_F32_BITS = 0x00800000
_NEG_MIN_NORMAL_F32_BITS = 0x80800000


def _previous_float32(value: float) -> float:
    """Step in the normal binary32 range shared by Unity and Blender with FTZ/DAZ."""
    bits, = unpack("<I", pack("<f", value))
    if bits & 0x7FFFFFFF < _MIN_NORMAL_F32_BITS:
        previous = _NEG_MIN_NORMAL_F32_BITS
    elif bits == _MIN_NORMAL_F32_BITS:
        return 0.0
    else:
        previous = bits + 1 if value < 0 else bits - 1
    result, = unpack("<f", pack("<I", previous))
    if not result < float32(value):
        raise ValueError("No smaller binary32 frame")
    return result


def _next_float32(value: float) -> float:
    return -_previous_float32(-value) or 0.0


def jump_guard_time(start: float, end: float, rate: float) -> float | None:
    """Place the approach key strictly between its neighbors at Unity's time precision."""
    guard = end - min(1e-3 / rate, 0.05 * (end - start))
    guard32 = float32(guard)
    if guard32 == float32(end) or 0.0 < abs(guard32) < 2.0 ** -126:
        guard32 = _previous_float32(end)
    return guard32 if float32(start) < guard32 < float32(end) and end - guard32 > 0.0 else None


def _probe_controls(v, one, two, w, x1, x2):
    """Fit at the binary32 frame positions Blender actually evaluated (normalized to [0, 1])."""
    span = w - v
    # Subtract the endpoint chord. The remaining cubic is x*(1-x) times a line.
    residuals = [(x, (y - v - x * span) / (x * (1 - x))) for x, y in ((x1, one), (x2, two)) if 0 < x < 1]
    tilt = 0.0
    if len(residuals) == 2 and x1 != x2:
        tilt = (residuals[1][1] - residuals[0][1]) / (x2 - x1)
    offset = residuals[0][1] - tilt * residuals[0][0] if residuals else 0.0
    return v + (span + offset) / 3, w - (span - offset - tilt) / 3


def _cubic_sample(v, h1, h2, w, u):
    t = 1 - u
    value = t**3 * v + 3 * t**2 * u * h1 + 3 * t * u**2 * h2 + u**3 * w
    derivative = 3 * (t**2 * (h1 - v) + 2 * t * u * (h2 - h1) + u**2 * (w - h2))
    return value, derivative


def _sampled_left_limit(v, one, two, w, x1, x2, x, before):
    # A depsgraph sample has no per-component interpolation metadata. Compare the approach
    # sample with the continuous fit at the very same frame, then extrapolate to the jump.
    if v == one == two == before:
        return before
    h1, h2 = _probe_controls(v, one, two, w, x1, x2)
    predicted, _ = _cubic_sample(v, h1, h2, w, x)
    error = before - predicted
    if abs(error) <= 1e-5 * max(1.0, abs(before), abs(predicted)):
        return w
    if 0 < x1 < x2 < x <= 1:
        weight = x * (x - x1) * (x - x2) / ((1 - x1) * (1 - x2))
        return w + error / weight
    return before


def _needs_cubic_split(
    curves: list[bpy.types.FCurve],
    a: float,
    b: float,
    jumps: set[float],
    eval_quat: Callable[[float], Quat] | None = None,
) -> bool:
    right_end = _before_jump_frame(a, b) if b in jumps else b
    eff_dt = right_end - a
    if eff_dt <= _MIN_BEZIER_SUBDIV_SPAN:
        # Even a short LINEAR segment can take the long arc. Stop when
        # Blender no longer has a distinct representable midpoint.
        return (
            eval_quat is not None
            and float32(a) < float32(a + eff_dt / 2) < float32(right_end)
            and _needs_quat_split(eval_quat, a, right_end, eff_dt)
        )
    first, second, q1, q3 = (float32(a + u * eff_dt) for u in (1 / 3, 2 / 3, 0.25, 0.75))
    x1, x2, x25, x75 = ((f - a) / eff_dt for f in (first, second, q1, q3))
    for curve in curves:
        v, one, two, w = (curve.evaluate(f) for f in (a, first, second, right_end))
        h1, h2 = _probe_controls(v, one, two, w, x1, x2)
        tol = 1e-5 * max(1.0, abs(v), abs(w), abs(one), abs(two))
        b25, _ = _cubic_sample(v, h1, h2, w, x25)
        b75, _ = _cubic_sample(v, h1, h2, w, x75)
        if max(abs(curve.evaluate(q1) - b25), abs(curve.evaluate(q3) - b75)) > tol:
            return True
    return eval_quat is not None and _needs_quat_split(eval_quat, a, right_end, eff_dt)


def _exact_cubic_curve(curve, knots):
    """Skip scalar probes only for a complete grid of polynomial segments."""
    if curve.modifiers or curve.sampled_points or not curve.keyframe_points:
        return False
    for left, right in pairwise(curve.keyframe_points):
        a, b = left.co.x, right.co.x
        if a not in knots or b not in knots or b <= a:
            return False
        if left.interpolation == "LINEAR":
            continue
        if left.interpolation != "BEZIER":
            return False
        # Only linear time handles make the cubic in parameter a cubic in
        # frame. Reject even slightly weighted handles and collapsed thirds.
        third = (b - a) / 3
        if left.handle_right.x != a + third or right.handle_left.x != b - third:
            return False
    return True


def _refine_cubic_frames(
    curves: list[bpy.types.FCurve],
    frames: list[float],
    jumps: set[float],
    eval_quat: Callable[[float], Quat] | None = None,
    *,
    jump_intervals_only: bool = False,
) -> list[float]:
    if len(frames) < 2:
        return frames
    if not jumps:
        knots = set(frames)
        curves = [curve for curve in curves if not _exact_cubic_curve(curve, knots)]
        if not curves and eval_quat is None:
            return frames
    refined = [frames[0]]

    def visit(a: float, b: float, depth: int) -> None:
        if depth < _MAX_BEZIER_SUBDIV_DEPTH and _needs_cubic_split(curves, a, b, jumps, eval_quat):
            mid = 0.5 * (a + b)
            visit(a, mid, depth + 1)
            visit(mid, b, depth + 1)
        else:
            check_sample_count(len(refined) + 1)
            refined.append(b)

    for a, b in pairwise(frames):
        if jump_intervals_only and b not in jumps:
            refined.append(b)
        else:
            visit(a, b, 0)
    return refined


@dataclass
class ExportGrid:
    frames: list[float]
    probes: list[float]
    pre_jump_probe: dict[int, int]
    main_len: int
    guard_probe: dict[int, int] = field(default_factory=dict)
    held_values: dict[int, dict[bpy.types.FCurve, float]] = field(default_factory=dict)

    def visual_subrange(self, first: float, last: float) -> tuple[ExportGrid, list[int]]:
        """Select the sampled probes for a visual track's own cycle interval."""
        left = bisect_left(self.frames, first)
        right = bisect_left(self.frames, last)
        indices = list(range(3 * left, 3 * right + 1))
        main_len = len(indices)
        jumps = {}
        guards = {}
        for index, probe in self.pre_jump_probe.items():
            if left <= index < right:
                jumps[index - left] = len(indices)
                indices.append(probe)
                if index in self.guard_probe:
                    guards[index - left] = len(indices)
                    indices.append(self.guard_probe[index])
        frames = self.frames[left : right + 1]
        return ExportGrid(frames, [self.probes[index] for index in indices], jumps, main_len, guards), indices

    @classmethod
    def from_curves(
        cls,
        curves: Iterable[bpy.types.FCurve],
        *,
        rate: float,
        start: float,
        eval_quat: Callable[[float], Quat] | None = None,
        force_cubic: bool = False,
        frame_range: tuple[float, float] | None = None,
    ) -> ExportGrid:
        curves = list(curves)
        knots = {f for c in curves for f in curve_frames(c)}
        modifier_only = any(is_modifier_only(curve) for curve in curves)
        if modifier_only and frame_range is not None:
            knots.update(sample_frames(set(frame_range)))
        frames = sample_frames(knots, rate=rate, start=start)
        # Check segment-start keys rather than trailing endpoints so a single final
        # BEZIER key doesn't push an otherwise linear action onto the probe path.
        cubic = (
            force_cubic
            or eval_quat is not None
            or modifier_only
            or any(
                a.interpolation not in {"LINEAR", "CONSTANT"} for c in curves for a, _ in pairwise(c.keyframe_points)
            )
        )
        steps = {}
        for curve in curves:
            for a, b in pairwise(curve.keyframe_points):
                if a.interpolation == "CONSTANT" and a.co.y != b.co.y:
                    steps.setdefault(b.co.x, {})[curve] = a.co.y
        jumps = set(steps)
        if cubic:
            frames = _refine_cubic_frames(curves, frames, jumps, eval_quat)
        grid = cls.from_knots(frames, jumps, cubic=cubic, rate=rate, start=start)
        for i, index in grid.pre_jump_probe.items():
            begin, end = frames[i : i + 2]
            held = steps[end]
            # Only override plain keyed data. Active modifiers may animate even a held segment.
            exact = {curve: value for curve, value in held.items() if curve_infinity(curve) is not None}
            left_limit = exact.copy()
            for curve in held.keys() - exact.keys():
                first, second = grid.probes[3 * i + 1 : 3 * i + 3]
                before = grid.probes[index]
                values = (curve.evaluate(f) for f in (begin, first, second, end))
                fractions = ((float32(f) - begin) / (end - begin) for f in (first, second, before))
                left_limit[curve] = _sampled_left_limit(*values, *fractions, curve.evaluate(before))
            grid.probes[index] = end
            grid.held_values[index] = left_limit
            if exact:
                for interior in (3 * i + 1, 3 * i + 2):
                    grid.held_values[interior] = exact
                if i in grid.guard_probe:
                    grid.held_values[grid.guard_probe[i]] = exact
        return grid

    @classmethod
    def from_knots(
        cls,
        frames: list[float],
        jumps: Set[float],
        *,
        cubic: bool,
        rate: float,
        start: float,
        humanoid_curves: Collection[bpy.types.FCurve] | None = None,
    ) -> ExportGrid:
        """Build interpolation probes between the supplied sorted output knots."""
        check_sample_count(len(frames))
        if not all(isfinite(frame) for frame in frames):
            raise ValueError("Animation timing must be finite (frame)")
        if len(frames) >= 2 and (cubic or jumps):
            check_sample_count(3 * (len(frames) - 1) + 1 + 2 * len(jumps))
        if humanoid_curves is not None:
            frames = humanoid_sample_frames(frames, rate, start, curves=humanoid_curves, jumps=jumps, cubic=cubic)
        probes: list[float] = []
        pre_jump_probe: dict[int, int] = {}
        guards = {}
        if len(frames) >= 2 and (cubic or jumps):
            for a, b in pairwise(frames):
                probes.extend((a, a + (b - a) / 3.0, b - (b - a) / 3.0))
            probes.extend(frames[-1:])
            main_len = len(probes)
            for i, (a, b) in enumerate(pairwise(frames)):
                if b in jumps:
                    pre_jump_probe[i] = len(probes)
                    probes.append(_before_jump_frame(a, b))
                    guard = jump_guard_time((a - start) / rate, (b - start) / rate, rate)
                    if guard is not None:
                        guards[i] = len(probes)
                        probes.append(start + guard * rate)
            return cls(frames, probes, pre_jump_probe, main_len, guards)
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
        first_time = (self.frames[0] - start) / rate
        channels = tuple([Keyframe(first_time, values[0])] for values in series_list)
        for i, (a, b) in enumerate(pairwise(self.frames)):
            ta, tb = (a - start) / rate, (b - start) / rate
            dt = (b - a) / rate
            probe = self.pre_jump_probe.get(i)
            guard = self.guard_probe.get(i)
            tg = jump_guard_time(ta, tb, rate) if guard is not None else None
            first = 3 * i
            x1, x2 = ((float32(f) - a) / (b - a) for f in self.probes[first + 1 : first + 3])
            for keys, values in zip(channels, series_list, strict=True):
                v, one, two, w = values[first : first + 4]
                endpoint = w
                if probe is not None:
                    if probe in self.held_values:
                        endpoint = values[probe]
                    else:
                        x = (float32(self.probes[probe]) - a) / (b - a)
                        endpoint = _sampled_left_limit(v, one, two, w, x1, x2, x, values[probe])
                jumps_here = endpoint != w
                h1, h2 = _probe_controls(v, one, two, endpoint, x1, x2)
                slope_a, slope_b = 3 * (h1 - v) / dt, 3 * (endpoint - h2) / dt
                keys[-1].out_slope = slope_a
                if tg is not None:
                    u = (tg - ta) / dt
                    predicted, derivative = _cubic_sample(v, h1, h2, endpoint, u)
                    actual = values[guard]
                    # A sampled pose can snap to the post-jump key inside Blender's key tolerance.
                    if jumps_here and guard not in self.held_values and actual == w:
                        actual = predicted
                    # Anchor both pieces at the evaluated guard, including frame rounding in Blender.
                    left = (actual - predicted) / (tg - ta)
                    right = (predicted - actual) / (tb - tg)
                    keys[-1].out_slope += left
                    slope_g = derivative / dt
                    keys.append(Keyframe(tg, actual, slope_g + left, slope_g + right))
                    slope_b += right
                if jumps_here:
                    keys[-1].out_slope = slope_b = float("inf")
                keys.append(Keyframe(tb, w, slope_b))
        return channels

    def align_quaternions(self, rotations: list[Quat]) -> list[Quat]:
        aligned = list(ensure_quat_continuity(rotations[: self.main_len]))
        if not self.pre_jump_probe:
            return aligned
        out = list(aligned)
        for p_idx in range(self.main_len, len(rotations)):
            out.append(rotations[p_idx])
        for probes in (self.pre_jump_probe, self.guard_probe):
            for i, p_idx in probes.items():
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


def direct_frame_range(action, slot, scene, explicit=None) -> tuple[float, float]:
    """Choose bounds for channels that need modifier sampling in direct export."""
    if explicit is not None:
        return explicit
    if action.use_frame_range:
        return tuple(action.frame_range)
    return (
        action_frame_range(action, object_slot=slot)
        or clip_timing_range(action, slot)
        or (scene.frame_start, scene.frame_end)
    )


def encode_scalar_fcurve(
    curve: bpy.types.FCurve,
    rate: float,
    start: float,
    scale: float = 1.0,
    frame_range: tuple[float, float] | None = None,
    *,
    bake_modifiers: bool = False,
    humanoid_motion: bool = False,
    modifier_frame_range: tuple[float, float] | None = None,
    modifier_limits: tuple[float, float] | None = None,
) -> list[Keyframe]:
    """Transfer scalar handles, or bake evaluated samples for other Blender representations."""
    transfer = (
        not any(m.is_valid and not m.mute for m in curve.modifiers)
        if bake_modifiers
        else curve_infinity(curve) is not None
    )
    if (
        curve.keyframe_points
        and not curve.sampled_points
        and transfer
        and (frame_range is None or (
            frame_range[0] <= curve.keyframe_points[0].co[0]
            and curve.keyframe_points[-1].co[0] <= frame_range[1]
        ))
        and all(key.interpolation in {"BEZIER", "LINEAR", "CONSTANT"} for key in curve.keyframe_points)
    ):
        return blender_bezier_to_unity_keyframes(read_fcurve_bezier(curve), rate, start, scale)
    knots = curve_frames(curve)
    sample_modifier = not bake_modifiers and not transfer
    if frame_range is None and (sample_modifier or is_modifier_only(curve)):
        frame_range = modifier_frame_range
    if frame_range is not None:
        first, last = frame_range
        knots = {t for t in knots if first <= t <= last} | {first, last}
    if not knots:
        return []
    boundaries, jumps, seams, reflections = _sample_events(
        (curve,), min(knots), max(knots), preserve_cycles=frame_range is None, bake_modifiers=True
    )
    frames = sample_frames(knots | boundaries | jumps, rate=rate, start=start)
    frames = _refine_cubic_frames([curve], frames, jumps)
    grid = ExportGrid.from_knots(
        frames, jumps, cubic=True, rate=rate, start=start, humanoid_curves=(curve,) if humanoid_motion else None
    )
    # A single sample normally shares its probe list with its output timestamps.
    if seams and grid.probes is grid.frames:
        grid.probes = grid.frames.copy()
    _set_jump_probes(grid, seams, reflections)
    values = (curve.evaluate(frame) for frame in grid.probes)
    if sample_modifier and modifier_limits is not None:
        # The depsgraph applies the ShapeKey slider bounds after evaluating the F-Curve.
        low, high = modifier_limits
        values = (min(high, max(low, value)) for value in values)
    return encode_scalar(grid, [value / scale for value in values], rate, start)


def warn_fcurve(
    armature: bpy.types.Object,
    action: bpy.types.Action,
    warn: Callable[[str], None] | None,
    *,
    relevant_bones: set[str] | None = None,
) -> None:
    """Report limitations of the direct F-Curve export path."""
    emit_warning = warn or logging.getLogger(__name__).warning
    if any(
        bone.constraints or bone.is_in_ik_chain
        for bone in armature.pose.bones
        if relevant_bones is None or bone.name in relevant_bones
    ):
        emit_warning("This armature has bone constraints. F-Curve export reads direct bone keyframes only.")
    if action_has_multiple_layers(action):
        emit_warning("Action has multiple layers. F-Curve export reads layers in order. Later curves take precedence.")


def visual_grid(
    curves: list[bpy.types.FCurve],
    scene: bpy.types.Scene,
    fps: float,
    rate: float,
    *,
    start: float,
    cycle_bounds: Iterable[float] = (),
    frame_range: tuple[float, float] | None = None,
) -> ExportGrid:
    ranges = [curve.range() for curve in curves if curve.keyframe_points or curve.sampled_points]
    if frame_range is not None:
        first, last = frame_range
    elif ranges:
        first = min(start for start, _ in ranges)
        last = max(end for _, end in ranges)
    else:
        first, last = scene.frame_start, scene.frame_end
    return sampled_range_grid(
        curves, first, last, fps, rate, start=start, cycle_bounds=cycle_bounds, preserve_cycles=frame_range is None
    )


def sampled_range_grid(
    curves: Sequence[bpy.types.FCurve],
    first: float,
    last: float,
    fps: float,
    rate: float,
    *,
    start: float,
    cycle_bounds: Iterable[float] = (),
    preserve_cycles: bool = False,
    eval_quat: Callable[[float], Quat] | None = None,
) -> ExportGrid:
    """Schedule evaluated samples and repeated holds within the selected bounds."""
    intervals = (last - first) * rate / fps
    check_sample_count(3 * intervals + 1)
    count = ceil(intervals)
    ticks = (first + i * fps / rate for i in range(count))
    frames, jumps, seams, reflections = _sample_events(curves, first, last, preserve_cycles)
    frames.update(t for curve in curves for t in curve_frames(curve) if first <= t <= last)
    frames.update(t for t in cycle_bounds if first <= t <= last)
    frames.update((first, last, *jumps))
    frames.update(_additional_ticks((t for t in ticks if t < last - 1e-8), frames, fps, start))
    check_sample_count(3 * (len(frames) - 1) + 1 + 2 * len(jumps))
    knots = sorted(frames)
    if jumps or eval_quat is not None:
        knots = _refine_cubic_frames(list(curves), knots, jumps, eval_quat, jump_intervals_only=eval_quat is None)
    grid = ExportGrid.from_knots(knots, jumps, cubic=True, rate=fps, start=start)
    _set_jump_probes(grid, seams, reflections)
    return grid


def _modifier_cycle(curve: bpy.types.FCurve, first: float, last: float):
    """Find candidate seams even when a modifier stack cannot transfer as Unity infinity."""
    modifier = next((m for m in curve.modifiers if m.type == "CYCLES" and m.is_valid and not m.mute), None)
    if modifier is None:
        return None
    begin, end = curve.range()
    span = end - begin
    if modifier.cycles_before:
        first = max(first, begin - span * modifier.cycles_before)
    if modifier.cycles_after:
        last = min(last, end + span * modifier.cycles_after)
    if modifier.use_restricted_range:
        first, last = max(first, modifier.frame_start), min(last, modifier.frame_end)
    if first > last:
        return None
    modes = {"NONE": CONSTANT_INFINITY, "MIRROR": PING_PONG, "REPEAT": LOOP, "REPEAT_OFFSET": LOOP}
    return begin, end, modes[modifier.mode_before], modes[modifier.mode_after], first, last


def _sample_events(curves, first, last, preserve_cycles, *, bake_modifiers=False):
    """Collect cycle boundaries and both directions of stepped transitions before adding ticks."""
    frames = set()
    jumps = set()
    seams = set()
    reflections = set()
    for curve in curves:
        infinity = curve_infinity(curve, for_sampling=True)
        cycle = None
        if infinity not in (None, CLAMPED):
            cycle = (*curve.range(), *infinity, first, last)
        elif infinity is None and bake_modifiers:
            cycle = _modifier_cycle(curve, first, last)
        # A scalar bake inside the authored period has no exterior intervals to probe.
        if bake_modifiers and cycle is not None and cycle[0] <= first and last <= cycle[1]:
            cycle = None
        if cycle is not None:
            cycle_end = cycle[1]
            points = curve.keyframe_points or curve.sampled_points
            for time, mode in cycle_boundaries(*cycle):
                if time < last:
                    frames.add(time)
                    check_sample_count(len(frames))
                if mode in CYCLE_INFINITY and points and points[0].co.y != points[-1].co.y:
                    if preserve_cycles and time == cycle_end:
                        continue
                    jumps.add(time)
                    if time >= cycle_end and (time < last or time > cycle_end):
                        seams.add(time)
                    check_sample_count(len(jumps))
        for left, right in pairwise(curve.keyframe_points):
            if left.interpolation != "CONSTANT" or left.co.y == right.co.y:
                continue
            time = right.co.x
            if first <= time <= last:
                jumps.add(time)
                check_sample_count(len(jumps))
            if cycle is not None:
                for projected, reflected in projected_jumps(time, *cycle, check_count=check_sample_count):
                    jumps.add(projected)
                    if reflected:
                        reflections.add(projected)
                    check_sample_count(len(jumps))
    return frames, jumps, seams, reflections


def _set_jump_probes(grid: ExportGrid, seams: set[float], reflections: set[float]) -> None:
    if not seams and not reflections:
        return
    knots = grid.frames
    last = knots[-1]
    # Blender evaluates a repeated last key on the left of the seam. Keep the
    # output knot fixed and evaluate the next representable frame on its right.
    for index, frame in enumerate(knots):
        if frame in seams or (frame in reflections and frame < last):
            after = _next_float32(frame)
            if frame in reflections:
                # Cross Blender's snap tolerance on backwards CONSTANT intervals.
                after = max(after, frame + 5e-4)
            if frame < last:
                after = min(after, frame + (knots[index + 1] - frame) / 4)
            grid.probes[3 * index] = after
