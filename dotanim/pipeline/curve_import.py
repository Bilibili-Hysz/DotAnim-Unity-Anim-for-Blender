# SPDX-License-Identifier: GPL-3.0-or-later
"""Write exact imported pose curves and shared sampled Action channels."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, floor, isfinite, ulp
from operator import attrgetter
from struct import pack, unpack

from mathutils import Euler, Quaternion

from ..core.evaluator import (
    CYCLE_INFINITY,
    PING_PONG_INFINITY,
    align_keys,
    curve_value_range,
    evaluate_curve,
    stepped_interval,
)
from ..core.ir import AnimClipIR, FloatTrack, Keyframe, iter_keyframe_channels
from ..core.math_utils import (
    BezierPoint,
    Quat,
    cubic_bezier_controls,
    float32_ulp,
    quat_dot,
    snap_near_integer_frames,
    split_bezier,
    unity_keyframes_to_blender_bezier,
)
from ..platform.action_io import Channelbag, write_fcurve_bezier_bulk
from .clip_metadata import BLENDSHAPE_FROM_UNITY
from .curve_infinity import CLAMPED, Infinity, apply_curve_infinity

KeyframeChannels = tuple[list[Keyframe], ...]
_MAX_IMPORT_SAMPLES = 100_000
_MAX_FLOAT_FRAME = float.fromhex("0x1.fffffep127")
_KEY_TIME = attrgetter("time")


def editable_value(keys: list[Keyframe], time: float, pre: int, post: int, rate: float) -> float:
    """At interior probes for another channel's arch, interpolate dense flat tangents linearly."""
    if keys[0].time <= time <= keys[-1].time:
        index = bisect_right(keys, time, key=_KEY_TIME)
        left = keys[index - 1]
        if time == left.time:
            return left.value
        right = keys[index]
        span = right.time - left.time
        if left.out_slope == right.in_slope == 0 and span * rate <= 1.5:
            return left.value + (time - left.time) / span * (right.value - left.value)
    return evaluate_curve(keys, time, pre, post)


def _validate_frame(frame: float) -> None:
    if not isfinite(frame) or abs(frame) > _MAX_FLOAT_FRAME:
        raise ValueError("Animation timing is outside the supported Blender frame range")


def validate_import_timing(clip: AnimClipIR, rate: float, start: float) -> None:
    for field, value in (
        ("sample_rate", clip.sample_rate),
        ("start_time", clip.settings.start_time),
        ("stop_time", clip.settings.stop_time),
        ("frame_start", start),
    ):
        if not isfinite(value):
            raise ValueError(f"Animation timing must be finite ({field})")
    _validate_frame(start + clip.settings.start_time * rate)
    _validate_frame(start + clip.settings.stop_time * rate)
    for keys in iter_keyframe_channels(clip):
        for key in keys:
            if not isfinite(key.time):
                raise ValueError(f"Animation timing must be finite ({'time'})")
            if not isfinite(key.value):
                raise ValueError("Animation keyframe values must be finite")
            _validate_frame(start + key.time * rate)


def _check_sample_count(count: int) -> None:
    if count > _MAX_IMPORT_SAMPLES:
        raise ValueError(f"Animation import exceeds the sampling limit ({_MAX_IMPORT_SAMPLES} samples)")


def _bounded_ticks(first: float, last: float, *, reserved: int = 0) -> range:
    """Build an integer sampling range only after checking its size."""
    if not (isfinite(first) and isfinite(last)):
        raise ValueError("Animation timing is outside the supported Blender frame range")
    start, stop = ceil(first), floor(last) + 1
    _check_sample_count(reserved + max(0, stop - start))
    return range(start, stop)


def _float_frame(frame: float) -> float:
    return unpack("f", pack("f", frame))[0]


PoseChannels = dict[str, tuple[float, ...]]


def _guard_step(frame, span):
    return min(max(0.0005, float32_ulp(max(1.0, abs(frame)))), span / 4.0)


def _append_import_segment(
    points: list[BezierPoint],
    b: float,
    handles: tuple[float, float],
    before: float,
    value: float,
    held: bool,
) -> None:
    left = points[-1]
    a = left.frame
    width = (b - a) / 3.0
    h1, h2 = handles
    left.interpolation = "BEZIER"
    point = b, value
    handle_left = point
    if held and max(abs(h1 - left.value), abs(h2 - left.value), abs(before - left.value)) < 1e-12:
        left.interpolation = "CONSTANT"
    elif before != value and abs(before - value) > 1e-10:
        # One component contains smooth motion AND a jump. Keep the cubic up
        # to a guard key, then hold for the last fraction of a Blender frame.
        guard = _float_frame(b - _guard_step(b, b - a))
        if a < guard < b:
            controls = ((a, left.value), (a + width, h1), (b - width, h2), (b, before))
            segment, _ = split_bezier(controls, (guard - a) / (b - a))
            left.handle_right = segment[1]
            points.append(BezierPoint(guard, segment[3][1], segment[2], segment[3], "CONSTANT"))
        else:
            left.interpolation = "CONSTANT"
    else:
        left.handle_right = (a + width, h1)
        handle_left = (b - width, h2)
    points.append(BezierPoint(b, value, handle_left, point))


def _align_pose(
    pose: PoseChannels, reference: PoseChannels, euler_order: str, euler_orders: dict[str, str] | None
) -> PoseChannels:
    for path, values in pose.items():
        if path.endswith("rotation_quaternion"):
            if quat_dot(reference[path], values) < 0.0:
                pose[path] = -values[0], -values[1], -values[2], -values[3]
        elif path.endswith("rotation_euler"):
            ref = reference[path]
            if max(abs(a - b) for a, b in zip(values, ref, strict=True)) > 1.5:
                order = euler_orders.get(path, euler_order) if euler_orders else euler_order
                pose[path] = tuple(Euler(values, order).to_quaternion().to_euler(order, Euler(ref, order)))
    return pose


def _append_linear_pose(
    curves: dict[str, list[list[BezierPoint]]],
    a: float,
    b: float,
    end: PoseChannels,
    before: PoseChannels,
    *,
    held: bool,
) -> None:
    guard = _float_frame(b - _guard_step(b, b - a)) if before is not end else b
    for path, components in curves.items():
        for points, left_limit, value in zip(components, before[path], end[path], strict=True):
            points[-1].interpolation = "LINEAR"
            if held and abs(left_limit - points[-1].value) < 1e-12:
                points[-1].interpolation = "CONSTANT"
            elif abs(left_limit - value) > 1e-10:
                if a < guard < b:
                    point = (guard, left_limit)
                    points.append(BezierPoint(*point, point, point, "CONSTANT"))
                else:
                    points[-1].interpolation = "CONSTANT"
            point = (b, value)
            points.append(BezierPoint(*point, point, point, "LINEAR"))


def _import_source_intervals(channels, extra_times, extra_jumps, *, linear_samples):
    source = set(extra_times)
    holds = []
    arches = set()
    jumps = set(extra_jumps)
    for keys in channels:
        source.update(key.time for key in keys)
        for left, right in pairwise(keys):
            if stepped_interval(left, right):
                holds.append((left.time, right.time))
                if left.value != right.value:
                    jumps.add(right.time)
            elif linear_samples and (left.out_slope or right.in_slope):
                middle = (left.time + right.time) / 2
                if abs(evaluate_curve([left, right], middle) - (left.value + right.value) / 2) > 1e-5:
                    arches.add((left.time, right.time))
    return source, holds, arches, jumps


def _unoccupied_ticks(authored, ticks):
    """Filter only generated ticks. Close source keys can encode a discontinuity."""
    for frame, time in ticks:
        tolerance = max(1e-5, 4.0 * float32_ulp(max(1.0, abs(frame))))
        index = bisect_right(authored, frame)
        if index and frame - authored[index - 1] <= tolerance:
            continue
        if index < len(authored) and authored[index] - frame <= tolerance:
            continue
        yield frame, time


def _dense_ticks(first, last, dense_rate, rate, start, reserved):
    ticks = _bounded_ticks(first * dense_rate, last * dense_rate, reserved=reserved)
    for tick in ticks:
        time = tick / dense_rate
        yield start + time * rate, time


def _import_frame_knots(source, jumps, rate, start, dense_rate, include_integer_ticks):
    _check_sample_count(len(source))
    times = sorted(source)
    first, last = times[0], times[-1]
    _validate_frame(start + first * rate)
    _validate_frame(start + last * rate)
    # Equal binary32 coordinates share one snap decision, preserving both time limits.
    authored = [_float_frame(start + t * rate) for t in times]
    frames = snap_near_integer_frames(authored, fps=rate, frame_start=start)
    grid = list(zip(frames, times, strict=True))
    if dense_rate is not None and dense_rate > 0:
        ticks = _dense_ticks(first, last, dense_rate, rate, start, len(times))
        grid.extend(_unoccupied_ticks(frames, ticks))
    if include_integer_ticks:
        ticks = _bounded_ticks(_float_frame(frames[0]), _float_frame(frames[-1]), reserved=len(grid))
        grid.extend(_unoccupied_ticks(frames, ((frame, (frame - start) / rate) for frame in ticks)))
    # Keep both time limits only when Blender cannot represent separate frames.
    knots = []
    for raw_frame, t in sorted(grid):
        frame = _float_frame(raw_frame)
        if knots and frame == knots[-1][0]:
            _, low, _, jump = knots.pop()
            knots.append((frame, low, t, jump or t in jumps))
        else:
            knots.append((frame, t, t, t in jumps))
    return knots


def _needs_pose_subdivision(
    initial, before, mid, controls, frame_span, ta, tb, dt, one, two, sample, euler_order, euler_orders
):
    split = any(
        abs((v + 3.0 * (h1 + h2) + w) / 8.0 - m) > 1e-5
        for path, values in initial.items()
        for v, (h1, h2), w, m in zip(values, controls[path], before[path], mid[path], strict=True)
    )
    if split or frame_span <= 1.5:
        return split, None, None

    # Child segments align against different references. Keep the raw poses for them.
    quarter = sample(ta + dt / 4.0)
    three_quarters = sample(tb - dt / 4.0)
    left = _align_pose(quarter.copy(), one, euler_order, euler_orders)
    right = _align_pose(three_quarters.copy(), two, euler_order, euler_orders)
    split = any(
        abs((27.0 * v + 27.0 * h1 + 9.0 * h2 + w) / 64.0 - q) > 1e-5
        or abs((v + 9.0 * h1 + 27.0 * h2 + 27.0 * w) / 64.0 - r) > 1e-5
        for path, values in initial.items()
        for v, (h1, h2), w, q, r in zip(
            values, controls[path], before[path], left[path], right[path], strict=True
        )
    )
    return split, quarter, three_quarters


def _pose_segment_fitter(sample, curves, euler_order, euler_orders):
    evaluations = 0

    def fit(
        a: float,
        b: float,
        ta: float,
        tb: float,
        initial: PoseChannels,
        end: PoseChannels,
        before: PoseChannels,
        held: bool,
        depth: int = 0,
        midpoint: PoseChannels | None = None,
    ) -> None:
        nonlocal evaluations
        evaluations += 1
        _check_sample_count(evaluations)
        dt = tb - ta
        one = _align_pose(sample(ta + dt / 3.0), initial, euler_order, euler_orders)
        tm = ta + dt / 2.0
        mid = _align_pose(sample(tm) if midpoint is None else midpoint, one, euler_order, euler_orders)
        two = _align_pose(sample(tb - dt / 3.0), mid, euler_order, euler_orders)
        _align_pose(before, two, euler_order, euler_orders)
        if end is not before:
            _align_pose(end, before, euler_order, euler_orders)
        middle = (a + b) / 2.0
        can_split = depth < 8 and _float_frame(a) < _float_frame(middle) < _float_frame(b)
        # Quaternion normalization, IK and weighted handles can make pose channels non-cubic.
        controls = {
            path: [cubic_bezier_controls(*v) for v in zip(values, one[path], two[path], before[path], strict=True)]
            for path, values in initial.items()
        }
        if can_split:
            split, quarter, three_quarters = _needs_pose_subdivision(
                initial, before, mid, controls, b - a, ta, tb, dt, one, two, sample, euler_order, euler_orders
            )
            if split:
                # Only reuse identical timestamps, even at a floating-point step boundary.
                if ta + (tm - ta) / 2.0 != ta + dt / 4.0:
                    quarter = None
                if tm + (tb - tm) / 2.0 != tb - dt / 4.0:
                    three_quarters = None
                fit(a, middle, ta, tm, initial, mid, mid, held, depth + 1, quarter)
                fit(middle, b, tm, tb, mid, end, before, held, depth + 1, three_quarters)
                return
        for path, components in curves.items():
            handles, limits, values = controls[path], before[path], end[path]
            for i, points in enumerate(components):
                _append_import_segment(points, b, handles[i], limits[i], values[i], held)

    return fit


def _sample_import_knots(knots, holds, arches, sample, euler_order, euler_orders, *, linear_samples):
    holds.sort()
    hold_index, hold_end = 0, float("-inf")
    pending_arches = iter(sorted(arches))
    arch = next(pending_arches, None)
    arch_end = float("-inf")

    # Probe both sides past the wrapping tolerance. Reversed steps change
    # immediately after the knot, while forward steps change at the knot.
    def limit(time, adjacent):
        delta = min(abs(adjacent - time) / 2, 32 * max(ulp(time), ulp(adjacent), ulp(1.0)))
        return sample(time + (delta if adjacent > time else -delta))

    first_frame, _, first_time, _ = knots[0]
    previous = sample(first_time)
    interpolation = "LINEAR" if linear_samples else "BEZIER"
    curves = {
        path: [[BezierPoint(first_frame, v, (first_frame, v), (first_frame, v), interpolation)] for v in values]
        for path, values in previous.items()
    }

    fit = _pose_segment_fitter(sample, curves, euler_order, euler_orders)
    for (a, _, ta, outgoing_jump), (b, low, tb, jump) in pairwise(knots):
        if outgoing_jump:
            after = _align_pose(limit(ta, low), previous, euler_order, euler_orders)
            if any(abs(v - w) > 1e-10 for path in previous
                   for v, w in zip(previous[path], after[path], strict=True)):
                # Preserve the exact endpoint of a reversed step or first Loop
                # period. Hold it only until the next representable guard.
                guard = _float_frame(a + _guard_step(a, b - a))
                if a < guard < b:
                    _append_linear_pose(curves, a, guard, after, previous, held=True)
                    ta += (low - ta) * (guard - a) / (b - a)
                    a, previous = guard, after
        while hold_index < len(holds) and holds[hold_index][0] <= ta:
            hold_end = max(hold_end, holds[hold_index][1])
            hold_index += 1
        end = sample(tb)
        # A finite change can also collapse onto one float32 frame. Fit to
        # the first value and guard the transition to the last value there.
        before = limit(low, ta) if jump else sample(low) if low < tb else end
        held = ta < hold_end or jump
        while arch is not None and arch[0] <= ta:
            arch_end = max(arch_end, arch[1])
            arch = next(pending_arches, None)
        if linear_samples and ta >= arch_end:
            _align_pose(before, previous, euler_order, euler_orders)
            if before is not end:
                _align_pose(end, before, euler_order, euler_orders)
            _append_linear_pose(curves, a, b, end, before, held=held)
        else:
            fit(a, b, ta, low, previous, end, before, held)
        previous = end
    return curves


def _write_import_curves(
    bag: Channelbag,
    channels: Iterable[list[Keyframe]],
    rate: float,
    start: float,
    sample: Callable[[float], PoseChannels],
    *,
    dense_rate: float | None = None,
    include_integer_ticks: bool = True,
    linear_samples: bool = False,
    euler_order: str = "XYZ",
    euler_orders: dict[str, str] | None = None,
    infinity: Infinity = CLAMPED,
    extra_times: Iterable[float] = (),
    extra_jumps: Iterable[float] = (),
) -> None:
    """Sample transformed components together, sharing each FK evaluation across the Action."""
    source, holds, arches, jumps = _import_source_intervals(
        channels,
        extra_times,
        extra_jumps,
        linear_samples=linear_samples,
    )
    if not source:
        return
    knots = _import_frame_knots(source, jumps, rate, start, dense_rate, include_integer_ticks)
    curves = _sample_import_knots(
        knots, holds, arches, sample, euler_order, euler_orders, linear_samples=linear_samples
    )
    for path, components in curves.items():
        for index, points in enumerate(components):
            curve = write_fcurve_bezier_bulk(bag, path, index, points)
            apply_curve_infinity(curve, infinity)


@dataclass(frozen=True, slots=True)
class TransformRotation:
    path: str
    euler_order: str | None


def write_pose(
    bag: Channelbag,
    channels: Sequence[list[Keyframe]],
    rate: float,
    start: float,
    sample: Callable[[float], PoseChannels],
    *,
    euler_orders: dict[str, str],
    dense_rate: float | None = None,
    include_integer_ticks: bool = True,
    linear_samples: bool = False,
    extra_times: Iterable[float] = (),
    extra_jumps: Iterable[float] = (),
    infinity: Infinity = CLAMPED,
) -> None:
    """Write synchronized pose channels while keeping cached samples reusable."""
    _write_import_curves(
        bag,
        channels,
        rate,
        start,
        lambda time: sample(time).copy(),
        dense_rate=dense_rate,
        include_integer_ticks=include_integer_ticks,
        linear_samples=linear_samples,
        euler_orders=euler_orders,
        extra_times=extra_times,
        extra_jumps=extra_jumps,
        infinity=infinity,
    )


def _euler_knots(channels):
    """Bound winding before conversion can alias every orientation probe."""
    times = set()
    for keys in channels:
        for left, right in pairwise(keys):
            if stepped_interval(left, right):
                continue
            low, high = curve_value_range([left, right])
            excursion = high - low
            if excursion > 90:
                count = ceil(excursion / 60)
                _check_sample_count(len(times) + count)
                times.update(left.time + (right.time - left.time) * i / count for i in range(1, count))
    return times


def write_transform(
    bag: Channelbag,
    sections: dict[str, tuple[KeyframeChannels, Infinity]],
    rate: float,
    start: float,
    sample: Callable[[float], PoseChannels],
    rotation: TransformRotation,
    clip_bounds: tuple[float, float],
    *,
    dense_rate: float | None = None,
    include_integer_ticks: bool = True,
    linear_samples: bool = False,
    coupled: bool = False,
    sample_path: Callable[[float, str], PoseChannels] | None = None,
    source_euler: KeyframeChannels | None = None,
    axis_modes: dict[str, tuple[Infinity | None, ...]] | None = None,
) -> None:
    """Write a transform's position, rotation and scale samples."""
    winding = _euler_knots(source_euler) if source_euler else set()
    orders = {rotation.path: rotation.euler_order} if rotation.euler_order else {}
    if (
        not axis_modes
        and (include_integer_ticks or coupled)
        and all(infinity == CLAMPED for _, infinity in sections.values())
    ):
        channels = [keys for group, _ in sections.values() for keys in group]
        write_pose(
            bag,
            channels,
            rate,
            start,
            lambda t: {p: v for p, v in sample(t).items() if p in sections},
            euler_orders=orders,
            extra_times=winding,
            dense_rate=dense_rate,
            include_integer_ticks=include_integer_ticks,
            linear_samples=linear_samples,
        )
        return
    for path, (channels, infinity) in sections.items():
        # Coordinate conversion can mix scalar axes with different Unity wrap modes or periods.
        modes = (axis_modes or {}).get(path)
        ranges = {(keys[0].time, keys[-1].time) for keys in channels if keys}
        times = winding.copy() if path == rotation.path else set()
        jumps: set[float] = set()
        if ranges and (modes or (infinity != CLAMPED and len(ranges) > 1)):
            first = min(clip_bounds[0], *(a for a, _ in ranges))
            last = max(clip_bounds[1], *(b for _, b in ranges))
            for keys, axis_mode in zip(channels, modes or (None,) * len(channels), strict=True):
                axis_times, axis_jumps = wrapped_knots((keys,), axis_mode or infinity, first, last, rate)
                times.update(axis_times)
                jumps.update(axis_jumps)
                _check_sample_count(len(times))
            infinity = CLAMPED
        _write_import_curves(
            bag,
            channels,
            rate,
            start,
            lambda time, path=path: sample_path(time, path) if sample_path else {path: sample(time)[path]},
            euler_orders=orders,
            infinity=infinity,
            extra_times=times,
            extra_jumps=jumps,
            dense_rate=dense_rate,
            include_integer_ticks=include_integer_ticks,
            linear_samples=linear_samples,
        )


def wrapped_knots(
    channels: KeyframeChannels,
    infinity: Infinity,
    first: float,
    last: float,
    rate: float,
) -> tuple[set[float], set[float]]:
    """Return the knots and discontinuities for source periods repeated within the clip."""
    times, jumps = {first, last}, set()
    for keys in channels:
        if len(keys) < 2 or (span := keys[-1].time - keys[0].time) <= 0:
            continue
        a, b = keys[0].time, keys[-1].time
        steps = {
            right.time for left, right in pairwise(keys)
            if stepped_interval(left, right) and left.value != right.value
        }
        for mode, low, high in (
            (infinity[0], (first - b) / span, -1),
            (infinity[1], 1, (last - a) / span),
        ):
            if mode not in CYCLE_INFINITY and mode not in PING_PONG_INFINITY:
                continue
            cycles = _bounded_ticks(low, high)
            _check_sample_count(len(times) + len(cycles) * len(keys))
            for cycle in cycles:
                mirror = mode in PING_PONG_INFINITY and cycle % 2
                for key in keys:
                    time = a + (b - key.time if mirror else key.time - a) + cycle * span
                    if first <= time <= last:
                        times.add(time)
                        if key.time in steps:
                            jumps.add(time)
                boundary = a + cycle * span
                if mode in CYCLE_INFINITY and keys[0].value != keys[-1].value:
                    if first <= boundary <= last:
                        jumps.add(boundary)
        if infinity[0] in CYCLE_INFINITY and keys[0].value != keys[-1].value:
            jumps.add(a)
    return times, jumps


def write_scalar(
    bag: Channelbag,
    path: str,
    index: int,
    keys: list[Keyframe],
    rate: float,
    start: float,
    infinity: Infinity,
    *,
    scale: float = 1.0,
    offset: float = 0.0,
    dense_rate: float | None = None,
) -> None:
    if dense_rate and dense_rate > 0:
        times = {k.time for k in keys}
        frames = snap_near_integer_frames([start + k.time * rate for k in keys], fps=rate, frame_start=start)
        ticks = _dense_ticks(keys[0].time, keys[-1].time, dense_rate, rate, start, len(keys))
        times.update(time for _, time in _unoccupied_ticks(frames, ticks))
        keys = align_keys(keys, sorted(times), *infinity)
    points = unity_keyframes_to_blender_bezier(keys, rate, start, scale)
    if offset:
        for point in points:
            point.value += offset
            point.handle_left = point.handle_left[0], point.handle_left[1] + offset
            point.handle_right = point.handle_right[0], point.handle_right[1] + offset
    curve = write_fcurve_bezier_bulk(bag, path, index, points)
    apply_curve_infinity(curve, infinity)


def write_shape(
    bag: Channelbag, path: str, track: FloatTrack, rate: float, start: float, *, dense_rate: float | None = None
) -> None:
    write_scalar(
        bag,
        path,
        0,
        track.keyframes,
        rate,
        start,
        (track.pre_infinity, track.post_infinity),
        scale=BLENDSHAPE_FROM_UNITY,
        dense_rate=dense_rate,
    )


def target_rotation_channel(mode: str) -> tuple[str, str]:
    if mode == "QUATERNION":
        return "rotation_quaternion", "XYZ"
    if mode == "AXIS_ANGLE":
        return "rotation_axis_angle", "XYZ"
    return "rotation_euler", mode


def rotation_from_quat(orientation: Quat, channel: str, euler_mode: str) -> tuple[float, ...]:
    if channel == "rotation_quaternion":
        return orientation
    q = Quaternion(orientation)
    if channel == "rotation_axis_angle":
        axis, angle = q.to_axis_angle()
        return angle, axis.x, axis.y, axis.z
    return tuple(q.to_euler(euler_mode))
