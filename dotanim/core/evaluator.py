# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Evaluate Unity scalar animation curves without Blender."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil, copysign, isfinite, isinf, sqrt, ulp
from operator import attrgetter

from .ir import AnimClipIR, Keyframe
from .math_utils import (
    ensure_quat_continuity,
    key_weight,
    quat_dot,
    quat_normalize,
    unity_handle,
)

_key_time = attrgetter("time")

# Unity 6000.6.11f1 AnimationCurve serialization and out-of-range Evaluate.
# Default (3) repeats. Keep the historical mirror for noncanonical 4, which
# reports ClampForever but repeats in the same probe.
PING_PONG = 0
LOOP = 1
CONSTANT_INFINITY = 2
CYCLE_INFINITY = frozenset({LOOP, 3})
PING_PONG_INFINITY = frozenset({PING_PONG, 4})
_PERIODIC = CYCLE_INFINITY | PING_PONG_INFINITY


def stepped_interval(left: Keyframe, right: Keyframe) -> bool:
    """Unity holds the left value if either tangent facing the interval is infinite."""
    return isinf(left.out_slope) or isinf(right.in_slope)


def _bezier(first: float, second: float, third: float, fourth: float, parameter: float) -> float:
    other = 1 - parameter
    return (
        other**3 * first + 3 * other**2 * parameter * second + 3 * other * parameter**2 * third + parameter**3 * fourth
    )


def _bezier_extrema(controls: tuple[float, float, float, float]) -> Iterator[float]:
    # Divide the derivative by three and solve it in the unit interval.
    steps = tuple(right - left for left, right in pairwise(controls))
    scale = max(map(abs, steps))
    if not scale or not all(map(isfinite, steps)):
        return
    first, middle, last = (step / scale for step in steps)
    a, b, c = first - 2 * middle + last, 2 * (middle - first), first
    if a == 0:
        roots = (-c / b,) if b else ()
    else:
        discriminant = b * b - 4 * a * c
        if discriminant < 0:
            return
        # Compute the second root from the product to avoid cancellation.
        q = -0.5 * (b + copysign(sqrt(discriminant), b))
        roots = (q / a, c / q) if q else (0.0,)
    for parameter in roots:
        if 0 < parameter < 1:
            yield _bezier(*controls, parameter)


def curve_value_range(keyframes: list[Keyframe]) -> tuple[float, float]:
    """Return the extrema of a nonempty Unity curve, including tangent overshoot."""
    low = high = keyframes[0].value
    for left, right in pairwise(keyframes):
        low, high = min(low, right.value), max(high, right.value)
        span = right.time - left.time
        if span <= 0 or not all(map(isfinite, (span, left.out_slope, right.in_slope))):
            continue
        # Unweighted Hermite is the Bezier segment with one-third handle widths.
        controls = (
            left.value,
            left.value + span * key_weight(left, 2) * left.out_slope,
            right.value - span * key_weight(right, 1) * right.in_slope,
            right.value,
        )
        for value in _bezier_extrema(controls):
            low, high = min(low, value), max(high, value)
    return low, high


def bezier_parameter(time: float, outgoing: float, incoming: float) -> float:
    """Invert normalized time on a cubic Bézier with time controls (0, outgoing, incoming, 1).

    All inputs lie in [0, 1]. For Unity keys, incoming is one minus the right key's in-weight.
    """
    low, high, parameter = 0.0, 1.0, time
    for _ in range(48):
        error = _bezier(0, outgoing, incoming, 1, parameter) - time
        if error == 0.0:
            break
        if error < 0:
            low = parameter
        else:
            high = parameter
        other = 1 - parameter
        derivative = 3 * (
            other**2 * outgoing + 2 * other * parameter * (incoming - outgoing) + parameter**2 * (1 - incoming)
        )
        candidate = parameter - error / derivative if derivative > 1e-12 else low
        if derivative > 1e-12 and candidate == parameter:
            break
        parameter = candidate if low < candidate < high else (low + high) / 2
    return parameter


def _wrap_time(time: float, start: float, stop: float, mode: int) -> float:
    span = stop - start
    if mode in CYCLE_INFINITY:
        offset = (time - start) % span
        tol = 8 * max(ulp(time), ulp(start), ulp(stop), ulp(span))
        if min(offset, span - offset) <= tol:
            return start
        return min(stop, start + offset)
    if mode in PING_PONG_INFINITY:
        offset = (time - start) % (2 * span)
        reflected = start + min(offset, 2 * span - offset)
        return min(stop, max(start, reflected))
    return min(max(time, start), stop)


def curve_sample_time(time: float, first: float, last: float, pre_infinity: int, post_infinity: int) -> float:
    """Wrap exterior times only. DotAnim samples the authored last key even for loops."""
    if first == last:
        return last
    if time < first:
        return _wrap_time(time, first, last, pre_infinity)
    if time > last:
        return _wrap_time(time, first, last, post_infinity)
    return time


def evaluate_curve(
    keyframes: list[Keyframe],
    time: float,
    pre_infinity: int = CONSTANT_INFINITY,
    post_infinity: int = CONSTANT_INFINITY,
) -> float:
    """Evaluate sorted Unity keys with clamp, loop, or ping-pong extrapolation."""
    if not keyframes:
        return 0.0
    first, last = keyframes[0], keyframes[-1]
    time = curve_sample_time(time, first.time, last.time, pre_infinity, post_infinity)
    if time == last.time:
        return last.value

    index = bisect_right(keyframes, time, key=_key_time)
    if index >= len(keyframes):
        return last.value
    return _interval_value(keyframes[index - 1], keyframes[index], time)


def _interval_value(left: Keyframe, right: Keyframe, time: float) -> float:
    if time == left.time or stepped_interval(left, right):
        return left.value
    span = right.time - left.time
    fraction = (time - left.time) / span
    if not (left.weighted_mode & 2 or right.weighted_mode & 1):
        squared = fraction * fraction
        cubed = squared * fraction
        return (
            (2 * cubed - 3 * squared + 1) * left.value
            + (cubed - 2 * squared + fraction) * span * left.out_slope
            + (3 * squared - 2 * cubed) * right.value
            + (cubed - squared) * span * right.in_slope
        )

    outgoing = key_weight(left, 2)
    incoming = key_weight(right, 1)
    parameter = bezier_parameter(fraction, outgoing, 1 - incoming)
    return _bezier(
        left.value,
        left.value + span * outgoing * left.out_slope,
        right.value - span * incoming * right.in_slope,
        right.value,
        parameter,
    )


def prepare_curve_evaluator(
    keys: list[Keyframe], pre_infinity: int = CONSTANT_INFINITY, post_infinity: int = CONSTANT_INFINITY,
) -> Callable[[float], float]:
    """Keep a right-biased cursor for successive probes of a fixed curve."""
    if not keys:
        return lambda time: 0.0
    first, last = keys[0].time, keys[-1].time
    if first == last:
        value = keys[-1].value
        return lambda time: value
    index = 1
    left, right = keys[0], keys[1]

    def sample(time: float) -> float:
        nonlocal index, left, right
        if time < first:
            time = _wrap_time(time, first, last, pre_infinity)
        elif time > last:
            time = _wrap_time(time, first, last, post_infinity)
        if not time < last:  # Like bisect_right, NaN falls past the last key.
            return keys[-1].value
        # Adaptive probes revisit the preceding interval. Large backwards
        # jumps (including loop boundaries) can seek directly to a new run.
        if time < left.time:
            index -= 1
            if time < keys[index - 1].time:
                index = bisect_right(keys, time, hi=index, key=_key_time)
            left, right = keys[index - 1], keys[index]
        elif time >= right.time:
            index += 1
            while keys[index].time <= time:
                index += 1
            left, right = keys[index - 1], keys[index]
        if time == left.time:
            return left.value
        return _interval_value(left, right, time)

    return sample


def evaluate_curve_at_times(
    keys: list[Keyframe], times: Iterable[float], *, pre_infinity: int = CONSTANT_INFINITY,
    post_infinity: int = CONSTANT_INFINITY,
) -> list[float]:
    """Evaluate in input order with a linear scan on sorted, in-range times."""
    sample = prepare_curve_evaluator(keys, pre_infinity, post_infinity)
    return [sample(time) for time in times]


def _alignment_time(time, delta, first, last, pre, post):
    """Map one side of a knot to its source time and playback direction."""
    if time < first or (time == first and delta < 0):
        mode = pre
    elif time > last or (time == last and delta > 0):
        mode = post
    else:
        return time, 1
    wrapped = _wrap_time(time, first, last, mode)
    if mode in CYCLE_INFINITY:
        # The incoming side of a loop seam belongs to the previous period.
        return (last if wrapped == first and delta < 0 else wrapped), 1
    if mode in PING_PONG_INFINITY:
        # Rounding a fractional period can put the modulo and the wrapped
        # time on opposite sides of a turn. Choose the inward segment there.
        span = last - first
        tol = 8 * max(ulp(time), ulp(first), ulp(last), ulp(span))
        if wrapped - first <= tol:
            return first, 1 if delta > 0 else -1
        if last - wrapped <= tol:
            return last, -1 if delta > 0 else 1
        return wrapped, -1 if (time - first) % (2 * span) > span else 1
    return wrapped, 0


def _aligned_handle(keys, times, time, neighbor, pre, post):
    delta = neighbor - time
    original = time
    time, direction = _alignment_time(time, delta, times[0], times[-1], pre, post)
    if not direction or not delta:
        return 1 / 3, 0.0
    if original < times[0] or original > times[-1]:
        # A projected knot may wrap a few ULPs to the wrong side of a split
        # tangent. Select its incoming and outgoing segments independently.
        index = bisect_left(times, time)
        tolerance = 8 * max(ulp(original), ulp(times[0]), ulp(times[-1]), ulp(times[-1] - times[0]))
        for candidate in (index, index - 1):
            if 0 < candidate < len(times) - 1 and abs(times[candidate] - time) <= tolerance:
                time = times[candidate]
                break
    forward = delta * direction > 0
    index = bisect_right(times, time) if forward else bisect_left(times, time)
    left, right = keys[index - 1], keys[index]
    if stepped_interval(left, right):
        return 1 / 3, float("inf")

    span = right.time - left.time
    fraction = (time - left.time) / span
    outgoing, incoming = key_weight(left, 2), key_weight(right, 1)
    if outgoing == incoming == 1 / 3:
        # Hermite subdivision preserves the one-third handle widths exactly.
        slope = (
            6 * fraction * (1 - fraction) * (right.value - left.value) / span
            + (1 - fraction) * (1 - 3 * fraction) * left.out_slope
            + fraction * (3 * fraction - 2) * right.in_slope
        )
        return 1 / 3, direction * slope

    # A subcurve's endpoint handle is one third of the derivative times
    # its parameter span. Use local coordinates to avoid large time offsets.
    u = bezier_parameter(fraction, outgoing, 1 - incoming)
    other = fraction + direction * delta / span
    v = bezier_parameter(min(1.0, max(0.0, other)), outgoing, 1 - incoming)
    width = abs(v - u)
    a, b, c = (1 - u)**2, 2 * u * (1 - u), u**2
    dx = span * (a * outgoing + b * (1 - incoming - outgoing) + c * incoming)
    rise = span * outgoing * left.out_slope
    fall = span * incoming * right.in_slope
    dy = a * rise + b * (right.value - left.value - rise - fall) + c * fall
    weight, slope = unity_handle(dx * width, direction * dy * width, abs(delta))
    # A sparse target interval may span several source segments. Only its
    # endpoint derivative is defined by this segment in that case.
    if other < -1e-12 or other > 1 + 1e-12 or abs(weight - 1 / 3) < 1e-12:
        weight = 1 / 3
    return weight, slope


def align_keys(keys: list[Keyframe], times: list[float], pre: int, post: int) -> list[Keyframe]:
    """Subdivide weighted cubic segments at the requested ordered knot times."""
    key_times = [key.time for key in keys]
    if key_times == times:
        return list(keys)
    if not keys or key_times[0] == key_times[-1]:
        return [Keyframe(time, keys[-1].value if keys else 0.0) for time in times]
    result = []
    for time in times:
        index = bisect_right(key_times, time)
        if index and key_times[index - 1] == time:
            result.append(replace(keys[index - 1]))
        else:
            result.append(Keyframe(time, evaluate_curve(keys, time, pre, post)))
    for start, stop in pairwise(result):
        index = bisect_right(key_times, start.time)
        if 0 < index < len(keys) and key_times[index - 1] == start.time and key_times[index] == stop.time:
            continue
        start.out_weight, start.out_slope = _aligned_handle(keys, key_times, start.time, stop.time, pre, post)
        stop.in_weight, stop.in_slope = _aligned_handle(keys, key_times, stop.time, start.time, pre, post)
        start.weighted_mode = (start.weighted_mode & ~2) | (2 if start.out_weight != 1 / 3 else 0)
        stop.weighted_mode = (stop.weighted_mode & ~1) | (1 if stop.in_weight != 1 / 3 else 0)
    return result


def _packed_rotation_knots(channels) -> bool:
    if not channels or len(channels) != 4 or not channels[0]:
        return False
    first = channels[0]
    return all(
        len(keys) == len(first) and all(a.time == b.time for a, b in zip(first, keys, strict=True))
        for keys in channels[1:]
    )


@dataclass(frozen=True, slots=True)
class DecompilerSlopeReport:
    partial_rotation_holds: int = 0
    constant_vector_sentinels: int = 0
    initial_key_sentinels: int = 0
    affected_tracks: int = 0
    has_unicode_infinity: bool = False
    affected_rotation_tracks: int = 0

    @property
    def has_false_holds(self) -> bool:
        return self.partial_rotation_holds > 0 or self.constant_vector_sentinels > 0


def _sentinel_intervals(channels, *, rotation: bool) -> Iterator[tuple[int, tuple[int, ...]]]:
    """Yield the right knot and axes to clear, grouping packed holds into one event."""
    if rotation and not _packed_rotation_knots(channels):
        return
    for axis, keys in enumerate(channels):
        if keys and isinf(keys[0].in_slope) and isfinite(keys[0].out_slope):
            yield 0, (axis,)
        if not rotation:
            for index, (left, right) in enumerate(pairwise(keys), 1):
                if isinf(right.in_slope) and abs(left.out_slope) <= 1e-6 and abs(left.value - right.value) <= 1e-6:
                    yield index, (axis,)
    if not rotation:
        return

    for index, (left, right) in enumerate(pairwise(zip(*channels, strict=True)), 1):
        axes = tuple(i for i, key in enumerate(right) if isinf(key.in_slope))
        if not axes or len(axes) == 4 or not all(isfinite(key.out_slope) for key in left):
            continue
        if not all(abs(left[i].out_slope) <= 1e-6 and abs(left[i].value - right[i].value) <= 1e-6 for i in axes):
            continue
        if any(abs(left[i].value - right[i].value) > 1e-5 for i in range(4) if i not in axes):
            yield index, axes


def _decompiler_slopes(clip: AnimClipIR, *, repair: bool) -> tuple[AnimClipIR, DecompilerSlopeReport]:
    rotations = vectors = initial = affected = rotation_tracks = 0
    tracks = clip.transform_tracks
    for track_index, track in enumerate(clip.transform_tracks):
        changes = {}
        matched = False
        previous_rotations = rotations
        for field in ("rotation", "position", "euler", "scale"):
            channels = getattr(track, field)
            if not channels:
                continue
            rotation = field == "rotation"
            for index, axes in _sentinel_intervals(channels, rotation=rotation):
                matched = True
                if index == 0:
                    initial += 1
                elif rotation:
                    rotations += 1
                else:
                    vectors += 1
                if repair:
                    if field not in changes:
                        changes[field] = tuple(keys.copy() for keys in channels)
                    for axis in axes:
                        changes[field][axis][index] = replace(channels[axis][index], in_slope=0.0)
        if rotations > previous_rotations:
            rotation_tracks += 1
        if matched:
            affected += 1
        if changes:
            if tracks is clip.transform_tracks:
                tracks = tracks.copy()
            tracks[track_index] = replace(track, **changes)
    floats = clip.float_tracks
    for track_index, track in enumerate(clip.float_tracks):
        keys = track.keyframes
        matched = False
        for index, _ in _sentinel_intervals((keys,), rotation=False):
            if index == 0:
                initial += 1
            else:
                vectors += 1
            if repair:
                if not matched:
                    keys = keys.copy()
                keys[index] = replace(keys[index], in_slope=0.0)
            matched = True
        if matched:
            affected += 1
            if repair:
                if floats is clip.float_tracks:
                    floats = floats.copy()
                floats[track_index] = replace(track, keyframes=keys)
    if tracks is not clip.transform_tracks or floats is not clip.float_tracks:
        clip = replace(clip, transform_tracks=tracks, float_tracks=floats)
    return clip, DecompilerSlopeReport(rotations, vectors, initial, affected, clip.has_unicode_infinity, rotation_tracks)


def inspect_decompiler_sentinel_slopes(clip: AnimClipIR) -> DecompilerSlopeReport:
    """Count candidate decompiler sentinels without changing the authored curves."""
    return _decompiler_slopes(clip, repair=False)[1]


def sanitize_decompiler_sentinel_slopes(clip: AnimClipIR) -> tuple[AnimClipIR, DecompilerSlopeReport]:
    """Clear only matched incoming tangents, copying affected curves on write."""
    return _decompiler_slopes(clip, repair=True)


def packed_rotation_samples(channels):
    """Derive sampling-only curves for Unity's packed XYZW interval holds.

    Check authored times before sign alignment can subdivide staggered axes.
    Keep the original keys for serialization, including signed tangents and weights.
    """
    if not _packed_rotation_knots(channels) or len(channels[0]) < 2:
        return channels
    result = channels
    for index, (left, right) in enumerate(pairwise(zip(*channels, strict=True))):
        steps = [stepped_interval(a, b) for a, b in zip(left, right, strict=True)]
        if not any(steps) or all(steps):
            continue
        if result is channels:
            result = tuple(list(keys) for keys in channels)
        for keys, stepped in zip(result, steps, strict=True):
            if not stepped:
                keys[index] = replace(keys[index], out_slope=float("inf"))
    return result


def _repeated_axis_knots(keys, times, pre, post):
    """Project the interior knots, turns and one-sided jumps of each exterior period."""
    first, last = keys[0].time, keys[-1].time
    span = last - first
    grid = set(times)
    jumps = set()
    repeated_values = {}
    for mode, direction, extent in ((pre, -1, first - times[0]), (post, 1, times[-1] - last)):
        if mode not in _PERIODIC or extent <= 0:
            continue
        periods = extent / span
        if not isfinite(periods) or ceil(periods) * len(keys) > 100_000:
            raise ValueError("Quaternion alignment exceeds the periodic sampling limit")
        loop_jump = mode in CYCLE_INFINITY and keys[0].value != keys[-1].value
        if loop_jump:
            jumps.add((last, 1) if direction > 0 else (first, -1))
        for cycle in range(1, ceil(periods) + 1):
            reverse = mode in PING_PONG_INFINITY and cycle % 2
            boundary = last + cycle * span if direction > 0 else first - cycle * span
            boundary = min(times[-1], max(times[0], boundary))
            grid.add(boundary)
            if loop_jump and _wrap_time(boundary, first, last, mode) == first:
                jumps.add((boundary, -1))
            base = last + (cycle - 1) * span if direction > 0 else first - cycle * span
            for previous, key in pairwise(keys):
                time = base + (last - key.time if reverse else key.time - first)
                if not times[0] <= time <= times[-1]:
                    continue
                if key.time != last:
                    grid.add(time)
                    repeated_values[time] = key.value
                if reverse and stepped_interval(previous, key):
                    jumps.add((time, 1))
    return grid, jumps, repeated_values


def _periodic_quaternion_axis(keys, times, pre, post, flips):
    first, last = keys[0].time, keys[-1].time
    span = last - first
    if span <= 0 or (times[0] == first and times[-1] == last):
        return align_keys(keys, times, pre, post), flips

    # Both endpoints define the period, even for one-sided wrapping. A common
    # sign lets the sampler repeat the original segments and their exact jumps.
    # A clamped zero needs no sign correction outside the authored range.
    start = bisect_left(times, first) if pre not in _PERIODIC and not keys[0].value else 0
    stop = bisect_right(times, last) if post not in _PERIODIC and not keys[-1].value else len(times)
    if all((time in flips) == (first in flips) for time in times[start:stop]):
        native = times[bisect_left(times, first):bisect_right(times, last)]
        return align_keys(keys, native, pre, post), flips

    # A different hemisphere on another pass needs distinct knots.
    grid, jumps, repeated_values = _repeated_axis_knots(keys, times, pre, post)
    guards = set()
    for seam, side in jumps:
        # Move past the eight-ULP snap in _wrap_time. Only the authored last
        # knot belongs to the outgoing period's end instead of the next start.
        guard = seam + side * 16 * max(ulp(seam), ulp(first), ulp(last), ulp(span))
        if times[0] <= guard <= times[-1]:
            grid.update((seam, guard))
            guards.add(min(seam, guard))
    aligned = align_keys(keys, sorted(grid), pre, post)
    for key in aligned:
        if key.time in repeated_values:
            key.value = repeated_values[key.time]
        if key.time in guards:
            key.out_slope = float("inf")
    signs = {time for time in grid if times[bisect_right(times, time) - 1] in flips}
    return aligned, signs


def _quaternion_knots(channels, modes, times):
    samplers = [
        prepare_curve_evaluator(keys, pre, post) if keys else None
        for keys, (pre, post) in zip(channels, modes, strict=True)
    ]
    for time in times:
        yield time, tuple(sample(time) if sample else float(i == 3) for i, sample in enumerate(samplers))


def align_quaternion_keys(channels, infinity=None):
    """Choose signs at authored knots before interpolating the component curves."""
    modes = infinity or [(CONSTANT_INFINITY, CONSTANT_INFINITY)] * 4
    # Duplicate knots need the ordinary right-biased sampler, even on identical axes.
    common = _packed_rotation_knots(channels) and all(a.time < b.time for a, b in pairwise(channels[0]))
    if common:
        knots = ((x.time, (x.value, y.value, z.value, w.value)) for x, y, z, w in zip(*channels, strict=True))
    else:
        times = sorted({key.time for keys in channels for key in keys})
        knots = _quaternion_knots(channels, modes, times)
    flips = set()
    zero_knots = set()
    previous = None
    for time, values in knots:
        # Staggered components can give a zero vector between antipodal source
        # keys. Only an actual orientation can establish a hemisphere.
        if not any(values):
            zero_knots.add(time)
            continue
        if previous is not None and quat_dot(previous, values) < 0:
            values = tuple(-value for value in values)
            flips.add(time)
        previous = values
    if not flips:
        return channels
    aligned = []
    for i, (keys, (pre, post)) in enumerate(zip(channels, modes, strict=True)):
        target_times = None if common else times
        if zero_knots and not common:
            # Keep authored zero keys but do not introduce an artificial zero quaternion.
            authored = {key.time for key in keys}
            target_times = [time for time in times if time not in zero_knots or time in authored]
        signs = flips
        if common:
            subdivided = keys
        elif not keys:
            subdivided = [Keyframe(time, float(i == 3)) for time in target_times]
        elif len(keys) > 1 and (pre in _PERIODIC or post in _PERIODIC):
            subdivided, signs = _periodic_quaternion_axis(keys, target_times, pre, post, flips)
        else:
            subdivided = align_keys(keys, target_times, pre, post)
        aligned.append(
            [
                Keyframe(
                    key.time, -key.value, -key.in_slope, -key.out_slope, key.tangent_mode,
                    key.weighted_mode, key.in_weight, key.out_weight,
                )
                if key.time in signs
                else key
                for key in subdivided
            ]
        )
    return tuple(aligned)


def evaluate_quaternion_channels(channels, times):
    """Evaluate four XYZW curves together, returning continuous unit XYZW samples."""
    modes = [(pre, post) for _, pre, post in channels]
    curves = align_quaternion_keys([keys for keys, _, _ in channels], modes)
    samplers = [
        prepare_curve_evaluator(keys, pre, post) if keys else None
        for keys, (pre, post) in zip(curves, modes, strict=True)
    ]
    samples = []
    for time in times:
        x, y, z, w = (sample(time) if sample else float(i == 3) for i, sample in enumerate(samplers))
        samples.append(quat_normalize((w, x, y, z)))
    return [(x, y, z, w) for w, x, y, z in ensure_quat_continuity(samples)]
