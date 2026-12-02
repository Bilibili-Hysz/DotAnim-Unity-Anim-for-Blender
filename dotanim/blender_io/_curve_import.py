# SPDX-License-Identifier: GPL-3.0-or-later
"""Write exact imported pose curves and shared sampled Action channels."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, floor, isfinite, nextafter
from struct import pack, unpack

import bpy
from mathutils import Euler, Quaternion

from ..core.evaluator import CYCLE_INFINITY, PING_PONG_INFINITY, stepped_interval
from ..core.diagnostics import Message
from ..core.ir import AnimClipIR, FloatTrack, Keyframe, iter_keyframe_channels
from ..core.math_utils import (
    BezierPoint,
    Quat,
    split_bezier,
    cubic_bezier_controls,
    quat_dot,
    unity_keyframes_to_blender_bezier,
)
from ._clip_metadata import BLENDSHAPE_FROM_UNITY
from ._curve_infinity import CLAMPED, Infinity, apply_curve_infinity
from ..platform.action_io import write_fcurve_bezier_bulk

KeyframeChannels = tuple[list[Keyframe], ...]
_MAX_IMPORT_SAMPLES = 100_000
_MAX_FLOAT_FRAME = float.fromhex('0x1.fffffep127')


def _validate_frame(frame: float) -> None:
    if not isfinite(frame) or abs(frame) > _MAX_FLOAT_FRAME:
        raise ValueError(Message('Animation timing is outside the supported Blender frame range'))


def validate_import_timing(clip: AnimClipIR, rate: float, start: float) -> None:
    for field, value in (
        ('sample_rate', clip.sample_rate), ('start_time', clip.settings.start_time),
        ('stop_time', clip.settings.stop_time), ('frame_start', start),
    ):
        if not isfinite(value):
            raise ValueError(Message('Animation timing must be finite ({field})', field=field))
    _validate_frame(start + clip.settings.start_time * rate)
    _validate_frame(start + clip.settings.stop_time * rate)
    for keys in iter_keyframe_channels(clip):
        for key in keys:
            if not isfinite(key.time):
                raise ValueError(Message('Animation timing must be finite ({field})', field='time'))
            if not isfinite(key.value):
                raise ValueError(Message('Animation keyframe values must be finite'))
            _validate_frame(start + key.time * rate)


def _check_sample_count(count: int) -> None:
    if count > _MAX_IMPORT_SAMPLES:
        raise ValueError(Message('Animation import exceeds the sampling limit ({count} samples)',
                                 count=_MAX_IMPORT_SAMPLES))


def _bounded_ticks(first: float, last: float, *, reserved: int = 0) -> range:
    """Build an integer sampling range only after checking its size."""
    if not (isfinite(first) and isfinite(last)):
        raise ValueError(Message('Animation timing is outside the supported Blender frame range'))
    start, stop = ceil(first), floor(last) + 1
    _check_sample_count(reserved + max(0, stop - start))
    return range(start, stop)


def _float_frame(frame: float) -> float:
    return unpack("f", pack("f", frame))[0]


PoseChannels = dict[str, tuple[float, ...]]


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
    right = BezierPoint(b, value, (b, value), (b, value))
    if held and max(abs(x - left.value) for x in (h1, h2, before)) < 1e-12:
        left.interpolation = 'CONSTANT'
    elif abs(before - value) > 1e-10:
        # One component contains smooth motion AND a jump. Keep the cubic up
        # to a guard key, then hold for the last fraction of a Blender frame.
        guard = _float_frame(b - min(0.0005, (b - a) / 4.0))
        if a < guard < b:
            controls = ((a, left.value), (a + width, h1), (b - width, h2), (b, before))
            segment, _ = split_bezier(controls, (guard - a) / (b - a))
            left.handle_right = segment[1]
            points.append(BezierPoint(guard, segment[3][1], segment[2], segment[3], 'CONSTANT'))
        else:
            left.interpolation = 'CONSTANT'
    else:
        left.handle_right = (a + width, h1)
        right.handle_left = (b - width, h2)
    points.append(right)


def _align_pose(
    pose: PoseChannels, reference: PoseChannels, euler_order: str, euler_orders: dict[str, str] | None
) -> PoseChannels:
    for path, values in pose.items():
        if path.endswith('rotation_quaternion') and quat_dot(reference[path], values) < 0.0:
            pose[path] = tuple(-v for v in values)
        elif path.endswith('rotation_euler'):
            ref = reference[path]
            if max(abs(a - b) for a, b in zip(values, ref, strict=True)) > 1.5:
                order = euler_orders.get(path, euler_order) if euler_orders else euler_order
                pose[path] = tuple(
                    Euler(values, order).to_quaternion().to_euler(order, Euler(ref, order))
                )
    return pose


def _write_import_curves(
    bag: bpy.types.ActionChannelbag,
    channels: Iterable[list[Keyframe]],
    rate: float,
    start: float,
    sample: Callable[[float], PoseChannels],
    *,
    dense_rate: float | None = None,
    euler_order: str = 'XYZ',
    euler_orders: dict[str, str] | None = None,
    infinity: Infinity = CLAMPED,
    extra_times: Iterable[float] = (),
    extra_jumps: Iterable[float] = (),
) -> None:
    """Fit transformed components together, sharing each FK evaluation across the Action."""
    # Sample Unity Hermite curves in pose space and subdivide each Bezier fit to tolerance.
    source = set(extra_times)
    holds = []
    jumps = set(extra_jumps)
    for keys in channels:
        source.update(key.time for key in keys)
        for left, right in pairwise(keys):
            if stepped_interval(left, right):
                holds.append((left.time, right.time))
                if left.value != right.value:
                    jumps.add(right.time)
    if not source:
        return
    _check_sample_count(len(source))
    first, last = min(source), max(source)
    if dense_rate is not None and dense_rate > 0:
        ticks = _bounded_ticks(first * dense_rate, last * dense_rate, reserved=len(source))
        source.update(tick / dense_rate for tick in ticks)
    _validate_frame(start + first * rate)
    _validate_frame(start + last * rate)
    frames = {_float_frame(start + t * rate) for t in source}
    grid = [(start + t * rate, t) for t in source]
    grid.extend(
        (frame, (frame - start) / rate)
        for frame in _bounded_ticks(min(frames), max(frames), reserved=len(grid))
    )
    # A serialized n/fps and an integer frame can coincide at Blender's
    # precision. Keep both sides of merged source knots for exact jump limits.
    knots = []
    for raw_frame, t in sorted(grid):
        frame = _float_frame(raw_frame)
        if knots and frame - knots[-1][0] <= max(1e-5, abs(frame) * 1e-7):
            prev, low, _, jump = knots.pop()
            knots.append((frame if frame.is_integer() else prev, low, t, jump or t in jumps))
        else:
            knots.append((frame, t, t, t in jumps))
    holds.sort()
    hold_index, hold_end = 0, float('-inf')
    first_frame, _, first_time, _ = knots[0]
    previous = sample(first_time)
    evaluations = 0
    curves = {
        path: [[BezierPoint(first_frame, v, (first_frame, v), (first_frame, v))] for v in values]
        for path, values in previous.items()
    }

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
    ) -> None:
        nonlocal evaluations
        evaluations += 1
        _check_sample_count(evaluations)
        dt = tb - ta
        one = _align_pose(sample(ta + dt / 3.0), initial, euler_order, euler_orders)
        mid = _align_pose(sample(ta + dt / 2.0), one, euler_order, euler_orders)
        two = _align_pose(sample(tb - dt / 3.0), mid, euler_order, euler_orders)
        _align_pose(before, two, euler_order, euler_orders)
        _align_pose(end, before, euler_order, euler_orders)
        quarter = _align_pose(sample(ta + dt / 4.0), one, euler_order, euler_orders)
        # Quaternion normalization, IK and weighted Unity handles can turn a
        # scalar cubic into a non-cubic pose channel. Refine such intervals.
        controls = {}
        for path, values in initial.items():
            controls[path] = [
                cubic_bezier_controls(*v)
                for v in zip(values, one[path], two[path], before[path], strict=True)
            ]
            if depth < 8 and any(
                abs((v + 3.0 * (h1 + h2) + w) / 8.0 - m) > 1e-5
                or abs((27.0 * v + 27.0 * h1 + 9.0 * h2 + w) / 64.0 - q) > 1e-5
                for v, (h1, h2), w, m, q in zip(
                    values, controls[path], before[path], mid[path], quarter[path], strict=True
                )
            ):
                middle = (a + b) / 2.0
                tm = ta + dt / 2.0
                fit(a, middle, ta, tm, initial, mid, mid, held, depth + 1)
                fit(middle, b, tm, tb, mid, end, before, held, depth + 1)
                return
        for path, components in curves.items():
            for i, points in enumerate(components):
                _append_import_segment(points, b, controls[path][i], before[path][i], end[path][i], held)

    for (a, _, ta, _), (b, low, tb, jump) in pairwise(knots):
        while hold_index < len(holds) and holds[hold_index][0] <= ta:
            hold_end = max(hold_end, holds[hold_index][1])
            hold_index += 1
        end = sample(tb)
        before = sample(nextafter(low, ta)) if jump else end
        fit(a, b, ta, low, previous, end, before, ta < hold_end)
        previous = end
    for path, components in curves.items():
        for index, points in enumerate(components):
            curve = write_fcurve_bezier_bulk(bag, path, index, points)
            apply_curve_infinity(curve, infinity)


@dataclass(frozen=True, slots=True)
class TransformRotation:
    path: str
    euler_order: str | None


def write_pose(
    bag: bpy.types.ActionChannelbag,
    channels: Sequence[list[Keyframe]],
    rate: float,
    start: float,
    sample: Callable[[float], PoseChannels],
    *,
    euler_orders: dict[str, str],
    dense_rate: float | None = None,
) -> None:
    """Fit synchronized pose channels while keeping cached samples reusable."""
    _write_import_curves(
        bag,
        channels,
        rate,
        start,
        lambda time: sample(time).copy(),
        dense_rate=dense_rate,
        euler_orders=euler_orders,
    )


def write_transform(
    bag: bpy.types.ActionChannelbag,
    sections: dict[str, tuple[KeyframeChannels, Infinity]],
    rate: float,
    start: float,
    sample: Callable[[float], PoseChannels],
    rotation: TransformRotation,
    clip_bounds: tuple[float, float],
) -> None:
    """Write a transform's position, rotation and scale samples."""
    orders = {rotation.path: rotation.euler_order} if rotation.euler_order else {}
    if all(infinity == CLAMPED for _, infinity in sections.values()):
        channels = [keys for group, _ in sections.values() for keys in group]
        write_pose(bag, channels, rate, start, sample, euler_orders=orders)
        return
    for path, (channels, infinity) in sections.items():
        # A Cycles modifier has one period per F-Curve. Coordinate conversion
        # can mix axes with different source periods into one Blender channel.
        ranges = {(keys[0].time, keys[-1].time) for keys in channels if keys}
        times: set[float] = set()
        jumps: set[float] = set()
        if infinity != CLAMPED and len(ranges) > 1:
            first = min(clip_bounds[0], *(a for a, _ in ranges))
            last = max(clip_bounds[1], *(b for _, b in ranges))
            times, jumps = _wrapped_knots(channels, infinity, first, last, rate)
            infinity = CLAMPED
        _write_import_curves(
            bag, channels, rate, start, lambda time: {path: sample(time)[path]},
            euler_orders=orders, infinity=infinity, extra_times=times, extra_jumps=jumps,
        )


def _wrapped_knots(
    channels: KeyframeChannels, infinity: Infinity, first: float, last: float, rate: float,
) -> tuple[set[float], set[float]]:
    times, jumps = {first, last}, set()
    for keys in channels:
        if len(keys) < 2 or (span := keys[-1].time - keys[0].time) <= 0:
            continue
        a, b = keys[0].time, keys[-1].time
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
                boundary = a + cycle * span
                if mode in CYCLE_INFINITY and keys[0].value != keys[-1].value:
                    if cycle == 1:
                        # The original end key precedes the first post-cycle jump.
                        guard = b + min(0.001 / rate, span / 4)
                        if guard < last:
                            times.add(guard)
                            jumps.add(guard)
                    elif first < boundary <= last:
                        jumps.add(boundary)
        if infinity[0] in CYCLE_INFINITY and keys[0].value != keys[-1].value:
            jumps.add(a)
    return times, jumps


def write_shape(
    bag: bpy.types.ActionChannelbag,
    path: str,
    track: FloatTrack,
    rate: float,
    start: float,
) -> None:
    points = unity_keyframes_to_blender_bezier(track.keyframes, rate, start, BLENDSHAPE_FROM_UNITY)
    curve = write_fcurve_bezier_bulk(bag, path, 0, points)
    apply_curve_infinity(curve, (track.pre_infinity, track.post_infinity))


def target_rotation_channel(mode: str) -> tuple[str, str]:
    if mode == 'QUATERNION':
        return 'rotation_quaternion', 'XYZ'
    if mode == 'AXIS_ANGLE':
        return 'rotation_axis_angle', 'XYZ'
    return 'rotation_euler', mode


def rotation_from_quat(orientation: Quat, channel: str, euler_mode: str) -> tuple[float, ...]:
    if channel == 'rotation_quaternion':
        return orientation
    q = Quaternion(orientation)
    if channel == 'rotation_axis_angle':
        axis, angle = q.to_axis_angle()
        return angle, axis.x, axis.y, axis.z
    return tuple(q.to_euler(euler_mode))
