# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Unity Humanoid scalar sampling before muscle-to-pose conversion."""

from bisect import bisect_right
from collections.abc import Callable
from itertools import pairwise
from math import floor, isfinite
from operator import attrgetter

from ..evaluator import CONSTANT_INFINITY, evaluate_curve, prepare_curve_evaluator, stepped_interval
from ..ir import AnimClipIR, FloatTrack

_key_time = attrgetter("time")


def humanoid_duration(clip: AnimClipIR, tracks) -> float:
    settings = clip.settings
    duration = settings.stop_time - settings.start_time
    if settings.stop_time == 0 and not settings.explicit_zero_stop:
        spans = [(t.keyframes[0].time, t.keyframes[-1].time) for t in tracks if t.keyframes]
        if spans:
            duration = max(end for _, end in spans) - min(start for start, _ in spans)
    return duration


def is_unity_dense_humanoid_track(track: FloatTrack, clip_duration: float, sample_rate: float) -> bool:
    """Check DenseClip eligibility for a Humanoid scalar when high quality curves are disabled."""
    if not isfinite(clip_duration) or clip_duration <= 0.0 or not isfinite(sample_rate) or sample_rate <= 0.0:
        return False
    keys = track.keyframes
    if len(keys) < 2 or track.pre_infinity != CONSTANT_INFINITY or track.post_infinity != CONSTANT_INFINITY:
        return False
    # Unity counts ticks across the clip, including the equality case at one key per seven ticks.
    ticks = clip_duration * sample_rate
    if not isfinite(ticks) or len(keys) * 7 < max(1, round(ticks)):
        return False
    if all(key.value == keys[0].value for key in keys[1:]):
        return False
    if any(stepped_interval(left, right) for left, right in pairwise(keys)):
        return False
    for key in keys:
        tick = key.time * sample_rate
        if not isfinite(tick) or abs(tick - round(tick)) > 1e-3:
            return False
    return True


def prepare_human_track(track: FloatTrack, dense_rate: float | None = None) -> Callable[[float], float]:
    """Bind the curve cursor and reuse the dense cell across adaptive pose probes."""
    keys = track.keyframes
    at = prepare_curve_evaluator(keys, track.pre_infinity, track.post_infinity)
    if not dense_rate or dense_rate <= 0.0:
        return at
    jumps = [right.time for left, right in pairwise(keys) if stepped_interval(left, right)]
    cell = None
    stepped = False
    first = 0.0
    last = None

    def sample(time: float) -> float:
        nonlocal cell, stepped, first, last
        frame = time * dense_rate
        start = floor(frame)
        if cell != start:
            left, right = start / dense_rate, (start + 1) / dense_rate
            index = bisect_right(jumps, left) if jumps else 0
            stepped = index < len(jumps) and jumps[index] <= right
            if not stepped:
                first = last if last is not None and cell == start - 1 else at(left)
            last = None
            cell = start
        if stepped:
            return at(time)
        fraction = frame - start
        if not fraction:
            return first
        if last is None:
            last = at((start + 1) / dense_rate)
        return first + fraction * (last - first)

    return sample


def sample_human_track(track: FloatTrack, time: float, dense_rate: float | None = None) -> float:
    """Evaluate a source curve or interpolate its low-quality, fixed-rate dense samples."""

    def at(seconds: float) -> float:
        return evaluate_curve(track.keyframes, seconds, track.pre_infinity, track.post_infinity)

    if not dense_rate or dense_rate <= 0.0:
        return at(time)
    frame = time * dense_rate
    start = floor(frame)
    fraction = frame - start
    # A dense cell ending at, or straddling, a jump cannot be lerped.
    keys = track.keyframes
    index = max(1, bisect_right(keys, start / dense_rate, key=_key_time))
    while index < len(keys) and keys[index].time <= (start + 1) / dense_rate:
        if stepped_interval(keys[index - 1], keys[index]):
            return at(time)
        index += 1
    first = at(start / dense_rate)
    return first + fraction * (at((start + 1) / dense_rate) - first) if fraction else first
