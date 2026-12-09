# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Unity Humanoid scalar sampling before muscle-to-pose conversion."""

from bisect import bisect_right
from math import floor
from operator import attrgetter

from ..evaluator import evaluate_curve, stepped_interval
from ..ir import FloatTrack

_key_time = attrgetter("time")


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
