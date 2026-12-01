# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Evaluate Unity scalar animation curves without Blender."""

from bisect import bisect_right
from math import isinf
from operator import attrgetter

from .ir import Keyframe
from .math_utils import _key_weight

_key_time = attrgetter("time")


def stepped_interval(left: Keyframe, right: Keyframe) -> bool:
    """Unity holds the left value if either tangent facing the interval is infinite."""
    return isinf(left.out_slope) or isinf(right.in_slope)


def _bezier(first: float, second: float, third: float, fourth: float, parameter: float) -> float:
    other = 1 - parameter
    return (other**3 * first + 3 * other**2 * parameter * second
            + 3 * other * parameter**2 * third + parameter**3 * fourth)


def _bezier_parameter(time: float, outgoing: float, incoming: float) -> float:
    low, high, parameter = 0.0, 1.0, time
    for _ in range(48):
        error = _bezier(0, outgoing, incoming, 1, parameter) - time
        if error == 0.:
            break
        if error < 0:
            low = parameter
        else:
            high = parameter
        other = 1 - parameter
        derivative = 3 * (other**2 * outgoing + 2 * other * parameter * (incoming - outgoing)
                          + parameter**2 * (1 - incoming))
        candidate = parameter - error / derivative if derivative > 1e-12 else low
        if derivative > 1e-12 and candidate == parameter:
            break
        parameter = candidate if low < candidate < high else (low + high) / 2
    return parameter


def _wrap_time(time: float, start: float, stop: float, mode: int) -> float:
    span = stop - start
    if mode == 3:
        return start + (time - start) % span
    if mode == 4:
        offset = (time - start) % (2 * span)
        return start + min(offset, 2 * span - offset)
    return min(max(time, start), stop)


def evaluate_curve(
    keyframes: list[Keyframe], time: float, pre_infinity: int = 2, post_infinity: int = 2
) -> float:
    """Evaluate sorted Unity keys with clamp (2), loop (3), or ping-pong (4) extrapolation."""
    if not keyframes:
        return 0.0
    first, last = keyframes[0], keyframes[-1]
    if first.time == last.time:
        return last.value
    if time < first.time:
        time = _wrap_time(time, first.time, last.time, pre_infinity)
    elif time > last.time:
        time = _wrap_time(time, first.time, last.time, post_infinity)
    if time == last.time:
        return last.value

    index = bisect_right(keyframes, time, key=_key_time)
    left, right = keyframes[index - 1], keyframes[index]
    if time == left.time or stepped_interval(left, right):
        return left.value
    span = right.time - left.time
    fraction = (time - left.time) / span
    if not (left.weighted_mode & 2 or right.weighted_mode & 1):
        squared = fraction * fraction
        cubed = squared * fraction
        return ((2 * cubed - 3 * squared + 1) * left.value + (cubed - 2 * squared + fraction) * span * left.out_slope
                + (3 * squared - 2 * cubed) * right.value + (cubed - squared) * span * right.in_slope)

    outgoing = _key_weight(left, 2)
    incoming = _key_weight(right, 1)
    parameter = _bezier_parameter(fraction, outgoing, 1 - incoming)
    return _bezier(left.value, left.value + span * outgoing * left.out_slope,
                   right.value - span * incoming * right.in_slope, right.value, parameter)


def sample_curve(
    keyframes: list[Keyframe], times: list[float], pre_infinity: int = 2, post_infinity: int = 2
) -> list[float]:
    """Evaluate sorted Unity keys at each requested time."""
    return [evaluate_curve(keyframes, time, pre_infinity, post_infinity) for time in times]
