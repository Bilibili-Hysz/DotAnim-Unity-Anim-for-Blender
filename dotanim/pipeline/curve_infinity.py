# SPDX-License-Identifier: GPL-3.0-or-later
"""Transfer Unity infinity settings through Blender's Cycles modifier."""

from __future__ import annotations

from collections.abc import Sequence

import bpy

from ..core.evaluator import CONSTANT_INFINITY, CYCLE_INFINITY, PING_PONG_INFINITY

Infinity = tuple[int, int]
CLAMPED = (CONSTANT_INFINITY, CONSTANT_INFINITY)
_MODES = {
    **dict.fromkeys(CYCLE_INFINITY, "REPEAT"),
    **dict.fromkeys(PING_PONG_INFINITY, "MIRROR"),
    CONSTANT_INFINITY: "NONE",
}
_CODES = {"REPEAT": 0, "MIRROR": 1, "NONE": CONSTANT_INFINITY}
_LABEL = "DotAnim Cycles "


def apply_curve_infinity(curve: bpy.types.FCurve, infinity: Infinity) -> None:
    pre, post = (_MODES.get(code, "NONE") for code in infinity)
    if (pre, post) != ("NONE", "NONE"):
        modifier = curve.modifiers.new("CYCLES")
        modifier.mode_before, modifier.mode_after = pre, post
        # Multiple source codes share a Blender mode. Retain the spelling in the
        # modifier name, including when the Action is saved or copied.
        if infinity != (_CODES[pre], _CODES[post]):
            modifier.name = f"{_LABEL}{infinity[0]}/{infinity[1]}"


def curve_infinity(curve: bpy.types.FCurve) -> Infinity | None:
    """Return infinity codes, or None when the active modifiers require baking."""
    active = [modifier for modifier in curve.modifiers if not modifier.mute and modifier.is_valid]
    if not active:
        return CLAMPED
    modifier = active[0]
    if (
        len(active) != 1
        or modifier.type != "CYCLES"
        or modifier.use_restricted_range
        or (modifier.use_influence and modifier.influence != 1)
        or modifier.cycles_before
        or modifier.cycles_after
        or modifier.mode_before not in _CODES
        or modifier.mode_after not in _CODES
    ):
        return None
    modes = (modifier.mode_before, modifier.mode_after)
    if "NONE" in modes and curve.extrapolation != "CONSTANT":
        return None
    name = modifier.name
    original = name.removeprefix(_LABEL).split("/") if name.startswith(_LABEL) else []
    if len(original) == 2 and all(code.isascii() and code.isdecimal() for code in original):
        pre, post = map(int, original)
        return (
            pre if _MODES.get(pre) == modes[0] else _CODES[modes[0]],
            post if _MODES.get(post) == modes[1] else _CODES[modes[1]],
        )
    return _CODES[modes[0]], _CODES[modes[1]]


def shared_curve_infinity(curves: Sequence[bpy.types.FCurve]) -> Infinity:
    """Resolve a Unity vector section's shared cycle period and modes."""
    if curves and (infinity := curve_infinity(curves[0])) not in (None, CLAMPED):
        interval = tuple(curves[0].range())
        if all(curve_infinity(curve) == infinity and tuple(curve.range()) == interval for curve in curves[1:]):
            return infinity
    return CLAMPED
