# SPDX-License-Identifier: GPL-3.0-or-later
"""Transfer Unity infinity settings through Blender's Cycles modifier."""

from __future__ import annotations

import re
from collections.abc import Sequence

import bpy

from ..core.evaluator import CONSTANT_INFINITY, CYCLE_INFINITY, LOOP, PING_PONG, PING_PONG_INFINITY

Infinity = tuple[int, int]
CLAMPED = (CONSTANT_INFINITY, CONSTANT_INFINITY)
_MODES = {
    **dict.fromkeys(CYCLE_INFINITY, "REPEAT"),
    **dict.fromkeys(PING_PONG_INFINITY, "MIRROR"),
    CONSTANT_INFINITY: "NONE",
}
_CODES = {"REPEAT": LOOP, "MIRROR": PING_PONG, "NONE": CONSTANT_INFINITY}
_V2_LABEL = "DotAnim Cycles v2 "
_LEGACY_LABEL = "DotAnim Cycles "
# Old 0/1 imports are indistinguishable from artist-created Cycles. Both must
# retain historical codes on full export, even though Unity interprets them in reverse.
_LEGACY_CODES = {"REPEAT": 0, "MIRROR": 1, "NONE": CONSTANT_INFINITY}
_LEGACY_MODES = {**_MODES, 0: "REPEAT", 1: "MIRROR"}


def apply_curve_infinity(curve: bpy.types.FCurve, infinity: Infinity) -> None:
    pre, post = (_MODES.get(code, "NONE") for code in infinity)
    if (pre, post) != ("NONE", "NONE"):
        modifier = curve.modifiers.new("CYCLES")
        modifier.mode_before, modifier.mode_after = pre, post
        # Only 0 and 1 need a version to disambiguate their original modes.
        label = _V2_LABEL if LOOP in infinity or PING_PONG in infinity else _LEGACY_LABEL
        modifier.name = f"{label}{infinity[0]}/{infinity[1]}"


def curve_infinity(curve: bpy.types.FCurve, *, for_sampling: bool = False) -> Infinity | None:
    """Return playback or round-trip codes, or None when modifiers require baking."""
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
    # The crop evaluator and jump scheduler need the actual Blender modes.
    if for_sampling:
        return _CODES[modes[0]], _CODES[modes[1]]
    name = modifier.name
    if match := re.fullmatch(_V2_LABEL + r"([0-4])/([0-4])", name):
        codes, imported_modes = _CODES, _MODES
    elif match := re.fullmatch(_LEGACY_LABEL + r"([0-9]+)/([0-9]+)", name):
        codes, imported_modes = _LEGACY_CODES, _LEGACY_MODES
    else:
        return _LEGACY_CODES[modes[0]], _LEGACY_CODES[modes[1]]
    pre, post = map(int, match.groups())
    return (
        pre if imported_modes.get(pre) == modes[0] else codes[modes[0]],
        post if imported_modes.get(post) == modes[1] else codes[modes[1]],
    )


def shared_curve_infinity(curves: Sequence[bpy.types.FCurve], *, for_sampling: bool = False) -> Infinity:
    """Resolve a Unity vector section's shared cycle period and modes."""
    if curves and (infinity := curve_infinity(curves[0], for_sampling=for_sampling)) not in (None, CLAMPED):
        interval = tuple(curves[0].range())
        if all(
            curve_infinity(curve, for_sampling=for_sampling) == infinity and tuple(curve.range()) == interval
            for curve in curves[1:]
        ):
            return infinity
    return CLAMPED
