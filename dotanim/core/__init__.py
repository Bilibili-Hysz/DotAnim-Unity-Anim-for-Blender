# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Pure-Python building blocks for Unity AnimationClips."""

from .ir import (
    ADDON_VERSION,
    AnimClipIR,
    AnimEvent,
    ClipBounds,
    ClipSettings,
    ClipType,
    FloatTrack,
    Keyframe,
    TransformTrack,
)

__all__ = [
    "ADDON_VERSION",
    "AnimClipIR",
    "AnimEvent",
    "ClipBounds",
    "ClipSettings",
    "ClipType",
    "FloatTrack",
    "Keyframe",
    "TransformTrack",
]
