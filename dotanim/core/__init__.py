# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
# The reload branch uses module bindings from the previous import.
# ruff: noqa: F401, F821
"""Pure-Python building blocks for Unity AnimationClips."""

if "ir" in locals():
    import importlib

    ir = importlib.reload(ir)
    math_utils = importlib.reload(math_utils)
    evaluator = importlib.reload(evaluator)
    yaml_lexer = importlib.reload(yaml_lexer)
    humanoid = importlib.reload(humanoid)
    codec = importlib.reload(codec)
else:
    from . import (
        ir,
        math_utils,
        evaluator,
        yaml_lexer,
        humanoid,
        codec,
    )

from .ir import (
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
    "AnimClipIR",
    "AnimEvent",
    "ClipBounds",
    "ClipSettings",
    "ClipType",
    "FloatTrack",
    "Keyframe",
    "TransformTrack",
]
