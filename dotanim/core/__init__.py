# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Pure-Python building blocks for Unity AnimationClips."""

_needs_reload = "diagnostics" in locals()
from . import (  # noqa: E402
    diagnostics,
    ir,
    math_utils,
    evaluator,
    yaml_lexer,
    humanoid,
    codec,
)

if _needs_reload:
    import importlib

    diagnostics = importlib.reload(diagnostics)
    ir = importlib.reload(ir)
    math_utils = importlib.reload(math_utils)
    evaluator = importlib.reload(evaluator)
    yaml_lexer = importlib.reload(yaml_lexer)
    humanoid = importlib.reload(humanoid)
    codec = importlib.reload(codec)

from .ir import (  # noqa: E402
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
