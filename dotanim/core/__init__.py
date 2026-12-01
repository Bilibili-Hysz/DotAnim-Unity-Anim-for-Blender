# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Pure-Python building blocks for Unity AnimationClips."""

from ._edition import EDITION, IS_LITE, IS_PRO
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
    "EDITION",
    "IS_PRO",
    "IS_LITE",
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

if IS_PRO:
    from .curve_crop import crop_clip_range, crop_keyframes_de_casteljau
    from .curve_fitting import (
        FittedChannel, can_direct_affine_transfer_quat, estimate_clip_key_density,
        fit_knot_anchored_curves, transfer_sparse_quat_curves,
    )
    from .decimation import decimate_clip, decimate_keyframes, resample_clip_rate
    from .euler_unwrap import (
        EulerOrder, euler_to_quat_blender, mat3_to_compatible_euler, quat_to_compatible_euler, unwrap_euler_sequence,
    )
    from .importers import compile_blendshape_arrays, compile_blendshape_file, merge_facial_tracks
    from .vrchat_av3 import VRChatAV3SplitResult, split_vrchat_av3_clips

    __all__ += [
        "EulerOrder",
        "FittedChannel",
        "VRChatAV3SplitResult",
        "can_direct_affine_transfer_quat",
        "compile_blendshape_arrays",
        "compile_blendshape_file",
        "crop_clip_range",
        "crop_keyframes_de_casteljau",
        "decimate_clip",
        "decimate_keyframes",
        "estimate_clip_key_density",
        "euler_to_quat_blender",
        "fit_knot_anchored_curves",
        "mat3_to_compatible_euler",
        "merge_facial_tracks",
        "quat_to_compatible_euler",
        "resample_clip_rate",
        "split_vrchat_av3_clips",
        "transfer_sparse_quat_curves",
        "unwrap_euler_sequence",
    ]
