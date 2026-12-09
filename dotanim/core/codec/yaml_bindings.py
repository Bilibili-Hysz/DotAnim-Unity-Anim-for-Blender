# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Unity binding attribute IDs used by AnimationClip YAML."""

import re
from collections.abc import Iterable, Iterator
from zlib import crc32

from ..humanoid.human_trait import IK_GOALS, MUSCLES, TDOF_BONES
from ..ir import ClipBinding, FloatTrack, TransformTrack

_MOTION_NAMES = ("Motion", "Root", *IK_GOALS)
_TDOF_START = dict(zip(TDOF_BONES, (140, 143, 146, 152, 164, 176, 188), strict=True))


def _motion_binding_names() -> Iterator[str]:
    for name in _MOTION_NAMES:
        for kind, axes in (("T", "xyz"), ("Q", "xyzw")):
            yield from (f"{name}{kind}.{axis}" for axis in axes)


_BINDING_NAMES = (
    *_motion_binding_names(),
    *(spec.name for spec in MUSCLES),
)
HUMANOID_ATTRIBUTES = {
    **{name: index for index, name in enumerate(_BINDING_NAMES)},
    **{f"{bone}TDOF.{axis}": start + index for bone, start in _TDOF_START.items() for index, axis in enumerate("xyz")},
    "LeftHandTDOF.z": 187,
    "RightHandTDOF.z": 199,
}
TRANSFORM_BINDINGS = {"position": 1, "rotation": 2, "scale": 3, "euler": 4}


def binding_hash(name: str) -> int:
    """Hash a Unity path or property name as UTF-8 CRC32."""
    return crc32(name.encode("utf-8"))


_EMPTY_SCRIPT_RE = re.compile(r"^\{\s*fileID\s*:\s*0\s*\}$")


def is_empty_script_ref(script: str) -> bool:
    """Return True when a YAML PPtr script reference points to null ({fileID: 0})."""
    stripped = script.strip()
    return not stripped or bool(_EMPTY_SCRIPT_RE.match(stripped))


def is_humanoid_float_track(track: FloatTrack) -> bool:
    """Return True when a scalar curve targets the root Animator Humanoid muscle/motion stream."""
    if track.path or not is_empty_script_ref(track.script) or track.class_id not in (95, 0):
        return False
    return track.attribute in HUMANOID_ATTRIBUTES


def is_blendshape_float_track(track: FloatTrack) -> bool:
    """Return True when a scalar curve targets a SkinnedMeshRenderer BlendShape."""
    return (
        track.attribute.startswith("blendShape.") and is_empty_script_ref(track.script) and track.class_id in (137, 0)
    )


def float_binding(track: FloatTrack) -> tuple[int, int, int]:
    """Return the attribute ID, Unity class ID, and custom type for a scalar curve."""
    if is_humanoid_float_track(track):
        return HUMANOID_ATTRIBUTES[track.attribute], 95, 8
    if is_blendshape_float_track(track):
        return (
            binding_hash(track.attribute.removeprefix("blendShape.")),
            137 if track.class_id == 0 else track.class_id,
            20,
        )
    custom_type = 24 if track.class_id == 114 else 0
    return binding_hash(track.attribute), track.class_id, custom_type


def script_binding_key(script: str) -> tuple[str, ...]:
    """Compare script references independently of YAML field spacing and order."""
    if is_empty_script_ref(script):
        return ()
    return tuple(sorted("".join(field.split()) for field in script.strip().strip("{}").split(",")))


def binding_key(binding: ClipBinding) -> tuple[int, int, int, tuple[str, ...]]:
    return binding.path, binding.attribute, binding.class_id, script_binding_key(binding.script)


def float_clip_binding(track: FloatTrack) -> ClipBinding:
    return ClipBinding(binding_hash(track.path), *float_binding(track), track.script, track.is_int_curve)


def transform_clip_bindings(tracks: Iterable[TransformTrack]) -> Iterator[ClipBinding]:
    for track in tracks:
        for field, attribute_id in TRANSFORM_BINDINGS.items():
            if getattr(track, field) is not None:
                yield ClipBinding(binding_hash(track.path), attribute_id, 4, 4 if field == "euler" else 0)
