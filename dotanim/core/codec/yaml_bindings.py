# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Unity binding attribute IDs used by AnimationClip YAML."""

import re
from collections.abc import Iterable, Iterator, Sequence
from math import inf, isfinite
from zlib import crc32

from ..evaluator import stepped_interval
from ..humanoid.human_trait import IK_GOALS, MUSCLES, TDOF_BONES
from ..ir import AnimClipIR, ClipBinding, FloatTrack, Keyframe, NULL_OBJECT_REF, ObjectRef, OpaqueCurveMeta, TransformTrack
from ..math_utils import float32

_TDOF_START = dict(zip(TDOF_BONES, (140, 143, 146, 152, 164, 176, 188), strict=True))


def _motion_binding_names(names: Iterable[str]) -> Iterator[str]:
    for name in names:
        for kind, axes in (("T", "xyz"), ("Q", "xyzw")):
            yield from (f"{name}{kind}.{axis}" for axis in axes)


_SHARED_MOTION_NAMES = tuple(_motion_binding_names(("Motion", "Root")))
_BINDING_NAMES = (
    *_SHARED_MOTION_NAMES,
    *_motion_binding_names(IK_GOALS),
    *(spec.name for spec in MUSCLES),
)
HUMANOID_ATTRIBUTES = {
    **{name: index for index, name in enumerate(_BINDING_NAMES)},
    **{f"{bone}TDOF.{axis}": start + index for bone, start in _TDOF_START.items() for index, axis in enumerate("xyz")},
    "LeftHandTDOF.z": 187,
    "RightHandTDOF.z": 199,
}
HUMANOID_MOTION_ATTRIBUTES = frozenset(_SHARED_MOTION_NAMES)
HUMANOID_EXCLUSIVE_ATTRIBUTES = frozenset(HUMANOID_ATTRIBUTES) - HUMANOID_MOTION_ATTRIBUTES
TRANSFORM_BINDINGS = {"position": 1, "rotation": 2, "scale": 3, "euler": 4}
ACTIVATION_ATTRIBUTE = "m_IsActive"
ACTIVATION_CLASS_ID = 1
ACTIVATION_BINDING_HASH = 2086281974
ACTIVATION_VALUE_EPSILON = 1e-4
_MATERIAL_SLOT = re.compile(r"m_Materials\.Array\.data\[(0|[1-9][0-9]*)\]")
_BIND_MATERIAL = 21
_BIND_SPRITE = 23
_OpaqueBindingKey = tuple[int, int, int, tuple[str, ...], int | None]


def binding_hash(name: str) -> int:
    """Hash a Unity path or property name as UTF-8 CRC32."""
    return crc32(name.encode("utf-8"))


def is_empty_script_ref(script: ObjectRef | str) -> bool:
    """Return True when a YAML PPtr script reference points to null ({fileID: 0})."""
    return ObjectRef.parse(script).is_null if isinstance(script, str) else script.is_null


def is_humanoid_float_track(track: FloatTrack) -> bool:
    """Return True when a scalar curve targets the root Animator Humanoid muscle/motion stream."""
    if track.path or not is_empty_script_ref(track.script) or track.class_id not in (95, 0):
        return False
    return track.attribute in HUMANOID_ATTRIBUTES


def is_humanoid_exclusive_float_track(track: FloatTrack) -> bool:
    """Return True when a scalar curve targets a Humanoid-only muscle, TDoF, or IK goal."""
    if track.path or not is_empty_script_ref(track.script) or track.class_id not in (95, 0):
        return False
    return track.attribute in HUMANOID_EXCLUSIVE_ATTRIBUTES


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


def script_binding_key(script: ObjectRef | str) -> tuple[str, ...]:
    """Compare script references independently of YAML field spacing and order."""
    return ObjectRef.parse(script).binding_key() if isinstance(script, str) else script.binding_key()


def binding_key(binding: ClipBinding) -> tuple[int, int, int, tuple[str, ...]]:
    return binding.path, binding.attribute, binding.class_id, script_binding_key(binding.script)


def opaque_binding_key(binding: ClipBinding) -> _OpaqueBindingKey:
    """Only native material and sprite rows reserve their own attribute IDs."""
    custom_type = binding.custom_type if binding.custom_type in (_BIND_MATERIAL, _BIND_SPRITE) else None
    return (*binding_key(binding), custom_type)


def opaque_binding_candidates(curve: OpaqueCurveMeta) -> set[_OpaqueBindingKey]:
    """Keep hashed and literal IDs distinct from Unity's native PPtr slot IDs."""
    path = binding_hash(curve.path)
    script = curve.script.binding_key()
    keys: set[_OpaqueBindingKey] = {(path, binding_hash(curve.attribute), curve.class_id, script, None)}
    if curve.attribute.removeprefix("-").isdecimal() and len(curve.attribute) <= 11:
        number = int(curve.attribute)
        if -(1 << 31) <= number < (1 << 32):
            keys.add((path, number & 0xFFFFFFFF, curve.class_id, script, None))
    if curve.section == "m_PPtrCurves" and curve.script.is_null:
        if match := _MATERIAL_SLOT.fullmatch(curve.attribute):
            if len(match[1]) <= 10 and (slot := int(match[1])) < (1 << 32):
                keys.add((path, slot, curve.class_id, script, _BIND_MATERIAL))
        elif curve.class_id == 212 and curve.attribute == "m_Sprite":
            keys.add((path, 0, curve.class_id, script, _BIND_SPRITE))
    return keys


def float_clip_binding(track: FloatTrack) -> ClipBinding:
    return ClipBinding(binding_hash(track.path), *float_binding(track), track.script, track.is_int_curve)


def derived_clip_bindings(clip: AnimClipIR) -> Iterator[ClipBinding]:
    yield from transform_clip_bindings(clip.transform_tracks)
    yield from map(float_clip_binding, clip.float_tracks)


def opaque_binding_conflicts(clip: AnimClipIR) -> tuple[str, ...]:
    """Find opaque curves that would claim an outgoing regular binding."""
    opaque = clip.opaque_sections
    if not opaque or opaque.is_empty:
        return ()
    regular = {opaque_binding_key(row) for row in derived_clip_bindings(clip)}
    regular.update(opaque_binding_key(row) for row in clip.bindings)
    return tuple(dict.fromkeys(
        curve.section for curve in opaque.curves if not regular.isdisjoint(opaque_binding_candidates(curve))
    ))


def is_activation_float_track(track: FloatTrack) -> bool:
    return (
        track.attribute == ACTIVATION_ATTRIBUTE
        and track.class_id == ACTIVATION_CLASS_ID
        and is_empty_script_ref(track.script)
        and not track.is_int_curve
    )


def has_standard_activation_binding(track: FloatTrack, bindings: Sequence[ClipBinding] = ()) -> bool:
    if not is_activation_float_track(track):
        return False
    key = binding_key(float_clip_binding(track))
    return all(
        b.attribute == ACTIVATION_BINDING_HASH
        and b.class_id == ACTIVATION_CLASS_ID
        and b.custom_type == 0
        and is_empty_script_ref(b.script)
        and not b.is_int_curve
        and not b.is_serialize_reference_curve
        and b.metadata == 0
        for b in bindings
        if binding_key(b) == key
    )


def is_binary_activation_value(value: float, *, epsilon: float = ACTIVATION_VALUE_EPSILON) -> bool:
    return isfinite(value) and (abs(value) <= epsilon or abs(value - 1.0) <= epsilon)


def normalize_binary_activation_value(value: float, *, epsilon: float = ACTIVATION_VALUE_EPSILON) -> float:
    if not isfinite(value):
        raise ValueError("Activation values must be finite binary 0/1 values")
    if abs(value) <= epsilon:
        return 0.0
    if abs(value - 1.0) <= epsilon:
        return 1.0
    raise ValueError("Activation values must be binary 0/1 values")


def is_valid_binary_activation_track(track: FloatTrack, bindings: Sequence[ClipBinding] = ()) -> bool:
    if not has_standard_activation_binding(track, bindings) or not track.keyframes:
        return False
    if (track.pre_infinity, track.post_infinity) != (2, 2):
        return False
    previous = None
    for key in track.keyframes:
        if not isfinite(key.time) or not is_binary_activation_value(key.value):
            return False
        if previous is not None:
            if key.time < previous.time or (
                key.time == previous.time
                and normalize_binary_activation_value(key.value) != normalize_binary_activation_value(previous.value)
            ):
                return False
            flat = key.value == previous.value and previous.out_slope == key.in_slope == 0.0
            if not flat and not stepped_interval(previous, key):
                return False
        previous = key
    return True


def make_activation_float_track(path: str, points: Sequence[tuple[float, float]]) -> FloatTrack:
    if not points:
        raise ValueError("Activation tracks require at least one keyframe")
    keys = []
    previous_unity_time = None
    for time, value in points:
        if not isfinite(time) or (keys and time < keys[-1].time):
            raise ValueError("Activation keyframe times must be finite and monotonic")
        # The runtime reader compares times at Unity's float32 precision.
        try:
            unity_time = float32(time)
        except OverflowError as error:
            raise ValueError("Activation keyframe time exceeds Unity's float32 range") from error
        binary_value = normalize_binary_activation_value(value)
        if unity_time == previous_unity_time and binary_value != keys[-1].value:
            raise ValueError("Conflicting activation values at the same keyframe time")
        keys.append(
            Keyframe(
                time=float(time),
                value=binary_value,
                in_slope=inf,
                out_slope=inf,
                tangent_mode=103,
                weighted_mode=0,
                in_weight=0.0,
                out_weight=0.0,
            )
        )
        previous_unity_time = unity_time
    return FloatTrack(
        path=path,
        attribute=ACTIVATION_ATTRIBUTE,
        class_id=ACTIVATION_CLASS_ID,
        keyframes=keys,
        pre_infinity=2,
        post_infinity=2,
        rotation_order=4,
        script=NULL_OBJECT_REF,
        flags=0,
        is_int_curve=False,
    )


def crop_activation_track(track: FloatTrack, t_start: float, t_end: float, *, offset: float = 0.0) -> FloatTrack:
    if not track.keyframes or t_end < t_start:
        raise ValueError("Activation crop range is invalid")
    epsilon = 1e-9
    start_value = track.keyframes[0].value
    for key in track.keyframes:
        if key.time <= t_start + epsilon:
            start_value = key.value
        else:
            break
    points = [(t_start - offset, normalize_binary_activation_value(start_value))]
    for key in track.keyframes:
        if t_start + epsilon < key.time <= t_end + epsilon:
            point = (key.time - offset, normalize_binary_activation_value(key.value))
            if float32(point[0]) == float32(points[-1][0]):
                points[-1] = point
            else:
                points.append(point)
    return make_activation_float_track(track.path, points)


def transform_clip_bindings(tracks: Iterable[TransformTrack]) -> Iterator[ClipBinding]:
    for track in tracks:
        for field, attribute_id in TRANSFORM_BINDINGS.items():
            if getattr(track, field) is not None:
                yield ClipBinding(binding_hash(track.path), attribute_id, 4, 4 if field == "euler" else 0)
