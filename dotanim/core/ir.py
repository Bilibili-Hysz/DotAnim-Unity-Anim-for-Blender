# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Intermediate representation for Unity AnimationClips."""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from itertools import chain


_REFERENCE_FIELD = re.compile(r"[ \t]*(fileID|guid|type)[ \t]*:[ \t]*([^ \t,]+)[ \t]*")


class ClipType(str, Enum):
    """Unity animation type."""

    LEGACY = "legacy"
    GENERIC = "generic"
    HUMANOID = "humanoid"


@dataclass(frozen=True, slots=True)
class ObjectRef:
    """Typed Unity YAML object reference."""

    file_id: int = 0
    guid: str | None = None
    type: int | None = None
    raw: str | None = None

    @classmethod
    def parse(cls, value: "ObjectRef | str") -> "ObjectRef":
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError("ObjectRef.parse expects ObjectRef or str")
        stripped = value.strip()
        if not stripped:
            return NULL_OBJECT_REF
        if stripped.startswith("{") and stripped.endswith("}"):
            fields = {}
            for entry in stripped[1:-1].split(","):
                match = _REFERENCE_FIELD.fullmatch(entry)
                if match is None or match[1] in fields:
                    return cls(raw=value)
                key, token = match.groups()
                if key != "guid":
                    if not re.fullmatch(r"-?[0-9]+", token):
                        return cls(raw=value)
                    digits = token.removeprefix("-").lstrip("0") or "0"
                    token = "-" + digits if token.startswith("-") else digits
                fields[key] = token
            if set(fields) not in ({"fileID"}, {"fileID", "guid", "type"}):
                return cls(raw=value)
            try:
                file_id = int(fields["fileID"])
                type_id = int(fields["type"]) if "type" in fields else None
            except ValueError:
                return cls(raw=value)
            guid = fields.get("guid")
            parsed = cls(file_id=file_id, guid=guid, type=type_id)
            if parsed.is_valid:
                return parsed
        return cls(raw=value)

    @property
    def is_null(self) -> bool:
        return self.raw is None and self.file_id == 0 and self.guid is None and self.type is None

    @property
    def is_valid(self) -> bool:
        file_id_valid = type(self.file_id) is int and -(1 << 63) <= self.file_id < (1 << 63)
        pair_valid = (self.guid is None and self.type is None) or (
            isinstance(self.guid, str)
            and re.fullmatch(r"[0-9a-fA-F]{32}", self.guid) is not None
            and type(self.type) is int
        )
        return file_id_valid and pair_valid and self.raw is None

    def to_yaml(self) -> str:
        if self.raw is not None:
            return self.raw
        if self.guid is not None and self.type is not None:
            return f"{{fileID: {self.file_id}, guid: {self.guid}, type: {self.type}}}"
        return f"{{fileID: {self.file_id}}}"

    def binding_key(self) -> tuple[str, ...]:
        if self.is_null:
            return ()
        if self.raw is None:
            if self.guid is None:
                return (f"fileID:{self.file_id}",)
            return (f"fileID:{self.file_id}", f"guid:{self.guid}", f"type:{self.type}")
        return tuple(sorted("".join(field.split()) for field in self.raw.strip().strip("{}").split(",")))

    def __str__(self) -> str:
        return self.to_yaml()


NULL_OBJECT_REF = ObjectRef()


@dataclass(slots=True)
class Keyframe:
    """Scalar animation sample with tangents and a time in seconds."""

    time: float
    value: float
    in_slope: float = 0.0
    out_slope: float = 0.0
    tangent_mode: int = 0
    weighted_mode: int = 0
    in_weight: float = 1.0 / 3.0
    out_weight: float = 1.0 / 3.0


@dataclass(slots=True)
class FloatTrack:
    """Scalar property curve bound to a Unity path and attribute."""

    path: str
    attribute: str
    class_id: int = 0
    keyframes: list[Keyframe] = field(default_factory=list)
    pre_infinity: int = 2
    post_infinity: int = 2
    rotation_order: int = 4
    script: ObjectRef = NULL_OBJECT_REF
    flags: int = 16
    is_int_curve: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.script, str):
            self.script = ObjectRef.parse(self.script)


@dataclass(slots=True, eq=False)
class TransformTrack:
    """Optional per-component transform curves in Unity field order (quaternion XYZW)."""

    path: str
    position: tuple[list[Keyframe], list[Keyframe], list[Keyframe]] | None = None
    rotation: tuple[list[Keyframe], list[Keyframe], list[Keyframe], list[Keyframe]] | None = None
    euler: tuple[list[Keyframe], list[Keyframe], list[Keyframe]] | None = None
    scale: tuple[list[Keyframe], list[Keyframe], list[Keyframe]] | None = None
    pre_infinity: int = 2
    post_infinity: int = 2
    rotation_order: int = 4
    section_meta: dict[str, tuple[int, int, int]] = field(default_factory=dict)

    def curve_meta(self, component: str) -> tuple[int, int, int]:
        """Return (pre_infinity, post_infinity, rotation_order) for one transform section."""
        return self.section_meta.get(component, (self.pre_infinity, self.post_infinity, self.rotation_order))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TransformTrack):
            return NotImplemented
        if (self.path, self.position, self.rotation, self.euler, self.scale) != (
            other.path,
            other.position,
            other.rotation,
            other.euler,
            other.scale,
        ):
            return False
        populated = [f for f in ("position", "rotation", "euler", "scale") if getattr(self, f) is not None]
        if not populated:
            return (self.pre_infinity, self.post_infinity, self.rotation_order, self.section_meta) == (
                other.pre_infinity,
                other.post_infinity,
                other.rotation_order,
                other.section_meta,
            )
        return all(self.curve_meta(f) == other.curve_meta(f) for f in populated)


@dataclass(slots=True)
class ClipBounds:
    """Unity clip bounds, expressed as a center and half extents."""

    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    extent: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(slots=True)
class ClipSettings:
    """Time range, looping, and motion import settings."""

    start_time: float = 0.0
    stop_time: float = 0.0
    orientation_offset_y: float = 0.0
    level: float = 0.0
    cycle_offset: float = 0.0
    has_additive_reference_pose: bool = False
    loop_time: bool = False
    loop_blend: bool = False
    loop_blend_orientation: bool = False
    loop_blend_position_y: bool = False
    loop_blend_position_xz: bool = False
    keep_original_orientation: bool = False
    keep_original_position_y: bool = True
    keep_original_position_xz: bool = False
    height_from_feet: bool = False
    mirror: bool = False
    additive_reference_pose_clip: ObjectRef = NULL_OBJECT_REF
    additive_reference_pose_time: float = 0.0
    explicit_zero_stop: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.additive_reference_pose_clip, str):
            self.additive_reference_pose_clip = ObjectRef.parse(self.additive_reference_pose_clip)


@dataclass(slots=True)
class AnimEvent:
    """A timed Unity function call and its scalar arguments."""

    time: float = 0.0
    function_name: str = ""
    data: str = ""
    float_parameter: float = 0.0
    int_parameter: int = 0
    message_options: int = 0
    object_reference_parameter: ObjectRef = NULL_OBJECT_REF

    def __post_init__(self) -> None:
        if isinstance(self.object_reference_parameter, str):
            self.object_reference_parameter = ObjectRef.parse(self.object_reference_parameter)


@dataclass(frozen=True, slots=True)
class ClipBinding:
    """Unity binding record carrying non-default serialization metadata."""

    path: int
    attribute: int
    class_id: int
    custom_type: int = 0
    script: ObjectRef = NULL_OBJECT_REF
    is_int_curve: bool = False
    is_serialize_reference_curve: bool = False
    metadata: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.script, str):
            object.__setattr__(self, "script", ObjectRef.parse(self.script))


@dataclass(frozen=True, slots=True)
class OpaqueCurveMeta:
    """Validated identity and timing information for one opaque Unity curve."""

    section: str
    path: str
    attribute: str
    class_id: int
    script: ObjectRef = NULL_OBJECT_REF
    min_time: float | None = None
    max_time: float | None = None
    key_count: int = 0
    binding_index: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.script, str):
            object.__setattr__(self, "script", ObjectRef.parse(self.script))


@dataclass(frozen=True, slots=True)
class OpaqueSectionPayload:
    """Raw, structurally validated Unity sections preserved for lossless export."""

    pptr_curves_yaml: str = ""
    int_curves_yaml: str = ""
    pptr_mapping_yaml: str = ""
    opaque_bindings_yaml: str = ""
    curves: tuple[OpaqueCurveMeta, ...] = ()
    has_v8_metadata: bool = False
    source_yaml_version: int = 7
    raw_sha256: str = ""
    raw_bytes: int = 0
    has_serialize_reference_curve: bool = False

    @property
    def has_pptr_curves(self) -> bool:
        return bool(self.pptr_curves_yaml)

    @property
    def has_int_curves(self) -> bool:
        return bool(self.int_curves_yaml)

    def supports_version(self, version: int) -> bool:
        if version < 7 and (self.has_int_curves or self.has_serialize_reference_curve):
            return False
        return version >= 8 or not self.has_v8_metadata

    @property
    def raw_blocks(self) -> tuple[str, str, str, str]:
        return self.pptr_curves_yaml, self.int_curves_yaml, self.pptr_mapping_yaml, self.opaque_bindings_yaml

    @property
    def min_time(self) -> float | None:
        values = [curve.min_time for curve in self.curves if curve.min_time is not None]
        return min(values) if values else None

    @property
    def max_time(self) -> float | None:
        values = [curve.max_time for curve in self.curves if curve.max_time is not None]
        return max(values) if values else None

    @property
    def section_names(self) -> tuple[str, ...]:
        return tuple(
            name for name, present in (
                ("m_PPtrCurves", self.has_pptr_curves),
                ("m_IntCurves", self.has_int_curves),
            ) if present
        )

    @property
    def is_empty(self) -> bool:
        return not self.section_names


@dataclass(slots=True)
class AnimClipIR:
    """AnimationClip metadata and its transform and scalar tracks."""

    name: str
    clip_type: ClipType = ClipType.GENERIC
    sample_rate: float = 60.0
    transform_tracks: list[TransformTrack] = field(default_factory=list)
    float_tracks: list[FloatTrack] = field(default_factory=list)
    wrap_mode: int = 0
    compressed: bool = False
    use_high_quality_curve: bool = True
    bounds: ClipBounds = field(default_factory=ClipBounds)
    settings: ClipSettings = field(default_factory=ClipSettings)
    has_generic_root_transform: bool = False
    has_motion_float_curves: bool = False
    events: list[AnimEvent] = field(default_factory=list)
    unsupported_sections: tuple[str, ...] = field(default=(), compare=False)
    yaml_version: int = 7
    document_file_id: str = field(default="7400000", compare=False)
    has_multiple_documents: bool = field(default=False, compare=False)
    bindings: tuple[ClipBinding, ...] = ()
    object_hide_flags: int = 0
    missing_sample_rate: bool = field(default=False, compare=False)
    has_unicode_infinity: bool = field(default=False, compare=False)
    opaque_sections: OpaqueSectionPayload | None = None

    def unpreserved_opaque(self, outgoing: "AnimClipIR | None") -> tuple[str, ...]:
        source = self.opaque_sections
        if not source or source.is_empty:
            return ()
        other = outgoing.opaque_sections if outgoing else None
        if other and source.raw_blocks == other.raw_blocks:
            return ()
        return source.section_names

    @property
    def overwrite_blockers(self) -> tuple[str, ...]:
        if self.missing_sample_rate:
            return (*self.unsupported_sections, "missing m_SampleRate")
        return self.unsupported_sections


def is_valid_document_file_id(value: object) -> bool:
    """Check whether a value can be emitted as a Unity YAML document anchor."""
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]+", value) is not None


def _transform_channels(track: TransformTrack) -> Iterator[list[Keyframe]]:
    for channels in (track.position, track.rotation, track.euler, track.scale):
        if channels is not None:
            yield from channels


def iter_keyframe_channels(clip: AnimClipIR) -> Iterator[list[Keyframe]]:
    """Yield the scalar keyframe channels of all tracks in the clip."""
    return chain(
        (track.keyframes for track in clip.float_tracks),
        chain.from_iterable(_transform_channels(track) for track in clip.transform_tracks),
    )
