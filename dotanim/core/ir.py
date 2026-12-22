# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Intermediate representation for Unity AnimationClips."""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from itertools import chain


class ClipType(str, Enum):
    """Unity animation type."""

    LEGACY = "legacy"
    GENERIC = "generic"
    HUMANOID = "humanoid"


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
    script: str = "{fileID: 0}"
    flags: int = 16
    is_int_curve: bool = False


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
    additive_reference_pose_clip: str = "{fileID: 0}"
    additive_reference_pose_time: float = 0.0
    _preserve_zero_stop: bool = field(default=False, repr=False, compare=False)


@dataclass(slots=True)
class AnimEvent:
    """A timed Unity function call and its scalar arguments."""

    time: float = 0.0
    function_name: str = ""
    data: str = ""
    float_parameter: float = 0.0
    int_parameter: int = 0
    message_options: int = 0
    object_reference_parameter: str = "{fileID: 0}"


@dataclass(frozen=True, slots=True)
class ClipBinding:
    """Unity binding record carrying non-default serialization metadata."""

    path: int
    attribute: int
    class_id: int
    custom_type: int = 0
    script: str = "{fileID: 0}"
    is_int_curve: bool = False
    is_serialize_reference_curve: bool = False
    metadata: int = 0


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
    # Export-only ownership. A restored transform can share a path with authored sections.
    passthrough_sections: list[tuple[FloatTrack | TransformTrack, str]] = field(
        default_factory=list, compare=False, repr=False
    )
    # Local object path -> emitted Unity path, excluding passthrough tracks.
    hierarchy_paths: dict[str, str] = field(default_factory=dict, compare=False, repr=False)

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
