# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Deterministic Unity YAML serialization for the AnimationClip IR."""

import os
import stat
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import replace
from functools import lru_cache
from io import StringIO
from itertools import chain
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from typing import TextIO

from ..ir import (
    AnimClipIR,
    ClipBinding,
    ClipType,
    FloatTrack,
    Keyframe,
    ObjectRef,
    TransformTrack,
    is_valid_document_file_id,
)
from ..yaml_lexer import (
    CLIP_FIELDS,
    CURVE_FIELDS,
    EVENT_FIELDS,
    RAW_REFERENCE_FIELDS,
    SETTINGS_FIELDS,
    TRANSFORM_SECTIONS,
    format_float,
    format_scalar,
    validate_byte_limit,
)
from .yaml_bindings import (
    binding_key,
    derived_clip_bindings,
    opaque_binding_conflicts,
)
from .yaml_parser import (
    DEFAULT_MAX_ANIM_BYTES,
    review_anim_destination,
    validate_key_numbers,
    validate_key_time,
)

_DEFAULT_WEIGHTS = f"        inWeight: {format_float(1 / 3)}\n        outWeight: {format_float(1 / 3)}\n"


def _vector(axes: str, values: tuple[float, ...]) -> str:
    return "{" + ", ".join(f"{axis}: {format_scalar(value)}" for axis, value in zip(axes, values, strict=True)) + "}"


def _xyz(x: float, y: float, z: float) -> str:
    return f"{{x: {format_float(x)}, y: {format_float(y)}, z: {format_float(z)}}}"


def _xyzw(x: float, y: float, z: float, w: float) -> str:
    return f"{{x: {format_float(x)}, y: {format_float(y)}, z: {format_float(z)}, w: {format_float(w)}}}"


_DEFAULT_XYZ = _xyz(1 / 3, 1 / 3, 1 / 3)
_DEFAULT_XYZW = _xyzw(1 / 3, 1 / 3, 1 / 3, 1 / 3)
_DEFAULT_XYZ_WEIGHTS = f"        inWeight: {_DEFAULT_XYZ}\n        outWeight: {_DEFAULT_XYZ}\n"
_DEFAULT_XYZW_WEIGHTS = f"        inWeight: {_DEFAULT_XYZW}\n        outWeight: {_DEFAULT_XYZW}\n"


def _vector_rows(channels: tuple[list[Keyframe], ...], path: str) -> Iterator[tuple[tuple[Keyframe, ...], bool]]:
    for keys in zip(*channels, strict=True):
        first = keys[0]
        default_weights = True
        for key in keys:
            validate_key_time(key.time)
            validate_key_numbers(key.value, key.in_slope, key.out_slope, key.in_weight, key.out_weight)
            if key.in_weight != 1 / 3 or key.out_weight != 1 / 3:
                default_weights = False
        for key in keys[1:]:
            if (
                key.time != first.time
                or key.tangent_mode != first.tangent_mode
                or key.weighted_mode != first.weighted_mode
            ):
                raise ValueError(f"Unity vector curve at {path!r} requires matching key times and tangent modes")
        yield keys, default_weights


def _emit_curve(
    target: TextIO,
    track: FloatTrack | TransformTrack,
    channels: tuple[list[Keyframe], ...],
    axes: str,
    format_time: Callable[[float], str],
    component: str = "",
) -> None:
    if len(channels) != (len(axes) or 1):
        raise ValueError(f"Unity curve at {track.path!r} requires {len(axes) or 1} components")
    if any(len(channel) != len(channels[0]) for channel in channels):
        raise ValueError(f"Unity vector curve at {track.path!r} requires equal component key counts")
    target.write("      serializedVersion: 2\n")
    target.write("      m_Curve:\n" if channels[0] else "      m_Curve: []\n")
    buffer = []

    def write(row: str) -> None:
        buffer.append(row)
        if len(buffer) == 256:
            target.write("".join(buffer))
            buffer.clear()

    if not axes:
        for key in channels[0]:
            validate_key_time(key.time)
            validate_key_numbers(key.value, key.in_slope, key.out_slope, key.in_weight, key.out_weight)
            weights = _DEFAULT_WEIGHTS
            if key.in_weight != 1 / 3 or key.out_weight != 1 / 3:
                weights = (
                    f"        inWeight: {format_float(key.in_weight)}\n"
                    f"        outWeight: {format_float(key.out_weight)}\n"
                )
            write(
                "      - serializedVersion: 3\n"
                f"        time: {format_time(key.time)}\n"
                f"        value: {format_float(key.value)}\n"
                f"        inSlope: {format_float(key.in_slope)}\n"
                f"        outSlope: {format_float(key.out_slope)}\n"
                f"        tangentMode: {key.tangent_mode}\n"
                f"        weightedMode: {key.weighted_mode}\n"
                f"{weights}"
            )
    elif axes == "xyz":
        for (x, y, z), default in _vector_rows(channels, track.path):
            weights = _DEFAULT_XYZ_WEIGHTS if default else (
                f"        inWeight: {_xyz(x.in_weight, y.in_weight, z.in_weight)}\n"
                f"        outWeight: {_xyz(x.out_weight, y.out_weight, z.out_weight)}\n"
            )
            write(
                "      - serializedVersion: 3\n"
                f"        time: {format_time(x.time)}\n"
                f"        value: {_xyz(x.value, y.value, z.value)}\n"
                f"        inSlope: {_xyz(x.in_slope, y.in_slope, z.in_slope)}\n"
                f"        outSlope: {_xyz(x.out_slope, y.out_slope, z.out_slope)}\n"
                f"        tangentMode: {x.tangent_mode}\n"
                f"        weightedMode: {x.weighted_mode}\n"
                f"{weights}"
            )
    else:
        for (x, y, z, w), default in _vector_rows(channels, track.path):
            weights = _DEFAULT_XYZW_WEIGHTS if default else (
                f"        inWeight: {_xyzw(x.in_weight, y.in_weight, z.in_weight, w.in_weight)}\n"
                f"        outWeight: {_xyzw(x.out_weight, y.out_weight, z.out_weight, w.out_weight)}\n"
            )
            write(
                "      - serializedVersion: 3\n"
                f"        time: {format_time(x.time)}\n"
                f"        value: {_xyzw(x.value, y.value, z.value, w.value)}\n"
                f"        inSlope: {_xyzw(x.in_slope, y.in_slope, z.in_slope, w.in_slope)}\n"
                f"        outSlope: {_xyzw(x.out_slope, y.out_slope, z.out_slope, w.out_slope)}\n"
                f"        tangentMode: {x.tangent_mode}\n"
                f"        weightedMode: {x.weighted_mode}\n"
                f"{weights}"
            )
    if buffer:
        target.write("".join(buffer))
    if isinstance(track, TransformTrack) and component:
        meta = track.curve_meta(component)
        for field, val in zip(CURVE_FIELDS, meta, strict=True):
            target.write(f"      {field}: {val}\n")
    else:
        for field, attribute in CURVE_FIELDS.items():
            target.write(f"      {field}: {getattr(track, attribute)}\n")


def is_valid_object_reference(value: object) -> bool:
    if isinstance(value, ObjectRef):
        return value.is_valid
    if isinstance(value, str):
        return bool(value) and value.startswith("{") and value.endswith("}") and ObjectRef.parse(value).is_valid
    return False


def _object_reference(value: ObjectRef | str) -> str:
    if not is_valid_object_reference(value):
        raise ValueError(f"Invalid Unity object reference: {value!r}")
    return ObjectRef.parse(value).to_yaml()


def _normalized_script(script: ObjectRef | str) -> str:
    if isinstance(script, str):
        script = ObjectRef.parse(script)
    return _object_reference(script)


def _merged_bindings(clip: AnimClipIR) -> Iterator[ClipBinding]:
    saved = {}
    conflicts = []
    for binding in clip.bindings:
        _object_reference(binding.script)
        if saved.setdefault(binding_key(binding), binding) != binding:
            conflicts.append(binding)
    for binding in derived_clip_bindings(clip):
        original = saved.pop(binding_key(binding), None)
        yield replace(original, is_int_curve=binding.is_int_curve or original.is_int_curve) if original else binding
    yield from saved.values()
    yield from conflicts


def _emit_bindings(target: TextIO, clip: AnimClipIR, version: int) -> None:
    if conflicts := opaque_binding_conflicts(clip):
        raise ValueError(f"Conflicting m_ClipBindingConstant entries for {', '.join(conflicts)}")
    target.write("  m_ClipBindingConstant:\n")
    opaque = clip.opaque_sections
    opaque_rows = opaque.opaque_bindings_yaml if opaque else ""
    # A regenerated table of only regular bindings would orphan the unbound integer curves.
    if opaque and opaque.has_int_curves and not opaque_rows:
        # Legacy curves can retain their original empty binding table.
        derived = clip.clip_type is not ClipType.LEGACY and any(derived_clip_bindings(clip))
        if clip.bindings or any(track.is_int_curve for track in clip.float_tracks) or derived:
            raise ValueError("Cannot combine unbound m_IntCurves with explicit bindings")
        target.write("    genericBindings: []\n    pptrCurveMapping: []\n")
        return
    bindings = _merged_bindings(clip)
    first = next(bindings, None)
    if first is None and not opaque_rows:
        target.write("    genericBindings: []\n")
    else:
        target.write("    genericBindings:\n")
        for binding in chain((first,), bindings) if first is not None else ():
            target.write(
                f"    - serializedVersion: 2\n"
                f"      path: {binding.path}\n"
                f"      attribute: {binding.attribute}\n"
                f"      script: {_normalized_script(binding.script)}\n"
                f"      typeID: {binding.class_id}\n"
                f"      customType: {binding.custom_type}\n"
                f"      isPPtrCurve: 0\n"
            )
            if version >= 7:
                target.write(
                    f"      isIntCurve: {int(binding.is_int_curve)}\n"
                    f"      isSerializeReferenceCurve: {int(binding.is_serialize_reference_curve)}\n"
                )
            if version == 8:
                target.write(f"      metaData: {binding.metadata:d}\n")
        if opaque_rows:
            target.write(opaque_rows)
    if opaque and opaque.pptr_mapping_yaml:
        target.write("    pptrCurveMapping:\n")
        target.write(opaque.pptr_mapping_yaml)
    else:
        target.write("    pptrCurveMapping: []\n")


def write_anim_stream(clip: AnimClipIR, target: TextIO, *, yaml_version: int | None = None) -> None:
    version = clip.yaml_version if yaml_version is None else yaml_version
    if version not in (6, 7, 8):
        raise ValueError(f"Unsupported Unity YAML version: {version}")

    if any(
        binding.metadata and version < 8 or binding.is_serialize_reference_curve and version < 7
        for binding in clip.bindings
    ):
        raise ValueError(f"Unity YAML version {version} cannot preserve the clip binding metadata")
    opaque = clip.opaque_sections
    if opaque and not opaque.supports_version(version):
        raise ValueError(f"Unity YAML version {version} cannot preserve {', '.join(opaque.section_names)} metadata")

    def emit_clip_field(field: str) -> None:
        target.write(f"  {field}: {format_scalar(getattr(clip, CLIP_FIELDS[field]))}\n")

    derive_stop = clip.settings.stop_time == 0 and not clip.settings.explicit_zero_stop
    latest_key: float | None = None

    if derive_stop and opaque and (opaque_end := opaque.max_time) is not None:
        latest_key = max(0.0, opaque_end)

    def include_key_times(keys: list[Keyframe]) -> None:
        nonlocal latest_key
        if derive_stop and keys:
            track_end = max(key.time for key in keys)
            latest_key = track_end if latest_key is None else max(latest_key, track_end)

    file_id = clip.document_file_id if is_valid_document_file_id(clip.document_file_id) else "7400000"
    target.write(
        "%YAML 1.1\n"
        "%TAG !u! tag:unity3d.com,2011:\n"
        f"--- !u!74 &{file_id}\n"
        "AnimationClip:\n"
        f"  m_ObjectHideFlags: {clip.object_hide_flags}\n"
        "  m_CorrespondingSourceObject: {fileID: 0}\n"
        "  m_PrefabInstance: {fileID: 0}\n"
        "  m_PrefabAsset: {fileID: 0}\n"
    )
    emit_clip_field("m_Name")
    target.write(f"  serializedVersion: {version}\n  m_Legacy: {int(clip.clip_type is ClipType.LEGACY)}\n")
    emit_clip_field("m_Compressed")
    emit_clip_field("m_UseHighQualityCurve")

    # Baked channels commonly share a sampling grid. Bound reuse to this export.
    format_time = lru_cache(maxsize=4096, typed=True)(format_float)
    for section, (field, axes) in TRANSFORM_SECTIONS.items():
        tracks = [
            (track, channels) for track in clip.transform_tracks if (channels := getattr(track, field)) is not None
        ]
        target.write(f"  {section}:\n" if tracks else f"  {section}: []\n")
        for track, channels in tracks:
            target.write("  - curve:\n")
            _emit_curve(target, track, channels, axes, format_time, field)
            target.write(f"    path: {format_scalar(track.path)}\n")
            include_key_times(channels[0])
        if section == "m_RotationCurves":
            target.write("  m_CompressedRotationCurves: []\n")

    target.write("  m_FloatCurves:\n" if clip.float_tracks else "  m_FloatCurves: []\n")
    float_wrapper = "  - serializedVersion: 2\n    curve:\n" if version >= 7 else "  - curve:\n"
    for track in clip.float_tracks:
        target.write(float_wrapper)
        _emit_curve(target, track, (track.keyframes,), "", format_time)
        target.write(
            f"    attribute: {format_scalar(track.attribute)}\n    path: {format_scalar(track.path)}\n"
            f"    classID: {track.class_id}\n    script: {_normalized_script(track.script)}\n"
        )
        # Some v6 exporters include explicit flags (notably 0 for RootT/RootQ).
        # Omitting these would restore FloatTrack's default of 16 on re-import.
        if version >= 7 or track.flags != 16:
            target.write(f"    flags: {track.flags}\n")
        include_key_times(track.keyframes)
    if opaque is not None and opaque.pptr_curves_yaml:
        target.write("  m_PPtrCurves:\n")
        target.write(opaque.pptr_curves_yaml)
    else:
        target.write("  m_PPtrCurves: []\n")
    if opaque is not None and opaque.int_curves_yaml:
        target.write("  m_IntCurves:\n")
        target.write(opaque.int_curves_yaml)
    emit_clip_field("m_SampleRate")
    emit_clip_field("m_WrapMode")
    target.write(
        f"  m_Bounds:\n    m_Center: {_vector('xyz', clip.bounds.center)}\n"
        f"    m_Extent: {_vector('xyz', clip.bounds.extent)}\n"
    )
    _emit_bindings(target, clip, version)

    target.write("  m_AnimationClipSettings:\n    serializedVersion: 2\n")
    for field, attribute in SETTINGS_FIELDS.items():
        value = latest_key if field == "m_StopTime" and latest_key is not None else getattr(clip.settings, attribute)
        target.write(
            f"    {field}: {_object_reference(value) if attribute in RAW_REFERENCE_FIELDS else format_scalar(value)}\n"
        )

    # Unity regenerates these editor-only scalar caches from the runtime curves.
    target.write("  m_EditorCurves: []\n  m_EulerEditorCurves: []\n")
    emit_clip_field("m_HasGenericRootTransform")
    emit_clip_field("m_HasMotionFloatCurves")
    target.write("  m_Events:\n" if clip.events else "  m_Events: []\n")
    for event in clip.events:
        for field, attribute in EVENT_FIELDS.items():
            prefix = "  - " if field == "time" else "    "
            value = getattr(event, attribute)
            scalar = _object_reference(value) if attribute in RAW_REFERENCE_FIELDS else format_scalar(value)
            target.write(f"{prefix}{field}: {scalar}\n")


def write_anim_text(clip: AnimClipIR, *, yaml_version: int | None = None) -> str:
    """Serialize a clip as Unity YAML text with LF endings."""
    target = StringIO()
    write_anim_stream(clip, target, yaml_version=yaml_version)
    return target.getvalue()


def _file_signature(info: os.stat_result) -> tuple[int, ...]:
    if not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError("Expected a regular .anim destination")
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns


def _destination_snapshot(path: Path, max_bytes: int | None, *, digest_only=False, preserved_by=None):
    try:
        before = _file_signature(os.lstat(path))
    except FileNotFoundError:
        return None, None
    if path.suffix.casefold() != ".anim":
        raise ValueError("Expected a regular .anim destination")
    try:
        info, digest, error = review_anim_destination(
            path, max_bytes=max_bytes, digest_only=digest_only, preserved_by=preserved_by,
        )
        if before != _file_signature(info) or before != _file_signature(os.lstat(path)):
            raise ValueError("Animation destination changed during verification")
    except FileNotFoundError as missing:
        raise ValueError("Animation destination disappeared during verification") from missing
    return (before, digest), error


def _publish_new(temporary: Path, destination: Path) -> None:
    try:
        os.link(temporary, destination)
        return
    except FileExistsError:
        raise
    except OSError:
        # Filesystems without hard links still support exclusive creation.
        pass
    partial = None
    try:
        with temporary.open("rb") as source, destination.open("xb") as target:
            partial = os.fstat(target.fileno())
            copyfileobj(source, target)
        partial = None
    finally:
        if partial is not None:
            with suppress(FileNotFoundError):
                if os.path.samestat(partial, os.lstat(destination)):
                    destination.unlink()


def write_anim_file(
    clip: AnimClipIR, path: str | os.PathLike[str], *, yaml_version: int | None = None,
    max_bytes: int | None = DEFAULT_MAX_ANIM_BYTES,
) -> None:
    """Create exclusively or replace a reviewed .anim file with a UTF-8, LF-terminated clip."""
    validate_byte_limit(max_bytes)
    destination = Path(os.path.abspath(path))
    baseline, review_error = _destination_snapshot(destination, max_bytes, preserved_by=clip)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            delete=False,
            dir=destination.parent,
        ) as target:
            temporary = Path(target.name)
            write_anim_stream(clip, target, yaml_version=yaml_version)
        if baseline is None:
            _publish_new(temporary, destination)
        else:
            if review_error is not None:
                raise review_error
            # Standard replace has no compare-and-swap. Keep verification adjacent to the rename.
            current, _ = _destination_snapshot(destination, max_bytes, digest_only=True)
            if current != baseline:
                raise ValueError("Animation destination changed before replacement")
            os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
