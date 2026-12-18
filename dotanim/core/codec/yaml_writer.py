# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Deterministic Unity YAML serialization for the AnimationClip IR."""

import os
import re
from collections.abc import Iterator
from dataclasses import replace
from io import StringIO
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO

from ..ir import (
    AnimClipIR,
    ClipBinding,
    ClipType,
    FloatTrack,
    Keyframe,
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
    format_scalar,
)
from .yaml_bindings import (
    binding_key,
    float_clip_binding,
    transform_clip_bindings,
)
from .yaml_parser import parse_anim_file, validate_key_numbers, validate_key_time


def _vector(axes: str, values: tuple[float, ...]) -> str:
    return "{" + ", ".join(f"{axis}: {format_scalar(value)}" for axis, value in zip(axes, values, strict=True)) + "}"


def _curve_value(keys: tuple[Keyframe, ...], axes: str, field: str) -> str:
    if axes:
        return _vector(axes, tuple(getattr(key, field) for key in keys))
    return format_scalar(getattr(keys[0], field))


def _emit_curve(
    target: TextIO,
    track: FloatTrack | TransformTrack,
    channels: tuple[list[Keyframe], ...],
    axes: str,
    component: str = "",
) -> None:
    if len(channels) != (len(axes) or 1):
        raise ValueError(f"Unity curve at {track.path!r} requires {len(axes) or 1} components")
    if any(len(channel) != len(channels[0]) for channel in channels):
        raise ValueError(f"Unity vector curve at {track.path!r} requires equal component key counts")
    target.write("      serializedVersion: 2\n")
    target.write("      m_Curve:\n" if channels[0] else "      m_Curve: []\n")
    for keys in zip(*channels, strict=True):
        first = keys[0]
        for key in keys:
            validate_key_time(key.time)
            validate_key_numbers(key.value, key.in_slope, key.out_slope, key.in_weight, key.out_weight)
        if axes and any(
            key.time != first.time
            or key.tangent_mode != first.tangent_mode
            or key.weighted_mode != first.weighted_mode
            for key in keys[1:]
        ):
            raise ValueError(f"Unity vector curve at {track.path!r} requires matching key times and tangent modes")
        target.write(
            f"      - serializedVersion: 3\n"
            f"        time: {format_scalar(first.time)}\n"
            f"        value: {_curve_value(keys, axes, 'value')}\n"
            f"        inSlope: {_curve_value(keys, axes, 'in_slope')}\n"
            f"        outSlope: {_curve_value(keys, axes, 'out_slope')}\n"
            f"        tangentMode: {first.tangent_mode}\n"
            f"        weightedMode: {first.weighted_mode}\n"
            f"        inWeight: {_curve_value(keys, axes, 'in_weight')}\n"
            f"        outWeight: {_curve_value(keys, axes, 'out_weight')}\n"
        )
    if isinstance(track, TransformTrack) and component:
        meta = track.curve_meta(component)
        for field, val in zip(CURVE_FIELDS, meta, strict=True):
            target.write(f"      {field}: {val}\n")
    else:
        for field, attribute in CURVE_FIELDS.items():
            target.write(f"      {field}: {getattr(track, attribute)}\n")


_REFERENCE_FIELD = re.compile(r"[ \t]*(fileID|guid|type)[ \t]*:[ \t]*(-?[0-9]+|[a-fA-F0-9]+)[ \t]*")


def is_valid_object_reference(value: object) -> bool:
    if not isinstance(value, str) or not value.startswith("{") or not value.endswith("}"):
        return False
    fields = {}
    for entry in value[1:-1].split(","):
        match = _REFERENCE_FIELD.fullmatch(entry)
        if match is None or match[1] in fields:
            return False
        fields[match[1]] = match[2]
    if (
        fields.keys() not in ({"fileID"}, {"fileID", "guid", "type"})
        or any(not re.fullmatch(r"-?[0-9]+", fields[name]) for name in ("fileID", "type") if name in fields)
        or ("guid" in fields and not re.fullmatch(r"[0-9a-fA-F]{32}", fields["guid"]))
    ):
        return False
    file_id = fields["fileID"]
    digits = file_id.removeprefix("-").lstrip("0") or "0"
    if len(digits) > 19:
        return False
    fid = -int(digits) if file_id.startswith("-") else int(digits)
    return -(1 << 63) <= fid < (1 << 63)


def _object_reference(value: str) -> str:
    if not is_valid_object_reference(value):
        raise ValueError(f"Invalid Unity object reference: {value!r}")
    return value


def _normalized_script(script: str) -> str:
    if isinstance(script, str):
        script = script.strip() or "{fileID: 0}"
    return _object_reference(script)


def _merged_bindings(clip: AnimClipIR) -> Iterator[ClipBinding]:
    saved = {}
    conflicts = []
    for binding in clip.bindings:
        if saved.setdefault(binding_key(binding), binding) != binding:
            conflicts.append(binding)
    derived = chain(transform_clip_bindings(clip.transform_tracks), map(float_clip_binding, clip.float_tracks))
    for binding in derived:
        binding = replace(binding, script=_normalized_script(binding.script))
        original = saved.pop(binding_key(binding), None)
        yield replace(original, is_int_curve=binding.is_int_curve or original.is_int_curve) if original else binding
    yield from saved.values()
    yield from conflicts


def _emit_bindings(target: TextIO, clip: AnimClipIR, version: int) -> None:
    target.write("  m_ClipBindingConstant:\n")
    bindings = _merged_bindings(clip)
    first = next(bindings, None)
    if first is None:
        target.write("    genericBindings: []\n")
    else:
        target.write("    genericBindings:\n")
        for binding in chain((first,), bindings):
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
    target.write("    pptrCurveMapping: []\n")


def _emit_clip(target: TextIO, clip: AnimClipIR, yaml_version: int | None) -> None:
    version = clip.yaml_version if yaml_version is None else yaml_version
    if version not in (6, 7, 8):
        raise ValueError(f"Unsupported Unity YAML version: {version}")

    if any(
        binding.metadata and version < 8 or binding.is_serialize_reference_curve and version < 7
        for binding in clip.bindings
    ):
        raise ValueError(f"Unity YAML version {version} cannot preserve the clip binding metadata")

    def emit_clip_field(field: str) -> None:
        target.write(f"  {field}: {format_scalar(getattr(clip, CLIP_FIELDS[field]))}\n")

    end_time = clip.settings.stop_time
    latest_key: float | None = None

    def include_key_times(keys: list[Keyframe]) -> None:
        nonlocal latest_key
        if end_time == 0 and not clip.settings._preserve_zero_stop and keys:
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

    for section, (field, axes) in TRANSFORM_SECTIONS.items():
        tracks = [
            (track, channels) for track in clip.transform_tracks if (channels := getattr(track, field)) is not None
        ]
        target.write(f"  {section}:\n" if tracks else f"  {section}: []\n")
        for track, channels in tracks:
            target.write("  - curve:\n")
            _emit_curve(target, track, channels, axes, field)
            target.write(f"    path: {format_scalar(track.path)}\n")
            include_key_times(channels[0])
        if section == "m_RotationCurves":
            target.write("  m_CompressedRotationCurves: []\n")

    target.write("  m_FloatCurves:\n" if clip.float_tracks else "  m_FloatCurves: []\n")
    float_wrapper = "  - serializedVersion: 2\n    curve:\n" if version >= 7 else "  - curve:\n"
    for track in clip.float_tracks:
        target.write(float_wrapper)
        _emit_curve(target, track, (track.keyframes,), "")
        target.write(
            f"    attribute: {format_scalar(track.attribute)}\n    path: {format_scalar(track.path)}\n"
            f"    classID: {track.class_id}\n    script: {_normalized_script(track.script)}\n"
        )
        if version >= 7:
            target.write(f"    flags: {track.flags}\n")
        include_key_times(track.keyframes)
    target.write("  m_PPtrCurves: []\n")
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
    _emit_clip(target, clip, yaml_version)
    return target.getvalue()


def write_anim_file(clip: AnimClipIR, path: str | os.PathLike[str], *, yaml_version: int | None = None) -> None:
    """Atomically replace a .anim file with a UTF-8, LF-terminated clip."""
    destination = Path(os.path.abspath(path))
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
            _emit_clip(target, clip, yaml_version)
        if destination.exists():
            if destination.suffix.casefold() != ".anim" or destination.is_symlink():
                raise ValueError("Expected a regular .anim destination")
            if skipped := parse_anim_file(destination).overwrite_blockers:
                raise ValueError(f"Cannot overwrite a clip with skipped sections ({', '.join(skipped)})")
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
