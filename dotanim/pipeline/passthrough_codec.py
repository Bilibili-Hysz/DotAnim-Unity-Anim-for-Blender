# SPDX-License-Identifier: GPL-3.0-or-later
"""Read and write the scalar and vector tracks preserved on Blender Actions."""

import base64
import json
import zlib
from collections import OrderedDict
from dataclasses import asdict, fields
from hashlib import sha256
from math import isfinite, nan
from operator import attrgetter
from sys import getsizeof

from ..core.codec import DEFAULT_MAX_ANIM_BYTES, parse_anim_text
from ..core.codec.yaml_parser import validate_key_numbers, validate_key_time
from ..core.codec.yaml_writer import is_valid_object_reference
from ..core.ir import FloatTrack, Keyframe, OpaqueSectionPayload, TransformTrack
from ..core.yaml_lexer import RAW_REFERENCE_FIELDS

_MAX_COMPRESSED_BYTES = 4 * 1024 * 1024
_MAX_ENTRIES = 16
_MAX_TOTAL_BYTES = 8 * 1024 * 1024
_MAX_ENTRY_BYTES = 2 * 1024 * 1024
_CODEC_VERSION = 1
_CACHE: OrderedDict[tuple[int, str, bytes], tuple[int, tuple]] = OrderedDict()
_CHANNELS = {"position": 3, "scale": 3, "euler": 3, "rotation": 4}
# This wire order is independent of the dataclass field order.
_KEY_FIELDS = (
    "time", "value", "in_slope", "out_slope", "tangent_mode", "weighted_mode", "in_weight", "out_weight",
)
_key_tuple = attrgetter(*_KEY_FIELDS)
_POSITIONAL_KEYS = tuple(field.name for field in fields(Keyframe)) == _KEY_FIELDS


def metadata_row(record):
    row = {}
    for field in fields(record):
        value = getattr(record, field.name)
        row[field.name] = str(value) if field.name in RAW_REFERENCE_FIELDS else value
    return row


def encode_passthrough(tracks, *, compact=False) -> str | None:
    """Keep legacy JSON and z85 writes by default. Compact writes explicitly opt into z64."""
    rows = [metadata_row(track) for track in tracks]
    raw = json.dumps(rows, default=_key_tuple if compact else asdict, separators=(",", ":"))
    return _pack(raw, compact=compact)


def _pack(raw, *, compact):
    if len(raw) > DEFAULT_MAX_ANIM_BYTES:
        return None
    if not compact and len(raw) < 4096:
        return raw
    compressed = zlib.compress(raw.encode("ascii"))
    if len(compressed) > _MAX_COMPRESSED_BYTES:
        return None
    if compact:
        return "z64:" + base64.b64encode(compressed).decode("ascii")
    return "z85:" + base64.b85encode(compressed).decode("ascii")


def encode_opaque(payload: OpaqueSectionPayload) -> str | None:
    """Store only the original blocks. Rebuild the index on read."""
    raw = json.dumps([payload.source_yaml_version, payload.raw_sha256, *payload.raw_blocks], separators=(",", ":"))
    return _pack(raw, compact=True)


def decode_opaque(payload) -> OpaqueSectionPayload:
    row = read_rows(payload)
    if not isinstance(row, list) or len(row) != 6 or not all(isinstance(item, str) for item in row[1:]):
        raise ValueError("Malformed opaque payload")
    version, digest, pptr, integer, mapping, bindings = row
    if type(version) is not int or version not in (6, 7, 8):
        raise ValueError("Invalid opaque source version")
    source = (
        f"AnimationClip:\n  serializedVersion: {version}\n  m_SampleRate: 60\n"
        f"  m_PPtrCurves:\n{pptr}  m_IntCurves:\n{integer}"
        f"  m_ClipBindingConstant:\n    genericBindings:\n{bindings}    pptrCurveMapping:\n{mapping}"
    )
    clip = parse_anim_text(source)
    opaque = clip.opaque_sections
    if (clip.overwrite_blockers or not opaque or opaque.raw_sha256 != digest
            or opaque.raw_blocks != (pptr, integer, mapping, bindings)):
        raise ValueError("Invalid opaque passthrough data")
    return opaque


def _unpack(payload: bytes) -> bytes:
    if payload.startswith(b"z64:"):
        if len(payload) - 4 > 4 * ((_MAX_COMPRESSED_BYTES + 2) // 3):
            raise ValueError("Oversized passthrough metadata")
        compressed = base64.b64decode(payload[4:], validate=True)
    elif payload.startswith(b"z85:"):
        if len(payload) - 4 > (_MAX_COMPRESSED_BYTES * 5 + 3) // 4:
            raise ValueError("Oversized passthrough metadata")
        compressed = base64.b85decode(payload[4:])
    else:
        if len(payload) > DEFAULT_MAX_ANIM_BYTES:
            raise ValueError("Oversized passthrough metadata")
        return payload
    if len(compressed) > _MAX_COMPRESSED_BYTES:
        raise ValueError("Oversized passthrough metadata")
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(compressed, DEFAULT_MAX_ANIM_BYTES + 1)
    except zlib.error as error:
        raise ValueError("Invalid passthrough metadata") from error
    if len(raw) > DEFAULT_MAX_ANIM_BYTES or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid passthrough metadata")
    return raw


def _json_float(token: str) -> float:
    # Only literal Infinity and -Infinity (handled by JSON separately) can encode steps.
    value = float(token)
    # Flag decimal overflow for per-track rejection, preserving valid siblings.
    return value if isfinite(value) else nan


def _payload_bytes(payload) -> bytes:
    if isinstance(payload, str):
        return payload.encode("utf-8")
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload)
    raise TypeError("Invalid passthrough payload")


def read_rows(payload):
    """Return independent JSON rows for legacy dictionary and inspector callers."""
    return json.loads(_unpack(_payload_bytes(payload)), parse_float=_json_float)


def _stored_keys(rows):
    if not isinstance(rows, list):
        raise ValueError
    keys = []
    for row in rows:
        if isinstance(row, list) and len(row) == 8:
            key = Keyframe(*row) if _POSITIONAL_KEYS else Keyframe(**dict(zip(_KEY_FIELDS, row, strict=True)))
        elif isinstance(row, dict):
            key = Keyframe(**row)
        else:
            raise ValueError
        if type(key.tangent_mode) is not int or type(key.weighted_mode) is not int:
            raise ValueError
        numbers = key.value, key.in_slope, key.out_slope, key.in_weight, key.out_weight
        if type(key.time) not in (float, int) or any(type(n) not in (float, int) for n in numbers):
            raise ValueError
        validate_key_time(key.time)
        validate_key_numbers(*numbers)
        keys.append(key)
    return keys


def stored_track(entry, *, transform):
    """Validate one stored row without replacing any of its JSON containers."""
    if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
        raise ValueError
    if any(
        type(entry[name]) is not int
        for name in ("pre_infinity", "post_infinity", "rotation_order", "flags", "class_id")
        if name in entry
    ):
        raise ValueError
    if not transform:
        if (
            not isinstance(entry.get("attribute"), str)
            or "class_id" not in entry
            or not is_valid_object_reference(entry.get("script", "{fileID: 0}"))
            or type(entry.get("is_int_curve", False)) is not bool
        ):
            raise ValueError
        return FloatTrack(**(entry | {"keyframes": _stored_keys(entry["keyframes"])}))
    row = entry.copy()
    for name, width in _CHANNELS.items():
        if (channels := entry.get(name)) is not None:
            if not isinstance(channels, list) or len(channels) != width:
                raise ValueError
            row[name] = tuple(_stored_keys(keys) for keys in channels)
    meta = entry.get("section_meta", {})
    if not isinstance(meta, dict) or not all(
        isinstance(v, list) and len(v) == 3 and all(type(i) is int for i in v) for v in meta.values()
    ):
        raise ValueError
    row["section_meta"] = {name: tuple(v) for name, v in meta.items()}
    return TransformTrack(**row)


def _freeze(track):
    row = metadata_row(track)
    if isinstance(track, FloatTrack):
        row["keyframes"] = tuple(map(_key_tuple, track.keyframes))
    else:
        for name in _CHANNELS:
            if row[name] is not None:
                row[name] = tuple(tuple(map(_key_tuple, keys)) for keys in row[name])
        row["section_meta"] = tuple(track.section_meta.items())
    return tuple(row.items())


def _materialize(items):
    row = dict(items)
    if "keyframes" in row:
        row["keyframes"] = [Keyframe(*key) for key in row["keyframes"]]
        return FloatTrack(**row)
    for name in _CHANNELS:
        if row[name] is not None:
            row[name] = tuple([Keyframe(*key) for key in keys] for keys in row[name])
    row["section_meta"] = dict(row["section_meta"])
    return TransformTrack(**row)


def _size(value) -> int:
    # All containers in the validated snapshot are tuples. Count shared scalars
    # each time to conservatively bound the retained Python object graph.
    size = getsizeof(value)
    if isinstance(value, tuple):
        size += sum(map(_size, value))
    return size


def clear_passthrough_cache() -> None:
    _CACHE.clear()


def _cache_tracks(key, tracks):
    frozen = tuple(map(_freeze, tracks))
    size = _size(key) + _size(frozen)
    if size > min(_MAX_ENTRY_BYTES, _MAX_TOTAL_BYTES):
        return
    _CACHE[key] = size, frozen
    total = sum(cost for cost, _ in _CACHE.values())
    while len(_CACHE) > _MAX_ENTRIES or total > _MAX_TOTAL_BYTES:
        _, (cost, _) = _CACHE.popitem(last=False)
        total -= cost


def decode_passthrough(payload, *, transform: bool) -> tuple[list[FloatTrack | TransformTrack], bool]:
    """Return fresh tracks and a damage flag. Preserve valid siblings of malformed rows."""
    data = _payload_bytes(payload)
    cache_key = None
    if len(data) <= _MAX_ENTRY_BYTES:
        cache_key = (_CODEC_VERSION, "transform" if transform else "float", sha256(data).digest())
        if cached := _CACHE.get(cache_key):
            _CACHE.move_to_end(cache_key)
            return [_materialize(items) for items in cached[1]], False
    raw = _unpack(data)
    if len(raw) > _MAX_ENTRY_BYTES:
        cache_key = None
    rows = json.loads(raw, parse_float=_json_float)
    del raw
    if not isinstance(rows, list):
        raise ValueError("Expected a list of passthrough tracks")
    tracks = []
    malformed = False
    for row in rows:
        try:
            tracks.append(stored_track(row, transform=transform))
        except (KeyError, TypeError, ValueError, OverflowError):
            malformed = True
    if cache_key and not malformed:
        _cache_tracks(cache_key, tracks)
    return tracks, malformed
