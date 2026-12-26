# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Read signed bind scales and compensate mirrored bone rest rotations."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from io import BytesIO, SEEK_END
import json
from math import acos, hypot, isfinite
from operator import mul, truediv
from pathlib import Path
import re
from struct import Struct, unpack_from
from typing import BinaryIO

from .codec import DEFAULT_MAX_ANIM_BYTES, parse_anim_file
from .evaluator import align_quaternion_keys, evaluate_curve, packed_rotation_samples
from .hierarchy import normalize_unity_path
from .ir import AnimClipIR, Keyframe, TransformTrack
from .math_utils import (
    Quat, Vec3, blender_bone_quat_to_unity, quat_conjugate, quat_mul, quat_normalize,
    unity_bone_quat_to_blender, unity_euler_to_quat,
)
from .yaml_lexer import flow_mapping, parse_string, parse_vector, read_bounded_text, regular_file_size

MIN_BIND_SCALE_ABS = 1e-6
UNIT_SCALE_TOL = 1e-4
_MAX_FBX_BYTES = 512 << 20
_MAX_NODES = 250_000
_MAX_DEPTH = 64
_MAX_PATH = 4096
_BINARY = b"Kaydara FBX Binary  \x00"
_UNIT = (1.0, 1.0, 1.0)
_Channels = tuple[list[Keyframe], list[Keyframe], list[Keyframe]]


def is_valid_bind_scale(scale: Sequence[float]) -> bool:
    try:
        return len(scale) == 3 and all(
            type(v) in (float, int) and isfinite(v) and abs(v) >= MIN_BIND_SCALE_ABS for v in scale
        )
    except (TypeError, OverflowError):
        return False


def is_non_unit_bind_scale(scale: Sequence[float]) -> bool:
    return is_valid_bind_scale(scale) and any(abs(v - 1.0) > UNIT_SCALE_TOL for v in scale)


def has_negative_bind_scale(scale: Sequence[float]) -> bool:
    return is_valid_bind_scale(scale) and any(v < 0.0 for v in scale)


def is_valid_bind_rot_offset(quat: Sequence[float]) -> bool:
    try:
        return (
            len(quat) == 4
            and all(type(v) in (float, int) and isfinite(v) for v in quat)
            and hypot(*quat) >= 1e-6
        )
    except (TypeError, OverflowError):
        return False


def compute_bind_rot_offset(fbx_rest_rot: Quat, blender_rest_rot: Quat) -> Quat | None:
    """Return the right-side correction mapping source rest to Blender bone rest."""
    if not is_valid_bind_rot_offset(fbx_rest_rot) or not is_valid_bind_rot_offset(blender_rest_rot):
        return None
    offset = quat_normalize(quat_mul(quat_conjugate(quat_normalize(fbx_rest_rot)), quat_normalize(blender_rest_rot)))
    if 2 * acos(min(1.0, abs(offset[0]))) <= 1e-3:
        return None
    return tuple(-v for v in offset) if offset[0] < 0 else offset


def apply_bind_rot_offset(local_rot_blender: Quat, offset: Quat) -> Quat:
    return quat_normalize(quat_mul(local_rot_blender, offset))


def remove_bind_rot_offset(local_rot_blender: Quat, offset: Quat) -> Quat:
    return quat_normalize(quat_mul(local_rot_blender, quat_conjugate(offset)))


def denormalize_rot_sample(unity_rot: Quat, offset_blender: Quat) -> Quat:
    return quat_normalize(quat_mul(unity_rot, blender_bone_quat_to_unity(quat_conjugate(offset_blender))))


@dataclass(frozen=True, slots=True)
class BindCompensation:
    scales: dict[str, Vec3] = field(default_factory=dict)
    rot_offsets: dict[str, Quat] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return not self.scales and not self.rot_offsets


@dataclass(frozen=True, slots=True)
class BindScaleTable:
    by_path: dict[str, Vec3]
    by_name: dict[str, Vec3]
    ambiguous_names: frozenset[str]
    source_kind: str
    _relative: dict[str, Vec3 | None] = field(default_factory=dict, repr=False, compare=False)
    rotations_by_path: dict[str, Quat] = field(default_factory=dict)
    rotations_by_name: dict[str, Quat] = field(default_factory=dict)
    _relative_rotations: dict[str, Quat | None] = field(default_factory=dict, repr=False, compare=False)

    def resolve(self, path: str, leaf_name: str) -> Vec3 | None:
        return self._resolve(path, leaf_name, self.by_path, self.by_name, self._relative)

    def resolve_rotation(self, path: str, leaf_name: str) -> Quat | None:
        return self._resolve(path, leaf_name, self.rotations_by_path, self.rotations_by_name, self._relative_rotations)

    def _resolve(self, path, leaf_name, by_path, by_name, relative_paths):
        path = normalize_unity_path(path)
        if path in by_path:
            return by_path[path]
        if path in relative_paths:
            return relative_paths[path]
        relative = path.partition("/")[2]
        if relative and relative in by_path:
            return by_path[relative]
        if leaf_name not in self.ambiguous_names:
            return by_name.get(leaf_name)
        return None


def _table(entries: Iterable[tuple[str, Vec3, Quat | None]], kind: str) -> BindScaleTable:
    paths = {}
    names = {}
    relative = {}
    ambiguous = set()
    for path, scale, rotation in entries:
        path = normalize_unity_path(path)
        if not path:
            continue
        # Unit and invalid siblings still make a leaf or relative path ambiguous.
        value = (
            scale if is_non_unit_bind_scale(scale) else None,
            rotation if rotation is not None and has_negative_bind_scale(scale) else None,
        )
        leaf = path.rsplit("/", 1)[-1]
        if leaf in names:
            ambiguous.add(leaf)
        names[leaf] = value
        paths[path] = (None, None) if path in paths else value
        suffix = path.partition("/")[2]
        if suffix:
            relative[suffix] = (None, None) if suffix in relative else value
    # An exact path also wins when a component is absent or ambiguous.
    relative_scales = {path: scale for path, (scale, _) in relative.items()}
    relative_scales.update((path, None) for path, (scale, _) in paths.items() if scale is None)
    relative_rotations = {path: rot for path, (_, rot) in relative.items()}
    relative_rotations.update((path, None) for path, (_, rot) in paths.items() if rot is None)
    return BindScaleTable(
        {path: scale for path, (scale, _) in paths.items() if scale},
        {name: scale for name, (scale, _) in names.items() if scale and name not in ambiguous},
        frozenset(ambiguous), kind,
        _relative=relative_scales,
        rotations_by_path={path: rot for path, (_, rot) in paths.items() if rot},
        rotations_by_name={name: rot for name, (_, rot) in names.items() if rot and name not in ambiguous},
        _relative_rotations=relative_rotations,
    )


def _convert(keys, factor, operation):
    return [
        replace(
            key,
            value=operation(key.value, factor),
            in_slope=operation(key.in_slope, factor),
            out_slope=operation(key.out_slope, factor),
        )
        for key in keys
    ]


def normalize_scale_channels(channels: _Channels, bind_scale: Vec3) -> _Channels:
    return tuple(_convert(keys, s, truediv) for keys, s in zip(channels, bind_scale, strict=True))


def denormalize_scale_channels(channels: _Channels, bind_scale: Vec3) -> _Channels:
    return tuple(_convert(keys, s, mul) for keys, s in zip(channels, bind_scale, strict=True))


def denormalize_scale_sample(sample: Vec3, bind_scale: Vec3) -> Vec3:
    return tuple(v * s for v, s in zip(sample, bind_scale, strict=True))


def _hierarchy(names, parents, scales, rotations, kind, *, included=None):
    paths = {}
    depths = {}
    # A long shared prefix can expand to many times the source size.
    remaining_chars = 32 << 20

    def path_for(uid, depth=1):
        nonlocal remaining_chars
        if depth > _MAX_DEPTH:
            raise ValueError("Cyclic or excessively deep hierarchy")
        if uid not in paths:
            parent = parents.get(uid)
            prefix = path_for(parent, depth + 1) + "/" if parent in names else ""
            depths[uid] = depths.get(parent, 0) + 1
            length = len(prefix) + len(names[uid])
            remaining_chars -= length
            if depths[uid] > _MAX_DEPTH or length > _MAX_PATH or remaining_chars < 0:
                raise ValueError("Hierarchy path exceeds the limit")
            paths[uid] = prefix + names[uid]
        return paths[uid]

    return _table(((path_for(uid), scales.get(uid, _UNIT), rotations.get(uid)) for uid in names
                   if included is None or uid in included), kind)


_NUMBERS = {
    ord("Y"): Struct("<h"), ord("I"): Struct("<i"), ord("L"): Struct("<q"),
    ord("C"): Struct("<B"), ord("F"): Struct("<f"), ord("D"): Struct("<d"),
}


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated FBX data")
    return data


def _properties(stream: BinaryIO, end: int, count: int):
    """Decode only the needed scalar prefix. Never unpack array properties."""
    pos = stream.tell()
    values = []
    for _ in range(count):
        if pos >= end:
            raise ValueError("Missing FBX property")
        code = _read_exact(stream, 1)[0]
        pos += 1
        if code == ord("S") and pos + 4 <= end:
            size, = unpack_from("<I", _read_exact(stream, 4))
            pos += 4
            if size > _MAX_PATH or pos + size > end:
                raise ValueError("Invalid FBX string length")
            values.append(_read_exact(stream, size))
            pos += size
        elif (number := _NUMBERS.get(code)) and pos + number.size <= end:
            values.append(number.unpack(_read_exact(stream, number.size))[0])
            pos += number.size
        else:
            raise ValueError("Invalid FBX scalar property")
    return values


def _fbx_euler_to_quat(rx_deg: float, ry_deg: float, rz_deg: float, order: int = 0) -> Quat:
    # FBX and Unity enumerate the same extrinsic orders. XYZ applies Rz * Ry * Rx.
    return unity_euler_to_quat(rx_deg, ry_deg, rz_deg, rotation_order=order)


_FBX_FLAGS = {b"RotationOrder", b"RotationActive"}
_FBX_FIELDS = {b"Lcl Scaling", b"Lcl Rotation", b"PreRotation", b"PostRotation", *_FBX_FLAGS}
_FBX_BONE_TYPES = {b"", b"LimbNode", b"Limb", b"Null", b"Root"}


def _fbx_rest_rotation(fields) -> Quat | None:
    zero = (0.0, 0.0, 0.0)
    if not fields.get(b"RotationActive", (0,))[0]:
        return _fbx_euler_to_quat(*fields.get(b"Lcl Rotation", zero))
    order, = fields.get(b"RotationOrder", (0,))
    if order == 6:
        order = 0
    if order not in range(6):
        return None
    pre = _fbx_euler_to_quat(*fields.get(b"PreRotation", zero))
    local = _fbx_euler_to_quat(*fields.get(b"Lcl Rotation", zero), order=int(order))
    post = _fbx_euler_to_quat(*fields.get(b"PostRotation", zero))
    return quat_normalize(quat_mul(quat_mul(pre, local), quat_conjugate(post)))


def _fbx_table(names, included, connections, properties):
    # A skinned Model can also have OO links to non-Model nodes such as Clusters.
    parents = {child: parent for child, parent in connections if child in names and parent in names}
    scales = {uid: fields[b"Lcl Scaling"] for uid, fields in properties.items() if b"Lcl Scaling" in fields}
    rotations = {uid: _fbx_rest_rotation(properties[uid]) for uid, scale in scales.items()
                 if has_negative_bind_scale(scale)}
    return _hierarchy(names, parents, scales, rotations, "fbx", included=included)


def _binary_fbx_stream(stream: BinaryIO, size: int) -> BindScaleTable:
    if size > _MAX_FBX_BYTES:
        raise ValueError("FBX exceeds the size limit")
    stream.seek(0)
    data = _read_exact(stream, 27)
    if size < 27 or not data.startswith(_BINARY + b"\x1a\x00"):
        raise ValueError("Invalid FBX header")
    version, = unpack_from("<I", data, 23)
    header = Struct("<QQQB" if version >= 7500 else "<IIIB")
    remaining = _MAX_NODES
    names, properties, included, connections = {}, {}, set(), []

    def nodes(pos, limit, *, root=False):
        """Yield with the stream at the property list. Skip unread subtrees on resume."""
        nonlocal remaining
        stream.seek(pos)
        while pos < limit:
            if pos + header.size > limit:
                raise ValueError("Truncated FBX node")
            end, count, prop_size, length = header.unpack(_read_exact(stream, header.size))
            pos += header.size
            if end == count == prop_size == length == 0:
                if not root and pos != limit:
                    raise ValueError("Invalid FBX terminator")
                return
            remaining -= 1
            body = pos + length + prop_size
            if remaining < 0 or not length or end > limit or body > end or count > prop_size:
                raise ValueError("Invalid FBX node bounds or node limit exceeded")
            yield _read_exact(stream, length), body, end, count
            stream.seek(end)
            pos = end
        if root:
            raise ValueError("Missing FBX terminator")

    # Fixed descent: Objects/Model/Properties70/P or Connections/C only.
    found_objects = False
    for section, children, limit, _ in nodes(27, size, root=True):
        if section not in (b"Objects", b"Connections"):
            continue
        if section == b"Objects":
            found_objects = True
        for tag, body, end, count in nodes(children, limit):
            if section == b"Connections":
                if tag == b"C" and count >= 3:
                    relation, child, parent = _properties(stream, body, 3)
                    if relation == b"OO" and type(child) is int and type(parent) is int:
                        connections.append((child, parent))
                continue
            if tag != b"Model":
                continue
            uid, name, *subclass = _properties(stream, body, 3 if count >= 3 else 2)
            if count < 2 or type(uid) is not int or not isinstance(name, bytes):
                raise ValueError("Invalid FBX model")
            names[uid] = name.removesuffix(b"\x00\x01Model").removeprefix(b"Model::").decode("utf-8", errors="replace")
            if not subclass or subclass[0] in _FBX_BONE_TYPES:
                included.add(uid)
            for block, props, stop, _ in nodes(body, end):
                if block != b"Properties70":
                    continue
                for key, last, _, length in nodes(props, stop):
                    if key != b"P" or length < 5:
                        continue
                    field_name, = _properties(stream, last, 1)
                    if field_name not in _FBX_FIELDS:
                        continue
                    required = 5 if field_name in _FBX_FLAGS else 7
                    if length < required:
                        continue
                    values = tuple(_properties(stream, last, required - 1)[3:])
                    if not all(isinstance(v, (float, int)) and isfinite(v) for v in values):
                        raise ValueError("Invalid FBX transform property")
                    properties.setdefault(uid, {})[field_name] = values
    if not found_objects:
        raise ValueError("Missing FBX Objects section")
    return _fbx_table(names, included, connections, properties)


_ASCII_TOKEN = re.compile(
    rb';[^\r\n]*|Model:\s*(-?\d+)\s*,\s*"Model::([^"\r\n]+)"\s*,\s*"([^"\r\n]*)"\s*\{'
    rb'|P:\s*"(Lcl Scaling|Lcl Rotation|PreRotation|PostRotation)"\s*,(?:\s*"[^"\r\n]*"\s*,){3}'
    rb'\s*([+\d.eE-]+)\s*,\s*([+\d.eE-]+)\s*,\s*([+\d.eE-]+)'
    rb'|P:\s*"(RotationOrder|RotationActive)"\s*,(?:\s*"[^"\r\n]*"\s*,){3}\s*(-?\d+)'
    rb'|C:\s*"OO"\s*,\s*(-?\d+)\s*,\s*(-?\d+)|\b(?:Model|P|C):|"[^"\r\n]*"|[{}]'
)


def parse_fbx_bind_scales(data: bytes) -> BindScaleTable:
    if len(data) > _MAX_FBX_BYTES:
        raise ValueError("FBX exceeds the size limit")
    if data.startswith(_BINARY):
        return _binary_fbx_stream(BytesIO(data), len(data))
    names, properties, included, connections = {}, {}, set(), []
    depth = model_depth = 0
    uid = None
    remaining = _MAX_NODES
    for match in _ASCII_TOKEN.finditer(data):
        if match[0].startswith((b"Model:", b"P:", b"C:")):
            remaining -= 1
        if remaining < 0 or depth > _MAX_DEPTH:
            raise ValueError("FBX node limit exceeded")
        if match[1]:
            uid = int(match[1])
            names[uid] = match[2].decode("utf-8", errors="replace")
            if match[3] in _FBX_BONE_TYPES:
                included.add(uid)
            depth += 1
            model_depth = depth
        elif match[4] and uid is not None:
            values = tuple(map(float, match.group(5, 6, 7)))
            if not all(isfinite(v) for v in values):
                raise ValueError("Invalid FBX transform property")
            properties.setdefault(uid, {})[match[4]] = values
        elif match[8] and uid is not None:
            properties.setdefault(uid, {})[match[8]] = (int(match[9]),)
        elif match[10]:
            connections.append((int(match[10]), int(match[11])))
        elif match[0] == b"{":
            depth += 1
        elif match[0] == b"}":
            if depth == model_depth:
                uid = None
            depth -= 1
            if depth < 0:
                raise ValueError("Unexpected FBX closing brace")
    if depth or not names:
        raise ValueError("Invalid ASCII FBX models")
    return _fbx_table(names, included, connections, properties)


def parse_unity_prefab_bind_scales(text: str) -> BindScaleTable:
    objects, transforms, parents, scales, rotations = {}, {}, {}, {}, {}
    kind = None
    for line in text.splitlines():
        if line.startswith("---"):
            header = re.match(r"--- !u!(1|4) &(-?\d+)", line)
            kind = header[1] if header else None
            if header:
                uid = int(header[2])
            continue
        if not kind or not line.startswith("  "):
            continue
        key, _, value = line[2:].partition(":")
        value = value.strip()
        if kind == "1" and key == "m_Name":
            objects[uid] = parse_string(value)
        elif kind == "4" and key in ("m_GameObject", "m_Father"):
            target = transforms if key == "m_GameObject" else parents
            reference = dict(flow_mapping(value))
            if key == "m_Father" and "guid" in reference:
                continue
            target[uid] = int(reference.get("fileID", "0"))
        elif kind == "4" and key == "m_LocalScale":
            scales[uid] = parse_vector(value, "xyz")
        elif kind == "4" and key == "m_LocalRotation":
            rotation = parse_vector(value, "wxyz")
            if is_valid_bind_rot_offset(rotation):
                rotations[uid] = unity_bone_quat_to_blender(quat_normalize(rotation))
    names = {uid: objects[obj] for uid, obj in transforms.items() if obj in objects}
    if not names:
        raise ValueError("Missing Unity transforms")
    return _hierarchy(names, parents, scales, rotations, "prefab")


def _anim_rest_rotation(track: TransformTrack, start: float) -> Quat | None:
    if track.rotation and all(track.rotation):
        modes = track.curve_meta("rotation")[:2]
        channels = align_quaternion_keys(packed_rotation_samples(track.rotation), [modes] * 4)
        x, y, z, w = (evaluate_curve(keys, start, *modes) for keys in channels)
        rotation = (w, x, y, z)
    elif track.euler and all(track.euler):
        pre, post, order = track.curve_meta("euler")
        angles = tuple(evaluate_curve(keys, start, pre, post) for keys in track.euler)
        rotation = unity_euler_to_quat(*angles, rotation_order=order if 0 <= order < 6 else 4)
    else:
        return None
    if is_valid_bind_rot_offset(rotation):
        return unity_bone_quat_to_blender(quat_normalize(rotation))
    return None


def extract_anim_bind_scales(clip: AnimClipIR) -> BindScaleTable:
    start = clip.settings.start_time

    def sample(keys):
        time = start if keys[0].time <= start <= keys[-1].time else keys[0].time
        return evaluate_curve(keys, time)

    scalar_scales = {}
    for track in clip.float_tracks:
        if track.class_id != 4 or not track.keyframes:
            continue
        prefix, _, axis = track.attribute.partition(".")
        if prefix == "m_LocalScale" and axis in ("x", "y", "z"):
            scalar_scales.setdefault(track.path, {})[axis] = sample(track.keyframes)

    def entries():
        for track in clip.transform_tracks:
            axes = scalar_scales.pop(track.path, {})
            if not axes and not (track.scale and all(track.scale)):
                continue
            channels = track.scale or ([], [], [])
            scale = tuple(sample(keys) if keys else axes.get(axis, 1.0)
                          for axis, keys in zip("xyz", channels, strict=True))
            rotation = _anim_rest_rotation(track, start) if has_negative_bind_scale(scale) else None
            yield track.path, scale, rotation
        for path, axes in scalar_scales.items():
            yield path, tuple(axes.get(axis, 1.0) for axis in "xyz"), None

    return _table(entries(), "anim")


def parse_bind_scale_json(text: str) -> BindScaleTable:
    try:
        bones = json.loads(text)
    except RecursionError as error:
        raise ValueError("Excessively nested bind scales") from error
    if isinstance(bones, dict) and ("schema_version" in bones or isinstance(bones.get("bones"), dict)):
        if type(bones.get("schema_version")) is not int or bones["schema_version"] != 1:
            raise ValueError("Unsupported bind scale schema")
        bones = bones.get("bones")
    if not isinstance(bones, dict) or any(
        not normalize_unity_path(path) or not isinstance(scale, list) or not is_valid_bind_scale(scale)
        for path, scale in bones.items()
    ):
        raise ValueError("Invalid bind scale data")
    return _table(((path, tuple(map(float, scale)), None) for path, scale in bones.items()), "json")


def load_bind_scales_from_file(path: Path) -> BindScaleTable:
    extension = path.suffix.lower()
    if extension == ".fbx":
        size = regular_file_size(path)
        if size > _MAX_FBX_BYTES:
            raise ValueError("FBX exceeds the size limit")
        with path.open("rb") as source:
            if source.read(27).startswith(_BINARY):
                table = _binary_fbx_stream(source, size)
                if source.seek(0, SEEK_END) != size:
                    raise ValueError("FBX size changed while reading")
                return table
            source.seek(0)
            data = source.read(size + 1)
        if len(data) != size:
            raise ValueError("FBX size changed while reading")
        return parse_fbx_bind_scales(data)
    if extension == ".anim":
        return extract_anim_bind_scales(parse_anim_file(path))
    if extension in (".prefab", ".unity"):
        return parse_unity_prefab_bind_scales(read_bounded_text(path, max_bytes=DEFAULT_MAX_ANIM_BYTES))
    if extension == ".json":
        return parse_bind_scale_json(read_bounded_text(path, max_bytes=16 << 20))
    raise ValueError("Unsupported bind scale file")
