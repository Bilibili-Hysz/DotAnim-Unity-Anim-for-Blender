# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Read signed bind scales and compensate mirrored bone rest rotations."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from hashlib import sha1
from io import BytesIO, SEEK_END
import json
from itertools import combinations
from math import acos, copysign, hypot, isclose, isfinite
from operator import attrgetter, mul, truediv
from pathlib import Path
import re
from struct import Struct, unpack_from
from typing import BinaryIO
import zlib

from .codec import DEFAULT_MAX_ANIM_BYTES, parse_anim_file
from .evaluator import align_quaternion_keys, evaluate_curve, packed_rotation_samples
from .hierarchy import normalize_unity_path
from .ir import AnimClipIR, Keyframe, TransformTrack
from .math_utils import (
    Mat4, Quat, Vec3, blender_bone_quat_to_unity, cross, divide, dot, mat3_to_quat, mat4_inv_trs, mat4_mul,
    quat_conjugate, quat_dot, quat_mul, quat_normalize,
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
    _unit_names: frozenset[str] = field(default_factory=frozenset, repr=False)

    def resolve(self, path: str, leaf_name: str) -> Vec3 | None:
        scale = self.resolve_source_scale(path, leaf_name)
        return None if scale == _UNIT else scale

    def resolve_source_scale(self, path: str, leaf_name: str) -> Vec3 | None:
        """Include unit matches so recapture can distinguish a reset from a missing bone."""
        default = _UNIT if leaf_name in self._unit_names else None
        return self._resolve(path, leaf_name, self.by_path, self.by_name, self._relative, default)

    def resolve_rotation(self, path: str, leaf_name: str) -> Quat | None:
        return self._resolve(path, leaf_name, self.rotations_by_path, self.rotations_by_name, self._relative_rotations)

    def _resolve(self, path, leaf_name, by_path, by_name, relative_paths, default=None):
        path = normalize_unity_path(path)
        while path:
            if path in by_path:
                return by_path[path]
            if path in relative_paths:
                return relative_paths[path]
            path = path.partition("/")[2]
            if "/" not in path:
                break
        if leaf_name not in self.ambiguous_names:
            return by_name.get(leaf_name, default)
        return None


def _canonical_rotation(rotation: Quat) -> Quat:
    quat = quat_normalize(rotation)
    if next(component for component in quat if component) < 0:
        return tuple(-component for component in quat)
    return quat


def _suffix_consensus(candidates):
    scales = {scale for scale, _ in candidates}
    if None in scales:
        return None, None
    if _UNIT in scales:
        return (_UNIT, None) if len(scales) == 1 else (None, None)

    # Closeness is not transitive, so compare the full span of each axis.
    for axis in range(3):
        lo = min(scale[axis] for scale in scales)
        hi = max(scale[axis] for scale in scales)
        if (lo < 0) != (hi < 0) or not isclose(lo, hi, rel_tol=1e-4, abs_tol=1e-7):
            return None, None

    rotations = {_canonical_rotation(rot) if rot is not None else None for _, rot in candidates}
    if None in rotations:
        return (min(scales), None) if len(rotations) == 1 else (None, None)
    for left, right in combinations(rotations, 2):
        if 2 * acos(min(1.0, abs(quat_dot(left, right)))) > 1e-4:
            return None, None
    return min(scales), min(rotations)


def _table(entries: Iterable[tuple[str, Vec3, Quat | None]], kind: str, *, wrapper_paths=()) -> BindScaleTable:
    paths = {}
    names = {}
    candidates = defaultdict(list)
    ambiguous = set()
    remaining_chars = 64 << 20
    for path, scale, rotation in entries:
        path = normalize_unity_path(path)
        if not path:
            continue
        # Unit and invalid siblings still make a leaf or relative path ambiguous.
        non_unit = is_non_unit_bind_scale(scale)
        value = (
            scale if non_unit else (_UNIT if is_valid_bind_scale(scale) else None),
            rotation if rotation is not None and has_negative_bind_scale(scale) else None,
        )
        leaf = path.rsplit("/", 1)[-1]
        if path not in wrapper_paths or non_unit:
            if leaf in names:
                ambiguous.add(leaf)
            names[leaf] = value
        elif path == leaf:
            # An unqualified unit wrapper must not shadow a same-named limb.
            continue
        paths[path] = (None, None) if path in paths else value
        suffix = path.partition("/")[2]
        while "/" in suffix:
            remaining_chars -= len(suffix)
            if remaining_chars < 0:
                raise ValueError("Bind scale suffix index exceeds the limit")
            candidates[suffix].append(value)
            suffix = suffix.partition("/")[2]
    # An exact path also wins when a component is absent or ambiguous.
    relative_scales = {}
    relative_rotations = {}
    for suffix, values in candidates.items():
        relative_scales[suffix], relative_rotations[suffix] = _suffix_consensus(values)
    relative_scales.update((path, scale) for path, (scale, _) in paths.items() if scale in (None, _UNIT))
    relative_rotations.update((path, None) for path, (_, rot) in paths.items() if rot is None)
    return BindScaleTable(
        {path: scale for path, (scale, _) in paths.items() if scale and scale != _UNIT},
        {name: scale for name, (scale, _) in names.items() if scale and scale != _UNIT and name not in ambiguous},
        frozenset(ambiguous), kind,
        _relative=relative_scales,
        rotations_by_path={path: rot for path, (_, rot) in paths.items() if rot},
        rotations_by_name={name: rot for name, (_, rot) in names.items() if rot and name not in ambiguous},
        _relative_rotations=relative_rotations,
        _unit_names=frozenset(name for name, (scale, _) in names.items() if scale == _UNIT and name not in ambiguous),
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


def _hierarchy(names, parents, scales, rotations, kind, *, included=None, wrappers=()):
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
                   if included is None or uid in included), kind,
                  wrapper_paths={normalize_unity_path(path_for(uid)) for uid in wrappers})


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


_FBX_FLAGS = {b"RotationOrder", b"RotationActive", b"InheritType"}
_FBX_FIELDS = {b"Lcl Translation", b"Lcl Scaling", b"Lcl Rotation", b"PreRotation", b"PostRotation", *_FBX_FLAGS}
_FBX_LIMBS = {b"LimbNode", b"Limb"}
_FBX_BONE_TYPES = {b"", b"Null", b"Root", *_FBX_LIMBS}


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


def _link_matrix(values) -> Mat4 | None:
    if len(values) != 16 or not all(map(isfinite, values)):
        return None
    rows = tuple((values[i], values[i + 4], values[i + 8], values[i + 12]) for i in range(3))
    return (*rows, (0.0, 0.0, 0.0, 1.0))


def _binary_link(stream, end) -> Mat4 | None:
    if end - stream.tell() < 13:
        return None
    code, length, encoding, size = unpack_from("<cIII", _read_exact(stream, 13))
    if code not in (b"d", b"f") or length != 16 or encoding not in (0, 1) or stream.tell() + size != end:
        return None
    array = Struct(b"<16" + code)
    if encoding == 0:
        if size != array.size:
            return None
        raw = _read_exact(stream, size)
    else:
        if size > 1024:
            return None
        decoder = zlib.decompressobj()
        try:
            raw = decoder.decompress(_read_exact(stream, size), 129)
        except zlib.error:
            return None
        if len(raw) != array.size or not decoder.eof or decoder.unused_data:
            return None
    return _link_matrix(array.unpack(raw))


def _cluster_components(matrix: Mat4, model_scale: Vec3) -> tuple[Vec3, Quat | None] | None:
    columns = tuple(zip(*matrix[:3]))[:3]
    scale = tuple(hypot(*col) for col in columns)
    if not is_valid_bind_scale(scale):
        return None
    a, b, c = (divide(col, length) for col, length in zip(columns, scale))
    if max(abs(dot(a, b)), abs(dot(b, c)), abs(dot(c, a))) > 0.05:
        return None
    reflected = dot(a, cross(b, c)) < 0
    if has_negative_bind_scale(model_scale) and (model_scale[0] * model_scale[1] * model_scale[2] < 0) == reflected:
        signs = model_scale
    elif reflected:
        signs = (-1, 1, 1)
    else:
        return scale, None
    signed = tuple(copysign(length, sign) for length, sign in zip(scale, signs))
    axes = (divide(col, length) for col, length in zip(columns, signed))
    return signed, mat3_to_quat(tuple(zip(*axes)))


def _unit_ancestors(parent, parents, scales, links):
    for _ in range(_MAX_DEPTH):
        if parent is None:
            return True
        scale = scales.get(parent, _UNIT)
        if not is_valid_bind_scale(scale) or is_non_unit_bind_scale(scale):
            return False
        if parent in links:
            matrix = links[parent]
            components = _cluster_components(matrix, scale) if matrix is not None else None
            if components is None or is_non_unit_bind_scale(components[0]):
                return False
        parent = parents.get(parent)
    return False


def _clusters_match(first: Mat4, second: Mat4) -> bool:
    def reflected(matrix):
        a, b, c = (row[:3] for row in matrix[:3])
        return dot(a, cross(b, c)) < 0

    return reflected(first) == reflected(second) and all(
        abs(x - y) <= max(1e-5, 1e-2 * max(abs(x), abs(y)))
        for a, b in zip(first, second) for x, y in zip(a, b)
    )


def _strip_scale(matrix: Mat4, scale: Vec3) -> Mat4:
    divisors = (*scale, 1.0)
    return tuple(tuple(x / s for x, s in zip(row, divisors)) for row in matrix)


def _apply_cluster_links(links, parents, properties, scales, rotations):
    model_scales = scales.copy()
    for uid, matrix in links.items():
        if matrix is None:
            continue
        parent = parents.get(uid)
        if parent in links:
            parent_matrix = links[parent]
            if parent_matrix is None:
                continue
            inherit = properties.get(uid, {}).get(b"InheritType", (0,))[0]
            if inherit in (0, 2):
                # RrSs and Rrs both apply the child's rotation before any scale.
                components = _cluster_components(parent_matrix, model_scales.get(parent, _UNIT))
                if components is None:
                    continue
                parent_scale = components[0]
                parent_matrix = _strip_scale(parent_matrix, parent_scale)
            try:
                matrix = mat4_mul(mat4_inv_trs(parent_matrix), matrix)
            except ValueError:  # Singular parent bind matrix.
                continue
            if inherit == 0:
                # RrSs leaves Rc Sp Sc. The two diagonal scales commute.
                matrix = _strip_scale(matrix, parent_scale)
        elif not _unit_ancestors(parent, parents, model_scales, links):
            continue
        components = _cluster_components(matrix, model_scales.get(uid, _UNIT))
        if components is None:
            continue
        scales[uid], rotation = components
        if rotation is not None:
            # World rotation is never a substitute for a local rest rotation.
            rotations[uid] = rotation if parent in links else _fbx_rest_rotation(properties.get(uid, {}))


_ZERO = (0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class FbxModelNode:
    uid: int
    name: str
    subclass: str
    is_limb: bool
    parent_uid: int | None
    lcl_translation: Vec3 = _ZERO


@dataclass(frozen=True, slots=True)
class FbxHierarchy:
    nodes: dict[int, FbxModelNode]
    children: dict[int | None, tuple[int, ...]]


def _fbx_metadata(names, subclasses, connections, properties, attributes, clusters):
    # A skinned Model can also have OO links to non-Model nodes such as Clusters.
    parents = {child: parent for child, parent in connections if child in names and parent in names}
    limbs = {uid for uid, kind in subclasses.items() if kind in _FBX_LIMBS}
    links = {}
    for child, parent in connections:
        if child in attributes and parent in names:
            limbs.add(parent)
        if child in names and parent in clusters:
            matrix = clusters[parent]
            if child not in links:
                links[child] = matrix
            elif links[child] is not None and not _clusters_match(links[child], matrix):
                links[child] = None
    limbs.update(links)
    limb_names = {names[uid] for uid in limbs}
    included = {uid for uid, kind in subclasses.items() if kind in _FBX_BONE_TYPES}
    scales = {uid: fields[b"Lcl Scaling"] for uid, fields in properties.items() if b"Lcl Scaling" in fields}
    rotations = {uid: _fbx_rest_rotation(properties[uid]) for uid, scale in scales.items()
                 if has_negative_bind_scale(scale)}
    _apply_cluster_links(links, parents, properties, scales, rotations)
    wrappers = {
        uid for uid in included - limbs
        if subclasses[uid] == b"Null" and names[uid] in limb_names
        and is_valid_bind_scale(scales.get(uid, _UNIT)) and not is_non_unit_bind_scale(scales.get(uid, _UNIT))
    }
    table = _hierarchy(names, parents, scales, rotations, "fbx", included=included, wrappers=wrappers)
    nodes = {}
    children = defaultdict(list)
    for uid, name in names.items():
        parent = parents.get(uid)
        children[parent].append(uid)
        kind = subclasses[uid]
        if not isinstance(kind, bytes):
            raise ValueError("Invalid FBX model subclass")
        nodes[uid] = FbxModelNode(
            uid, name, kind.decode("utf-8", errors="replace"), uid in limbs, parent,
            properties.get(uid, {}).get(b"Lcl Translation", _ZERO),
        )
    return table, FbxHierarchy(nodes, {parent: tuple(ids) for parent, ids in children.items()})


def _binary_fbx_stream(stream: BinaryIO, size: int, data: bytes) -> tuple[BindScaleTable, FbxHierarchy]:
    if len(data) != 27 or not data.startswith(_BINARY + b"\x1a\x00"):
        raise ValueError("Invalid FBX header")
    version, = unpack_from("<I", data, 23)
    header = Struct("<QQQB" if version >= 7500 else "<IIIB")
    remaining = _MAX_NODES
    names, properties, subclasses, connections = {}, {}, {}, []
    attributes, clusters = set(), {}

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

    # Fixed descent skips Geometry and all arrays except Cluster/TransformLink.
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
            if tag in (b"Deformer", b"NodeAttribute") and count >= 3:
                uid, _, kind = _properties(stream, body, 3)
                if type(uid) is not int:
                    continue
                if tag == b"NodeAttribute" and kind in _FBX_LIMBS:
                    attributes.add(uid)
                elif tag == b"Deformer" and kind == b"Cluster":
                    for key, last, _, length in nodes(body, end):
                        if key == b"TransformLink" and length == 1 and (matrix := _binary_link(stream, last)):
                            clusters[uid] = matrix
                continue
            if tag != b"Model":
                continue
            uid, name, *subclass = _properties(stream, body, 3 if count >= 3 else 2)
            if count < 2 or type(uid) is not int or not isinstance(name, bytes):
                raise ValueError("Invalid FBX model")
            names[uid] = name.removesuffix(b"\x00\x01Model").removeprefix(b"Model::").decode("utf-8", errors="replace")
            subclasses[uid] = subclass[0] if subclass else b""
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
    return _fbx_metadata(names, subclasses, connections, properties, attributes, clusters)


_ASCII_TOKEN = re.compile(
    rb';[^\r\n]*|Model:\s*(-?\d+)\s*,\s*"Model::([^"\r\n]+)"\s*,\s*"([^"\r\n]*)"\s*\{'
    rb'|P:\s*"(Lcl Translation|Lcl Scaling|Lcl Rotation|PreRotation|PostRotation)"\s*,(?:\s*"[^"\r\n]*"\s*,){3}'
    rb'\s*([+\d.eE-]+)\s*,\s*([+\d.eE-]+)\s*,\s*([+\d.eE-]+)'
    rb'|P:\s*"(RotationOrder|RotationActive|InheritType)"\s*,(?:\s*"[^"\r\n]*"\s*,){3}\s*(-?\d+)'
    rb'|C:\s*"OO"\s*,\s*(-?\d+)\s*,\s*(-?\d+)'
    rb'|(?P<tag>Deformer|NodeAttribute):\s*(-?\d+)\s*,\s*"[^"\r\n]*"\s*,\s*"([^"\r\n]*)"\s*\{'
    rb'|TransformLink:\s*\*16\s*\{\s*a:\s*(?P<link>[+\d.eE,\s-]{1,2048})\}'
    rb'|\b(?:Model|P|C|Deformer|NodeAttribute|TransformLink):|"[^"\r\n]*"|[{}]'
)


def parse_fbx_bind_scales(data: bytes) -> BindScaleTable:
    return _parse_fbx_metadata(data)[0]


def parse_fbx_hierarchy(data: bytes) -> FbxHierarchy:
    return _parse_fbx_metadata(data)[1]


def _parse_fbx_metadata(data: bytes) -> tuple[BindScaleTable, FbxHierarchy]:
    if len(data) > _MAX_FBX_BYTES:
        raise ValueError("FBX exceeds the size limit")
    if data.startswith(_BINARY):
        return _binary_fbx_stream(BytesIO(data), len(data), data[:27])
    names, properties, subclasses, connections = {}, {}, {}, []
    attributes, clusters = set(), {}
    cluster = None
    cluster_depth = 0
    depth = model_depth = 0
    uid = None
    remaining = _MAX_NODES
    for match in _ASCII_TOKEN.finditer(data):
        if match[0].startswith((b"Model:", b"P:", b"C:", b"Deformer:", b"NodeAttribute:", b"TransformLink:")):
            remaining -= 1
        if remaining < 0 or depth > _MAX_DEPTH:
            raise ValueError("FBX node limit exceeded")
        if match[1]:
            uid = int(match[1])
            names[uid] = match[2].decode("utf-8", errors="replace")
            subclasses[uid] = match[3]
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
        elif match["tag"]:
            depth += 1
            if match["tag"] == b"NodeAttribute" and match[14] in _FBX_LIMBS:
                attributes.add(int(match[13]))
            elif match["tag"] == b"Deformer" and match[14] == b"Cluster":
                cluster, cluster_depth = int(match[13]), depth
        elif match["link"] and cluster is not None and depth == cluster_depth:
            try:
                matrix = _link_matrix(tuple(map(float, match["link"].split(b","))))
            except ValueError:
                continue
            if matrix is not None:
                clusters[cluster] = matrix
        elif match[0] == b"{":
            depth += 1
        elif match[0] == b"}":
            if depth == cluster_depth:
                cluster = None
            if depth == model_depth:
                uid = None
            depth -= 1
            if depth < 0:
                raise ValueError("Unexpected FBX closing brace")
    if depth or not names:
        raise ValueError("Invalid ASCII FBX models")
    return _fbx_metadata(names, subclasses, connections, properties, attributes, clusters)


@dataclass(frozen=True, slots=True)
class BlenderBoneSnapshot:
    name: str
    parent_name: str | None = None
    head: Vec3 = _ZERO
    local_translation: Vec3 | None = None


@dataclass(frozen=True, slots=True)
class BlenderObjectSnapshot:
    uid: int
    name: str
    type: str
    parent_uid: int | None = None
    parent_type: str = "OBJECT"
    parent_bone: str = ""
    location: Vec3 = _ZERO
    bones: tuple[BlenderBoneSnapshot, ...] = ()


@dataclass(frozen=True, slots=True)
class FbxNameMatchResult:
    object_names: dict[int, str]
    bone_names: dict[tuple[int, str], str]
    ambiguous_count: int
    matched_object_uids: frozenset[int] = frozenset()
    matched_bone_keys: frozenset[tuple[int, str]] = frozenset()


_SUFFIX = re.compile(r"\.\d{3,}$")
_OBJECT_TYPES = {"Mesh": "MESH", "Camera": "CAMERA", "Light": "LIGHT"}


def _import_name(name: str) -> str:
    # Reproduce Blender 4.2's byte limit, including split UTF-8 characters.
    raw = name.encode()
    if len(raw) <= 63:
        return name
    prefix = raw[:55].decode(errors="replace")
    while len(prefix.encode()) > 55:
        prefix = prefix[:-1]
    return prefix + "_" + sha1(raw).hexdigest()[:7]


def _name_family(name):
    # A second copy of a 63-byte name loses its last four bytes to the .NNN suffix.
    return _SUFFIX.sub("", name).encode()[:59]


def _name_rank(name, source):
    if name == source:
        return 2
    imported = _import_name(source)
    base = _SUFFIX.sub("", name)
    if base != name and len(name.encode()) == 63 and imported.startswith(base):
        return 1
    if name == imported or (base != name and base == _SUFFIX.sub("", imported)):
        return 1
    return 0


def _distance(position, translation, scale):
    return round(hypot(*(x - y * scale for x, y in zip(position, translation))), 6)


def _unit_distance(position, translation):
    return min(_distance(position, translation, scale) for scale in (1.0, 0.01, 100.0))


def _unique_pairs(scores):
    """Reserve only mutually unique best choices. Revisit ties after reservations."""
    pairs = {}
    while scores:
        best = {}
        for key, score in scores.items():
            for side, item in enumerate(key):
                previous = best.get((side, item))
                if previous is None or score > previous[0]:
                    best[side, item] = score, key
                elif score == previous[0]:
                    best[side, item] = score, None
        chosen = {a: b for a, b in scores if best[0, a][1] == best[1, b][1] == (a, b)}
        if not chosen:
            break
        pairs.update(chosen)
        used = set(chosen.values())
        scores = {(a, b): score for (a, b), score in scores.items() if a not in chosen and b not in used}
    return pairs, len({a for a, _ in scores})


def _branch_shapes(children, identifier):
    """Index descendant names and topology from the leaves up, ignoring sibling order."""
    shapes = {}

    def shape(parent, depth):
        if depth > _MAX_DEPTH:
            raise ValueError("Cyclic or excessively deep hierarchy")
        if parent not in shapes:
            branches = [
                (_name_family(_import_name(child.name)), shape(identifier(child), depth + 1))
                for child in children.get(parent, ())
            ]
            shapes[parent] = tuple(sorted(branches))
        return shapes[parent]

    for parent in children:
        shape(parent, 0)
    return shapes


def _match_siblings(items, nodes, positions, *, bone_shapes=None, limb_shapes=None):
    """Compare like-named siblings in a common unit system, independent of input order."""
    groups = defaultdict(list)
    for node in nodes:
        groups[_name_family(_import_name(node.name))].append(node)
    families = defaultdict(list)
    for item in items:
        families[_name_family(_import_name(item.name))].append(item)
    scores = {}
    for base, family in families.items():
        candidates = groups.get(base)
        if not candidates:
            continue
        longest = max(hypot(*node.lcl_translation) for node in candidates)
        extent = max(hypot(*positions[item.name]) for item in family)
        scale = extent / longest if longest and extent else 1.0
        # A pre-existing Prop can shift Prop and Prop.001 to Prop.001 and Prop.002.
        # An overlapping literal name then provides no evidence of identity.
        candidate_names = {node.name for node in candidates}
        shifted = (len(family) > 1 and all(_SUFFIX.search(item.name) for item in family)
                   and any(item.name not in candidate_names for item in family))
        for item in family:
            for node in candidates:
                rank = _name_rank(item.name, node.name)
                if not rank:
                    continue
                if bone_shapes is not None and bone_shapes[item.name] != limb_shapes[node.uid]:
                    continue
                if len(family) == len(candidates):
                    distance = _distance(positions[item.name], node.lcl_translation, scale)
                else:
                    distance = _unit_distance(positions[item.name], node.lcl_translation)
                scores[item.name, node.uid] = (0 if shifted else rank), -distance
    return _unique_pairs(scores)


def _match_bone_tree(children, positions, owner, limbs, bone_shapes=None, limb_shapes=None):
    matched = {}
    ambiguous = 0
    pending = [(None, owner)]
    while pending:
        parent, uid = pending.pop()
        bones = children.get(parent, ())
        nodes = limbs.get(uid, ())
        if not bones:
            continue
        pairs, ties = _match_siblings(bones, nodes, positions, bone_shapes=bone_shapes, limb_shapes=limb_shapes)
        if bone_shapes is not None and len(pairs) + ties != len(bones):
            return None
        ambiguous += ties
        matched.update(pairs)
        pending.extend(pairs.items())
    return matched, ambiguous


def _limb_count(owner, limbs):
    pending = [owner]
    count = 0
    while pending:
        children = limbs.get(pending.pop(), ())
        count += len(children)
        pending.extend(node.uid for node in children)
    return count


def _ancestor_score(arm, owner, objects, nodes):
    depth = exact = 0
    distance = 0.0
    obj = arm
    while obj is not None and owner is not None and depth < _MAX_DEPTH:
        node = nodes[owner]
        rank = _name_rank(obj.name, node.name)
        if not rank:
            break
        depth += 1
        exact += rank == 2
        distance += _unit_distance(obj.location, node.lcl_translation)
        obj = objects.get(obj.parent_uid)
        owner = node.parent_uid
    return depth, -distance, exact


def match_fbx_unity_names(
    objects: Iterable[BlenderObjectSnapshot], hierarchy: FbxHierarchy,
) -> FbxNameMatchResult:
    """Anchor skeletons first so Blender's object creation order cannot change paths."""
    objects = {obj.uid: obj for obj in objects}
    nodes = hierarchy.nodes
    limbs = defaultdict(list)
    for node in nodes.values():
        if node.is_limb:
            limbs[node.parent_uid].append(node)

    # 1. Compare whole skeletons, then use the owner chain to break ties between rigs.
    limb_shapes = _branch_shapes(limbs, attrgetter("uid"))
    owners = defaultdict(list)
    sizes = {}
    for owner in limbs:
        if owner is not None and nodes[owner].is_limb:
            continue
        owners[limb_shapes[owner]].append(owner)
        sizes[owner] = _limb_count(owner, limbs)
    scores = {}
    trees = {}
    for arm in objects.values():
        if arm.type != "ARMATURE" or not arm.bones:
            continue
        children = defaultdict(list)
        heads = {bone.name: bone.head for bone in arm.bones}
        positions = {}
        for bone in arm.bones:
            children[bone.parent_name].append(bone)
            origin = heads.get(bone.parent_name, _ZERO)
            positions[bone.name] = bone.local_translation or tuple(x - y for x, y in zip(bone.head, origin))
        bone_shapes = _branch_shapes(children, attrgetter("name"))
        candidates = {}
        for owner in owners.get(bone_shapes.get(None), ()):
            if len(arm.bones) == 1 and owner is not None and not _name_rank(arm.name, nodes[owner].name):
                continue
            tree = _match_bone_tree(children, positions, owner, limbs, bone_shapes, limb_shapes)
            if tree is not None:
                candidates[owner] = tree
        exact_shape = bool(candidates)
        if not exact_shape:
            # Extra controls and omitted end bones leave the shared parent chains intact.
            for owner, size in sizes.items():
                tree = _match_bone_tree(children, positions, owner, limbs)
                matched, _ = tree
                if not matched or 2 * len(matched) < min(size, len(arm.bones)):
                    continue
                if len(matched) == 1 and (owner is None or not _name_rank(arm.name, nodes[owner].name)):
                    continue
                candidates[owner] = tree
        distinct_owners = {nodes[owner].name for owner in candidates if owner is not None}
        for owner, tree in candidates.items():
            matched, _ = tree
            exact = sum(name == nodes[uid].name for name, uid in matched.items())
            distance = sum(_unit_distance(positions[name], nodes[uid].lcl_translation)
                           for name, uid in matched.items())
            ancestry = _ancestor_score(arm, owner, objects, nodes)
            if not ancestry[0] and len(distinct_owners) > 1:
                # With no matching owner, suffixes cannot identify a rig among equally complete skeletons.
                exact = distance = 0
            scores[arm.uid, owner] = exact_shape, len(matched), ancestry, exact, -distance
            trees[arm.uid, owner] = tree

    anchors, ambiguous = _unique_pairs(scores)
    bone_ids = {}
    object_names = {}
    bone_names = {}
    for arm_uid, owner in anchors.items():
        matched, ties = trees[arm_uid, owner]
        ambiguous += ties
        for name, uid in matched.items():
            bone_ids[arm_uid, name] = uid
            if name != nodes[uid].name:
                bone_names[arm_uid, name] = nodes[uid].name
        if owner is None:
            object_names[arm_uid] = ""

    # 2. Walk up from folded Nulls, including consecutive identically named wrappers.
    used = set(anchors.values()) | set(bone_ids.values())
    for arm_uid, owner in tuple(anchors.items()):
        parent = objects[arm_uid].parent_uid
        while parent in objects and owner is not None:
            owner = nodes[owner].parent_uid
            if owner is None or owner in used or parent in anchors or nodes[owner].is_limb:
                break
            if not _name_rank(objects[parent].name, nodes[owner].name):
                break
            anchors[parent] = owner
            used.add(owner)
            parent = objects[parent].parent_uid

    # 3. Descend from anchored objects, individual bones, and the scene root.
    children = defaultdict(list)
    for obj in objects.values():
        if obj.uid in anchors or obj.type == "ARMATURE":
            continue
        if obj.parent_type == "BONE":
            key = (obj.parent_uid, obj.parent_bone)
            if key not in bone_ids:
                continue
        else:
            key = obj.parent_uid
        children[key].append(obj)
    # Pool reparented skins by FBX parent so sibling rigs compete for each mesh only once.
    skins = defaultdict(list)
    pending = [(None, None), *anchors.items(), *bone_ids.items()]
    while pending or skins:
        kinds = defaultdict(list)
        if pending:
            parent, owner = pending.pop()
            for obj in children.get(parent, ()):
                kinds[obj.type].append(obj)
        else:
            parent = None
            owner, kinds["MESH"] = skins.popitem()
        for kind, siblings in kinds.items():
            candidates = [nodes[uid] for uid in hierarchy.children.get(owner, ())
                          if uid not in used and not nodes[uid].is_limb
                          and _OBJECT_TYPES.get(nodes[uid].subclass, "EMPTY") == kind]
            positions = {obj.name: obj.location for obj in siblings}
            pairs, ties = _match_siblings(siblings, candidates, positions)
            ambiguous += ties
            for obj in siblings:
                if obj.name in pairs:
                    uid = pairs[obj.name]
                    anchors[obj.uid] = uid
                    used.add(uid)
                    pending.append((obj.uid, uid))
            if (kind == "MESH" and owner is not None and parent in objects
                    and objects[parent].type == "ARMATURE" and len(pairs) < len(siblings)):
                skins[nodes[owner].parent_uid].extend(obj for obj in siblings if obj.name not in pairs)
    for uid, owner in anchors.items():
        if owner is not None and nodes[owner].name and objects[uid].name != nodes[owner].name:
            object_names[uid] = nodes[owner].name
    return FbxNameMatchResult(object_names, bone_names, ambiguous, frozenset(anchors), frozenset(bone_ids))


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


def load_fbx_metadata_from_file(path: Path) -> tuple[BindScaleTable, FbxHierarchy]:
    size = regular_file_size(path)
    if size > _MAX_FBX_BYTES:
        raise ValueError("FBX exceeds the size limit")
    with path.open("rb") as source:
        header = source.read(27)
        if header.startswith(_BINARY):
            metadata = _binary_fbx_stream(source, size, header)
            if source.seek(0, SEEK_END) != size:
                raise ValueError("FBX size changed while reading")
            return metadata
        data = header + source.read(max(0, size + 1 - len(header)))
    if len(data) != size:
        raise ValueError("FBX size changed while reading")
    return _parse_fbx_metadata(data)


def load_fbx_hierarchy_from_file(path: Path) -> FbxHierarchy:
    return load_fbx_metadata_from_file(path)[1]


def load_bind_scales_from_file(path: Path) -> BindScaleTable:
    extension = path.suffix.lower()
    if extension == ".fbx":
        return load_fbx_metadata_from_file(path)[0]
    if extension == ".anim":
        return extract_anim_bind_scales(parse_anim_file(path))
    if extension in (".prefab", ".unity"):
        return parse_unity_prefab_bind_scales(read_bounded_text(path, max_bytes=DEFAULT_MAX_ANIM_BYTES))
    if extension == ".json":
        return parse_bind_scale_json(read_bounded_text(path, max_bytes=16 << 20))
    raise ValueError("Unsupported bind scale file")
