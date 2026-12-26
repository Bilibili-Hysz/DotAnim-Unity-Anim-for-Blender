# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Read signed Unity rest scales and convert between absolute and pose scales."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
import json
from math import isfinite
from operator import mul, truediv
from pathlib import Path
import re
from struct import Struct, unpack_from

from .codec import DEFAULT_MAX_ANIM_BYTES, parse_anim_file
from .evaluator import evaluate_curve
from .hierarchy import normalize_unity_path
from .ir import AnimClipIR, Keyframe
from .math_utils import Vec3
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


@dataclass(frozen=True, slots=True)
class BindScaleTable:
    by_path: dict[str, Vec3]
    by_name: dict[str, Vec3]
    ambiguous_names: frozenset[str]
    source_kind: str
    _relative: dict[str, Vec3 | None] = field(default_factory=dict, repr=False, compare=False)

    def resolve(self, path: str, leaf_name: str) -> Vec3 | None:
        path = normalize_unity_path(path)
        if path in self.by_path:
            return self.by_path[path]
        if path in self._relative:
            return self._relative[path]
        relative = path.partition("/")[2]
        if relative and relative in self.by_path:
            return self.by_path[relative]
        if leaf_name not in self.ambiguous_names:
            return self.by_name.get(leaf_name)
        return None


def _table(entries: Iterable[tuple[str, Vec3]], kind: str) -> BindScaleTable:
    paths = {}
    names = {}
    relative = {}
    ambiguous = set()
    for path, scale in entries:
        path = normalize_unity_path(path)
        if not path:
            continue
        # Unit and invalid siblings still make a leaf or relative path ambiguous.
        value = scale if is_non_unit_bind_scale(scale) else None
        leaf = path.rsplit("/", 1)[-1]
        if leaf in names:
            ambiguous.add(leaf)
        names[leaf] = value
        paths[path] = None if path in paths else value
        suffix = path.partition("/")[2]
        if suffix:
            relative[suffix] = None if suffix in relative else value
    # An exact unit path must win over a scaled path with the same suffix.
    relative.update((path, None) for path, scale in paths.items() if scale is None)
    return BindScaleTable(
        {path: scale for path, scale in paths.items() if scale},
        {name: scale for name, scale in names.items() if scale and name not in ambiguous},
        frozenset(ambiguous), kind, relative,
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


def _hierarchy(names, parents, scales, kind):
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

    return _table(((path_for(uid), scales.get(uid, _UNIT)) for uid in names), kind)


_NUMBERS = {
    ord("Y"): Struct("<h"), ord("I"): Struct("<i"), ord("L"): Struct("<q"),
    ord("F"): Struct("<f"), ord("D"): Struct("<d"),
}


def _properties(data, pos, end, count):
    """Decode only the needed scalar prefix. Never unpack array properties."""
    values = []
    for _ in range(count):
        if pos >= end:
            raise ValueError("Missing FBX property")
        code = data[pos]
        pos += 1
        if code == ord("S") and pos + 4 <= end:
            size, = unpack_from("<I", data, pos)
            pos += 4
            if size > _MAX_PATH or pos + size > end:
                raise ValueError("Invalid FBX string length")
            values.append(data[pos:pos + size])
            pos += size
        elif (number := _NUMBERS.get(code)) and pos + number.size <= end:
            values.append(number.unpack_from(data, pos)[0])
            pos += number.size
        else:
            raise ValueError("Invalid FBX scalar property")
    return values


def _binary_fbx(data):
    if len(data) < 27 or data[21:23] != b"\x1a\x00":
        raise ValueError("Invalid FBX header")
    version, = unpack_from("<I", data, 23)
    header = Struct("<QQQB" if version >= 7500 else "<IIIB")
    remaining = _MAX_NODES
    names, scales, parents = {}, {}, {}

    def nodes(pos, limit, *, root=False):
        nonlocal remaining
        while pos < limit:
            if pos + header.size > limit:
                raise ValueError("Truncated FBX node")
            end, count, size, length = header.unpack_from(data, pos)
            pos += header.size
            if end == count == size == length == 0:
                if not root and pos != limit:
                    raise ValueError("Invalid FBX terminator")
                return
            remaining -= 1
            start = pos + length
            if remaining < 0 or not length or end > limit or start + size > end or count > size:
                raise ValueError("Invalid FBX node bounds or node limit exceeded")
            yield data[pos:start], start, start + size, end, count
            pos = end
        if root:
            raise ValueError("Missing FBX terminator")

    # Fixed descent: Objects/Model/Properties70/P or Connections/C only.
    found_objects = False
    for section, _, children, limit, _ in nodes(27, len(data), root=True):
        if section not in (b"Objects", b"Connections"):
            continue
        if section == b"Objects":
            found_objects = True
        for tag, start, body, end, count in nodes(children, limit):
            if section == b"Connections":
                if tag == b"C" and count >= 3:
                    relation, child, parent = _properties(data, start, body, 3)
                    if relation == b"OO" and type(child) is int and type(parent) is int:
                        parents[child] = parent
                continue
            if tag != b"Model":
                continue
            uid, name = _properties(data, start, body, 2)
            if count < 2 or type(uid) is not int or not isinstance(name, bytes):
                raise ValueError("Invalid FBX model")
            names[uid] = name.removesuffix(b"\x00\x01Model").removeprefix(b"Model::").decode("utf-8")
            for block, _, props, stop, _ in nodes(body, end):
                if block != b"Properties70":
                    continue
                for key, first, last, _, length in nodes(props, stop):
                    if key == b"P" and _properties(data, first, last, 1)[0] == b"Lcl Scaling":
                        if length < 7:
                            raise ValueError("Incomplete FBX scale")
                        scales[uid] = tuple(_properties(data, first, last, 7)[4:])
    if not found_objects:
        raise ValueError("Missing FBX Objects section")
    return _hierarchy(names, parents, scales, "fbx")


_ASCII_TOKEN = re.compile(
    rb';[^\r\n]*|Model:\s*(-?\d+)\s*,\s*"Model::([^"\r\n]+)"\s*,\s*"[^"\r\n]*"\s*\{'
    rb'|P:\s*"Lcl Scaling"\s*,(?:\s*"[^"\r\n]*"\s*,){3}\s*([+\d.eE-]+)\s*,\s*([+\d.eE-]+)\s*,\s*([+\d.eE-]+)'
    rb'|C:\s*"OO"\s*,\s*(-?\d+)\s*,\s*(-?\d+)|"[^"\r\n]*"|[{}]'
)


def parse_fbx_bind_scales(data: bytes) -> BindScaleTable:
    if len(data) > _MAX_FBX_BYTES:
        raise ValueError("FBX exceeds the size limit")
    if data.startswith(_BINARY):
        return _binary_fbx(data)
    names, scales, parents = {}, {}, {}
    depth = model_depth = 0
    uid = None
    for index, match in enumerate(_ASCII_TOKEN.finditer(data)):
        if index >= _MAX_NODES or depth > _MAX_DEPTH:
            raise ValueError("FBX node limit exceeded")
        if match[1]:
            uid = int(match[1])
            names[uid] = match[2].decode("utf-8")
            depth += 1
            model_depth = depth
        elif match[3] and uid is not None:
            scales[uid] = tuple(map(float, match.group(3, 4, 5)))
        elif match[6]:
            parents[int(match[6])] = int(match[7])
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
    return _hierarchy(names, parents, scales, "fbx")


def parse_unity_prefab_bind_scales(text: str) -> BindScaleTable:
    objects, transforms, parents, scales = {}, {}, {}, {}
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
            target[uid] = int(dict(flow_mapping(value)).get("fileID", "0"))
        elif kind == "4" and key == "m_LocalScale":
            scales[uid] = parse_vector(value, "xyz")
    names = {uid: objects[obj] for uid, obj in transforms.items() if obj in objects}
    if not names:
        raise ValueError("Missing Unity transforms")
    return _hierarchy(names, parents, scales, "prefab")


def extract_anim_bind_scales(clip: AnimClipIR) -> BindScaleTable:
    start = clip.settings.start_time

    def sample(keys):
        time = start if keys[0].time <= start <= keys[-1].time else keys[0].time
        return evaluate_curve(keys, time)

    entries = (
        (track.path, tuple(map(sample, track.scale)))
        for track in clip.transform_tracks if track.scale and all(track.scale)
    )
    return _table(entries, "anim")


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
    return _table(((path, tuple(map(float, scale))) for path, scale in bones.items()), "json")


def load_bind_scales_from_file(path: Path) -> BindScaleTable:
    extension = path.suffix.lower()
    if extension == ".fbx":
        size = regular_file_size(path)
        if size > _MAX_FBX_BYTES:
            raise ValueError("FBX exceeds the size limit")
        with path.open("rb") as source:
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
