# SPDX-License-Identifier: GPL-3.0-or-later
"""Local inverse-solver dependencies and per-slot Exact Source track snapshots."""

from __future__ import annotations

import base64
import json
import sys
import zlib
from array import array
from collections import OrderedDict
from dataclasses import dataclass, fields
from functools import cache, lru_cache
from hashlib import sha256
from math import isfinite
from operator import attrgetter
from struct import pack
from types import MappingProxyType

from ..core.codec.yaml_bindings import is_humanoid_float_track
from ..core.humanoid import (
    HUMAN_BONE_DEFAULT_MASS,
    IK_GOALS,
    MUSCLE_BY_NAME,
    TDOF_BONES,
    TDOF_CHANNELS,
    BoneCalibration,
    HumanoidCalibration,
)
from ..core.humanoid.body_frame import COMPLETE_BODY_BONES
from ..core.humanoid.muscle_solver import folded_muscle_sources, muscle_fold_target, twist_links
from ..core.ir import FloatTrack, Keyframe, ObjectRef
from ..platform import blend_schema as schema
from ..platform.action_io import (
    POSE_CHANNEL_DEFAULTS,
    curve_modifier_state,
    iter_action_slots,
    slot_binding_key,
    slot_metadata_owner,
)
from ..platform.clip_properties import ACTION_WIDE_BINDING, as_mapping
from ..platform.session_state import has_multiple_object_slots
from .clip_metadata import IK_GOAL_ATTRS, MOTION_CHANNELS
from .track_codec import parent_rest, rotation_channel

SOURCE_FIDELITY_KEY = schema.SOURCE_FIDELITY_KEY
SNAPSHOT_VERSION = 1
DIGEST_VERSION = 1
_MAX_SOURCE_FIDELITY_BYTES = 4 * 1024 * 1024
_MAX_SOURCE_FIDELITY_EXPANDED_BYTES = 16 * 1024 * 1024
_MAX_SOURCE_FIDELITY_KEYS = 200_000
_CHECKSUM_PREFIX = b'{"sha256":"'
_CHECKSUM_END = b'",'
_CHECKSUM_HEADER_SIZE = len(_CHECKSUM_PREFIX) + 64 + len(_CHECKSUM_END)
BODY_MASS_BONES = frozenset(HUMAN_BONE_DEFAULT_MASS)
BODY_ORIENTATION_BONES = frozenset(
    (
        "Hips",
        "Spine",
        "Chest",
        "UpperChest",
        "LeftShoulder",
        "RightShoulder",
        "LeftUpperArm",
        "RightUpperArm",
        "LeftUpperLeg",
        "RightUpperLeg",
    )
)
_ROOT_FIELDS = attrgetter(
    "hips_parent_q", "hips_parent_pos", "hips_tpose_q", "hips_rest_rot_unity", "hips_rest_pos_unity", "body_rest_q"
)
_GLOBAL_FIELDS = attrgetter(
    "human_scale", "has_translation_dof", "upper_arm_twist", "lower_arm_twist", "upper_leg_twist", "lower_leg_twist"
)
_BONE_FIELDS = attrgetter(*(f.name for f in fields(BoneCalibration)))
_KEY_FIELDS = attrgetter(*(f.name for f in fields(Keyframe)))
_TRACK_FIELDS = tuple(f.name for f in fields(FloatTrack) if f.name != "keyframes")


def _mapped(humans, calibration):
    return frozenset(calibration.bone_map[h] for h in humans if h in calibration.bone_map)


def bone_tdof_dependency_bones(human_bone: str, calibration: HumanoidCalibration) -> frozenset[str]:
    return _mapped((human_bone,), calibration)


def bone_muscle_dependency_bones(human_bone: str, calibration: HumanoidCalibration) -> frozenset[str]:
    return _with_twist_parents({human_bone}, calibration)


def _with_twist_parents(humans, calibration):
    links = twist_links(calibration)
    closure = set(humans)
    while True:
        previous = len(closure)
        for parent, (child, share) in links.items():
            if child in closure and share < 1.0:
                closure.add(parent)
            if parent in closure and share == 0.0:
                closure.add(child)
        if len(closure) == previous:
            return _mapped(closure, calibration)


def root_q_dependency_bones(calibration: HumanoidCalibration) -> frozenset[str]:
    return _with_twist_parents(BODY_ORIENTATION_BONES, calibration)


def root_t_dependency_bones(calibration: HumanoidCalibration) -> frozenset[str]:
    return _mapped(BODY_MASS_BONES, calibration)


def ik_goal_dependency_bones(goal_human: str, calibration: HumanoidCalibration) -> frozenset[str]:
    chain = set()
    while goal_human in calibration.bones and goal_human not in chain:
        chain.add(goal_human)
        goal_human = calibration.bones[goal_human].parent_human_bone
    return (
        root_t_dependency_bones(calibration)
        | root_q_dependency_bones(calibration)
        | _with_twist_parents(chain, calibration)
    )


def humanoid_dependencies(calibration):
    groups = {"root_t": root_t_dependency_bones(calibration), "root_q": root_q_dependency_bones(calibration)}
    groups.update(("ik_goal:" + h, ik_goal_dependency_bones(h, calibration)) for h in IK_GOALS)
    groups.update(("bone:" + h, bone_muscle_dependency_bones(h, calibration)) for h in sorted(calibration.bones))
    groups.update(
        ("tdof:" + h, bone_tdof_dependency_bones(h, calibration)) for h in TDOF_BONES if h in calibration.bones
    )
    return groups


def _canonical(value):
    if isinstance(value, float):
        return pack("<d", 0.0 if value == 0.0 else value).hex()
    if isinstance(value, (list, tuple)):
        return tuple(map(_canonical, value))
    return value


def _bytes(value):
    return json.dumps(_canonical(value), separators=(",", ":")).encode("ascii")


def calibration_group_digest(
    dep_rig_bones: frozenset[str], calibration: HumanoidCalibration, *, include_root_frame: bool = False
) -> str:
    records = []
    links = twist_links(calibration)
    for name in sorted(dep_rig_bones):
        human = calibration.rig_to_human[name]
        bone = calibration.bones[human]
        parent = calibration.bones.get(bone.parent_human_bone)
        # TDOF uses the parent's post frame.
        parent_frame = parent.post_q if parent and human in TDOF_BONES else None
        folded = folded_muscle_sources(human, calibration.bones)
        # Preserve the v1 presence bits for Chest and Head, and False for an ordinary Spine.
        fold_flag = human in ("Chest", "Head") and not folded
        if human == "Spine" and folded:
            fold_flag = folded
        if human.endswith("UpperArm"):
            # The parent is already hashed. Record only deviations from that shoulder mapping
            # so existing snapshots keep their original False bit on standard arm chains.
            fold_flag = (not folded) != (bone.parent_human_bone == human.removesuffix("UpperArm") + "Shoulder")
        records.append((name, human, _BONE_FIELDS(bone), parent_frame, fold_flag, links.get(human)))
    root = _ROOT_FIELDS(calibration) if include_root_frame else None
    # Partial rigs can change horizontal mass landmarks without changing scale.
    # Distinguish their RootT/IK records even when the rest pose is symmetric.
    if (
        include_root_frame and not COMPLETE_BODY_BONES <= calibration.bones.keys()
        and {"LeftUpperArm", "RightUpperArm", "LeftUpperLeg", "RightUpperLeg"} <= calibration.bones.keys()
        and root_t_dependency_bones(calibration) <= dep_rig_bones
    ):
        root = (*root, calibration.body_rest_pos)
    return sha256(_bytes((_GLOBAL_FIELDS(calibration), root, records))).hexdigest()


def _curve_digest(curve):
    keys, samples = curve.keyframe_points, curve.sampled_points
    digest = sha256(
        _bytes(
            (
                curve.mute,
                curve.extrapolation,
                curve.auto_smoothing,
                [curve_modifier_state(m) for m in curve.modifiers],
                len(keys),
                len(samples),
            )
        )
    )
    for points, props, kind, width in (
        (samples, ("co",), "f", 2),
        (keys, ("co", "handle_left", "handle_right"), "f", 2),
        (keys, ("interpolation", "handle_left_type", "handle_right_type", "easing"), "i", 1),
        (keys, ("amplitude", "back", "period"), "f", 1),
    ):
        if points:
            buffer = array(kind, [0]) * (len(points) * width)
            for prop in props:
                points.foreach_get(prop, buffer)
                if sys.byteorder != "little":
                    buffer.byteswap()
                digest.update(buffer)
    return digest.hexdigest()


def _bone_digest(armature, name, fcurves, curve_digest, *, rotation=True, location=True, is_active: bool = True):
    bone = armature.pose.bones[name]
    props = ([rotation_channel(bone)] if rotation else []) + (["location"] if location else [])
    # Neutral unanimated scale retains the digest of flat Actions saved before scale tracking.
    if (is_active and tuple(bone.scale) != POSE_CHANNEL_DEFAULTS["scale"]) or any(
        (bone.path_from_id("scale"), i) in fcurves for i in range(3)
    ):
        props.append("scale")
    components = []
    for prop in props:
        path = bone.path_from_id(prop)
        defaults = getattr(bone, prop) if is_active else POSE_CHANNEL_DEFAULTS[prop]
        for index, value in enumerate(defaults):
            curve = fcurves.get((path, index))
            components.append(curve_digest(curve) if curve is not None else value)
    return sha256(_bytes((name, bone.rotation_mode, props, components))).hexdigest()


def _group_digest(deps, bone_digest):
    return sha256("".join(bone_digest(name) for name in sorted(deps)).encode("ascii")).hexdigest()


def group_fingerprints(armature, calibration, fcurves, dependencies, is_active: bool = True):
    # Overlapping body and IK groups share the expensive bulk RNA reads for this invocation only.
    curve_digest = cache(_curve_digest)

    @cache
    def bone_digest(name, rotation, location):
        return _bone_digest(
            armature, name, fcurves, curve_digest, rotation=rotation, location=location, is_active=is_active
        )

    @cache
    def cal_digest(deps, root):
        return calibration_group_digest(deps, calibration, include_root_frame=root)

    result = {}
    for group, deps in dependencies.items():
        root = group.startswith(("root_", "ik_goal:"))
        rotation, location = not group.startswith("tdof:"), not group.startswith("bone:")
        result[group] = (
            cal_digest(deps, root),
            _group_digest(
                deps, lambda name, rotation=rotation, location=location: bone_digest(name, rotation, location)
            ),
        )
    return result


def _source_group(attribute, calibration):
    if muscle := MUSCLE_BY_NAME.get(attribute):
        human = muscle_fold_target(muscle.bone, calibration.bones) or muscle.bone
        return "bone:" + human if human in calibration.bones else None
    if attribute in TDOF_CHANNELS:
        return "tdof:" + TDOF_CHANNELS[attribute]
    if attribute in IK_GOAL_ATTRS:
        return "ik_goal:" + attribute[:-3]
    if attribute.startswith("RootT."):
        return "root_t"
    if attribute.startswith("RootQ."):
        return "root_q"
    if attribute.startswith("MotionQ."):
        return "motion_q"
    if attribute.startswith("MotionT."):
        return attribute
    return None


def sampled_rotation_digest(armature, rig, name, fcurves, rate, start, bind_rot_offset=None):
    """Bind packed tangents to the sampled pose curves, rest basis and timebase."""
    bone = rig.bones[name]
    curves = _bone_digest(armature, name, fcurves, _curve_digest, location=False, is_active=False)
    basis = (curves, bone.rest_local, parent_rest(rig, bone), float(rate), float(start))
    # Preserve the original digest for clips without mirrored rotation compensation.
    if bind_rot_offset is not None:
        basis += (bind_rot_offset,)
    return sha256(_bytes(basis)).hexdigest()


def location_digest(bone, fcurves):
    path = bone.path_from_id("location")
    curves = (fcurves.get((path, index)) for index in range(3))
    return sha256(_bytes(tuple(_curve_digest(c) if c is not None else None for c in curves))).hexdigest()


def motion_curve_digest(group, fcurves):
    if group == "motion_q":
        components = [
            fcurves.get((f'["{schema.MOTION_Q}"]', index)) for index in range(len(MOTION_CHANNELS["MotionQ"]))
        ]
        return sha256(
            _bytes(tuple(_curve_digest(curve) if curve is not None else None for curve in components))
        ).hexdigest()
    prefix, axis = group.split(".")
    curve = fcurves.get((f'["{schema.MOTION_PROPERTIES[prefix]}"]', MOTION_CHANNELS[prefix].index(axis)))
    return _curve_digest(curve) if curve is not None else None


def _storage(action, slot):
    return slot_metadata_owner(action, slot) if slot is not None else (action, "")


@dataclass(frozen=True, slots=True)
class SourceFidelityStatus:
    state: str
    size_bytes: int = 0


_SIZE_KEY = schema.SIZE_KEY


@dataclass(frozen=True, slots=True)
class _Validation:
    """Fresh captures have a validated digest but no live inspection status yet."""

    digest: bytes | None
    status: SourceFidelityStatus | None
    metadata: MappingProxyType | None


_snapshot_validation: OrderedDict[tuple[int, str], _Validation] = OrderedDict()


def clear_snapshot_validation_cache() -> None:
    _snapshot_validation.clear()


def _snapshot_encoded(action, slot):
    owner, handle = _storage(action, slot)
    encoded = owner.get(SOURCE_FIDELITY_KEY)
    if hasattr(encoded, "get"):
        if not handle:
            objects = [s for s in iter_action_slots(action) if s.target_id_type == "OBJECT"]
            if len(objects) == 1:
                _, handle = _storage(action, objects[0])
        return encoded.get(handle)
    return None if has_multiple_object_slots(action) else encoded


def _snapshot_metadata(data):
    groups = {}
    for name, record in data["groups"].items():
        fields = {key: record[key] for key in ("present", "cal_digest", "fc_digest")}
        fields["attributes"] = tuple(row["attribute"] for row in record["tracks"])
        if "location_digest" in record:
            # An invalid digest must still fail the connected-travel comparison.
            digest = record["location_digest"]
            fields["location_digest"] = digest if isinstance(digest, str) else None
        groups[name] = MappingProxyType(fields)
    return MappingProxyType({
        "rate": data["rate"], "frame_start": data["frame_start"], "groups": MappingProxyType(groups),
    })


def _remember_validation(key, digest, status, metadata):
    _snapshot_validation[key] = _Validation(digest, status, metadata)
    _snapshot_validation.move_to_end(key)
    if len(_snapshot_validation) > 128:
        _snapshot_validation.popitem(last=False)


def inspect_source_fidelity(action, slot, *, is_dirty=False, cached_only: bool = False) -> SourceFidelityStatus:
    key = action.session_uid, slot_binding_key(action, slot)
    entry = _snapshot_validation.get(key)
    if cached_only:
        if SOURCE_FIDELITY_KEY not in action:
            return SourceFidelityStatus("NONE")
        status = entry.status if entry and entry.status else SourceFidelityStatus("UNCHECKED")
    else:
        encoded = _snapshot_encoded(action, slot)
        live = encoded if isinstance(encoded, str) else ""
        size = len(live)
        digest = metadata = None
        if encoded is None:
            status = SourceFidelityStatus("NONE")
        elif not isinstance(encoded, str) or size > (_MAX_SOURCE_FIDELITY_BYTES * 5 + 3) // 4:
            status = SourceFidelityStatus("INVALID", size)
        else:
            digest = sha256(live.encode("utf-8", errors="surrogatepass")).digest()
            if entry is not None and entry.digest == digest:
                metadata = entry.metadata
            else:
                data = _load_snapshot(encoded, metadata_only=True)
                if data is not None:
                    metadata = _snapshot_metadata(data)
            status = SourceFidelityStatus("ACTIVE" if metadata is not None else "INVALID", size)
        _remember_validation(key, digest, status, metadata)
    return SourceFidelityStatus("PARTIAL", status.size_bytes) if status.state == "ACTIVE" and is_dirty else status


def humanoid_snapshot_metadata(action, slot):
    """Recheck live storage before sharing immutable, key-free planning records."""
    if inspect_source_fidelity(action, slot).state == "ACTIVE":
        return _snapshot_validation[action.session_uid, slot_binding_key(action, slot)].metadata
    return None


def _prune_snapshots(owner, slots):
    live = {str(slot.handle) for slot in owner.slots}
    for key in set(slots.keys()) - live:
        del slots[key]


def _record_snapshot_sizes(owner, slots, handle, size):
    # Migrate legacy entries with unknown lengths without reading their payloads.
    previous = as_mapping(owner.get(_SIZE_KEY))
    owner[_SIZE_KEY] = {
        key: size if key == handle else previous.get(key, -1) for key in slots.keys()
    }


def clear_source_fidelity(action, slot=None, *, clear_all=False) -> bool:
    clear_snapshot_validation_cache()
    owner, handle = _storage(action, slot)
    payload = owner.get(SOURCE_FIDELITY_KEY)
    if payload is None:
        return False
    if hasattr(payload, "keys") and hasattr(owner, "slots") and not clear_all:
        if not handle:
            return False
        _prune_snapshots(owner, payload)
        removed = handle in payload
        if removed:
            del payload[handle]
        if len(payload):
            _record_snapshot_sizes(owner, payload, handle, 0)
            owner.update_tag()
            return removed
    elif isinstance(payload, str) and has_multiple_object_slots(action) and not clear_all:
        return False
    owner.pop(SOURCE_FIDELITY_KEY, None)
    owner.pop(_SIZE_KEY, None)
    owner.update_tag()
    return True


@lru_cache(maxsize=1)
def encode_source_snapshot(raw: bytes) -> bytes | None:
    """Reuse compression for a byte-identical reimport, including all live fingerprints."""
    header = _CHECKSUM_PREFIX + sha256(raw).hexdigest().encode("ascii") + _CHECKSUM_END
    compressor = zlib.compressobj(level=6)
    payload = compressor.compress(header) + compressor.compress(memoryview(raw)[1:]) + compressor.flush()
    return base64.b85encode(payload) if len(payload) <= _MAX_SOURCE_FIDELITY_BYTES else None


def capture_humanoid_source_fidelity(action, slot, armature, clip, calibration, fcurves, *, rate, frame_start) -> None:
    if (
        slot is None
        and hasattr(action, "slots")
        and (has_multiple_object_slots(action) or hasattr(action.get(SOURCE_FIDELITY_KEY), "keys"))
    ):
        return
    if sum(len(t.keyframes) for t in clip.float_tracks if is_humanoid_float_track(t)) > _MAX_SOURCE_FIDELITY_KEYS:
        clear_source_fidelity(action, slot)
        return
    dependencies = humanoid_dependencies(calibration)
    fingerprints = group_fingerprints(armature, calibration, fcurves, dependencies)
    groups = {
        name: dict(cal_digest=cal, fc_digest=fc, present=False, tracks=[]) for name, (cal, fc) in fingerprints.items()
    }
    for track in clip.float_tracks:
        if not track.keyframes or not is_humanoid_float_track(track):
            continue
        group = _source_group(track.attribute, calibration)
        if (group == "motion_q" or group == track.attribute) and group not in groups:
            groups[group] = dict(
                cal_digest=None, fc_digest=motion_curve_digest(group, fcurves), present=False, tracks=[]
            )
        if group in groups:
            record = {
                name: track.script.to_yaml() if name == "script" else getattr(track, name)
                for name in _TRACK_FIELDS
            }
            record["keyframes"] = [_KEY_FIELDS(key) for key in track.keyframes]
            groups[group]["tracks"].append(record)
            groups[group]["present"] = True
    if groups["root_t"]["present"]:
        hips = armature.pose.bones[calibration.bone_map["Hips"]]
        groups["root_t"]["location_digest"] = location_digest(hips, fcurves)
    data = dict(
        version=SNAPSHOT_VERSION,
        digest_version=DIGEST_VERSION,
        rate=rate,
        frame_start=frame_start,
        groups=groups,
    )
    raw = json.dumps(data, separators=(",", ":")).encode("ascii")
    if len(raw) + _CHECKSUM_HEADER_SIZE - 1 > _MAX_SOURCE_FIDELITY_EXPANDED_BYTES:
        clear_source_fidelity(action, slot)
        return
    encoded_bytes = encode_source_snapshot(raw)
    if encoded_bytes is None:
        clear_source_fidelity(action, slot)
        return
    owner, handle = _storage(action, slot)
    encoded = encoded_bytes.decode("ascii")
    if handle:
        if not hasattr(owner.get(SOURCE_FIDELITY_KEY), "keys"):
            owner[SOURCE_FIDELITY_KEY] = {}
        slots = owner[SOURCE_FIDELITY_KEY]
        _prune_snapshots(owner, slots)
        slots[handle] = encoded
        _record_snapshot_sizes(owner, slots, handle, len(encoded_bytes))
    else:
        owner[SOURCE_FIDELITY_KEY] = encoded
        owner[_SIZE_KEY] = {ACTION_WIDE_BINDING: len(encoded_bytes)}
    # Validate the records before discarding them. The next live inspection
    # checks the stored bytes against this digest, so edits still force a full
    # decode. Keyed export independently verifies and reconstructs the tracks.
    key = action.session_uid, handle
    _snapshot_validation.pop(key, None)
    if _snapshot_records(data, captured=True) is not None:
        _remember_validation(key, sha256(encoded_bytes).digest(), None, _snapshot_metadata(data))


def _verified_payload(payload):
    decoder = zlib.decompressobj()
    header = decoder.decompress(payload, _CHECKSUM_HEADER_SIZE)
    if not header.startswith(_CHECKSUM_PREFIX) or not header.endswith(_CHECKSUM_END):
        return None
    digest = sha256(b"{")
    raw = bytearray(header)
    while not decoder.eof:
        remaining = _MAX_SOURCE_FIDELITY_EXPANDED_BYTES - len(raw)
        if remaining < 0:
            return None
        chunk = decoder.decompress(decoder.unconsumed_tail, min(remaining + 1, 64 * 1024))
        if len(chunk) > remaining or (not chunk and not decoder.eof):
            return None
        digest.update(chunk)
        raw.extend(chunk)
    if decoder.unused_data or header != _CHECKSUM_PREFIX + digest.hexdigest().encode("ascii") + _CHECKSUM_END:
        return None
    return raw


def _decode_snapshot(raw, *, metadata_only):
    try:
        data = json.loads(raw)
    except RecursionError as error:
        raise ValueError("Invalid snapshot nesting") from error
    return _snapshot_records(data, captured=False, metadata_only=metadata_only)


def _snapshot_records(data, *, captured, metadata_only=False):
    row_type = tuple if captured else list
    unpack = not captured and not metadata_only
    if (
        not isinstance(data, dict)
        or data.get("version") != SNAPSHOT_VERSION
        or not isinstance(data.get("groups"), dict)
    ):
        return None
    digest_version = data.get("digest_version", 1)
    if type(digest_version) is not int or digest_version != DIGEST_VERSION:
        return None
    if not all(
        type(data[key]) in (float, int) and abs(data[key]) <= sys.float_info.max and isfinite(data[key])
        for key in ("rate", "frame_start")
    ):
        return None
    total_keys = 0
    for group in data["groups"].values():
        if (
            not isinstance(group, dict)
            or not isinstance(group["tracks"], list)
            or group["present"] is not bool(group["tracks"])
        ):
            return None
        if not all(group[key] is None or isinstance(group[key], str) for key in ("cal_digest", "fc_digest")):
            return None
        tracks = []
        for row in group["tracks"]:
            track = FloatTrack(**row)
            if not isinstance(track.script, ObjectRef) or not track.script.is_valid:
                return None
            if not all(isinstance(v, str) for v in (track.attribute, track.path)):
                return None
            if not is_humanoid_float_track(track) or not isinstance(track.keyframes, list) or not track.keyframes:
                return None
            total_keys += len(track.keyframes)
            if total_keys > _MAX_SOURCE_FIDELITY_KEYS:
                return None
            for key in track.keyframes:
                if not isinstance(key, row_type) or len(key) != 8:
                    return None
                for value in key:
                    if not isinstance(value, (float, int)):
                        return None
            if unpack:
                track.keyframes = [Keyframe(*k) for k in track.keyframes]
                tracks.append(track)
        if unpack:
            group["tracks"] = tracks
    return data


def load_humanoid_source_fidelity(action, slot) -> dict | None:
    return _load_snapshot(_snapshot_encoded(action, slot))


def _load_snapshot(encoded, *, metadata_only=False) -> dict | None:
    if not isinstance(encoded, str) or len(encoded) > (_MAX_SOURCE_FIDELITY_BYTES * 5 + 3) // 4:
        return None
    try:
        payload = base64.b85decode(encoded)
        raw = _verified_payload(payload)
        return _decode_snapshot(raw, metadata_only=metadata_only) if raw is not None else None
    except (KeyError, TypeError, ValueError, zlib.error):
        return None
