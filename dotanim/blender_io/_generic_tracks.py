# SPDX-License-Identifier: GPL-3.0-or-later
"""Transfer object, bone and ShapeKey animation between Unity and Blender."""

from __future__ import annotations

import json
import warnings
from dataclasses import replace
from itertools import chain
from typing import cast

import bpy
from mathutils import Euler, Matrix, Quaternion

from ..core._yaml_bindings import is_blendshape_float_track
from ..core.evaluator import evaluate_curve
from ..core.ir import AnimClipIR, FloatTrack, Keyframe, TransformTrack
from ..core.math_utils import (
    Mat4,
    Quat,
    Vec3,
    blender_bezier_to_unity_keyframes,
    blender_pos_to_unity,
    blender_quat_to_unity,
    blender_scale_to_unity,
    compose_trs,
    decompose_trs,
    ensure_quat_continuity,
    local_transform_to_pose_basis,
    mat4_mul,
    pose_basis_to_local_transform,
    quat_dot,
    quat_normalize,
    quat_to_unity_euler,
    unity_euler_to_quat,
    unity_pos_to_blender,
    unity_quat_to_blender,
    unity_scale_to_blender,
)
from ._clip_metadata import _BLENDSHAPE_PATHS, _MOTION_PATHS, _TRANSFORM_FLOAT_ATTRS
from ._curve_export import _ExportGrid, _ExportOptions, _DEFAULT_EXPORT, _xyzw
from ._curve_import import (
    _Channels, _ImportCurves, _PoseChannels, _TransformRotation, _target_rotation_channel,
)
from ._visual_binding import _FCurves, _slot_fcurves
from .action_io import (
    ensure_slot_channelbag, find_action_slot, iter_slot_fcurves, read_fcurve_bezier, slot_metadata_owner,
)
from .rig_inspector import BoneInfo, RigInfo, resolve_bone_name, resolve_mesh_object

_UNIT_SCALE: Vec3 = (1.0, 1.0, 1.0)
_IDENTITY: Mat4 = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
_ROTATION_CHANNELS = {"rotation_quaternion": 4, "rotation_euler": 3, "rotation_axis_angle": 4}
_BONE_CHANNELS = {"location": 3, **_ROTATION_CHANNELS, "scale": 3}
_OBJECT_DELTA_CHANNELS = frozenset({
    "delta_location",
    "delta_rotation_euler",
    "delta_rotation_quaternion",
    "delta_scale",
})
_VectorChannels = tuple[list[Keyframe], list[Keyframe], list[Keyframe]]
_QuaternionChannels = tuple[list[Keyframe], list[Keyframe], list[Keyframe], list[Keyframe]]


def _active_driver_channels(animation: bpy.types.AnimData | None) -> set[tuple[str, int]]:
    if animation is None:
        return set()
    return {
        (curve.data_path, curve.array_index)
        for curve in animation.drivers
        if not curve.mute and curve.is_valid
    }


def _has_visual_animation(
    armature: bpy.types.Object, rig: RigInfo, action: bpy.types.Action | None = None,
) -> bool:
    driver_channels = _active_driver_channels(armature.animation_data)
    if action is None and armature.animation_data is not None:
        action = armature.animation_data.action
    influence_paths = {path for path, _ in driver_channels if path.endswith('.influence')}
    if action is not None:
        slot = find_action_slot(action, armature, 'OBJECT')
        influence_paths.update(
            curve.data_path for curve in iter_slot_fcurves(action, slot)
            if not curve.mute and not curve.is_empty and curve.data_path.endswith('.influence')
        )
    for owner in chain((armature,), armature.pose.bones):
        for constraint in owner.constraints:
            if not constraint.mute and constraint.is_valid and (
                constraint.influence > 0.0
                or (influence_paths and constraint.path_from_id('influence') in influence_paths)
            ):
                return True
    for path, _ in driver_channels:
        if (
            path in _BONE_CHANNELS
            or path in _OBJECT_DELTA_CHANNELS
            or path in _MOTION_PATHS
            or path.startswith('pose.bones[')
        ):
            return True
    for mesh in rig.meshes.values():
        keys = mesh.data.shape_keys
        if keys and any(
            path.startswith('key_blocks[') and path.endswith('].value')
            for path, _ in _active_driver_channels(keys.animation_data)
        ):
            return True
    return False


def _parent_rest(rig: RigInfo, bone: BoneInfo) -> Mat4 | None:
    return rig.bones[bone.parent_name].rest_local if bone.parent_name is not None else None


def _wxyz(quat: Quat) -> Quat:
    return quat[3], quat[0], quat[1], quat[2]


def _align_rotation_keys(channels: _Channels | None) -> _Channels | None:
    if not channels or not any(channels):
        return None
    if not channels[0]:
        return channels
    times = [key.time for key in channels[0]]
    if any([key.time for key in channel] != times for channel in channels[1:]):
        return channels
    quats = [cast(Quat, tuple(key.value for key in keys)) for keys in zip(*channels, strict=True)]
    flips = [
        quat_dot(old, new) < 0 for old, new in zip(quats, ensure_quat_continuity(quats), strict=True)
    ]
    if not any(flips):
        return channels
    return tuple(
        [
            replace(key, value=-key.value, in_slope=-key.in_slope, out_slope=-key.out_slope)
            if flip
            else key
            for key, flip in zip(channel, flips, strict=True)
        ]
        for channel in channels
    )


def _sample_channels(
    channels: _Channels | None,
    time: float,
    defaults: tuple[float, ...],
    track: TransformTrack,
    field: str = "",
) -> tuple[float, ...]:
    if channels is None:
        return defaults
    pre, post, _ = (
        track.curve_meta(field)
        if field
        else (track.pre_infinity, track.post_infinity, track.rotation_order)
    )
    return tuple(
        evaluate_curve(keys, time, pre, post) if keys else default
        for keys, default in zip(channels, defaults, strict=True)
    )


def _is_non_identity(mat: Mat4) -> bool:
    return any(abs(mat[r][c] - float(r == c)) > 1e-7 for r in range(4) for c in range(4))


def _mat4_from_bpy(mat: Matrix) -> Mat4:
    return cast(Mat4, tuple(tuple(float(v) for v in row) for row in mat))


def _import_transform(
    track: TransformTrack,
    pose_bone: bpy.types.PoseBone,
    bone: BoneInfo,
    parent_rest: Mat4 | None,
    bag: bpy.types.ActionChannelbag,
    rate: float,
    frame_start: float,
    *,
    assign: bool,
    options: _ImportCurves,
) -> None:
    """Bake on the frame grid and at every source key, preserving signed local scale."""
    rotation = _align_rotation_keys(track.rotation)
    euler = track.euler if track.euler and any(track.euler) and rotation is None else None
    has_rotation = rotation is not None or euler is not None
    has_position = bool(track.position and any(track.position))
    has_scale = bool(track.scale and any(track.scale))
    euler_order = _resolve_euler_order(track) if euler is not None else 4
    mode = options.target_mode(pose_bone, assign)
    rot_channel, blender_euler = _target_rotation_channel(mode)
    relative_rest = pose_basis_to_local_transform(_IDENTITY, bone.rest_local, parent_rest)
    inverse_rest = local_transform_to_pose_basis(_IDENTITY, bone.rest_local, parent_rest)
    rest_pos, rest_rot, rest_scale = decompose_trs(relative_rest)
    default_pos, default_rot = blender_pos_to_unity(rest_pos), blender_quat_to_unity(rest_rot)
    default_euler = (
        quat_to_unity_euler(default_rot, euler_order) if euler is not None else (0.0, 0.0, 0.0)
    )
    default_scale = blender_scale_to_unity(rest_scale)
    location_path, rotation_path, scale_path = (
        pose_bone.path_from_id(prop) for prop in ('location', rot_channel, 'scale')
    )

    def sample(time: float) -> _PoseChannels:
        pos = cast(Vec3, _sample_channels(track.position, time, default_pos, track, "position"))
        scale = cast(Vec3, _sample_channels(track.scale, time, default_scale, track, "scale"))
        if rotation is not None:
            quat = _wxyz(
                cast(Quat, _sample_channels(rotation, time, _xyzw(default_rot), track, "rotation"))
            )
        elif euler is not None:
            quat = unity_euler_to_quat(
                *_sample_channels(euler, time, default_euler, track, "euler"), rotation_order=euler_order
            )
        else:
            quat = default_rot
        local = compose_trs(unity_pos_to_blender(pos), unity_quat_to_blender(quat), _UNIT_SCALE)
        location, orientation, _ = decompose_trs(mat4_mul(inverse_rest, local))
        channels: _PoseChannels = {}
        if has_position:
            channels[location_path] = location
        if has_rotation:
            channels[rotation_path] = options.rotation_values(orientation, rot_channel, blender_euler)
        if has_scale:
            channels[scale_path] = unity_scale_to_blender(scale)
        return channels

    if assign and has_rotation:
        pose_bone.rotation_mode = mode
    channels = [
        keys for group in (track.position, rotation, euler, track.scale) if group for keys in group
    ]
    options.write_transform(
        bag, channels, rate, frame_start, sample,
        _TransformRotation(rotation_path, rotation, inverse_rest,
                           blender_euler if rot_channel == 'rotation_euler' else None),
    )


def _resolve_euler_order(track: TransformTrack) -> int:
    if 0 <= track.rotation_order < 6:
        return track.rotation_order
    warnings.warn(
        f"Transform track {track.path!r} uses unvalidated m_RotationOrder={track.rotation_order}; falling back to ZXY (4).",
        RuntimeWarning,
        stacklevel=2,
    )
    return 4


def _object_quat_blender(obj: bpy.types.Object) -> Quat:
    if obj.rotation_mode == 'QUATERNION':
        quat = tuple(obj.rotation_quaternion)
    elif obj.rotation_mode == 'AXIS_ANGLE':
        angle, *axis = obj.rotation_axis_angle
        quat = tuple(Quaternion(axis, angle))
    else:
        quat = tuple(obj.rotation_euler.to_quaternion())
    return quat_normalize(cast(Quat, quat))


def _import_object_transform(
    track: TransformTrack,
    obj: bpy.types.Object,
    bag: bpy.types.ActionChannelbag,
    rate: float,
    frame_start: float,
    *,
    assign: bool,
    options: _ImportCurves,
) -> None:
    rotation = _align_rotation_keys(track.rotation)
    has_pos = bool(track.position and any(track.position))
    has_rot = rotation is not None or bool(track.euler and any(track.euler))
    has_scale = bool(track.scale and any(track.scale))
    if not (has_pos or has_rot or has_scale):
        return
    euler = track.euler if has_rot and rotation is None else None
    euler_order = _resolve_euler_order(track) if euler is not None else 4
    mode = options.target_mode(obj, assign)
    rot_channel, blender_euler = _target_rotation_channel(mode)
    has_parent_inv = obj.parent is not None and _is_non_identity(
        _mat4_from_bpy(obj.matrix_parent_inverse)
    )
    parent_inv = _mat4_from_bpy(obj.matrix_parent_inverse) if has_parent_inv else _IDENTITY
    inv_parent_inv = (
        _mat4_from_bpy(obj.matrix_parent_inverse.inverted()) if has_parent_inv else _IDENTITY
    )

    basis_default = compose_trs(
        cast(Vec3, tuple(obj.location)), _object_quat_blender(obj), cast(Vec3, tuple(obj.scale))
    )
    local_default = mat4_mul(parent_inv, basis_default) if has_parent_inv else basis_default
    loc_def_b, rot_def_b, scl_def_b = decompose_trs(local_default)
    default_pos = blender_pos_to_unity(loc_def_b)
    default_rot = blender_quat_to_unity(rot_def_b)
    default_euler = (
        quat_to_unity_euler(default_rot, euler_order) if euler is not None else (0.0, 0.0, 0.0)
    )
    default_scale = blender_scale_to_unity(scl_def_b)

    def sample(time: float) -> _PoseChannels:
        pos = cast(Vec3, _sample_channels(track.position, time, default_pos, track, "position"))
        scale = cast(Vec3, _sample_channels(track.scale, time, default_scale, track, "scale"))
        if rotation is not None:
            quat = _wxyz(
                cast(Quat, _sample_channels(rotation, time, _xyzw(default_rot), track, "rotation"))
            )
        elif euler is not None:
            quat = unity_euler_to_quat(
                *_sample_channels(euler, time, default_euler, track, "euler"), rotation_order=euler_order
            )
        else:
            quat = default_rot
        b_pos = unity_pos_to_blender(pos)
        b_rot = unity_quat_to_blender(quat)
        b_scl = unity_scale_to_blender(scale)
        if has_parent_inv:
            b_pos, b_rot, b_scl = decompose_trs(
                mat4_mul(inv_parent_inv, compose_trs(b_pos, b_rot, b_scl))
            )
        channels: _PoseChannels = {}
        if has_parent_inv or has_pos:
            channels["location"] = b_pos
        if has_rot:
            channels[rot_channel] = options.rotation_values(b_rot, rot_channel, blender_euler)
        if has_parent_inv or has_scale:
            channels["scale"] = b_scl
        return channels

    if assign and has_rot:
        obj.rotation_mode = mode
    channels = [
        keys for group in (track.position, rotation, euler, track.scale) if group for keys in group
    ]
    blender_euler_order = (
        blender_euler
        if rot_channel == 'rotation_euler' and has_rot
        else None
    )
    options.write_transform(
        bag, channels, rate, frame_start, sample,
        _TransformRotation(rot_channel, rotation, inv_parent_inv, blender_euler_order),
    )


def _scalar_float_transform_tracks(
    clip: AnimClipIR,
    rig: RigInfo,
    import_root_object: bool,
    exclude: set[str],
    consumed_floats: set[int] | None,
) -> list[TransformTrack]:
    by_path: dict[str, dict[str, dict[int, FloatTrack]]] = {}
    for track in clip.float_tracks:
        if track.class_id != 4 or not track.keyframes or track.attribute not in _TRANSFORM_FLOAT_ATTRS:
            continue
        name = '' if not track.path and import_root_object else resolve_bone_name(rig, track.path)
        if name is None or name in exclude:
            continue
        field, index = _TRANSFORM_FLOAT_ATTRS[track.attribute]
        by_path.setdefault(name, {}).setdefault(field, {})[index] = track
        if consumed_floats is not None:
            consumed_floats.add(id(track))
    tracks = []
    for path, fields in by_path.items():
        merged = TransformTrack(path)
        for field, count in (("position", 3), ("rotation", 4), ("euler", 3), ("scale", 3)):
            if comps := fields.get(field):
                setattr(
                    merged, field, tuple(comps[i].keyframes if i in comps else [] for i in range(count))
                )
                first = next(iter(comps.values()))
                merged.section_meta[field] = (
                    first.pre_infinity,
                    first.post_infinity,
                    first.rotation_order,
                )
                if field == "euler":
                    merged.rotation_order = first.rotation_order
        tracks.append(merged)
    return tracks


def _merge_transform_tracks(base: TransformTrack, overlay: TransformTrack) -> TransformTrack:
    merged = replace(base, section_meta=base.section_meta.copy())
    for field in ('position', 'rotation', 'euler', 'scale'):
        incoming = getattr(overlay, field)
        if not incoming or not any(incoming):
            continue
        previous = getattr(base, field)
        if previous and any(previous):
            incoming = tuple(new or old for old, new in zip(previous, incoming, strict=True))
        else:
            merged.section_meta[field] = overlay.curve_meta(field)
            if field == 'euler':
                merged.rotation_order = overlay.curve_meta(field)[2]
        setattr(merged, field, incoming)
    return merged


def _import_extra_transforms(
    clip: AnimClipIR,
    armature_obj: bpy.types.Object,
    rig: RigInfo,
    bag: bpy.types.ActionChannelbag,
    rate: float,
    frame_start: float,
    *,
    exclude: set[str] | None = None,
    import_root_object: bool = False,
    assign: bool = True,
    options: _ImportCurves,
    consumed_floats: set[int] | None = None,
    unmatched_transforms: list[TransformTrack] | None = None,
) -> set[str]:
    exclude = exclude or set()
    by_bone: dict[str, TransformTrack] = {}
    for track in clip.transform_tracks:
        name = '' if not track.path and import_root_object else resolve_bone_name(rig, track.path)
        if name in exclude:
            if track.scale is not None and any(track.scale) and unmatched_transforms is not None:
                unmatched_transforms.append(
                    TransformTrack(
                        path=track.path,
                        scale=track.scale,
                        pre_infinity=track.pre_infinity,
                        post_infinity=track.post_infinity,
                        rotation_order=track.rotation_order,
                        section_meta=(
                            {'scale': track.section_meta['scale']}
                            if 'scale' in track.section_meta
                            else {}
                        ),
                    )
                )
            continue
        if name is None:
            if unmatched_transforms is not None:
                unmatched_transforms.append(track)
            continue
        base = by_bone.get(name)
        by_bone[name] = _merge_transform_tracks(base, track) if base else track
    for track in _scalar_float_transform_tracks(clip, rig, import_root_object, exclude, consumed_floats):
        base = by_bone.get(track.path)
        by_bone[track.path] = _merge_transform_tracks(base, track) if base else track

    for name, track in by_bone.items():
        if not name:
            _import_object_transform(
                track,
                armature_obj,
                bag,
                rate,
                frame_start,
                assign=assign,
                options=options,
            )
        else:
            bone = rig.bones[name]
            _import_transform(
                track,
                armature_obj.pose.bones[name],
                bone,
                _parent_rest(rig, bone),
                bag,
                rate,
                frame_start,
                assign=assign,
                options=options,
            )
    return by_bone.keys() - {''}


def _import_blendshapes(
    clip: AnimClipIR,
    rig: RigInfo,
    action: bpy.types.Action,
    rate: float,
    frame_start: float,
    bindings: dict[bpy.types.ID, bpy.types.ActionSlot] | None,
    *,
    consumed_floats: set[int] | None = None,
    options: _ImportCurves = _ImportCurves(),
) -> None:
    saved_paths: dict[bpy.types.Action, dict[str, dict[str, str]]] = {}
    for track in clip.float_tracks:
        if not track.keyframes or not is_blendshape_float_track(track):
            continue
        name = track.attribute.removeprefix("blendShape.")
        mesh = resolve_mesh_object(rig, track.path, shape_key=name)
        keys = mesh.data.shape_keys if mesh is not None else None
        block = keys.key_blocks.get(name) if keys is not None else None
        if block is not None:
            shape_slot, shape_bag = ensure_slot_channelbag(action, 'KEY', keys.name)
            path = block.path_from_id('value')
            options.write_shape(shape_bag, path, track, rate, frame_start)
            owner, slot_key = slot_metadata_owner(action, shape_slot)
            saved_paths.setdefault(owner, {}).setdefault(slot_key, {})[path] = track.path
            if consumed_floats is not None:
                consumed_floats.add(id(track))
            if bindings is not None:
                bindings[keys] = shape_slot
    for owner, paths in saved_paths.items():
        owner[_BLENDSHAPE_PATHS] = json.dumps(paths)


def _bone_channels(
    pose_bone: bpy.types.PoseBone, name: str, count: int, fcurves: _FCurves
) -> tuple[bpy.types.FCurve | None, ...]:
    path = pose_bone.path_from_id(name)
    return tuple(fcurves.get((path, index)) for index in range(count))


def _evaluate_channels(
    channels: tuple[bpy.types.FCurve | None, ...],
    defaults: tuple[float, ...],
    frame: float,
) -> tuple[float, ...]:
    return tuple(
        curve.evaluate(frame) if curve is not None else default
        for curve, default in zip(channels, defaults, strict=True)
    )


def _rotation_channel(
    pose_bone: bpy.types.PoseBone, groups: dict[str, tuple[bpy.types.FCurve | None, ...]]
) -> str:
    mode = pose_bone.rotation_mode
    preferred = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(
        mode, "rotation_euler"
    )
    return (
        preferred
        if any(groups[preferred])
        else next((name for name in _ROTATION_CHANNELS if any(groups[name])), preferred)
    )


def _basis_rotation(pose_bone: bpy.types.PoseBone, channel: str, values: tuple[float, ...]) -> Quat:
    if channel == "rotation_euler":
        order = (
            pose_bone.rotation_mode
            if pose_bone.rotation_mode not in ('QUATERNION', 'AXIS_ANGLE')
            else 'XYZ'
        )
        return cast(Quat, tuple(Euler(values, order).to_quaternion()))
    if channel == "rotation_axis_angle":
        angle, *axis = values
        return cast(Quat, tuple(Quaternion(axis, angle)))
    return quat_normalize(cast(Quat, values))


def _export_transform(
    pose_bone: bpy.types.PoseBone,
    bone: BoneInfo,
    parent_rest: Mat4 | None,
    fcurves: _FCurves,
    rate: float,
    start: float,
    path: str,
    *,
    options: _ExportOptions = _DEFAULT_EXPORT,
) -> TransformTrack | None:
    groups = {
        name: _bone_channels(pose_bone, name, count, fcurves) for name, count in _BONE_CHANNELS.items()
    }
    rotation = _rotation_channel(pose_bone, groups)
    non_quat_rot = rotation != "rotation_quaternion" and any(groups[rotation])
    relative_rest = pose_basis_to_local_transform(_IDENTITY, bone.rest_local, parent_rest)

    def evaluate(name: str, frame: float) -> tuple[float, ...]:
        return _evaluate_channels(groups[name], tuple(getattr(pose_bone, name)), frame)

    def eval_unity_quat(frame: float) -> Quat:
        quat = _basis_rotation(pose_bone, rotation, evaluate(rotation, frame))
        _, local_rot, _ = decompose_trs(
            mat4_mul(relative_rest, compose_trs((0.0, 0.0, 0.0), quat, _UNIT_SCALE))
        )
        return blender_quat_to_unity(local_rot)

    grid = _ExportGrid.from_curves(
        (curve for curve in chain.from_iterable(groups.values()) if curve is not None),
        eval_quat=eval_unity_quat if non_quat_rot else None,
        force_cubic=non_quat_rot,
    )
    if not grid.frames:
        return None
    positions: list[Vec3] = []
    rotations: list[Quat] = []
    scales: list[Vec3] = []
    for frame in grid.probes:
        pos = cast(Vec3, evaluate("location", frame))
        scale = cast(Vec3, evaluate("scale", frame))
        quat = _basis_rotation(pose_bone, rotation, evaluate(rotation, frame))
        basis = compose_trs(pos, quat, _UNIT_SCALE)
        local_pos, local_rot, _ = decompose_trs(mat4_mul(relative_rest, basis))
        positions.append(blender_pos_to_unity(local_pos))
        rotations.append(blender_quat_to_unity(local_rot))
        scales.append(blender_scale_to_unity(scale))

    def encode(samples: list[tuple[float, ...]], *, quaternion: bool = False) -> _Channels:
        return options.encode(grid, samples, rate, start, quaternion=quaternion)

    return TransformTrack(
        path,
        position=cast(_VectorChannels, encode(list(positions))),
        rotation=cast(_QuaternionChannels, encode(list(rotations), quaternion=True)),
        scale=cast(_VectorChannels, encode(list(scales))),
    )


def _active_object_rotation_channel(obj: bpy.types.Object) -> str:
    return {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(
        obj.rotation_mode, "rotation_euler"
    )


def _export_object_transform(
    obj: bpy.types.Object,
    fcurves: _FCurves,
    rate: float,
    start: float,
    *,
    options: _ExportOptions = _DEFAULT_EXPORT,
) -> TransformTrack | None:
    rot_channel = _active_object_rotation_channel(obj)
    active_names = ("location", rot_channel, "scale")
    groups = {
        name: tuple(fcurves.get((name, index)) for index in range(_BONE_CHANNELS[name]))
        for name in active_names
    }
    has_pos = any(groups["location"])
    has_rot = any(groups[rot_channel])
    has_scale = any(groups["scale"])
    if not (has_pos or has_rot or has_scale):
        return None

    has_parent_inv = obj.parent is not None and _is_non_identity(
        _mat4_from_bpy(obj.matrix_parent_inverse)
    )
    parent_inv = _mat4_from_bpy(obj.matrix_parent_inverse) if has_parent_inv else _IDENTITY
    write_all = has_parent_inv
    non_quat_rot = has_rot and rot_channel != "rotation_quaternion"

    def evaluate(name: str, frame: float) -> tuple[float, ...]:
        return _evaluate_channels(groups[name], tuple(getattr(obj, name)), frame)

    def eval_unity_quat(frame: float) -> Quat:
        quat = _basis_rotation(obj, rot_channel, evaluate(rot_channel, frame))
        if has_parent_inv:
            scl = cast(Vec3, evaluate("scale", frame))
            _, quat, _ = decompose_trs(mat4_mul(parent_inv, compose_trs((0.0, 0.0, 0.0), quat, scl)))
        return blender_quat_to_unity(quat)

    grid = _ExportGrid.from_curves(
        (curve for curve in chain.from_iterable(groups.values()) if curve is not None),
        eval_quat=eval_unity_quat if non_quat_rot else None,
        force_cubic=non_quat_rot,
    )
    if not grid.frames:
        return None

    positions: list[Vec3] = []
    rotations: list[Quat] = []
    scales: list[Vec3] = []
    for frame in grid.probes:
        if has_parent_inv:
            pos = cast(Vec3, evaluate("location", frame))
            rot = _basis_rotation(obj, rot_channel, evaluate(rot_channel, frame))
            scl = cast(Vec3, evaluate("scale", frame))
            l_pos, l_rot, l_scl = decompose_trs(mat4_mul(parent_inv, compose_trs(pos, rot, scl)))
            positions.append(blender_pos_to_unity(l_pos))
            rotations.append(blender_quat_to_unity(l_rot))
            scales.append(blender_scale_to_unity(l_scl))
        else:
            if has_pos:
                positions.append(blender_pos_to_unity(cast(Vec3, evaluate("location", frame))))
            if has_rot:
                rotations.append(
                    blender_quat_to_unity(
                        _basis_rotation(obj, rot_channel, evaluate(rot_channel, frame))
                    )
                )
            if has_scale:
                scales.append(blender_scale_to_unity(cast(Vec3, evaluate("scale", frame))))

    def encode(samples: list[tuple[float, ...]], *, quaternion: bool = False) -> _Channels:
        return options.encode(grid, samples, rate, start, quaternion=quaternion)

    return TransformTrack(
        "",
        position=cast(_VectorChannels, encode(list(positions))) if (write_all or has_pos) else None,
        rotation=cast(_QuaternionChannels, encode(list(rotations), quaternion=True))
        if (write_all or has_rot)
        else None,
        scale=cast(_VectorChannels, encode(list(scales))) if (write_all or has_scale) else None,
    )


def _export_extra_transforms(
    rig: RigInfo,
    armature_obj: bpy.types.Object,
    fcurves: _FCurves,
    rate: float,
    frame_start: float,
    include_armature_prefix: bool,
    *,
    exclude: set[str] | None = None,
    options: _ExportOptions = _DEFAULT_EXPORT,
) -> list[TransformTrack]:
    tracks = []
    for bone in rig.bones.values():
        if exclude is not None and bone.name in exclude:
            continue
        path = f"{rig.armature_name}/{bone.path}" if include_armature_prefix else bone.path
        track = _export_transform(
            armature_obj.pose.bones[bone.name],
            bone,
            _parent_rest(rig, bone),
            fcurves,
            rate,
            frame_start,
            path,
            options=options,
        )
        if track is not None:
            tracks.append(track)
    return tracks


def _export_blendshapes(
    rig: RigInfo,
    action: bpy.types.Action,
    rate: float,
    frame_start: float,
    *,
    options: _ExportOptions = _DEFAULT_EXPORT,
    sampled_shapes: dict[bpy.types.Object, dict[str, list[float]]] | None = None,
    is_active: bool = True,
) -> list[FloatTrack]:
    tracks = []
    for mesh in sorted(rig.meshes.values(), key=lambda obj: obj.name):
        keys = mesh.data.shape_keys
        if keys is None:
            continue
        bound_action, slot = _shape_key_binding(action, keys, is_active=is_active)
        fcurves = _slot_fcurves(bound_action, slot)
        unity_paths = _blendshape_paths(bound_action, slot)
        sampled = sampled_shapes.get(mesh, {}) if sampled_shapes else {}
        for block in keys.key_blocks:
            if block.name in sampled:
                continue
            path = block.path_from_id('value')
            if (curve := fcurves.get((path, 0))) is not None:
                points = read_fcurve_bezier(curve)
                if points and not _has_curve_modifiers(curve) and all(
                    point.interpolation in {"BEZIER", "LINEAR", "CONSTANT"} for point in points
                ):
                    keyframes = blender_bezier_to_unity_keyframes(points, rate, frame_start, 0.01)
                else:
                    keyframes = options.encode_shape(curve, rate, frame_start)
                if keyframes:
                    unity_path = unity_paths.get(path, mesh.name)
                    tracks.append(FloatTrack(unity_path, f'blendShape.{block.name}', 137, keyframes))
    return tracks


def _has_curve_modifiers(curve: bpy.types.FCurve) -> bool:
    return any(not modifier.mute and modifier.is_valid for modifier in curve.modifiers)


def _blendshape_paths(action: bpy.types.Action | None, slot: bpy.types.ActionSlot | None) -> dict[str, str]:
    if slot is None:
        return {}
    owner, slot_key = slot_metadata_owner(action, slot)
    paths = json.loads(owner.get(_BLENDSHAPE_PATHS, '{}'))
    return paths.get(slot_key, {})


def _shape_key_binding(
    action: bpy.types.Action, keys: bpy.types.Key, *, is_active: bool = True,
) -> tuple[bpy.types.Action | None, bpy.types.ActionSlot | None]:
    animation = keys.animation_data
    live_action = animation.action if animation is not None else None
    if is_active and live_action is not None and live_action != action and _BLENDSHAPE_PATHS not in live_action:
        # Honor a user-assigned independent ShapeKey Action on the active clip
        # over an imported clip's bundled KEY slot, while isolating ShapeKeys
        # owned by a different imported clip.
        if (slot := find_action_slot(live_action, keys, 'KEY')) is not None:
            return live_action, slot
    clip_slot = find_action_slot(action, keys, 'KEY')
    if clip_slot is not None:
        return action, clip_slot
    if live_action is not None and live_action != action and _BLENDSHAPE_PATHS not in live_action:
        if (slot := find_action_slot(live_action, keys, 'KEY')) is not None:
            return live_action, slot
    return action, None
