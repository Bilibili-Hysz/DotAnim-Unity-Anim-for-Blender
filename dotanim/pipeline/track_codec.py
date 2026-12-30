# SPDX-License-Identifier: GPL-3.0-or-later
"""Transfer object, bone and ShapeKey animation between Unity and Blender."""

from __future__ import annotations

import json
import warnings
from collections import OrderedDict
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from itertools import chain
from math import isclose, isfinite
from typing import cast

import bpy
from mathutils import Euler, Matrix, Quaternion

from ..core.bind_scale import (
    BindCompensation, apply_bind_rot_offset, denormalize_scale_channels, normalize_scale_channels, remove_bind_rot_offset,
)
from ..core.codec.yaml_bindings import is_blendshape_float_track
from ..core.evaluator import align_quaternion_keys, curve_value_range, packed_rotation_samples, prepare_curve_evaluator
from ..core.hierarchy import normalize_unity_path
from ..core.humanoid.visual_pose import mat3_polar_rotation
from ..core.ir import (
    AnimClipIR,
    FloatTrack,
    Keyframe,
    TransformTrack,
    iter_keyframe_channels,
)
from ..core.math_utils import (
    CAMERA_LOCAL_OFFSET_MAT4,
    IDENTITY_MAT4,
    Mat4,
    Quat,
    Vec3,
    blender_bone_pos_to_unity,
    blender_bone_quat_to_unity,
    blender_bone_scale_to_unity,
    blender_local_trs_to_unity,
    blender_pos_to_unity,
    blender_scale_to_unity,
    compose_trs,
    decompose_trs,
    local_transform_to_pose_basis,
    mat3_to_quat,
    mat4_mul,
    pose_basis_to_local_transform,
    quat_conjugate,
    quat_mul,
    quat_normalize,
    quat_to_mat3,
    quat_to_unity_euler,
    unity_bone_pos_to_blender,
    unity_bone_quat_to_blender,
    unity_bone_scale_to_blender,
    unity_euler_to_quat,
    unity_local_trs_to_blender,
    unity_scale_to_blender,
)
from ..platform import edition_hooks
from ..platform.action_io import (
    LEGACY_SLOT_NAME,
    POSE_CHANNEL_DEFAULTS,
    Channelbag,
    action_owns_key_binding,
    channelbag_fcurves,
    curve_key_signature,
    ensure_hierarchy_slot,
    ensure_slot_channelbag,
    find_action_slot,
    find_key_action_slot,
    is_curve_muted,
    is_modifier_only,
    iter_slot_fcurves,
    pose_bone_from_path,
    record_key_slot_owner,
    slot_metadata_owner,
)
from ..platform.clip_properties import (
    BLENDSHAPE_PATHS,
    CONFLICTING_BONE_PATHS,
    set_clip_property,
)
from ..platform.rig_inspector import (
    BoneInfo,
    RigInfo,
    bone_export_path,
    exact_bone_name,
    resolve_bone_name,
    resolve_mesh_object,
    shared_shape_keys,
)
from .bind_scale_io import (
    read_rig_bind_compensation, resolve_bind_compensation, set_bind_compensation_snapshot,
)
from .clip_metadata import BLENDSHAPE_FROM_UNITY, TRANSFORM_FLOAT_ATTRS
from .curve_export import ExportGrid, encode_curve, encode_scalar_fcurve, quat_to_xyzw, sampled_range_grid
from .curve_import import (
    KeyframeChannels,
    PoseChannels,
    TransformRotation,
    editable_value,
    rotation_from_quat,
    target_rotation_channel,
    write_scalar,
    write_shape,
    write_transform,
)
from .curve_infinity import CLAMPED, Infinity, curve_infinity, shared_curve_infinity
from .options import BindScaleWarning
from .visual_binding import FCurves, active_driver_channels, object_delta_channels, slot_fcurves

_UNIT_SCALE: Vec3 = (1.0, 1.0, 1.0)
ROTATION_CHANNELS = {"rotation_quaternion": 4, "rotation_euler": 3, "rotation_axis_angle": 4}
BONE_CHANNELS = {"location": 3, **ROTATION_CHANNELS, "scale": 3}
OBJECT_DELTA_CHANNELS = frozenset(
    {
        "delta_location",
        "delta_rotation_euler",
        "delta_rotation_quaternion",
        "delta_scale",
    }
)


def _has_object_delta(armature):
    if any(abs(value) > 1e-6 for value in armature.delta_location) or any(
        abs(value - 1.0) > 1e-6 for value in armature.delta_scale
    ):
        return True
    if armature.rotation_mode == "QUATERNION":
        w, *xyz = armature.delta_rotation_quaternion
        if abs(abs(w) - 1.0) > 1e-6 or any(abs(value) > 1e-6 for value in xyz):
            return True
    # Blender applies neither delta rotation channel in Axis Angle mode.
    elif armature.rotation_mode != "AXIS_ANGLE" and any(abs(value) > 1e-6 for value in armature.delta_rotation_euler):
        return True
    return False


def _has_visual_parent(armature):
    child = armature
    while (parent := child.parent) is not None:
        if parent.animation_data or parent.constraints or child.parent_type == "BONE":
            return True
        child = parent
    return False


def _visual_action_channels(armature, action):
    if action is None and armature.animation_data is not None:
        action = armature.animation_data.action
    influence_paths = set()
    if action is not None:
        slot = find_action_slot(action, armature, "OBJECT")
        for curve in iter_slot_fcurves(action, slot):
            if (curve.is_empty and not is_modifier_only(curve)) or is_curve_muted(curve):
                continue
            if curve.data_path in OBJECT_DELTA_CHANNELS:
                return True, influence_paths
            if curve.data_path.endswith(".influence"):
                influence_paths.add(curve.data_path)
    return False, influence_paths


def _has_visual_blendshapes(rig):
    for mesh in rig.meshes.values():
        keys = mesh.data.shape_keys
        if keys and any(
            path.startswith("key_blocks[") and path.endswith("].value")
            for path, _ in active_driver_channels(keys.animation_data)
        ):
            return True
    return False


def has_visual_animation(
    armature: bpy.types.Object,
    rig: RigInfo,
    action: bpy.types.Action | None = None,
    *,
    relevant_bones: set[str] | None = None,
    include_blendshapes: bool = True,
    include_live_shapekeys: bool = True,
) -> bool:
    if _has_object_delta(armature) or _has_visual_parent(armature):
        return True
    driver_channels = active_driver_channels(armature.animation_data)
    if any(
        not path.startswith("pose.bones[") or relevant_bones is None or pose_bone_from_path(path) in relevant_bones
        for path, _ in driver_channels
    ):
        return True
    has_delta, influence_paths = _visual_action_channels(armature, action)
    if has_delta:
        return True

    def constrained(owner):
        return any(
            not c.mute
            and c.is_valid
            and (c.influence > 0.0 or (influence_paths and c.path_from_id("influence") in influence_paths))
            for c in owner.constraints
        )

    if constrained(armature):
        return True
    bones = armature.pose.bones
    scoped_bones = bones if relevant_bones is None else (bones[name] for name in relevant_bones if name in bones)
    for pose_bone in scoped_bones:
        bone = pose_bone.bone
        # An IK constraint on an unmapped tip can solve a mapped ancestor.
        if (
            pose_bone.is_in_ik_chain
            or constrained(pose_bone)
            or (
                bone.parent
                and (not bone.use_inherit_rotation or bone.inherit_scale != "FULL" or not bone.use_local_location)
            )
        ):
            return True
    return bool(include_blendshapes and include_live_shapekeys) and _has_visual_blendshapes(rig)


def parent_rest(rig: RigInfo, bone: BoneInfo) -> Mat4 | None:
    return rig.bones[bone.parent_name].rest_local if bone.parent_name is not None else None


def _wxyz(quat: Quat) -> Quat:
    return quat[3], quat[0], quat[1], quat[2]


def align_rotation_keys(channels: KeyframeChannels | None, modes=None) -> KeyframeChannels | None:
    if not channels or not any(channels):
        return None
    return align_quaternion_keys(channels, modes)


# A Blender CONSTANT segment loses which Unity component supplied the step.
# Keep only mixed packed sources, scoped to the exact imported curves and basis.
_mixed_rotations = OrderedDict()
_MAX_MIXED_KNOTS = 50_000
_mixed_knot_count = 0
_rotation_cache_hook: Callable[[], None] | None = None


def set_rotation_cache_hook(hook: Callable[[], None] | None) -> None:
    """Notify the add-on when pointer-backed rotation data first needs history tracking."""
    global _rotation_cache_hook
    _rotation_cache_hook = hook
    if hook and _mixed_rotations:
        hook()


def clear_rotation_cache():
    global _mixed_knot_count
    _mixed_rotations.clear()
    _mixed_knot_count = 0


def _rotation_identity(curves):
    return curves[0].id_data.session_uid, tuple(curve.as_pointer() for curve in curves)


def _rotation_signature(curves, mode, basis, rate, start):
    return mode, basis, rate, start, tuple(
        (curve.data_path, curve.array_index, is_curve_muted(curve), curve_key_signature(curve)) for curve in curves
    )


def _remember_rotation(source, bag, path, mode, basis, rate, start):
    global _mixed_knot_count
    count = len(source.rotation[0])
    if count > _MAX_MIXED_KNOTS:
        return
    channel, _ = target_rotation_channel(mode)
    collection = channelbag_fcurves(bag)
    curves = tuple(collection.find(path, index=i) for i in range(ROTATION_CHANNELS[channel]))
    identity = _rotation_identity(curves)
    signature = _rotation_signature(curves, mode, basis, rate, start)
    if not _mixed_rotations and _rotation_cache_hook:
        _rotation_cache_hook()
    # Bound retained source keys across imports. Never retain RNA objects.
    if previous := _mixed_rotations.pop(identity, None):
        _mixed_knot_count -= len(previous[1][0])
    while _mixed_knot_count + count > _MAX_MIXED_KNOTS:
        _, (_, evicted, _) = _mixed_rotations.popitem(last=False)
        _mixed_knot_count -= len(evicted[0])
    keys = tuple([replace(key) for key in axis] for axis in source.rotation)
    _mixed_rotations[identity] = signature, keys, source.curve_meta("rotation")
    _mixed_knot_count += count


def _restore_rotation(track, curves, mode, basis, rate, start):
    if not _mixed_rotations or not all(curves) or edition_hooks.rotation_processing_active():
        return
    saved = _mixed_rotations.get(_rotation_identity(curves))
    if saved is None:
        return
    signature, rotation, meta = saved
    if signature == _rotation_signature(curves, mode, basis, rate, start):
        track.rotation = tuple([replace(key) for key in axis] for axis in rotation)
        track.section_meta["rotation"] = meta


def _aligned_rotation(track, axis_modes):
    modes = axis_modes.get("rotation", (None,) * 4)
    return align_rotation_keys(track.rotation, [mode or track.curve_meta("rotation")[:2] for mode in modes])


def _prepare_channels(track, channels, defaults, field, axis_modes, editable_rate):
    if not channels:
        return lambda time: defaults
    pre, post, _ = track.curve_meta(field)
    modes = axis_modes.get(field, (None,) * len(channels))
    samplers = []
    for keys, mode in zip(channels, modes, strict=True):
        before, after = mode or (pre, post)
        if not keys:
            samplers.append(None)
        elif editable_rate is not None:
            samplers.append(partial(editable_value, keys, pre=before, post=after, rate=editable_rate))
        else:
            samplers.append(prepare_curve_evaluator(keys, before, after))
    axes = tuple(zip(samplers, defaults, strict=True))
    return lambda time: tuple(at(time) if at else default for at, default in axes)


def _prepare_transform_inputs(track, rotation, euler, order, defaults, axis_modes, editable_rate):
    pos, rot, angles, scale = defaults
    prepare = partial(_prepare_channels, track, axis_modes=axis_modes, editable_rate=editable_rate)
    if rotation is not None:
        read = prepare(rotation, quat_to_xyzw(rot), "rotation")

        def orientation(time):
            return _wxyz(read(time))
    elif euler is not None:
        read = prepare(euler, angles, "euler")

        def orientation(time):
            return unity_euler_to_quat(*read(time), rotation_order=order)
    else:
        def orientation(time):
            return rot
    return prepare(track.position, pos, "position"), orientation, prepare(track.scale, scale, "scale")


def _rigid_basis(matrix):
    """Accept only a positive similarity transform, within double arithmetic roundoff."""
    _, rotation, scales = decompose_trs(matrix)
    factor = scales[0]
    if not isfinite(factor) or factor <= 0.0:
        return None
    axes = quat_to_mat3(rotation)
    if not all(
        abs(matrix[i][j] - factor * axes[i][j]) <= 2e-14 * factor for i in range(3) for j in range(3)
    ):
        return None
    return rotation, factor


def _basis_rotation(basis, rotation):
    result = quat_normalize(quat_mul(basis, quat_normalize(rotation)))
    # Match the hemisphere chosen by mat3_to_quat: positive W for positive
    # trace, otherwise the largest diagonal's quaternion component is positive.
    w, x, y, z = result
    # At a trace or diagonal tie even a rounding bit can change the sign.
    if abs(abs(w) - 0.5) <= 1e-13:
        return None
    pivot = w
    if abs(w) < 0.5:
        pivot, second, _ = sorted((x, y, z), key=abs, reverse=True)
        if abs(pivot) - abs(second) <= 1e-13:
            return None
    return tuple(-v for v in result) if pivot < 0 else result


def _transform_position(matrix, pos):
    x, y, z = pos
    return tuple(sum((a * x, b * y, c * z, d)) for a, b, c, d in matrix[:3])


def _bone_rotation(matrix, rigid, quat):
    if rigid is not None and (result := _basis_rotation(rigid[0], quat)) is not None:
        return result
    local = compose_trs((0.0, 0.0, 0.0), quat, _UNIT_SCALE)
    return decompose_trs(mat4_mul(matrix, local))[1]


def _section_axis_modes(axis_modes, location_path, rotation_path, scale_path, *, euler):
    return {
        path: axis_modes[field]
        for path, field in (
            (location_path, "position"),
            (rotation_path, "euler" if euler else "rotation"),
            (scale_path, "scale"),
        )
        if field in axis_modes
    }


def _is_non_identity(mat: Mat4) -> bool:
    return any(abs(mat[r][c] - float(r == c)) > 1e-7 for r in range(4) for c in range(4))


def has_linear_transform(mat: Mat4 | Matrix) -> bool:
    return any(abs(mat[r][c] - float(r == c)) > 1e-7 for r in range(3) for c in range(3))


def mat4_from_bpy(mat: Matrix) -> Mat4:
    return cast(Mat4, tuple(tuple(float(v) for v in row) for row in mat))


def _transform_sections(
    track: TransformTrack,
    location_path: str,
    rotation_path: str,
    scale_path: str,
    rotation: KeyframeChannels | None,
    euler: KeyframeChannels | None,
) -> dict[str, tuple[KeyframeChannels, Infinity]]:
    return {
        path: (channels, (pre, post))
        for path, field, channels in (
            (location_path, "position", track.position),
            (rotation_path, "euler" if euler is not None else "rotation", rotation or euler),
            (scale_path, "scale", track.scale),
        )
        if channels and any(channels)
        for pre, post, _ in (track.curve_meta(field),)
    }


def _transfer_affine_axes(bag, sections, path, rows, defaults, rate, start):
    """Transfer independent scalar control polygons, including constant missing axes."""
    channels, infinity = sections[path]
    if infinity != CLAMPED and len({(keys[0].time, keys[-1].time) for keys in channels if keys}) > 1:
        return  # The vector needs its differing periods expanded together for round-trip export.
    plans = []
    for coefficients, offset in rows:
        driven = [i for i, factor in enumerate(coefficients) if factor and channels[i]]
        if len(driven) > 1:
            varying = []
            for i in driven:
                lo, hi = curve_value_range(channels[i])
                if lo == hi:
                    offset += coefficients[i] * lo
                else:
                    varying.append(i)
            if len(varying) > 1:
                return  # Independent weighted time handles cannot generally be summed.
            driven = varying
        offset += sum(
            factor * default for factor, default, keys in zip(coefficients, defaults, channels, strict=True) if not keys
        )
        if driven:
            (axis,) = driven
            plans.append((channels[axis], coefficients[axis], offset))
        else:
            first = min(keys[0].time for keys in channels if keys)
            last = max(keys[-1].time for keys in channels if keys)
            plans.append(([Keyframe(t, offset) for t in sorted({first, last})], 1.0, 0.0))
    for index, (keys, factor, offset) in enumerate(plans):
        write_scalar(bag, path, index, keys, rate, start, infinity, scale=factor, offset=offset)
    del sections[path]


def _position_rows(matrix, delta=(0.0, 0.0, 0.0), *, to_unity=blender_pos_to_unity):
    return [(to_unity(row[:3]), row[3] - offset) for row, offset in zip(matrix[:3], delta, strict=True)]


def _scale_rows(delta=_UNIT_SCALE, original=_UNIT_SCALE, factors=_UNIT_SCALE, *, to_unity=blender_scale_to_unity):
    rows = []
    for i, divisor in enumerate(delta):
        axis = [0.0, 0.0, 0.0]
        if divisor:
            axis[i] = factors[i] / divisor
        rows.append((to_unity(axis), 0.0 if divisor else original[i]))
    return rows


def _parent_scale_factors(matrix, rotation, animated_rotation):
    # With an animated R the column lengths of A @ R are constant only if
    # A is orthogonal up to uniform scale.
    if animated_rotation:
        linear = Matrix(matrix).to_3x3()
        gram = linear.transposed() @ linear
        if any(
            abs(gram[i][j] - (gram[0][0] if i == j else 0.0)) > 1e-7 * gram[0][0] for i in range(3) for j in range(3)
        ):
            return None
    basis = mat4_mul(matrix, compose_trs((0.0, 0.0, 0.0), rotation, _UNIT_SCALE))
    # Under shear, the polar factor itself depends on the animated scale.
    axes = mat3_polar_rotation(basis)
    factors = _project_scale(basis, axes)
    return None if _has_shear(basis, axes, factors) else factors


def _import_transform(
    track: TransformTrack,
    pose_bone: bpy.types.PoseBone,
    bone: BoneInfo,
    parent_rest: Mat4 | None,
    bag: Channelbag,
    rate: float,
    frame_start: float,
    clip_bounds: tuple[float, float],
    *,
    bind_rot_offset: Quat | None = None,
    mixed_source,
    axis_modes: dict[str, tuple[Infinity | None, ...]],
    assign: bool,
    rotation_mode: str | None,
    dense_rate: float | None,
    include_integer_ticks: bool,
    linear_samples: bool,
) -> None:
    """Write the source transform in pose space, preserving signed local scale."""
    rotation = _aligned_rotation(track, axis_modes)
    euler = track.euler if track.euler and any(track.euler) and rotation is None else None
    has_rotation = rotation is not None or euler is not None
    has_position = bool(track.position and any(track.position))
    has_scale = bool(track.scale and any(track.scale))
    euler_order = _resolve_euler_order(track) if euler is not None else 4
    mode = pose_bone.rotation_mode if not assign or rotation_mode == "KEEP" else rotation_mode or "QUATERNION"
    rot_channel, blender_euler = target_rotation_channel(mode)
    relative_rest = pose_basis_to_local_transform(IDENTITY_MAT4, bone.rest_local, parent_rest)
    inverse_rest = local_transform_to_pose_basis(IDENTITY_MAT4, bone.rest_local, parent_rest)
    rest_pos, rest_rot, rest_scale = decompose_trs(relative_rest)
    if bind_rot_offset is not None:
        rest_rot = remove_bind_rot_offset(rest_rot, bind_rot_offset)
    default_pos, default_rot = blender_bone_pos_to_unity(rest_pos), blender_bone_quat_to_unity(rest_rot)
    default_euler = quat_to_unity_euler(default_rot, euler_order) if euler is not None else (0.0, 0.0, 0.0)
    default_scale = blender_bone_scale_to_unity(rest_scale)
    location_path, rotation_path, scale_path = (
        pose_bone.path_from_id(prop) for prop in ("location", rot_channel, "scale")
    )

    position_at, rotation_at, scale_at = _prepare_transform_inputs(
        track, rotation, euler, euler_order, (default_pos, default_rot, default_euler, default_scale),
        axis_modes, rate if linear_samples else None,
    )
    rigid = _rigid_basis(inverse_rest) if has_rotation else None

    def sample(time: float, path=None) -> PoseChannels:
        channels: PoseChannels = {}
        if has_position and path in (None, location_path):
            channels[location_path] = _transform_position(inverse_rest, unity_bone_pos_to_blender(position_at(time)))
        if has_rotation and path in (None, rotation_path):
            rot_bl = unity_bone_quat_to_blender(rotation_at(time))
            if bind_rot_offset is not None:
                rot_bl = apply_bind_rot_offset(rot_bl, bind_rot_offset)
            orientation = _bone_rotation(inverse_rest, rigid, rot_bl)
            channels[rotation_path] = rotation_from_quat(orientation, rot_channel, blender_euler)
        if has_scale and path in (None, scale_path):
            channels[scale_path] = unity_bone_scale_to_blender(scale_at(time))
        return channels

    if assign and has_rotation:
        pose_bone.rotation_mode = mode
    sections = _transform_sections(track, location_path, rotation_path, scale_path, rotation, euler)
    if not include_integer_ticks and dense_rate is None:
        if has_position and "position" not in axis_modes:
            rows = _position_rows(inverse_rest, to_unity=blender_bone_pos_to_unity)
            _transfer_affine_axes(bag, sections, location_path, rows, default_pos, rate, frame_start)
        if has_scale and "scale" not in axis_modes:
            rows = _scale_rows(to_unity=blender_bone_scale_to_unity)
            _transfer_affine_axes(bag, sections, scale_path, rows, default_scale, rate, frame_start)
    write_transform(
        bag,
        sections,
        rate,
        frame_start,
        sample,
        TransformRotation(rotation_path, blender_euler if rot_channel == "rotation_euler" else None),
        clip_bounds,
        sample_path=sample,
        source_euler=euler,
        dense_rate=dense_rate,
        include_integer_ticks=include_integer_ticks,
        linear_samples=linear_samples,
        axis_modes=_section_axis_modes(axis_modes, location_path, rotation_path, scale_path, euler=euler is not None),
    )
    if mixed_source is not None:
        rot_basis = (relative_rest, bind_rot_offset) if bind_rot_offset else relative_rest
        _remember_rotation(mixed_source, bag, rotation_path, mode, rot_basis, rate, frame_start)


def _resolve_euler_order(track: TransformTrack) -> int:
    if 0 <= track.rotation_order < 6:
        return track.rotation_order
    warnings.warn(
        f"Transform track {track.path!r} uses unvalidated m_RotationOrder={track.rotation_order}; "
        "falling back to ZXY (4).",
        stacklevel=2,
    )
    return 4


def _object_quat_blender(obj: bpy.types.Object) -> Quat:
    if obj.rotation_mode == "QUATERNION":
        quat = tuple(obj.rotation_quaternion)
    elif obj.rotation_mode == "AXIS_ANGLE":
        angle, *axis = obj.rotation_axis_angle
        quat = tuple(Quaternion(axis, angle))
    else:
        quat = tuple(obj.rotation_euler.to_quaternion())
    return quat_normalize(cast(Quat, quat))


def _object_delta_rotation(obj: bpy.types.Object, mode: str) -> Quat:
    if mode == "QUATERNION":
        return quat_normalize(cast(Quat, tuple(obj.delta_rotation_quaternion)))
    if mode == "AXIS_ANGLE":
        return 1.0, 0.0, 0.0, 0.0
    return cast(Quat, tuple(obj.delta_rotation_euler.to_quaternion()))


def _object_import_rotation(obj, assign, has_rot, rotation_mode):
    mode = obj.rotation_mode
    delta_rotation = _object_delta_rotation(obj, mode)
    # Keep the current mode when switching would change which static delta Blender applies.
    if assign and has_rot and rotation_mode in {"QUATERNION", "XYZ"}:
        mode = rotation_mode
        delta_rotation = _object_delta_rotation(obj, mode)
    elif (
        assign
        and rotation_mode is None
        and not any(delta_rotation[1:])
        and not any(_object_delta_rotation(obj, "QUATERNION")[1:])
    ):
        mode = "QUATERNION"
    return mode, delta_rotation


def _apply_parent_matrix(matrix, has_linear, position, rotation, scale, *, rigid=None, on_shear=None):
    if not has_linear:
        translated = tuple(value + row[3] for value, row in zip(position, matrix[:3], strict=True))
        return translated, rotation, scale
    if rigid is not None and scale[0] == scale[1] == scale[2] and scale[0] > 0:
        quat, factor = rigid
        result = _basis_rotation(quat, rotation)
        if result is not None:
            return _transform_position(matrix, position), result, (scale[0] * factor,) * 3
    basis = mat4_mul(matrix, compose_trs(position, rotation, scale))
    rotation, scale = polar_rotation_scale(basis, scale, on_shear=on_shear)
    return tuple(row[3] for row in basis[:3]), rotation, scale


def _object_import_defaults(obj, delta_rotation, parent_inv, has_linear, euler, euler_order, camera):
    # Blender builds the basis as T(location + delta) @ R(delta * rotation) @ S(scale * delta).
    delta_location, delta_scale = tuple(obj.delta_location), tuple(obj.delta_scale)
    base_scale = tuple(obj.scale)
    loc_def_b = cast(Vec3, tuple(obj.location + obj.delta_location))
    rot_def_b = quat_mul(delta_rotation, _object_quat_blender(obj))
    scl_def_b = cast(Vec3, tuple(scale * delta for scale, delta in zip(base_scale, delta_scale, strict=True)))
    loc_def_b, rot_def_b, scl_def_b = _apply_parent_matrix(parent_inv, has_linear, loc_def_b, rot_def_b, scl_def_b)
    default_pos, default_rot, default_scale = blender_local_trs_to_unity(loc_def_b, rot_def_b, scl_def_b, **camera)
    default_euler = quat_to_unity_euler(default_rot, euler_order) if euler is not None else (0.0, 0.0, 0.0)

    return (default_pos, default_rot, default_euler, default_scale), (delta_location, delta_scale, base_scale)


def _object_transform_sampler(
    track,
    rotation,
    euler,
    euler_order,
    rot_channel,
    blender_euler,
    *,
    defaults,
    offsets,
    delta_rotation,
    parent_inverse,
    camera,
    enabled,
    axis_modes,
    editable_rate,
    on_shear,
):
    default_pos, default_rot, _, default_scale = defaults
    delta_location, delta_scale, base_scale = offsets
    inv_parent_inv, has_parent_inv, has_linear_inverse = parent_inverse
    has_pos, has_rot, has_scale = enabled
    inverse_delta_rotation = quat_conjugate(delta_rotation)
    position_at, rotation_at, scale_at = _prepare_transform_inputs(
        track, rotation, euler, euler_order, defaults, axis_modes, editable_rate,
    )
    rigid = _rigid_basis(inv_parent_inv) if has_linear_inverse else None

    def sample(time: float, path=None) -> PoseChannels:
        pos = position_at(time) if path in (None, "location") else default_pos
        # Polar projection couples rotation and scale, but never translation.
        coupled = has_linear_inverse and path != "location"
        quat = rotation_at(time) if coupled or path in (None, rot_channel) else default_rot
        scale = scale_at(time) if coupled or path in (None, "scale") else default_scale
        b_pos, b_rot, b_scl = unity_local_trs_to_blender(pos, quat, scale, **camera)
        if path == "location" and has_linear_inverse:
            b_pos = _transform_position(inv_parent_inv, b_pos)
        elif has_parent_inv:
            b_pos, b_rot, b_scl = _apply_parent_matrix(
                inv_parent_inv, has_linear_inverse, b_pos, b_rot, b_scl, rigid=rigid, on_shear=on_shear
            )
        channels: PoseChannels = {}
        if (has_linear_inverse or has_pos) and path in (None, "location"):
            channels["location"] = tuple(value - delta for value, delta in zip(b_pos, delta_location, strict=True))
        if has_rot and path in (None, rot_channel):
            channels[rot_channel] = rotation_from_quat(
                quat_mul(inverse_delta_rotation, b_rot), rot_channel, blender_euler
            )
        if (has_linear_inverse or has_scale) and path in (None, "scale"):
            channels["scale"] = tuple(
                value / delta if delta else original
                for value, delta, original in zip(b_scl, delta_scale, base_scale, strict=True)
            )
        return channels

    return sample


def _transfer_object_affine_axes(
    bag, sections, track, axis_modes, defaults, offsets, parent_inverse, enabled, rate, frame_start, camera
):
    default_pos, default_rot, _, default_scale = defaults
    delta_location, delta_scale, base_scale = offsets
    inv_parent_inv, _, has_linear_inverse = parent_inverse
    has_pos, has_rot, has_scale = enabled
    if has_pos and "position" not in axis_modes:
        matrix = mat4_mul(inv_parent_inv, CAMERA_LOCAL_OFFSET_MAT4) if camera.get("parent_is_camera") else inv_parent_inv
        _transfer_affine_axes(
            bag, sections, "location", _position_rows(matrix, delta_location), default_pos, rate, frame_start
        )
    if has_scale and "scale" not in axis_modes:
        factors = (
            _parent_scale_factors(
                inv_parent_inv,
                unity_local_trs_to_blender(default_pos, default_rot, default_scale, **camera)[1],
                has_rot,
            )
            if has_linear_inverse
            else _UNIT_SCALE
        )
        if factors is not None:
            rows = _scale_rows(delta_scale, base_scale, factors)
            if camera.get("is_camera"):
                rows = [(unity_scale_to_blender(axis), offset) for axis, offset in rows]
            _transfer_affine_axes(bag, sections, "scale", rows, default_scale, rate, frame_start)


def _object_parent_inverse(obj, hierarchy_root) -> Mat4:
    if obj.parent is None or (hierarchy_root is not None and (obj == hierarchy_root or obj.parent_type != "OBJECT")):
        return IDENTITY_MAT4
    matrix = mat4_from_bpy(obj.matrix_parent_inverse)
    return matrix if _is_non_identity(matrix) else IDENTITY_MAT4


def object_camera_axes(obj, root):
    return {
        "is_camera": obj.type == "CAMERA",
        "parent_is_camera": obj != root and obj.parent is not None and obj.parent.type == "CAMERA",
    }


def _import_object_transform(
    track: TransformTrack,
    obj: bpy.types.Object,
    bag: Channelbag,
    rate: float,
    frame_start: float,
    clip_bounds: tuple[float, float],
    *,
    mixed_source,
    axis_modes: dict[str, tuple[Infinity | None, ...]],
    assign: bool,
    rotation_mode: str | None,
    dense_rate: float | None,
    include_integer_ticks: bool,
    linear_samples: bool,
    hierarchy_root=None,
    on_shear=None,
) -> None:
    rotation = _aligned_rotation(track, axis_modes)
    has_pos = bool(track.position and any(track.position))
    has_rot = rotation is not None or bool(track.euler and any(track.euler))
    has_scale = bool(track.scale and any(track.scale))
    if not (has_pos or has_rot or has_scale):
        return
    euler = track.euler if has_rot and rotation is None else None
    euler_order = _resolve_euler_order(track) if euler is not None else 4
    mode, delta_rotation = _object_import_rotation(obj, assign, has_rot, rotation_mode)
    rot_channel, blender_euler = target_rotation_channel(mode)
    camera = object_camera_axes(obj, hierarchy_root) if hierarchy_root is not None else {}
    parent_inv = _object_parent_inverse(obj, hierarchy_root)
    has_parent_inv = _is_non_identity(parent_inv)
    has_linear_inverse = has_linear_transform(parent_inv)
    inv_parent_inv = mat4_from_bpy(obj.matrix_parent_inverse.inverted()) if has_parent_inv else IDENTITY_MAT4

    parent_inverse = inv_parent_inv, has_parent_inv, has_linear_inverse
    defaults, offsets = _object_import_defaults(
        obj, delta_rotation, parent_inv, has_linear_inverse, euler, euler_order, camera
    )
    enabled = has_pos, has_rot, has_scale
    sample = _object_transform_sampler(
        track,
        rotation,
        euler,
        euler_order,
        rot_channel,
        blender_euler,
        defaults=defaults,
        offsets=offsets,
        delta_rotation=delta_rotation,
        parent_inverse=parent_inverse,
        camera=camera,
        enabled=enabled,
        axis_modes=axis_modes,
        editable_rate=rate if linear_samples else None,
        on_shear=on_shear,
    )

    if assign and has_rot:
        obj.rotation_mode = mode
    sections = _transform_sections(track, "location", rot_channel, "scale", rotation, euler)
    if has_linear_inverse:
        channels = tuple(keys for group, _ in sections.values() for keys in group)
        sections.setdefault("location", (channels, CLAMPED))
        sections.setdefault("scale", (channels, CLAMPED))
    if not include_integer_ticks and dense_rate is None:
        _transfer_object_affine_axes(
            bag,
            sections,
            track,
            axis_modes,
            defaults,
            offsets,
            parent_inverse,
            enabled,
            rate,
            frame_start,
            camera,
        )
    blender_euler_order = blender_euler if rot_channel == "rotation_euler" and has_rot else None
    write_transform(
        bag,
        sections,
        rate,
        frame_start,
        sample,
        TransformRotation(rot_channel, blender_euler_order),
        clip_bounds,
        sample_path=sample,
        source_euler=euler,
        dense_rate=dense_rate,
        include_integer_ticks=include_integer_ticks,
        linear_samples=linear_samples,
        coupled=has_linear_inverse,
        axis_modes=_section_axis_modes(axis_modes, "location", rot_channel, "scale", euler=euler is not None),
    )
    if mixed_source is not None and not has_linear_inverse:
        _remember_rotation(mixed_source, bag, rot_channel, mode, (camera, delta_rotation), rate, frame_start)


def _transform_target(rig: RigInfo | None, path, import_root_object):
    if rig is not None and rig.objects:
        return rig.object_path(path, transform=True)
    if not path and import_root_object:
        return ""
    return resolve_bone_name(rig, path) if rig is not None else None


def _scalar_float_transform_tracks(
    clip: AnimClipIR,
    rig: RigInfo | None,
    import_root_object: bool,
    exclude: set[str],
    consumed_floats: set[int] | None,
    claim: Callable[[str | None, FloatTrack], bool],
    by_bone: dict[str, TransformTrack],
) -> list[tuple[str, TransformTrack, dict[str, tuple[Infinity | None, ...]]]]:
    by_path: dict[tuple[str, str], dict[str, dict[int, FloatTrack]]] = {}
    for track in clip.float_tracks:
        if track.class_id != 4 or not track.keyframes or track.attribute not in TRANSFORM_FLOAT_ATTRS:
            continue
        name = _transform_target(rig, track.path, import_root_object)
        if name in exclude or not claim(name, track):
            continue
        field, index = TRANSFORM_FLOAT_ATTRS[track.attribute]
        channels = getattr(by_bone.get(name), field, None)
        if channels and channels[index]:
            continue
        axes = by_path.setdefault((name, track.path), {}).setdefault(field, {})
        if index in axes:
            continue
        axes[index] = track
        if consumed_floats is not None:
            consumed_floats.add(id(track))
    tracks = []
    for (name, path), fields in by_path.items():
        merged = TransformTrack(path)
        modes = {}
        for field, count in (("position", 3), ("rotation", 4), ("euler", 3), ("scale", 3)):
            if comps := fields.get(field):
                setattr(merged, field, tuple(comps[i].keyframes if i in comps else [] for i in range(count)))
                first = next(iter(comps.values()))
                modes[field] = tuple(
                    (comps[i].pre_infinity, comps[i].post_infinity) if i in comps else None for i in range(count)
                )
                merged.section_meta[field] = (
                    first.pre_infinity,
                    first.post_infinity,
                    first.rotation_order,
                )
                if field == "euler":
                    merged.rotation_order = first.rotation_order
        tracks.append((name, merged, modes))
    return tracks


def _merge_transform_tracks(base: TransformTrack, overlay: TransformTrack) -> TransformTrack:
    merged = replace(base, section_meta=base.section_meta.copy())
    for field in ("position", "rotation", "euler", "scale"):
        incoming = getattr(overlay, field)
        if not incoming or not any(incoming):
            continue
        previous = getattr(base, field)
        if previous and any(previous):
            incoming = tuple(old or new for old, new in zip(previous, incoming, strict=True))
        else:
            merged.section_meta[field] = overlay.curve_meta(field)
            if field == "euler":
                merged.rotation_order = overlay.curve_meta(field)[2]
        setattr(merged, field, incoming)
    return merged


def _preserve_excluded_transform(track, unmatched_transforms):
    if unmatched_transforms is not None and any(
        any(channel or ()) for channel in (track.position, track.rotation, track.euler, track.scale)
    ):
        unmatched_transforms.append(track)


def _bind_extra_transforms(clip, rig, import_root_object, exclude, consumed_floats, unmatched_transforms):
    by_bone: dict[str, TransformTrack] = {}
    mixed_sources = {}
    claimed_paths: dict[str, str] = {}
    if rig is not None:
        # Reserve exact matches across both Unity encodings before resolving any leaf aliases.
        scalar_tracks = (
            track for track in clip.float_tracks
            if track.class_id == 4 and track.keyframes and track.attribute in TRANSFORM_FLOAT_ATTRS
        )
        for track in chain(clip.transform_tracks, scalar_tracks):
            path = normalize_unity_path(track.path)
            if rig.objects and path in rig.nodes:
                claimed_paths.setdefault(rig.nodes[path].path, track.path)
            elif not rig.objects and (name := exact_bone_name(rig, path)) and name not in exclude:
                claimed_paths.setdefault(name, track.path)

    def claim(name, track):
        if name is None:
            if unmatched_transforms is not None:
                unmatched_transforms.append(track)
            return False
        existing = claimed_paths.setdefault(name, track.path)
        if existing != track.path:
            if unmatched_transforms is not None:
                unmatched_transforms.append(track)
            warnings.warn(
                f"Skipped conflicting transform path '{track.path}' for '{name}' (already bound to '{existing}')",
                UserWarning,
                stacklevel=2,
            )
            return False
        return True

    def bind(name, track):
        base = by_bone.get(name)
        by_bone[name] = _merge_transform_tracks(base, track) if base else track

    for track in clip.transform_tracks:
        name = _transform_target(rig, track.path, import_root_object)
        if name in exclude:
            _preserve_excluded_transform(track, unmatched_transforms)
            continue
        if claim(name, track):
            # Only the vector source proves packing. Scalar axes merged below
            # may have identical knot times and still interpolate independently.
            rotation = packed_rotation_samples(track.rotation)
            if rotation is not track.rotation:
                mixed_sources[name] = track
                track = replace(track, rotation=rotation)
            bind(name, track)
    differing_modes = {}
    for name, track, modes in _scalar_float_transform_tracks(
        clip, rig, import_root_object, exclude, consumed_floats, claim, by_bone
    ):
        bind(name, track)
        bound = by_bone[name]
        for field, axes in modes.items():
            pre, post, _ = bound.curve_meta(field)
            if any(mode is not None and mode != (pre, post) for mode in axes):
                differing_modes.setdefault(name, {})[field] = axes
    if rig is None or not rig.objects:
        claimed_paths.pop("", None)
    return by_bone, claimed_paths, differing_modes, mixed_sources


def _extra_transform_bounds(clip, differing_modes):
    first, last = clip.settings.start_time, clip.settings.stop_time
    if differing_modes:
        for keys in iter_keyframe_channels(clip):
            if keys:
                first, last = min(first, keys[0].time), max(last, keys[-1].time)
    return first, last


def _write_extra_transforms(
    by_bone, armature_obj, rig, bag, rate, frame_start, clip_bounds, differing_modes, mixed_sources,
    *, bind_compensation: BindCompensation, on_shear, **options,
):
    for name, track in by_bone.items():
        axis_modes = differing_modes.get(name, {})
        if not name:
            _import_object_transform(
                track,
                armature_obj,
                bag,
                rate,
                frame_start,
                clip_bounds,
                on_shear=on_shear,
                mixed_source=mixed_sources.get(name),
                axis_modes=axis_modes,
                **options,
            )
        else:
            bone = rig.bones[name]
            _import_transform(
                track,
                armature_obj.pose.bones[name],
                bone,
                parent_rest(rig, bone),
                bag,
                rate,
                frame_start,
                clip_bounds,
                bind_rot_offset=bind_compensation.rot_offsets.get(name),
                mixed_source=mixed_sources.get(name),
                axis_modes=axis_modes,
                **options,
            )


def _constant_bone_scale(channels):
    if not channels or len(channels) != 3 or not all(channels):
        return None
    scale = []
    for keys in channels:
        low, high = curve_value_range(keys)
        if not isfinite(low) or not isclose(low, high, rel_tol=1e-6) or low <= 0 <= high:
            return None
        scale.append(low)
    return scale


def import_extra_transforms(
    clip: AnimClipIR,
    armature_obj: bpy.types.Object,
    rig: RigInfo | None,
    bag: Channelbag,
    rate: float,
    frame_start: float,
    *,
    exclude: set[str] | None = None,
    import_root_object: bool = False,
    assign: bool = True,
    rotation_mode: str | None = "KEEP",
    dense_rate: float | None = None,
    exact_source: bool = True,
    include_integer_ticks: bool | None = None,
    linear_samples: bool = False,
    consumed_floats: set[int] | None = None,
    unmatched_transforms: list[TransformTrack | FloatTrack] | None = None,
    action: bpy.types.Action | None = None,
    slot=None,
    sampled_bone_rotations: dict[str, TransformTrack] | None = None,
    bind_compensation: BindCompensation | None = None,
) -> set[str]:
    if include_integer_ticks is None:
        include_integer_ticks = not exact_source
    exclude = exclude or set()
    by_bone, export_paths, differing_modes, mixed_sources = _bind_extra_transforms(
        clip,
        rig,
        import_root_object,
        exclude,
        consumed_floats,
        unmatched_transforms,
    )
    if not exact_source or include_integer_ticks or dense_rate is not None or linear_samples:
        # Generic cubic resampling retains the authored motion, but Blender
        # cannot represent the individual tangent signs of a packed hold.
        if sampled_bone_rotations is not None and not linear_samples:
            remaining = _MAX_MIXED_KNOTS
            for name, source in mixed_sources.items():
                if name and len(source.rotation[0]) <= remaining:
                    sampled_bone_rotations[name] = TransformTrack(
                        name, rotation=source.rotation, section_meta={"rotation": source.curve_meta("rotation")}
                    )
                    remaining -= len(source.rotation[0])
        mixed_sources.clear()
    applied = BindCompensation()
    if rig is not None and not rig.objects:
        if bind_compensation is None:
            bind_compensation = read_rig_bind_compensation(armature_obj)
        mirrored = non_unit = 0
        for name, track in by_bone.items():
            if not name or name not in rig.bones:
                continue
            if (any(track.rotation or ()) or any(track.euler or ())) and (
                offset := bind_compensation.rot_offsets.get(name)
            ):
                applied.rot_offsets[name] = offset
            if not any(track.scale or ()):
                continue
            if bind := bind_compensation.scales.get(name):
                by_bone[name] = replace(track, scale=normalize_scale_channels(track.scale, bind))
                continue
            scale = _constant_bone_scale(track.scale)
            if scale and sum(value < 0 for value in scale) % 2:
                mirrored += 1
            elif any(keys and (all(k.value > 2.0 for k in keys) or all(0 < k.value < 0.2 for k in keys))
                     for keys in track.scale):
                non_unit += 1
        if action is not None:
            set_bind_compensation_snapshot(action, bind_compensation, slot)
        if mirrored:
            message = bpy.app.translations.pgettext_iface(
                "Bones with mirrored scale ({count}) may deform if the FBX rest pose differs. Original scale retained. "
                "Use Capture Bind Scale before importing again.",
                edition_hooks.I18N_CONTEXT,
            )
            warnings.warn(message.format(count=mirrored), BindScaleWarning, stacklevel=2)
        if non_unit:
            message = bpy.app.translations.pgettext_iface(
                "Bones with large non-unit bind scale ({count}) may stretch in Blender. "
                "Use Capture Bind Scale before importing again.",
                edition_hooks.I18N_CONTEXT,
            )
            warnings.warn(message.format(count=non_unit), BindScaleWarning, stacklevel=2)
    if export_paths and action is not None:
        set_clip_property(action, slot, CONFLICTING_BONE_PATHS, json.dumps(export_paths))

    clip_bounds = _extra_transform_bounds(clip, differing_modes)
    _write_extra_transforms(
        by_bone,
        armature_obj,
        rig,
        bag,
        rate,
        frame_start,
        clip_bounds,
        differing_modes,
        mixed_sources,
        bind_compensation=applied,
        on_shear=shear_reporter(clip, warnings.warn),
        assign=assign,
        rotation_mode=rotation_mode,
        dense_rate=dense_rate,
        include_integer_ticks=include_integer_ticks,
        linear_samples=linear_samples,
    )
    return by_bone.keys() - {""}


def import_hierarchy_transforms(
    clip, root, rig, action, bindings, rollback, rate, frame_start, consumed_floats, unmatched_transforms,
    *, assign, rotation_mode, dense_rate, exact_source, linear_samples,
):
    if rig is None:
        return None
    tracks, paths, modes, mixed = _bind_extra_transforms(clip, rig, True, set(), consumed_floats, unmatched_transforms)
    if not exact_source or dense_rate is not None or linear_samples:
        mixed.clear()
    bounds = _extra_transform_bounds(clip, modes)
    for path, obj in rig.objects.items():
        if path and path not in tracks:
            continue
        slot, bag = ensure_hierarchy_slot(action, obj, path)
        if not path:
            root_slot = slot
        if assign:
            bindings[obj] = slot
            if path:
                rollback.callback(setattr, obj, "rotation_mode", obj.rotation_mode)
        if path in tracks:
            _import_object_transform(
                tracks[path], obj, bag, rate, frame_start, bounds, axis_modes=modes.get(path, {}),
                mixed_source=mixed.get(path),
                on_shear=shear_reporter(clip, warnings.warn),
                assign=assign, rotation_mode=rotation_mode, dense_rate=dense_rate,
                include_integer_ticks=not exact_source, linear_samples=linear_samples, hierarchy_root=root,
            )
    if paths:
        set_clip_property(action, root_slot, CONFLICTING_BONE_PATHS, json.dumps(paths))
        for path, source in paths.items():
            if path != source:
                warnings.warn(f"Bound Unity path '{source}' to hierarchy object '{path}' by name", stacklevel=2)
    return root_slot


def _blendshape_targets(clip, rig):
    # Reserve editable keys for exact owners before considering any leaf-only match.
    exact = {rig.mesh_paths[mesh.name]: mesh for mesh in rig.meshes.values()}
    pending = []
    for track in clip.float_tracks:
        if not track.keyframes or not is_blendshape_float_track(track):
            continue
        name = track.attribute.removeprefix("blendShape.")
        path = normalize_unity_path(track.path)
        mesh = exact.get(path)
        if mesh is not None:
            yield track, name, mesh
        else:
            pending.append((track, name, path))
    for track, name, path in pending:
        yield track, name, resolve_mesh_object(rig, path, shape_key=name)


def import_blendshapes(
    clip: AnimClipIR,
    rig: RigInfo | None,
    action: bpy.types.Action,
    rate: float,
    frame_start: float,
    bindings: dict[bpy.types.ID, bpy.types.ActionSlot | None] | None,
    rollback: ExitStack,
    *,
    armature: bpy.types.Object,
    scene: bpy.types.Scene | None = None,
    outgoing_action: bpy.types.Action | None = None,
    consumed_floats: set[int] | None = None,
    dense_rate: float | None = None,
) -> None:
    if rig is None:
        return
    rig_keys = {keys for mesh in rig.meshes.values() if (keys := mesh.data.shape_keys) is not None}
    shared = shared_shape_keys(rig_keys, armature, scene)
    saved_paths: dict[bpy.types.Action, dict[str, dict[str, str]]] = {}
    represented = {}
    for track, name, mesh in _blendshape_targets(clip, rig):
        keys = mesh.data.shape_keys if mesh is not None else None
        block = keys.key_blocks.get(name) if keys is not None else None
        if block is not None:
            path = block.path_from_id("value")
            binding = keys, path
            if binding in represented:
                warnings.warn(
                    f"Shared ShapeKey {name}: kept {represented[binding]} and preserved {track.path} as passthrough",
                    stacklevel=2,
                )
                continue
            represented[binding] = track.path
            if keys not in shared:
                _expand_shape_slider(block, track, rollback)
            shape_slot, shape_bag = ensure_slot_channelbag(action, "KEY", keys.name)
            write_shape(shape_bag, path, track, rate, frame_start, dense_rate=dense_rate)
            owner, slot_key = slot_metadata_owner(action, shape_slot)
            saved_paths.setdefault(owner, {}).setdefault(slot_key, {})[path] = track.path
            if consumed_floats is not None:
                consumed_floats.add(id(track))
            record_key_slot_owner(keys, owner, shape_slot, rollback=rollback)
            if (
                bindings is not None
                and keys not in shared
                and (
                    rig.objects
                    or keys.animation_data is None
                    or keys.animation_data.action is None
                    or outgoing_action is not None
                    and action_owns_key_binding(outgoing_action, keys)
                )
            ):
                bindings[keys] = shape_slot
    for owner, paths in saved_paths.items():
        owner[BLENDSHAPE_PATHS] = json.dumps(paths)
    if bindings is not None and outgoing_action is not None:
        for keys in rig_keys - shared:
            if keys not in bindings and action_owns_key_binding(outgoing_action, keys):
                bindings[keys] = None


def _expand_shape_slider(block, track, rollback):
    minimum, maximum = curve_value_range(track.keyframes)
    lo = max(-10.0, minimum * BLENDSHAPE_FROM_UNITY)
    hi = min(10.0, maximum * BLENDSHAPE_FROM_UNITY)
    if lo < block.slider_min:
        rollback.callback(setattr, block, "slider_min", block.slider_min)
        block.slider_min = lo
    if hi > block.slider_max:
        rollback.callback(setattr, block, "slider_max", block.slider_max)
        block.slider_max = hi


def bone_channels(
    pose_bone: bpy.types.PoseBone, name: str, count: int, fcurves: FCurves
) -> tuple[bpy.types.FCurve | None, ...]:
    path = pose_bone.path_from_id(name)
    return tuple(fcurves.get((path, index)) for index in range(count))


def evaluate_channels(
    channels: tuple[bpy.types.FCurve | None, ...],
    defaults: tuple[float, ...],
    frame: float,
    overrides: dict[bpy.types.FCurve, float] | None = None,
) -> tuple[float, ...]:
    values = []
    for curve, default in zip(channels, defaults, strict=True):
        if curve is None:
            values.append(default)
        elif overrides and curve in overrides:
            values.append(overrides[curve])
        else:
            values.append(curve.evaluate(frame))
    return tuple(values)


def rotation_channel(target: bpy.types.Object | bpy.types.PoseBone) -> str:
    return {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(
        target.rotation_mode,
        "rotation_euler",
    )


def object_rotation_channels(obj: bpy.types.Object) -> tuple[str, ...]:
    channel = rotation_channel(obj)
    return (channel,) if channel == "rotation_axis_angle" else (channel, f"delta_{channel}")


def basis_rotation(pose_bone: bpy.types.PoseBone, channel: str, values: tuple[float, ...]) -> Quat:
    if channel == "rotation_euler":
        order = pose_bone.rotation_mode if pose_bone.rotation_mode not in ("QUATERNION", "AXIS_ANGLE") else "XYZ"
        return cast(Quat, tuple(Euler(values, order).to_quaternion()))
    if channel == "rotation_axis_angle":
        angle, *axis = values
        return cast(Quat, tuple(Quaternion(axis, angle)))
    return quat_normalize(cast(Quat, values))


def _encode_transform_fields(
    path: str,
    fields: dict[str, tuple[tuple[bpy.types.FCurve, ...], Callable[..., tuple[float, ...]]]],
    rate: float,
    start: float,
    *,
    frame_range: tuple[float, float] | None,
    sample_cycles: bool,
    sample_rate: float | None,
    rotation_scale=None,
) -> TransformTrack:
    track = TransformTrack(path)
    shared_grid = None
    for field, (curves, evaluate) in fields.items():
        if field == "scale" and track.scale is not None:
            continue  # Already encoded alongside rotation on the shared grid.
        infinity = shared_curve_infinity(curves, for_sampling=sample_cycles)
        if sample_cycles and frame_range is not None and infinity == CLAMPED and any(
            curve_infinity(curve, for_sampling=True) not in (None, CLAMPED) for curve in curves
        ):
            # A single Unity section cannot describe different axis modes or periods.
            grid = sampled_range_grid(
                curves, *frame_range, rate, sample_rate if sample_rate is not None else rate,
                start=start, eval_quat=evaluate if field == "rotation" else None,
            )
        elif infinity == CLAMPED:
            if shared_grid is None:
                shared_grid = ExportGrid.from_curves(
                    dict.fromkeys(curve for curves, _ in fields.values() for curve in curves),
                    eval_quat=fields["rotation"][1] if "rotation" in fields else None,
                    rate=rate,
                    start=start,
                    frame_range=frame_range,
                )
            grid = shared_grid
        else:
            grid = ExportGrid.from_curves(
                curves,
                eval_quat=evaluate if field == "rotation" else None,
                rate=rate,
                start=start,
                frame_range=frame_range,
            )
            track.section_meta[field] = (*infinity, track.rotation_order)
        # Cyclic sections can have different refinement knots even when their
        # contributing F-Curves match. Pair only the same grid and held probes.
        if field == "rotation" and rotation_scale is not None and grid is shared_grid:
            samples, scales = [], []
            for i, frame in enumerate(grid.probes):
                quat, scale = rotation_scale(frame, grid.held_values.get(i))
                samples.append(quat)
                scales.append(scale)
            track.scale = encode_curve(grid, scales, rate, start)
        else:
            samples = [evaluate(frame, grid.held_values.get(i)) for i, frame in enumerate(grid.probes)]
        keys = encode_curve(grid, samples, rate, start, quaternion=field == "rotation")
        setattr(track, field, keys)
    return track


def _export_transform(
    pose_bone: bpy.types.PoseBone,
    bone: BoneInfo,
    parent_rest: Mat4 | None,
    fcurves: FCurves,
    rate: float,
    start: float,
    path: str,
    frame_range: tuple[float, float] | None,
    *,
    bind_rot_offset: Quat | None = None,
    is_active: bool,
    sample_cycles: bool,
    sample_rate: float | None,
) -> TransformTrack | None:
    rotation = rotation_channel(pose_bone)
    groups = {
        name: bone_channels(pose_bone, name, BONE_CHANNELS[name], fcurves) for name in ("location", rotation, "scale")
    }
    has_pos = any(groups["location"])
    has_rot = any(groups[rotation])
    has_scale = any(groups["scale"])
    relative_rest = pose_basis_to_local_transform(IDENTITY_MAT4, bone.rest_local, parent_rest)

    def evaluate(name: str, frame: float, overrides) -> tuple[float, ...]:
        defaults = tuple(getattr(pose_bone, name)) if is_active else POSE_CHANNEL_DEFAULTS[name]
        return evaluate_channels(groups[name], defaults, frame, overrides)

    def eval_position(frame: float, overrides=None) -> Vec3:
        pos = cast(Vec3, evaluate("location", frame, overrides))
        return blender_bone_pos_to_unity(_transform_position(relative_rest, pos))

    rigid = _rigid_basis(relative_rest) if has_rot else None

    def eval_rotation(frame: float, overrides=None) -> Quat:
        quat = basis_rotation(pose_bone, rotation, evaluate(rotation, frame, overrides))
        local_rot = _bone_rotation(relative_rest, rigid, quat)
        if bind_rot_offset is not None:
            local_rot = remove_bind_rot_offset(local_rot, bind_rot_offset)
        return blender_bone_quat_to_unity(local_rot)

    def eval_scale(frame: float, overrides=None) -> Vec3:
        return blender_bone_scale_to_unity(cast(Vec3, evaluate("scale", frame, overrides)))

    fields = {
        field: (tuple(curve for curve in groups[channel] if curve is not None), evaluator)
        for field, channel, evaluator, enabled in (
            ("position", "location", eval_position, has_pos),
            ("rotation", rotation, eval_rotation, has_rot),
            ("scale", "scale", eval_scale, has_scale),
        )
        if enabled
    }
    if not fields:
        return None
    track = _encode_transform_fields(
        path, fields, rate, start, frame_range=frame_range, sample_cycles=sample_cycles, sample_rate=sample_rate,
    )
    if has_rot and not sample_cycles and sample_rate in (None, rate):
        rot_basis = (relative_rest, bind_rot_offset) if bind_rot_offset else relative_rest
        _restore_rotation(track, groups[rotation], pose_bone.rotation_mode, rot_basis, rate, start)
    return track


def shear_reporter(clip: AnimClipIR, warn=None) -> Callable[[], None]:
    """Disclose the projection once and route it through the source overwrite guard."""
    message = "Object transform contains shear. Rotation and scale approximate it because TRS cannot store shear."

    def report():
        if message not in clip.unsupported_sections:
            clip.unsupported_sections += (message,)
            if warn is not None:
                warn(message)

    return report


def _project_scale(matrix, rotation) -> Vec3:
    # Project the original columns onto R so the diagonal of R^T M retains the signs.
    return tuple(sum(rotation[i][j] * matrix[i][j] for i in range(3)) for j in range(3))


def _has_shear(matrix, rotation, scale) -> bool:
    # Squared Frobenius residual relative to magnitude, with a float32 noise floor.
    residual = sum((matrix[i][j] - rotation[i][j] * scale[j]) ** 2 for i in range(3) for j in range(3))
    return residual > 1e-10 * max(1.0, sum(s * s for s in scale))


def polar_rotation_scale(
    matrix: Matrix | Mat4, authored_scale: Vec3 | None = None, *, on_shear: Callable[[], None] | None = None,
) -> tuple[Quat, Vec3]:
    """Remove shear in Blender axes, undoing authored reflections before finding the rotation."""
    linear = matrix
    if authored_scale is not None and min(authored_scale) < 0:
        signs = tuple(-1 if value < 0 else 1 for value in authored_scale)
        linear = tuple(tuple(matrix[i][j] * signs[j] for j in range(3)) for i in range(3))
    rotation = mat3_polar_rotation(linear)
    scale = _project_scale(matrix, rotation)
    if on_shear is not None and _has_shear(matrix, rotation, scale):
        on_shear()
    return mat3_to_quat(rotation), scale


def export_object_transform(
    obj: bpy.types.Object,
    fcurves: FCurves,
    rate: float,
    start: float,
    *,
    is_active: bool = True,
    frame_range: tuple[float, float] | None = None,
    sample_cycles: bool = False,
    hierarchy_root=None,
    sample_rate: float | None = None,
    on_shear: Callable[[], None] | None = None,
) -> TransformTrack | None:
    rot_channel = rotation_channel(obj)
    active_names = ("location", rot_channel, "scale")
    groups = {name: tuple(fcurves.get((name, index)) for index in range(BONE_CHANNELS[name])) for name in active_names}
    has_pos = any(groups["location"])
    has_rot = any(groups[rot_channel])
    has_scale = any(groups["scale"])
    if not (has_pos or has_rot or has_scale):
        return None

    camera = object_camera_axes(obj, hierarchy_root) if hierarchy_root is not None else {}
    parent_inv = _object_parent_inverse(obj, hierarchy_root)
    write_all = has_linear_transform(parent_inv)
    rigid = _rigid_basis(parent_inv) if write_all else None
    position_matrix = mat4_mul(CAMERA_LOCAL_OFFSET_MAT4, parent_inv) if camera.get("parent_is_camera") else parent_inv
    if hierarchy_root is not None:
        offsets = object_delta_channels(obj, is_active=is_active)
        delta_location, delta_scale = offsets["delta_location"], offsets["delta_scale"]
        delta_rotation = basis_rotation(
            obj, rot_channel, offsets.get(f"delta_{rot_channel}", POSE_CHANNEL_DEFAULTS[rot_channel])
        )

    def evaluate(name: str, frame: float, overrides) -> tuple[float, ...]:
        defaults = tuple(getattr(obj, name)) if is_active else POSE_CHANNEL_DEFAULTS[name]
        return evaluate_channels(groups[name], defaults, frame, overrides)

    def eval_position(frame: float, overrides=None) -> Vec3:
        pos = evaluate("location", frame, overrides)
        if hierarchy_root is not None:
            pos = tuple(a + b for a, b in zip(pos, delta_location, strict=True))
        local = tuple(sum(row[i] * pos[i] for i in range(3)) + row[3] for row in position_matrix[:3])
        return blender_pos_to_unity(cast(Vec3, local))

    def object_rotation(frame, overrides):
        quat = basis_rotation(obj, rot_channel, evaluate(rot_channel, frame, overrides))
        return quat_mul(delta_rotation, quat) if hierarchy_root is not None else quat

    def object_scale(frame, overrides):
        scale = evaluate("scale", frame, overrides)
        if hierarchy_root is not None:
            scale = tuple(a * b for a, b in zip(scale, delta_scale, strict=True))
        return scale

    def eval_rotation_scale(frame: float, overrides) -> tuple[Quat, Vec3]:
        _, quat, scale = _apply_parent_matrix(
            parent_inv, True, (0.0, 0.0, 0.0), object_rotation(frame, overrides), object_scale(frame, overrides),
            rigid=rigid, on_shear=on_shear,
        )
        return blender_local_trs_to_unity((0.0, 0.0, 0.0), quat, scale, **camera)[1:]

    def eval_rotation(frame: float, overrides=None) -> Quat:
        if write_all:
            return eval_rotation_scale(frame, overrides)[0]
        quat = object_rotation(frame, overrides)
        return blender_local_trs_to_unity((0.0, 0.0, 0.0), quat, _UNIT_SCALE, **camera)[1]

    def eval_scale(frame: float, overrides=None) -> Vec3:
        if write_all:
            return eval_rotation_scale(frame, overrides)[1]
        scale = object_scale(frame, overrides)
        return scale if camera.get("is_camera") else blender_scale_to_unity(scale)

    fields = {
        field: (
            tuple(curve for channel in channels for curve in groups[channel] if curve is not None),
            evaluator,
        )
        for field, channels, evaluator, enabled in (
            ("position", ("location",), eval_position, has_pos or write_all),
            ("rotation", (rot_channel, "scale") if write_all else (rot_channel,), eval_rotation, has_rot or write_all),
            ("scale", (rot_channel, "scale") if write_all else ("scale",), eval_scale, has_scale or write_all),
        )
        if enabled
    }
    track = _encode_transform_fields(
        "", fields, rate, start, frame_range=frame_range, sample_cycles=sample_cycles, sample_rate=sample_rate,
        rotation_scale=eval_rotation_scale if write_all else None,
    )
    if has_rot and not write_all and not sample_cycles and sample_rate in (None, rate) and _mixed_rotations:
        # Match the import basis even when inactive playback filters outgoing delta channels.
        basis = camera, _object_delta_rotation(obj, obj.rotation_mode)
        _restore_rotation(track, groups[rot_channel], obj.rotation_mode, basis, rate, start)
    return track


def export_extra_transforms(
    rig: RigInfo,
    armature_obj: bpy.types.Object,
    fcurves: FCurves,
    rate: float,
    frame_start: float,
    include_armature_prefix: bool,
    *,
    track_owners: dict[int, str] | None = None,
    bind_compensation: BindCompensation | None = None,
    bind_scales: dict[str, Vec3] | None = None,
    bind_rot_offsets: dict[str, Quat] | None = None,
    is_active: bool = True,
    exclude: set[str] | None = None,
    frame_range: tuple[float, float] | None = None,
    sample_cycles: bool = False,
    sample_rate: float | None = None,
) -> list[TransformTrack]:
    if bind_compensation is None:
        bind_compensation = resolve_bind_compensation(armature_obj, bind_scales, bind_rot_offsets)
    tracks = []
    for bone in rig.bones.values():
        if exclude is not None and bone.name in exclude:
            continue
        path = bone_export_path(rig, bone, include_armature_prefix)
        track = _export_transform(
            armature_obj.pose.bones[bone.name],
            bone,
            parent_rest(rig, bone),
            fcurves,
            rate,
            frame_start,
            path,
            frame_range,
            bind_rot_offset=bind_compensation.rot_offsets.get(bone.name),
            is_active=is_active,
            sample_cycles=sample_cycles,
            sample_rate=sample_rate,
        )
        if track is not None:
            if track.scale and (bind := bind_compensation.scales.get(bone.name)):
                track.scale = denormalize_scale_channels(track.scale, bind)
            if track_owners is not None:
                track_owners[id(track)] = bone.name
            tracks.append(track)
    return tracks


def blendshape_export_path(rig, mesh, source, preserve_imported_paths=True, original_paths=None):
    current = rig.mesh_paths[mesh.name]
    if source is None:
        return current
    if rig.objects and not preserve_imported_paths:
        original = original_paths.get(mesh) if original_paths is not None else None
        if normalize_unity_path(source) in (original, mesh.name):
            return current
    return source


def export_blendshapes(
    rig: RigInfo | None,
    action: bpy.types.Action,
    rate: float,
    frame_start: float,
    *,
    sampled_shapes: dict[bpy.types.Object, dict[str, list[float]]] | None = None,
    preserve_imported_paths: bool = True,
    original_paths: dict[bpy.types.Object, str] | None = None,
    is_active: bool = True,
    include_live_shapekeys: bool = True,
    frame_range: tuple[float, float] | None = None,
    modifier_frame_range: tuple[float, float] | None = None,
    sample_cycles: bool = False,
) -> list[FloatTrack]:
    if rig is None:
        return []
    tracks = []
    represented = set()
    sampled_by_key = {mesh.data.shape_keys: names for mesh, names in (sampled_shapes or {}).items()}
    for mesh in sorted(rig.meshes.values(), key=lambda obj: obj.name):
        keys = mesh.data.shape_keys
        if keys is None or keys in represented:
            continue
        represented.add(keys)
        bound_action, slot = shape_key_binding(action, keys, is_active=is_active and include_live_shapekeys)
        fcurves = slot_fcurves(bound_action, slot)
        unity_paths = blendshape_paths(bound_action, slot)
        sampled = sampled_by_key.get(keys, {})
        for block in keys.key_blocks:
            if block.name in sampled:
                continue
            path = block.path_from_id("value")
            if (curve := fcurves.get((path, 0))) is not None:
                keyframes = encode_scalar_fcurve(
                    curve,
                    rate,
                    frame_start,
                    BLENDSHAPE_FROM_UNITY,
                    frame_range,
                    modifier_frame_range=modifier_frame_range,
                    modifier_limits=(block.slider_min, block.slider_max),
                )
                if keyframes:
                    unity_path = blendshape_export_path(
                        rig, mesh, unity_paths.get(path), preserve_imported_paths, original_paths,
                    )
                    infinity = curve_infinity(curve, for_sampling=sample_cycles) or CLAMPED
                    tracks.append(FloatTrack(unity_path, f"blendShape.{block.name}", 137, keyframes, *infinity))
    return tracks


def has_curve_modifiers(curve: bpy.types.FCurve) -> bool:
    return curve_infinity(curve) is None


def blendshape_paths(action: bpy.types.Action | None, slot: bpy.types.ActionSlot | None) -> dict[str, str]:
    if slot is None:
        return {}
    owner, slot_key = slot_metadata_owner(action, slot)
    try:
        paths = json.loads(owner.get(BLENDSHAPE_PATHS, "{}"))
    except (TypeError, ValueError, RecursionError):
        return {}
    if not isinstance(paths, dict):
        return {}
    raw = paths.get(slot_key)
    if raw is None and LEGACY_SLOT_NAME in owner:
        raw = paths.get("", paths.get(owner[LEGACY_SLOT_NAME]))
    return {key: value for key, value in raw.items() if isinstance(value, str)} if isinstance(raw, dict) else {}


def shape_key_binding(
    action: bpy.types.Action,
    keys: bpy.types.Key,
    *,
    is_active: bool = True,
) -> tuple[bpy.types.Action | None, bpy.types.ActionSlot | None]:
    animation = keys.animation_data
    live_action = animation.action if animation is not None else None
    # Honor a user-assigned independent ShapeKey Action on the active clip.
    if (
        is_active
        and live_action is not None
        and live_action != action
        and BLENDSHAPE_PATHS not in live_action
        and (slot := find_action_slot(live_action, keys, "KEY")) is not None
    ):
        return live_action, slot
    bound_action, clip_slot = find_key_action_slot(action, keys)
    if clip_slot is not None:
        return bound_action, clip_slot
    return edition_hooks.extra_shape_key_binding(action, keys, is_active=is_active) or (action, None)
