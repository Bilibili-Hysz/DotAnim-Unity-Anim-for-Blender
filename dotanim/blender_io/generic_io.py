# SPDX-License-Identifier: GPL-3.0-or-later
"""Bidirectional Legacy/Generic AnimationClip sync with Blender Actions."""

from __future__ import annotations

from collections.abc import Callable
from math import floor, isfinite, sqrt
from typing import cast

import bpy
from mathutils import Matrix

from ..core.humanoid.visual_pose import mat3_polar_rotation
from ..core.i18n_catalog import Message
from ..core.ir import AnimClipIR, ClipType, FloatTrack, TransformTrack
from ..core.math_utils import (
    Quat,
    Vec3,
    blender_pos_to_unity,
    blender_quat_to_unity,
    blender_scale_to_unity,
    decompose_trs as decompose_trs,
    local_transform_to_pose_basis as local_transform_to_pose_basis,
    mat3_to_quat,
    pose_basis_to_local_transform,
    quat_normalize,
)
from ._clip_metadata import (
    _EVENTS as _EVENTS,
    _PASSTHROUGH_FLOATS as _PASSTHROUGH_FLOATS,
    _PASSTHROUGH_TRANSFORMS as _PASSTHROUGH_TRANSFORMS,
    _RATE,
    _SETTINGS as _SETTINGS,
    _START,
    _TYPE,
    _restore_clip_metadata,
    _store_clip_metadata,
)
from ._curve_export import (
    _ExportGrid as _ExportGrid,
    _ExportOptions,
    _STANDARD_EXPORT,
    _curve_frames as _curve_frames,
    _sample_frames as _sample_frames,
    _visual_grid,
)
from ._curve_import import (
    _ImportCurves,
    _PoseChannels as _PoseChannels,
    _rotation_from_quat as _rotation_from_quat,
    _validate_import_timing,
    _target_rotation_channel as _target_rotation_channel,
    _write_import_curves as _write_import_curves,
    _write_samples as _write_samples,
)
from ._generic_tracks import (
    _BONE_CHANNELS,
    _IDENTITY,
    _QuaternionChannels,
    _VectorChannels,
    _active_driver_channels,
    _blendshape_paths,
    _ROTATION_CHANNELS as _ROTATION_CHANNELS,
    _align_rotation_keys as _align_rotation_keys,
    _basis_rotation as _basis_rotation,
    _bone_channels as _bone_channels,
    _evaluate_channels as _evaluate_channels,
    _rotation_channel as _rotation_channel,
    _export_blendshapes,
    _export_extra_transforms,
    _export_object_transform,
    _has_visual_animation,
    _has_curve_modifiers,
    _import_blendshapes,
    _import_extra_transforms,
    _mat4_from_bpy as _mat4_from_bpy,
    _parent_rest,
    _shape_key_binding,
)
from ._visual_binding import _FCurves as _FCurves
from ._visual_binding import _slot_fcurves, _visual_evaluation
from .action_io import (
    ensure_armature_pose,
    staged_import_action,
    ensure_slot_channelbag,
    find_action_slot,
)
from .rig_inspector import RigInfo, inspect_armature


def _validate_settings(clip_type: ClipType, rate: float) -> None:
    if clip_type not in (ClipType.LEGACY, ClipType.GENERIC):
        raise ValueError("Only Legacy and Generic clips are supported")
    _validate_rate(rate)


def _validate_rate(rate: float) -> None:
    if not isfinite(rate) or rate <= 0:
        raise ValueError("The animation frame rate must be positive and finite")


def _action_rate(action: bpy.types.Action, sample_rate: float | None) -> float:
    render = bpy.context.scene.render
    return float(action.get(_RATE, render.fps / render.fps_base)) if sample_rate is None else sample_rate


def import_generic_clip(
    clip: AnimClipIR,
    armature_obj: bpy.types.Object,
    *,
    fps: float | None = None,
    frame_start: float = 1.0,
    action_name: str | None = None,
    assign: bool = True,
) -> bpy.types.Action:
    """Import a Legacy or Generic clip as an Action with object and ShapeKey slots."""
    return _import_generic_clip(
        clip,
        armature_obj,
        fps=fps,
        frame_start=frame_start,
        action_name=action_name,
        assign=assign,
        options=_ImportCurves(),
    )


def _import_generic_clip(
    clip: AnimClipIR,
    armature_obj: bpy.types.Object,
    *,
    fps: float | None,
    frame_start: float,
    action_name: str | None,
    assign: bool,
    options: _ImportCurves,
) -> bpy.types.Action:
    rate = clip.sample_rate if fps is None else fps
    _validate_settings(clip.clip_type, rate)
    _validate_import_timing(clip, rate, frame_start)
    ensure_armature_pose(armature_obj)
    rig = inspect_armature(armature_obj)
    with staged_import_action(action_name or clip.name, armature_obj) as (action, bindings, _):
        action[_RATE] = rate
        action[_START] = frame_start
        action[_TYPE] = clip.clip_type.value
        slot, bag = ensure_slot_channelbag(action, 'OBJECT', armature_obj.name)
        if assign:
            bindings[armature_obj] = slot
        consumed_floats: set[int] = set()
        unmatched_transforms: list[TransformTrack] = []
        _import_extra_transforms(
            clip,
            armature_obj,
            rig,
            bag,
            rate,
            frame_start,
            import_root_object=True,
            assign=assign,
            options=options,
            consumed_floats=consumed_floats,
            unmatched_transforms=unmatched_transforms,
        )
        _import_blendshapes(
            clip, rig, action, rate, frame_start, bindings if assign else None,
            consumed_floats=consumed_floats, options=options
        )
        _store_clip_metadata(
            action, clip, exclude_float_ids=consumed_floats, passthrough_transforms=unmatched_transforms
        )
    return action


def _use_visual_export(
    mode: str,
    armature: bpy.types.Object,
    rig: RigInfo,
) -> bool:
    if mode not in {'AUTO', 'FCURVE', 'DEPSGRAPH'}:
        raise ValueError(Message('Unknown export evaluation mode {mode!r}', mode=mode))
    return mode == 'DEPSGRAPH' or (
        mode == 'AUTO' and _has_visual_animation(armature, rig)
    )


def _uniform_rotation(matrix: Matrix) -> tuple[Matrix, float] | None:
    """Identify a proper rotation with positive uniform scale at Blender float precision."""
    linear = matrix.to_3x3()
    if not linear.determinant() > 1e-12:
        return None
    x, y, z = linear.col
    xx, yy, zz = x.length_squared, y.length_squared, z.length_squared
    largest, smallest = max(xx, yy, zz), min(xx, yy, zz)
    tolerance = 8e-7 * largest
    if (
        not isfinite(tolerance)
        or smallest <= 0.0
        or largest - smallest > tolerance
        or max(abs(x.dot(y)), abs(x.dot(z)), abs(y.dot(z))) > tolerance
    ):
        return None
    return linear, sqrt(xx)


def _orthogonal_quaternion(linear: Matrix, scale: float) -> Quat:
    w, x, y, z = linear.to_quaternion()
    (a, b, c), (d, e, f), (g, h, i) = linear
    # Refine the float32 seed in double precision. Shifting the quaternion
    # eigenproblem by the uniform scale cancels the three non-dominant terms
    # for a scaled rotation, so one step also corrects float32 matrix drift.
    wx, wy, wz = h - f, c - g, d - b
    xy, xz, yz = b + d, c + g, f + h
    trace = a + e + i
    q = quat_normalize(
        (
            (scale + trace) * w + wx * x + wy * y + wz * z,
            wx * w + (scale + a - e - i) * x + xy * y + xz * z,
            wy * w + xy * x + (scale - a + e - i) * y + yz * z,
            wz * w + xz * x + yz * y + (scale - a - e + i) * z,
        )
    )
    # Match the polar converter's quaternion hemisphere before curve alignment.
    diagonal = tuple(abs(value) for value in q[1:])
    component = 0 if abs(q[0]) > 0.5 else diagonal.index(max(diagonal)) + 1
    return cast(Quat, tuple(-v for v in q)) if q[component] < 0.0 else q


def _visual_trs(matrix: Matrix) -> tuple[Vec3, Quat, Vec3]:
    position = blender_pos_to_unity(tuple(matrix.translation))
    if (uniform := _uniform_rotation(matrix)) is not None:
        linear, scale = uniform
        return (
            position,
            blender_quat_to_unity(_orthogonal_quaternion(linear, scale)),
            blender_scale_to_unity(tuple(linear.to_scale())),
        )
    rotation = mat3_polar_rotation(matrix)
    # The diagonal of RᵀM is the representable signed scale after removing shear.
    scale = tuple(sum(rotation[i][j] * matrix[i][j] for i in range(3)) for j in range(3))
    return position, blender_quat_to_unity(mat3_to_quat(rotation)), blender_scale_to_unity(scale)


def _sample_visual_export(
    clip: AnimClipIR,
    action: bpy.types.Action,
    armature: bpy.types.Object,
    rig: RigInfo,
    include_armature_prefix: bool,
    include_transforms: bool,
    include_shapes: bool,
    *,
    exclude: set[str] | None = None,
    sample_human: Callable[[bpy.types.Object], None] | None = None,
    options: _ExportOptions = _STANDARD_EXPORT,
) -> tuple[_ExportGrid, float]:
    """Sample all visual channels in one scene traversal and restore bindings before the playhead."""
    scene = bpy.context.scene
    fps = _action_rate(action, None)
    _validate_rate(fps)
    slot = find_action_slot(action, armature, 'OBJECT')
    armature_action = armature.animation_data.action if armature.animation_data else None
    bindings = {armature: (action, slot)}
    curves = _slot_fcurves(action, slot)
    range_curves = list(curves.values())
    shape_samples = {}
    shape_paths = {}
    for mesh in sorted(rig.meshes.values(), key=lambda obj: obj.name):
        keys = mesh.data.shape_keys
        if not keys:
            continue
        binding = _shape_key_binding(action, keys, armature_action)
        bindings[keys] = binding
        if include_shapes:
            authored = _slot_fcurves(*binding)
            range_curves.extend(authored.values())
            channels = options.visual_channels(keys.animation_data, authored, include_action=False)
            paths = {path for path, _ in channels}
            paths.update(curve.data_path for curve in authored.values() if _has_curve_modifiers(curve))
            names = {block.name: [] for block in keys.key_blocks if block.path_from_id('value') in paths}
            if names:
                shape_samples[mesh] = names
                shape_paths[mesh] = _blendshape_paths(*binding)

    sample_range, frame_start = options.visual_range(action, range_curves, scene)
    grid = _visual_grid(range_curves, scene, fps, clip.sample_rate, frame_range=sample_range)
    bones = [
        bone
        for bone in rig.bones.values()
        if include_transforms and (not exclude or bone.name not in exclude)
    ]
    driven_channels = _active_driver_channels(armature.animation_data)
    evaluated_channels = options.visual_channels(armature.animation_data, curves, include_action=True)
    authored_channels = (evaluated_channels - driven_channels) | curves.keys()
    keyed_paths = {path for path, _ in authored_channels}
    driven_paths = {path for path, _ in driven_channels}
    keyed = {
        bone.name
        for bone in bones
        if any(
            armature.pose.bones[bone.name].path_from_id(prop) in keyed_paths for prop in _BONE_CHANNELS
        )
    }
    if sample_human:
        # Hybrid clips own only the extra Transform bindings authored alongside the muscles.
        bones = [bone for bone in bones if bone.name in keyed]
    rest = {
        bone.name: Matrix(
            pose_basis_to_local_transform(_IDENTITY, bone.rest_local, _parent_rest(rig, bone))
        )
        for bone in bones
        if bone.name not in keyed
    }
    active = set(keyed)
    samples = {bone.name: [] for bone in bones}
    root_samples = []
    with _visual_evaluation(
        scene, bindings, frame_range=options.frame_range, single_action=options.single_action
    ):
        for sample_index, frame in enumerate(grid.probes):
            whole = floor(frame)
            scene.frame_set(whole, subframe=frame - whole)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            evaluated = armature.evaluated_get(depsgraph)
            if sample_human:
                sample_human(evaluated)
            elif include_transforms:
                root_samples.append(_visual_trs(evaluated.matrix_local))
            for bone in bones:
                pb = evaluated.pose.bones[bone.name]
                local = pb.parent.matrix.inverted_safe() @ pb.matrix if pb.parent else pb.matrix
                values = samples[bone.name]
                if bone.name not in active:
                    neutral = rest[bone.name]
                    if all(abs(local[i][j] - neutral[i][j]) < 1e-5 for i in range(3) for j in range(4)):
                        continue
                    active.add(bone.name)
                    values.extend([_visual_trs(neutral)] * sample_index)
                values.append(_visual_trs(local))
            for mesh, names in shape_samples.items():
                blocks = mesh.evaluated_get(depsgraph).data.shape_keys.key_blocks
                for name, values in names.items():
                    values.append(100.0 * blocks[name].value)

    def transform(path: str, trs: list[tuple[Vec3, Quat, Vec3]]) -> TransformTrack:
        positions, rotations, scales = zip(*trs, strict=True)
        return TransformTrack(
            path,
            position=cast(_VectorChannels, options.encode(grid, positions, fps, frame_start)),
            rotation=cast(
                _QuaternionChannels,
                options.encode(
                    grid,
                    rotations,
                    fps,
                    frame_start,
                    quaternion=True,
                ),
            ),
            scale=cast(_VectorChannels, options.encode(grid, scales, fps, frame_start)),
        )

    if root_samples and (
        (keyed_paths | driven_paths).intersection(_BONE_CHANNELS)
        or armature.constraints
        or any(sample != root_samples[0] for sample in root_samples[1:])
    ):
        clip.transform_tracks.append(transform('', root_samples))
    for bone in bones:
        if bone.name not in active:
            continue
        path = f'{rig.armature_name}/{bone.path}' if include_armature_prefix else bone.path
        clip.transform_tracks.append(transform(path, samples[bone.name]))
    if include_shapes:
        clip.float_tracks.extend(
            _export_blendshapes(
                rig, action, fps, frame_start, armature_action=armature_action, options=options,
                sampled_shapes=shape_samples,
            )
        )
        for mesh, names in shape_samples.items():
            blocks = mesh.data.shape_keys.key_blocks
            for name, values in names.items():
                path = shape_paths[mesh].get(blocks[name].path_from_id('value'), mesh.name)
                keys = options.encode_driven_shape(grid, values, fps, frame_start)
                clip.float_tracks.append(FloatTrack(path, f'blendShape.{name}', 137, keys))
    return grid, frame_start


def export_generic_clip(
    action: bpy.types.Action,
    armature_obj: bpy.types.Object,
    *,
    clip_type: ClipType = ClipType.GENERIC,
    sample_rate: float | None = None,
    frame_start: float = 1.0,
    include_armature_prefix: bool = True,
    include_extra_transforms: bool = True,
    include_blendshapes: bool = True,
    evaluation_mode: str = 'AUTO',
    warn: Callable[[str], None] | None = None,
) -> AnimClipIR:
    """Export a single Action's bone transforms and linked ShapeKeys to a Unity clip."""
    clip, _, _, _ = _export_generic_clip(
        action,
        armature_obj,
        clip_type=clip_type,
        sample_rate=sample_rate,
        frame_start=frame_start,
        include_armature_prefix=include_armature_prefix,
        include_extra_transforms=include_extra_transforms,
        include_blendshapes=include_blendshapes,
        evaluation_mode=evaluation_mode,
        warn=warn,
        options=_STANDARD_EXPORT,
    )
    return clip


def _export_generic_clip(
    action: bpy.types.Action,
    armature_obj: bpy.types.Object,
    *,
    clip_type: ClipType,
    sample_rate: float | None,
    frame_start: float,
    include_armature_prefix: bool,
    include_extra_transforms: bool,
    include_blendshapes: bool,
    evaluation_mode: str,
    warn: Callable[[str], None] | None,
    options: _ExportOptions,
) -> tuple[AnimClipIR, float, float, bool]:
    rate = _action_rate(action, sample_rate)
    _validate_settings(clip_type, rate)
    rig = inspect_armature(armature_obj)
    clip = AnimClipIR(action.name, clip_type, rate)
    visual = _use_visual_export(evaluation_mode, armature_obj, rig)
    if not visual:
        options.warn_fcurve(armature_obj, action, warn)
    if visual:
        _, frame_start = _sample_visual_export(
            clip,
            action,
            armature_obj,
            rig,
            include_armature_prefix,
            include_extra_transforms,
            include_blendshapes,
            options=options,
        )
        rate = _action_rate(action, None)
    elif include_extra_transforms:
        fcurves = _slot_fcurves(action, find_action_slot(action, armature_obj, 'OBJECT'))
        root_track = _export_object_transform(armature_obj, fcurves, rate, frame_start, options=options)
        bone_tracks = _export_extra_transforms(
            rig,
            armature_obj,
            fcurves,
            rate,
            frame_start,
            include_armature_prefix,
            options=options,
        )
        clip.transform_tracks = [root_track, *bone_tracks] if root_track is not None else bone_tracks
    if include_blendshapes and not visual:
        armature_action = armature_obj.animation_data.action if armature_obj.animation_data else None
        clip.float_tracks = _export_blendshapes(
            rig, action, rate, frame_start, armature_action=armature_action, options=options
        )
    _restore_clip_metadata(
        action,
        clip,
        include_transforms=include_extra_transforms,
        include_blendshapes=include_blendshapes,
    )
    if any(not track.path for track in clip.transform_tracks):
        clip.has_generic_root_transform = True
    return clip, frame_start, rate, visual
