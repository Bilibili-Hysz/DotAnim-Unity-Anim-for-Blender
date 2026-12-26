# SPDX-License-Identifier: GPL-3.0-or-later
"""Bidirectional Legacy/Generic AnimationClip sync with Blender Actions."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import ExitStack
from dataclasses import dataclass
from math import floor, isfinite, sqrt
from typing import TYPE_CHECKING, cast

import bpy
from mathutils import Matrix

from ..core.bind_scale import BindCompensation, denormalize_rot_sample, denormalize_scale_sample
from ..core.ir import AnimClipIR, ClipType, FloatTrack, TransformTrack
from ..core.math_utils import (
    IDENTITY_MAT4,
    Quat,
    Vec3,
    blender_bone_pos_to_unity,
    blender_bone_quat_to_unity,
    blender_bone_scale_to_unity,
    blender_pos_to_unity,
    blender_quat_to_unity,
    blender_scale_to_unity,
    pose_basis_to_local_transform,
    quat_dot,
    quat_normalize,
)
from ..platform import edition_hooks
from ..platform.action_io import (
    action_has_multiple_layers,
    ensure_armature_pose,
    ensure_slot_channelbag,
    is_active_action,
    is_modifier_only,
    object_slot_for_export,
)
from ..platform.rig_inspector import (
    RigInfo, bone_export_path, inspect_anim_target, inspect_armature,
)
from .bind_scale_io import export_bind_compensation, read_rig_bind_compensation, resolve_bind_compensation
from .clip_metadata import (
    BLENDSHAPE_TO_UNITY,
    export_origin,
    read_clip_sample_rate,
    restore_clip_metadata,
    store_clip_metadata,
    stored_sampled_rotations,
    validate_target,
)
from .activation_tracks import export_activation_tracks, import_activation_tracks
from .clip_switcher import import_action_bindings
from .curve_export import (
    ExportGrid,
    direct_frame_range,
    encode_curve,
    encode_scalar,
    visual_grid,
    warn_fcurve,
)
from .curve_import import validate_import_timing
from .curve_infinity import CLAMPED, Infinity, shared_curve_infinity
from .object_hierarchy import export_hierarchy_clip, hierarchy_export_channels, import_hierarchy_clip
from .options import ExportBuildContext
from .source_fidelity import sampled_rotation_digest
from .track_codec import (
    BONE_CHANNELS,
    ROTATION_CHANNELS,
    blendshape_export_path,
    blendshape_paths,
    export_blendshapes,
    export_extra_transforms,
    export_object_transform,
    has_curve_modifiers,
    has_visual_animation,
    import_blendshapes,
    import_extra_transforms,
    object_rotation_channels,
    parent_rest,
    polar_rotation_scale,
    rotation_channel,
    shape_key_binding,
)
from .visual_binding import (
    FCurves,
    active_driver_channels,
    slot_fcurves,
    visual_channels,
    visual_evaluation,
)

if TYPE_CHECKING:
    from ..platform.action_io import ActionSlot


def _validate_settings(clip_type: ClipType, rate: float) -> None:
    if clip_type not in (ClipType.LEGACY, ClipType.GENERIC):
        raise ValueError("Only Legacy and Generic clips are supported")
    validate_rate(rate)


def validate_rate(rate: float) -> None:
    if not isfinite(rate) or rate <= 0:
        raise ValueError("The animation frame rate must be positive and finite")


def action_rate(
    action: bpy.types.Action,
    sample_rate: float | None,
    *,
    slot=None,
    scene: bpy.types.Scene | None = None,
) -> float:
    if sample_rate is not None:
        return sample_rate
    render = (scene or bpy.context.scene).render
    return read_clip_sample_rate(action, slot) or render.fps / render.fps_base


def import_generic_clip(
    clip: AnimClipIR,
    armature_obj: bpy.types.Object,
    *,
    fps: float | None = None,
    frame_start: float = 1.0,
    action_name: str | None = None,
    assign: bool = True,
    rotation_mode: str | None = "KEEP",
    dense_rate: float | None = None,
    exact_source: bool = True,
    linear_samples: bool = False,
    transaction: ExitStack | None = None,
    scene: bpy.types.Scene | None = None,
    include_activation_tracks: bool = False,
    unmatched_paths: set[str] | None = None,
) -> bpy.types.Action:
    """Import a Legacy or Generic clip as an Action with object and ShapeKey slots."""
    validate_target(armature_obj, clip.clip_type)
    rate = clip.sample_rate if fps is None else fps
    _validate_settings(clip.clip_type, rate)
    validate_import_timing(clip, rate, frame_start)
    if armature_obj.type != "ARMATURE":
        return import_hierarchy_clip(
            clip, armature_obj, rate=rate, frame_start=frame_start, action_name=action_name, assign=assign,
            rotation_mode=rotation_mode, dense_rate=dense_rate, exact_source=exact_source,
            linear_samples=linear_samples, transaction=transaction, scene=scene,
            include_activation_tracks=include_activation_tracks,
            unmatched_paths=unmatched_paths,
        )
    ensure_armature_pose(armature_obj)
    rig = inspect_armature(armature_obj, scene=scene)
    with import_action_bindings(action_name or clip.name, armature_obj, transaction) as (
        action,
        bindings,
        rollback,
    ):
        slot, bag = ensure_slot_channelbag(action, "OBJECT", armature_obj.name)
        if assign:
            bindings[armature_obj] = slot
        consumed_floats: set[int] = set()
        unmatched_transforms: list[TransformTrack | FloatTrack] = []
        sampled_bones = {}
        bind_comp = read_rig_bind_compensation(armature_obj)
        import_extra_transforms(
            clip,
            armature_obj,
            rig,
            bag,
            rate,
            frame_start,
            import_root_object=True,
            assign=assign,
            rotation_mode=rotation_mode,
            dense_rate=dense_rate,
            exact_source=exact_source,
            linear_samples=linear_samples,
            consumed_floats=consumed_floats,
            unmatched_transforms=unmatched_transforms,
            action=action,
            slot=slot,
            sampled_bone_rotations=sampled_bones,
            bind_compensation=bind_comp,
        )
        import_blendshapes(
            clip,
            rig,
            action,
            rate,
            frame_start,
            bindings if assign else None,
            rollback,
            armature=armature_obj,
            scene=scene,
            outgoing_action=armature_obj.animation_data.action if armature_obj.animation_data else None,
            consumed_floats=consumed_floats,
            dense_rate=dense_rate,
        )
        import_activation_tracks(
            action, clip, armature_obj, rig, root_slot=slot, root_bag=bag, bindings=bindings,
            assign=assign, rate=rate, frame_start=frame_start, consumed_floats=consumed_floats,
            transaction=rollback, include_activation_tracks=include_activation_tracks, scene=scene,
        )
        sampled_rotations = {}
        if sampled_bones:
            curves = slot_fcurves(action, slot)
            for name, source in sampled_bones.items():
                digest = sampled_rotation_digest(
                    armature_obj, rig, name, curves, rate, frame_start, bind_rot_offset=bind_comp.rot_offsets.get(name),
                )
                sampled_rotations[digest] = source
        store_clip_metadata(
            action,
            clip,
            slot=slot,
            rate=rate,
            frame_start=frame_start,
            exclude_float_ids=consumed_floats,
            passthrough_transforms=unmatched_transforms,
            sampled_rotations=sampled_rotations,
        )
    return action


def use_visual_export(
    mode: str,
    armature: bpy.types.Object,
    rig: RigInfo,
    action: bpy.types.Action,
    *,
    relevant_bones: set[str] | None = None,
    include_blendshapes: bool = True,
    include_live_shapekeys: bool = True,
) -> bool:
    if mode not in {"AUTO", "FCURVE", "DEPSGRAPH"}:
        raise ValueError(f"Unknown export evaluation mode {mode!r}")
    if mode == "AUTO" and edition_hooks.active_combine_strips(armature, action):
        return True
    return mode == "DEPSGRAPH" or (
        mode == "AUTO"
        and has_visual_animation(
            armature,
            rig,
            action,
            relevant_bones=relevant_bones,
            include_blendshapes=include_blendshapes,
            include_live_shapekeys=include_live_shapekeys,
        )
    )


def uniform_rotation(matrix: Matrix) -> tuple[Matrix, float] | None:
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


def orthogonal_quaternion(linear: Matrix, scale: float) -> Quat:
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


def _visual_trs(matrix: Matrix, *, bone: bool = False, authored_scale: Vec3 | None = None) -> tuple[Vec3, Quat, Vec3]:
    if bone:
        to_pos, to_quat, to_scale = blender_bone_pos_to_unity, blender_bone_quat_to_unity, blender_bone_scale_to_unity
    else:
        to_pos, to_quat, to_scale = blender_pos_to_unity, blender_quat_to_unity, blender_scale_to_unity
    position = to_pos(tuple(matrix.translation))
    if (authored_scale is None or min(authored_scale) >= 0) and (uniform := uniform_rotation(matrix)) is not None:
        linear, scale = uniform
        return (
            position,
            to_quat(orthogonal_quaternion(linear, scale)),
            to_scale(tuple(linear.to_scale())),
        )
    rotation, scale = polar_rotation_scale(matrix, authored_scale)
    return position, to_quat(rotation), to_scale(scale)


def _visual_bone_trs(local: Matrix, pose_scale: Vec3) -> tuple[Vec3, Quat, Vec3]:
    # Polar decomposition assigns a reflection to X. Move any authored Y/Z
    # signs there in pairs before decomposition, then restore the signed axes.
    if pose_scale[1] >= 0 and pose_scale[2] >= 0:
        return _visual_trs(local, bone=True)
    y = -1 if pose_scale[1] < 0 else 1
    z = -1 if pose_scale[2] < 0 else 1
    signs = (y * z, y, z)
    position, rotation, scale = _visual_trs(local @ Matrix.Diagonal((*signs, 1)), bone=True)
    return position, rotation, tuple(s * sign for s, sign in zip(scale, signs, strict=True))


_TRS = tuple[Vec3, Quat, Vec3]
_ShapeSamples = dict[bpy.types.Object, dict[str, list[float]]]
_Bindings = dict[bpy.types.ID, tuple[bpy.types.Action | None, "ActionSlot | None"]]


def _visual_shape_bindings(
    action: bpy.types.Action,
    rig: RigInfo,
    include_shapes: bool,
    *,
    is_active: bool,
    include_live_shapekeys: bool,
) -> tuple[_Bindings, list[bpy.types.FCurve], _ShapeSamples, dict[bpy.types.Object, dict[str, str]]]:
    bindings: _Bindings = {}
    curves: list[bpy.types.FCurve] = []
    samples: _ShapeSamples = {}
    source_paths = {}
    for mesh in sorted(rig.meshes.values(), key=lambda obj: obj.name):
        keys = mesh.data.shape_keys
        if not keys or keys in bindings:
            continue
        binding = shape_key_binding(action, keys, is_active=is_active and include_live_shapekeys)
        bindings[keys] = binding if binding[1] is not None else (None, None)
        if not include_shapes:
            continue
        authored = slot_fcurves(*binding)
        curves.extend(authored.values())
        channels = active_driver_channels(keys.animation_data) if include_live_shapekeys else ()
        paths = {path for path, _ in channels}
        paths.update(curve.data_path for curve in authored.values() if has_curve_modifiers(curve))
        names = {block.name: [] for block in keys.key_blocks if block.path_from_id("value") in paths}
        if names:
            samples[mesh] = names
            source_paths[mesh] = blendshape_paths(*binding)
    return bindings, curves, samples, source_paths


_TRS_FIELDS = ("position", "rotation", "scale")
_TRANSFORM_FIELD = {"location": "position", **dict.fromkeys(ROTATION_CHANNELS, "rotation"), "scale": "scale"}


def _transform_fields(
    owner: bpy.types.Object | bpy.types.PoseBone,
    paths: set[str],
    properties: Iterable[str],
) -> set[str]:
    return {_TRANSFORM_FIELD[prop.removeprefix("delta_")] for prop in properties if owner.path_from_id(prop) in paths}


def _constraint_fields(owner: bpy.types.Object | bpy.types.PoseBone) -> set[str]:
    fields = set()
    for constraint in owner.constraints:
        if constraint.mute or not constraint.is_valid or not constraint.influence:
            continue
        kind = constraint.type
        if kind in {"COPY_LOCATION", "LIMIT_LOCATION", "LIMIT_DISTANCE", "FLOOR", "CLAMP_TO"}:
            fields.add("position")
        elif kind in {"COPY_ROTATION", "LIMIT_ROTATION", "TRACK_TO", "DAMPED_TRACK", "LOCKED_TRACK"}:
            fields.add("rotation")
        elif kind in {"COPY_SCALE", "LIMIT_SCALE", "MAINTAIN_VOLUME"}:
            fields.add("scale")
        elif kind == "COPY_TRANSFORMS":
            fields.update(_TRS_FIELDS)
        elif kind == "TRANSFORM":
            fields.add({"LOCATION": "position", "ROTATION": "rotation", "SCALE": "scale"}[constraint.map_to])
        # For solvers such as IK, detect the actual affected channels across the chain.
    return fields


@dataclass
class _VisualTrack:
    rest: _TRS | None
    channels: dict[str, list[tuple[float, ...]]]
    cycles: dict[str, tuple[Infinity, tuple[float, float]]]

    def append(self, sample: _TRS, index: int) -> None:
        if self.rest is None:
            self.rest = sample
        for field, value, rest in zip(_TRS_FIELDS, sample, self.rest, strict=True):
            if field not in self.channels:
                if field == "rotation":
                    changed = 1.0 - abs(quat_dot(value, rest)) > 1e-11
                else:
                    changed = any(abs(a - b) > 1e-5 for a, b in zip(value, rest, strict=True))
                if not changed:
                    continue
                self.channels[field] = [rest] * index
            self.channels[field].append(value)


@dataclass
class _VisualTransforms:
    bones: dict[str, _VisualTrack]
    root: _VisualTrack

    def append(self, evaluated: bpy.types.Object, index: int, *, include_root: bool) -> None:
        if include_root:
            authored_scale = tuple(evaluated.scale * evaluated.delta_scale)
            # Use the initial object placement as rest. A constant constraint offset
            # is visible too, so compare it with the unconstrained local placement.
            if self.root.rest is None and evaluated.constraints:
                basis = evaluated.matrix_basis
                if evaluated.parent:
                    basis = evaluated.matrix_parent_inverse @ basis
                self.root.rest = _visual_trs(basis, authored_scale=authored_scale)
            self.root.append(_visual_trs(evaluated.matrix_local, authored_scale=authored_scale), index)
        for name, track in self.bones.items():
            pb = evaluated.pose.bones[name]
            local = pb.parent.matrix.inverted_safe() @ pb.matrix if pb.parent else pb.matrix
            track.append(_visual_bone_trs(local, pb.scale), index)


def _visual_transforms(
    armature: bpy.types.Object,
    rig: RigInfo,
    curves: FCurves,
    *,
    include_transforms: bool,
    exclude: set[str],
    hybrid: bool,
    preserve_cycles: bool,
) -> _VisualTransforms:
    def cycles(owner: bpy.types.Object | bpy.types.PoseBone, fields: set[str], properties: Iterable[str]):
        grouped: dict[str, list[bpy.types.FCurve]] = {}
        for prop in properties:
            field = _TRANSFORM_FIELD[prop]
            if field in fields:
                path = owner.path_from_id(prop)
                grouped.setdefault(field, []).extend(
                    curves[path, index] for index in range(BONE_CHANNELS[prop]) if (path, index) in curves
                )
        return {
            field: (infinity, tuple(group[0].range()))
            for field, group in grouped.items()
            if (infinity := shared_curve_infinity(group)) != CLAMPED
        }

    paths = {path for path, _ in visual_channels(armature.animation_data, curves)}
    keyed_paths = {path for path, _ in curves}
    bones = {}
    for bone in rig.bones.values():
        if not include_transforms or bone.name in exclude:
            continue
        pb = armature.pose.bones[bone.name]
        properties = ("location", rotation_channel(pb), "scale")
        if hybrid and not _transform_fields(pb, keyed_paths, properties):
            continue  # Hybrid clips own only extra transforms authored alongside the muscles.
        fields = _transform_fields(pb, paths, properties) | _constraint_fields(pb)
        rest = Matrix(pose_basis_to_local_transform(IDENTITY_MAT4, bone.rest_local, parent_rest(rig, bone)))
        cyclic = cycles(pb, fields, properties) if preserve_cycles else {}
        bones[bone.name] = _VisualTrack(_visual_trs(rest, bone=True), {field: [] for field in fields}, cyclic)
    base_properties = ("location", rotation_channel(armature), "scale")
    properties = ("location", "scale", "delta_location", "delta_scale", *object_rotation_channels(armature))
    fields = _transform_fields(armature, paths, properties) | _constraint_fields(armature)
    cyclic = {}
    if include_transforms and preserve_cycles and not hybrid:
        if armature.parent is None:
            cyclic = cycles(armature, fields, base_properties)
        elif armature.parent_type == "OBJECT":
            cyclic = cycles(armature, fields & {"position"}, ("location",))
    return _VisualTransforms(bones, _VisualTrack(None, {field: [] for field in fields}, cyclic))


def _encode_visual_transforms(
    transforms: _VisualTransforms,
    bind_compensation: BindCompensation,
    rig: RigInfo,
    include_prefix: bool,
    grid: ExportGrid,
    fps: float,
    start: float,
    track_owners: dict[int, str] | None = None,
) -> list[TransformTrack]:
    def track(
        path: str, samples: _VisualTrack, bind: Vec3 | None = None, rot_offset: Quat | None = None,
    ) -> TransformTrack:
        output = TransformTrack(path)
        for field, values in samples.channels.items():
            field_grid = grid
            if field in samples.cycles:
                infinity, bounds = samples.cycles[field]
                field_grid, indices = grid.visual_subrange(*bounds)
                values = [values[index] for index in indices]
                output.section_meta[field] = (*infinity, output.rotation_order)
            if field == "scale" and bind:
                values = [denormalize_scale_sample(value, bind) for value in values]
            elif field == "rotation" and rot_offset:
                values = [denormalize_rot_sample(value, rot_offset) for value in values]
            setattr(output, field, encode_curve(field_grid, values, fps, start, quaternion=field == "rotation"))
        return output

    result = []
    root = transforms.root
    if root.rest is not None and root.channels:
        result.append(track("", root))
    for name, samples in transforms.bones.items():
        if samples.channels:
            bone = rig.bones[name]
            path = bone_export_path(rig, bone, include_prefix)
            output = track(path, samples, bind_compensation.scales.get(name), bind_compensation.rot_offsets.get(name))
            if track_owners is not None:
                track_owners[id(output)] = name
            result.append(output)
    return result


def _encode_visual_shapes(
    rig: RigInfo,
    shape_samples: _ShapeSamples,
    source_paths: dict[bpy.types.Object, dict[str, str]],
    grid: ExportGrid,
    fps: float,
    start: float,
    preserve_imported_paths: bool = True,
    original_paths: dict[bpy.types.Object, str] | None = None,
) -> list[FloatTrack]:
    result = []
    for mesh, names in shape_samples.items():
        blocks = mesh.data.shape_keys.key_blocks
        for name, values in names.items():
            source = source_paths[mesh].get(blocks[name].path_from_id("value"))
            path = blendshape_export_path(rig, mesh, source, preserve_imported_paths, original_paths)
            keys = encode_scalar(grid, values, fps, start)
            result.append(FloatTrack(path, f"blendShape.{name}", 137, keys))
    return result


def _visual_object_curves(action: bpy.types.Action, armature: bpy.types.Object, slot: ActionSlot | None) -> FCurves:
    curves = slot_fcurves(action, slot)
    object_rotations = object_rotation_channels(armature)
    bone_rotations = {bone.path_from_id(rotation_channel(bone)) for bone in armature.pose.bones}
    return {
        (path, index): curve
        for (path, index), curve in curves.items()
        if not (path.removeprefix("delta_") in ROTATION_CHANNELS and path not in object_rotations)
        and not (
            path.startswith("pose.bones[")
            and path.rpartition(".")[2] in ROTATION_CHANNELS
            and path not in bone_rotations
        )
    }


def sample_visual_export(
    clip: AnimClipIR,
    action: bpy.types.Action,
    armature: bpy.types.Object,
    rig: RigInfo,
    include_armature_prefix: bool,
    include_transforms: bool,
    include_shapes: bool,
    *,
    track_owners: dict[int, str] | None = None,
    preserve_imported_paths: bool = True,
    bind_compensation: BindCompensation | None = None,
    bind_scales: dict[str, Vec3] | None = None,
    bind_rot_offsets: dict[str, Quat] | None = None,
    frame_start: float,
    fps: float,
    include_live_shapekeys: bool = True,
    exclude: set[str] | None = None,
    relevant_bones: set[str] | None = None,
    sample_human: Callable[[bpy.types.Object], None] | None = None,
    set_human_reference: Callable[[bpy.types.Object], None] | None = None,
    visual_frame_range: tuple[float, float] | None = None,
    scene: bpy.types.Scene | None = None,
) -> ExportGrid:
    """Sample all visual channels in a single traversal of the scene."""
    scene = scene or bpy.context.scene
    slot = object_slot_for_export(action, armature, meshes=rig.meshes.values())
    if bind_compensation is None:
        bind_compensation = resolve_bind_compensation(
            armature, bind_scales, bind_rot_offsets, action=action, slot=slot,
        ) if include_transforms else BindCompensation()
    strips = edition_hooks.active_combine_strips(armature, action)
    curves, strip_bounds = edition_hooks.visual_combine_curves(
        armature, action, slot, _visual_object_curves(action, armature, slot), strips,
        include_root=include_transforms and sample_human is None, fps=fps, scene=scene,
    )
    is_active = is_active_action(armature, action, slot)
    bindings, shape_curves, shape_samples, shape_paths = _visual_shape_bindings(
        action,
        rig,
        include_shapes,
        is_active=is_active,
        include_live_shapekeys=include_live_shapekeys,
    )
    bindings = {armature: (action, slot), **bindings}
    if slot is None or ((shape_curves or shape_samples) and not curves and sample_human is None):
        include_transforms = False
    transforms = _visual_transforms(
        armature,
        rig,
        curves,
        include_transforms=include_transforms,
        exclude=exclude or set(),
        hybrid=sample_human is not None,
        preserve_cycles=visual_frame_range is None
        and not strips
        and not action_has_multiple_layers(action)
        and not has_visual_animation(
            armature,
            rig,
            action,
            relevant_bones=relevant_bones,
            include_blendshapes=include_shapes,
            include_live_shapekeys=include_live_shapekeys,
        ),
    )
    cycle_bounds = set(strip_bounds)
    for track in (transforms.root, *transforms.bones.values()):
        for _, bounds in track.cycles.values():
            cycle_bounds.update(bounds)
    sampled_curves = [*curves.values(), *shape_curves]
    modifier_bounds = visual_frame_range
    if (
        modifier_bounds is None
        and any(is_modifier_only(curve) for curve in sampled_curves)
        and (
            action.use_frame_range or not any(curve.keyframe_points or curve.sampled_points for curve in sampled_curves)
        )
    ):
        modifier_bounds = direct_frame_range(action, slot, scene)
    grid = visual_grid(
        sampled_curves,
        scene,
        fps,
        clip.sample_rate,
        cycle_bounds=cycle_bounds,
        frame_range=modifier_bounds,
        start=frame_start,
    )
    with visual_evaluation(scene, armature, bindings) as depsgraph:
        if visual_frame_range and set_human_reference:
            reference = min(
                (curve.range()[0] for curve in (*curves.values(), *shape_curves)), default=scene.frame_start
            )
            scene.frame_set(floor(reference), subframe=reference - floor(reference))
            set_human_reference(armature.evaluated_get(depsgraph))
        for index, frame in enumerate(grid.probes):
            whole = floor(frame)
            scene.frame_set(whole, subframe=frame - whole)
            evaluated = armature.evaluated_get(depsgraph)
            if sample_human:
                sample_human(evaluated)
            transforms.append(evaluated, index, include_root=include_transforms and sample_human is None)
            for mesh, names in shape_samples.items():
                blocks = mesh.evaluated_get(depsgraph).data.shape_keys.key_blocks
                for name, values in names.items():
                    values.append(BLENDSHAPE_TO_UNITY * blocks[name].value)

    clip.transform_tracks.extend(
        _encode_visual_transforms(
            transforms,
            bind_compensation,
            rig,
            include_armature_prefix,
            grid,
            fps,
            frame_start,
            track_owners,
        )
    )
    if include_shapes:
        clip.float_tracks.extend(
            export_blendshapes(
                rig,
                action,
                fps,
                frame_start,
                sampled_shapes=shape_samples,
                preserve_imported_paths=preserve_imported_paths,
                is_active=is_active,
                include_live_shapekeys=include_live_shapekeys,
                frame_range=visual_frame_range,
                sample_cycles=visual_frame_range is not None,
            )
        )
        clip.float_tracks.extend(
            _encode_visual_shapes(
                rig,
                shape_samples,
                shape_paths,
                grid,
                fps,
                frame_start,
                preserve_imported_paths,
            )
        )
    return grid


def planned_bone_channels(target, rig, curves, options, *, visual, human_transforms=None):
    """Mirror extra-transform channel selection without evaluating the scene."""
    if not options.include_extra_transforms:
        return
    paths = {path for path, _ in curves}
    if visual and human_transforms is None:
        paths.update(path for path, _ in active_driver_channels(target.animation_data))
    for bone in rig.bones.values():
        if human_transforms is not None and bone.name in human_transforms:
            continue
        pose = target.pose.bones[bone.name]
        keyed = _transform_fields(pose, paths, ("location", rotation_channel(pose), "scale"))
        if visual and human_transforms is None:
            keyed.update(_constraint_fields(pose))
        if keyed:
            yield bone_export_path(rig, bone, options.include_armature_prefix), bone.name, keyed


def inspect_generic_channels(action, target, rig, slot, options):
    """Return visual mode and authored hierarchy paths for a metadata-only export."""
    if not rig.objects:
        visual = use_visual_export(
            options.evaluation_mode, target, rig, action, include_blendshapes=options.include_blendshapes,
            include_live_shapekeys=options.include_live_shapekeys,
        )
        object_slot = object_slot_for_export(action, target, meshes=rig.meshes.values())
        curves = slot_fcurves(action, object_slot)
        return visual, None, tuple(planned_bone_channels(target, rig, curves, options, visual=visual))
    _, bindings, curves, objects, shapes = hierarchy_export_channels(
        action, target, rig, slot, options.evaluation_mode, options.include_extra_transforms,
        options.include_blendshapes, options.include_live_shapekeys,
    )
    paths = []
    if options.include_extra_transforms:
        for path, obj in rig.objects.items():
            if obj in objects:
                fields = set(objects[obj][1])
            else:
                channels = ("location", rotation_channel(obj), "scale")
                fields = {_TRANSFORM_FIELD[name] for name, _ in curves.get(obj, ()) if name in channels}
            if fields:
                paths.append((path, None, fields))
    return bool(objects or shapes), bindings, paths


def export_generic_clip(
    action: bpy.types.Action,
    armature_obj: bpy.types.Object,
    *,
    clip_type: ClipType = ClipType.GENERIC,
    sample_rate: float | None = None,
    frame_start: float = 1.0,
    include_armature_prefix: bool = True,
    preserve_imported_paths: bool = False,
    include_extra_transforms: bool = True,
    include_blendshapes: bool = True,
    include_live_shapekeys: bool = True,
    evaluation_mode: str = "AUTO",
    visual_frame_range: tuple[float, float] | None = None,
    scene: bpy.types.Scene | None = None,
    warn: Callable[[str], None] | None = None,
    binding_slot: ActionSlot | None = None,
    context: ExportBuildContext | None = None,
    include_activation_tracks: bool = False,
) -> AnimClipIR:
    """Export a single Action's bone transforms and linked ShapeKeys to a Unity clip."""
    scene = scene or bpy.context.scene
    validate_target(armature_obj, clip_type)
    if armature_obj.type == "ARMATURE":
        ensure_armature_pose(armature_obj)
    rig = inspect_anim_target(armature_obj, scene=scene)
    slot = object_slot_for_export(action, armature_obj, meshes=rig.meshes.values())
    metadata_slot = slot if binding_slot is None else binding_slot
    rate = action_rate(action, sample_rate, slot=metadata_slot, scene=scene)
    _validate_settings(clip_type, rate)
    frame_start = export_origin(action, frame_start, metadata_slot)
    if rig.objects:
        return export_hierarchy_clip(
            action, armature_obj, rig, metadata_slot, clip_type=clip_type, rate=rate,
            fps=action_rate(action, None, slot=metadata_slot, scene=scene), frame_start=frame_start,
            include_extra_transforms=include_extra_transforms, include_blendshapes=include_blendshapes,
            include_live_shapekeys=include_live_shapekeys, evaluation_mode=evaluation_mode,
            preserve_imported_paths=preserve_imported_paths,
            visual_frame_range=visual_frame_range, scene=scene,
            context=context,
            include_activation_tracks=include_activation_tracks,
        )
    clip = AnimClipIR(action.name, clip_type, rate)
    track_owners = context.track_owners if context is not None else {}
    bind_comp = export_bind_compensation(action, armature_obj, metadata_slot) if include_extra_transforms else BindCompensation()
    visual = use_visual_export(
        evaluation_mode,
        armature_obj,
        rig,
        action,
        include_blendshapes=include_blendshapes,
        include_live_shapekeys=include_live_shapekeys,
    )
    if visual:
        fps = action_rate(action, None, slot=metadata_slot, scene=scene)
        validate_rate(fps)
        sample_visual_export(
            clip,
            action,
            armature_obj,
            rig,
            include_armature_prefix,
            include_extra_transforms,
            include_blendshapes,
            track_owners=track_owners,
            preserve_imported_paths=preserve_imported_paths,
            bind_compensation=bind_comp,
            frame_start=frame_start,
            fps=fps,
            include_live_shapekeys=include_live_shapekeys,
            visual_frame_range=visual_frame_range,
            scene=scene,
        )
    else:
        warn_fcurve(armature_obj, action, warn)
        bounds = direct_frame_range(action, slot, scene, visual_frame_range)
        sample_cycles = visual_frame_range is not None
        is_active = is_active_action(armature_obj, action, slot)
        if include_extra_transforms:
            fcurves = slot_fcurves(action, slot)
            root_track = export_object_transform(
                armature_obj, fcurves, rate, frame_start, is_active=is_active, frame_range=bounds,
                sample_cycles=sample_cycles,
            )
            bone_tracks = export_extra_transforms(
                rig,
                armature_obj,
                fcurves,
                rate,
                frame_start,
                include_armature_prefix,
                track_owners=track_owners,
                bind_compensation=bind_comp,
                is_active=is_active,
                frame_range=bounds,
                sample_cycles=sample_cycles,
            )
            if (
                not sample_cycles and not edition_hooks.rotation_processing_active()
                and (sources := stored_sampled_rotations(action, metadata_slot))
            ):
                by_path = {track.path: track for track in bone_tracks}
                for digest, source in sources.items():
                    bone = rig.bones.get(source.path)
                    if bone is None or not source.rotation:
                        continue
                    path = bone_export_path(rig, bone, include_armature_prefix)
                    track = by_path.get(path)
                    if track and track.rotation and digest == sampled_rotation_digest(
                        armature_obj, rig, bone.name, fcurves, rate, frame_start,
                        bind_rot_offset=bind_comp.rot_offsets.get(bone.name),
                    ):
                        track.rotation = source.rotation
                        track.section_meta["rotation"] = source.curve_meta("rotation")
            clip.transform_tracks = [root_track, *bone_tracks] if root_track is not None else bone_tracks
        if include_blendshapes:
            clip.float_tracks = export_blendshapes(
                rig,
                action,
                rate,
                frame_start,
                is_active=is_active,
                include_live_shapekeys=include_live_shapekeys,
                modifier_frame_range=bounds,
                sample_cycles=sample_cycles,
            )
    restore_clip_metadata(
        action,
        clip,
        slot=metadata_slot,
        context=context,
        track_owners=track_owners,
        rig=rig,
        preserve_imported_paths=preserve_imported_paths,
        include_transforms=include_extra_transforms,
        include_blendshapes=include_blendshapes,
    )
    activation, editable, blockers = export_activation_tracks(
        action, armature_obj, rig, metadata_slot, rate=rate, frame_start=frame_start,
        include_activation_tracks=include_activation_tracks, scene=scene,
    )
    clip.float_tracks.extend(activation)
    if context is not None:
        context.bridged_activation_paths.update(editable)
        for blocker in blockers:
            context.add_blocker(blocker)
    if any(not track.path for track in clip.transform_tracks):
        clip.has_generic_root_transform = True
    return clip
