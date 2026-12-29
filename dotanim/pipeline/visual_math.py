# SPDX-License-Identifier: GPL-3.0-or-later
"""Decompose evaluated transforms and encode visual samples into Unity tracks."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import TYPE_CHECKING, cast

from ..core.bind_scale import BindCompensation, denormalize_rot_sample, denormalize_scale_sample
from ..core.humanoid.parallel_twist import strip_limb_twist
from ..core.humanoid.visual_pose import visual_rotation_quat
from ..core.ir import FloatTrack, TransformTrack
from ..core.math_utils import (
    Quat,
    Vec3,
    blender_bone_pos_to_unity,
    blender_bone_quat_to_unity,
    blender_bone_scale_to_unity,
    blender_pos_to_unity,
    blender_quat_to_unity,
    blender_scale_to_unity,
    quat_dot,
    quat_normalize,
)
from ..platform.rig_inspector import RigInfo, bone_export_path
from .curve_export import ExportGrid, encode_curve, encode_scalar
from .curve_infinity import Infinity
from .track_codec import blendshape_export_path, polar_rotation_scale

if TYPE_CHECKING:
    import bpy
    from mathutils import Matrix, Vector

TRS_FIELDS = ("position", "rotation", "scale")
_TRS = tuple[Vec3, Quat, Vec3]


def uniform_rotation(matrix: Matrix) -> tuple[Matrix, float, tuple[Vector, Vector, Vector]] | None:
    """Identify a proper rotation with positive uniform scale at Blender float precision."""
    linear = matrix.to_3x3()
    if not linear.determinant() > 1e-12:
        return None
    # Keep Blender's native dot products (including float32 product rounding)
    # and reuse these three column views for the double-precision refinement.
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
    return linear, sqrt(xx), (x, y, z)


def orthogonal_quaternion(linear: Matrix, scale: float, axes: tuple[Vector, Vector, Vector]) -> Quat:
    w, x, y, z = linear.to_quaternion()
    (a, d, g), (b, e, h), (c, f, i) = axes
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
    # At a component switch the last rounding bit can flip the entire curve.
    # Resolve ambiguous signs with the polar converter's own tie-breaking.
    if abs(abs(q[0]) - 0.5) <= 1e-12:
        return visual_rotation_quat(linear)
    dominant = q[0]
    if abs(dominant) <= 0.5:
        high, low = max(q[1], q[2], q[3]), min(q[1], q[2], q[3])
        if abs(high + low) <= 1e-12:
            return visual_rotation_quat(linear)
        dominant = high if high > -low else low
    return cast(Quat, tuple(-v for v in q)) if dominant < 0.0 else q


def visual_trs(
    matrix: Matrix, *, bone: bool = False, authored_scale: Vec3 | None = None, on_shear=None,
) -> _TRS:
    if bone:
        to_pos, to_quat, to_scale = blender_bone_pos_to_unity, blender_bone_quat_to_unity, blender_bone_scale_to_unity
    else:
        to_pos, to_quat, to_scale = blender_pos_to_unity, blender_quat_to_unity, blender_scale_to_unity
    position = to_pos(tuple(matrix.translation))
    if (authored_scale is None or min(authored_scale) >= 0) and (uniform := uniform_rotation(matrix)) is not None:
        return (
            position,
            to_quat(orthogonal_quaternion(*uniform)),
            to_scale(tuple(uniform[0].to_scale())),
        )
    # Materialize each row once for polar iteration and column projection.
    rows = tuple(tuple(row) for row in matrix)
    rotation, scale = polar_rotation_scale(rows, authored_scale, on_shear=on_shear)
    return position, to_quat(rotation), to_scale(scale)


def visual_bone_trs(local: Matrix, pose_scale: Vec3) -> _TRS:
    # Polar decomposition assigns a reflection to X. Move any authored Y/Z
    # signs there in pairs before decomposition, then restore the signed axes.
    sy, sz = pose_scale[1], pose_scale[2]
    if sy >= 0 and sz >= 0:
        return visual_trs(local, bone=True)
    y = -1 if sy < 0 else 1
    z = -1 if sz < 0 else 1
    # The polar converter undoes these signs and projects the original columns
    # onto the rotation, restoring the signed scale without a diagonal Matrix.
    return visual_trs(local, bone=True, authored_scale=(y * z, y, z))


@dataclass
class VisualTrack:
    rest: _TRS | None
    channels: dict[str, list[tuple[float, ...]]]
    cycles: dict[str, tuple[Infinity, tuple[float, float]]]
    folded_axis: Vec3 | None = None

    def append(self, sample: _TRS, index: int) -> None:
        if self.rest is None:
            self.rest = sample
        for field, value, rest in zip(TRS_FIELDS, sample, self.rest, strict=True):
            if field == "rotation" and self.folded_axis is not None:
                value = strip_limb_twist(value, rest, self.folded_axis)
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
class VisualTransforms:
    bones: dict[str, VisualTrack]
    root: VisualTrack

    def append(self, evaluated: bpy.types.Object, index: int, *, include_root: bool, on_shear=None) -> None:
        if include_root:
            authored_scale = tuple(evaluated.scale * evaluated.delta_scale)
            # Use the initial object placement as rest. A constant constraint offset
            # is visible too, so compare it with the unconstrained local placement.
            if self.root.rest is None and evaluated.constraints:
                basis = evaluated.matrix_basis
                if evaluated.parent:
                    basis = evaluated.matrix_parent_inverse @ basis
                self.root.rest = visual_trs(basis, authored_scale=authored_scale)
            self.root.append(visual_trs(evaluated.matrix_local, authored_scale=authored_scale, on_shear=on_shear), index)
        for name, track in self.bones.items():
            pb = evaluated.pose.bones[name]
            parent = pb.parent
            local = parent.matrix.inverted_safe() @ pb.matrix if parent else pb.matrix
            track.append(visual_bone_trs(local, pb.scale), index)


def _encode_track(
    path: str,
    samples: VisualTrack,
    grid: ExportGrid,
    fps: float,
    start: float,
    bind: Vec3 | None = None,
    rot_offset: Quat | None = None,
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


def encode_visual_object(root: VisualTrack, grid: ExportGrid, fps: float, start: float) -> TransformTrack | None:
    if root.rest is not None and root.channels:
        return _encode_track("", root, grid, fps, start)
    return None


def encode_visual_bones(
    bones: dict[str, VisualTrack],
    bind_compensation: BindCompensation,
    rig: RigInfo,
    include_prefix: bool,
    grid: ExportGrid,
    fps: float,
    start: float,
    track_owners: dict[int, str] | None = None,
) -> list[TransformTrack]:
    result = []
    for name, samples in bones.items():
        if samples.channels:
            bone = rig.bones[name]
            path = bone_export_path(rig, bone, include_prefix)
            output = _encode_track(
                path, samples, grid, fps, start, bind_compensation.scales.get(name), bind_compensation.rot_offsets.get(name),
            )
            if track_owners is not None:
                track_owners[id(output)] = name
            result.append(output)
    return result


def encode_visual_shapes(
    rig: RigInfo,
    shape_samples: dict[bpy.types.Object, dict[str, list[float]]],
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
