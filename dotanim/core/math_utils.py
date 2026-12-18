# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Unity and Blender coordinate, rotation, and curve conversion math."""

from dataclasses import dataclass
from itertools import pairwise
from math import atan2, cos, degrees, hypot, inf, isfinite, isinf, radians, sin, sqrt
from struct import pack, unpack
from typing import cast

from .ir import Keyframe

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]
Mat4 = tuple[Quat, Quat, Quat, Quat]
_Mat3 = tuple[Vec3, Vec3, Vec3]
_IDENTITY_QUAT: Quat = (1.0, 0.0, 0.0, 0.0)
_AFFINE_ROW: Quat = (0.0, 0.0, 0.0, 1.0)
_BASIS: Mat4 = ((-1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), _AFFINE_ROW)
_BASIS_INV: Mat4 = ((-1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), _AFFINE_ROW)
_UNWEIGHTED = 1.0 / 3.0
_Point = tuple[float, float]
_Controls = tuple[_Point, _Point, _Point, _Point]


def quat_normalize(q: Quat) -> Quat:
    """Normalize a WXYZ quaternion, using identity for a zero quaternion."""
    length = hypot(*q)
    return cast(Quat, tuple(value / length for value in q)) if length else _IDENTITY_QUAT


def quat_conjugate(q: Quat) -> Quat:
    """Return the conjugate of a quaternion."""
    scalar, axis_x, axis_y, axis_z = q
    return scalar, -axis_x, -axis_y, -axis_z


def quat_mul(a: Quat, b: Quat) -> Quat:
    """Return the Hamilton product, applying rotation b before a."""
    left_w, left_x, left_y, left_z = a
    right_w, right_x, right_y, right_z = b
    return (
        left_w * right_w - left_x * right_x - left_y * right_y - left_z * right_z,
        left_w * right_x + left_x * right_w + left_y * right_z - left_z * right_y,
        left_w * right_y - left_x * right_z + left_y * right_w + left_z * right_x,
        left_w * right_z + left_x * right_y - left_y * right_x + left_z * right_w,
    )


def quat_dot(a: Quat, b: Quat) -> float:
    """Return the four-dimensional dot product."""
    return sum(left * right for left, right in zip(a, b, strict=True))


def quat_to_mat3(q: Quat) -> _Mat3:
    """Convert a WXYZ quaternion to a row-major rotation matrix."""
    scalar, axis_x, axis_y, axis_z = quat_normalize(q)
    return (
        (
            1 - 2 * (axis_y**2 + axis_z**2),
            2 * (axis_x * axis_y - axis_z * scalar),
            2 * (axis_x * axis_z + axis_y * scalar),
        ),
        (
            2 * (axis_x * axis_y + axis_z * scalar),
            1 - 2 * (axis_x**2 + axis_z**2),
            2 * (axis_y * axis_z - axis_x * scalar),
        ),
        (
            2 * (axis_x * axis_z - axis_y * scalar),
            2 * (axis_y * axis_z + axis_x * scalar),
            1 - 2 * (axis_x**2 + axis_y**2),
        ),
    )


def mat3_to_quat(m: _Mat3) -> Quat:
    """Convert a proper rotation matrix to a unit WXYZ quaternion."""
    diag_x, diag_y, diag_z = (m[index][index] for index in range(3))
    trace = diag_x + diag_y + diag_z
    if trace > 0:
        factor = 2 * sqrt(1 + trace)
        result = (factor / 4, (m[2][1] - m[1][2]) / factor, (m[0][2] - m[2][0]) / factor, (m[1][0] - m[0][1]) / factor)
    else:
        axis = max(range(3), key=lambda index: m[index][index])
        second, third = (axis + 1) % 3, (axis + 2) % 3
        factor = 2 * sqrt(1 + m[axis][axis] - m[second][second] - m[third][third])
        vector = [0.0, 0.0, 0.0]
        vector[axis] = factor / 4
        vector[second] = (m[axis][second] + m[second][axis]) / factor
        vector[third] = (m[axis][third] + m[third][axis]) / factor
        result = ((m[third][second] - m[second][third]) / factor, *vector)
    return quat_normalize(cast(Quat, result))


def mat4_mul(a: Mat4, b: Mat4) -> Mat4:
    """Multiply two row-major 4×4 matrices."""
    columns = tuple(zip(*b, strict=True))
    return cast(Mat4, tuple(tuple(quat_dot(row, column) for column in columns) for row in a))


def cross(left: Vec3, right: Vec3) -> Vec3:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def dot(left: Vec3, right: Vec3) -> float:
    return sum(first * second for first, second in zip(left, right, strict=True))


def divide(vector: Vec3, divisor: float) -> Vec3:
    return vector[0] / divisor, vector[1] / divisor, vector[2] / divisor


def _linear_columns(m: Mat4) -> _Mat3:
    return cast(_Mat3, tuple(zip(*(row[:3] for row in m[:3]), strict=True)))


def mat4_inv_trs(m: Mat4) -> Mat4:
    """Invert a nonsingular affine transform, including nonuniform scale."""
    first, second, third = _linear_columns(m)
    cofactor_rows = (cross(second, third), cross(third, first), cross(first, second))
    determinant = dot(first, cofactor_rows[0])
    if determinant == 0:
        raise ValueError("Cannot invert a singular transform")
    position = (m[0][3], m[1][3], m[2][3])
    inverse_rows = tuple(divide(row, determinant) for row in cofactor_rows)
    rows = tuple((*row, -dot(row, position)) for row in inverse_rows)
    return cast(Mat4, (*rows, _AFFINE_ROW))


def compose_trs(pos: Vec3, quat: Quat, scale: Vec3) -> Mat4:
    """Compose translation, rotation, and local-axis scale into a matrix."""
    rows = tuple(
        (row[0] * scale[0], row[1] * scale[1], row[2] * scale[2], location)
        for row, location in zip(quat_to_mat3(quat), pos, strict=True)
    )
    return cast(Mat4, (*rows, _AFFINE_ROW))


def decompose_trs(m: Mat4) -> tuple[Vec3, Quat, Vec3]:
    """Decompose a shear-free affine matrix, putting any reflection on X."""
    position = (m[0][3], m[1][3], m[2][3])
    columns = _linear_columns(m)
    scales = [hypot(*column) for column in columns]
    present = [axis for axis, scale in enumerate(scales) if scale]
    if not present:
        return position, _IDENTITY_QUAT, (0.0, 0.0, 0.0)
    if dot(columns[0], cross(columns[1], columns[2])) < 0:
        scales[0] = -scales[0]
    axes = [
        (divide(column, scale) if scale else (0.0, 0.0, 0.0)) for column, scale in zip(columns, scales, strict=True)
    ]
    if len(present) == 1:
        axis = present[0]
        cardinal = min(range(3), key=lambda index: abs(axes[axis][index]))
        unit = cast(Vec3, tuple(float(index == cardinal) for index in range(3)))
        perpendicular = cross(axes[axis], unit)
        axes[(axis + 1) % 3] = divide(perpendicular, hypot(*perpendicular))
        present.append((axis + 1) % 3)
    if len(present) == 2:
        missing = 3 - sum(present)
        axes[missing] = cross(axes[(missing + 1) % 3], axes[(missing + 2) % 3])
    rotation = cast(_Mat3, tuple(zip(*axes, strict=True)))
    return position, mat3_to_quat(rotation), cast(Vec3, tuple(scales))


UNITY_ROTATION_ORDERS: tuple[str, ...] = ("XYZ", "XZY", "YZX", "YXZ", "ZXY", "ZYX")


def unity_euler_to_quat(x_deg: float, y_deg: float, z_deg: float, rotation_order: int = 4) -> Quat:
    """Convert Unity Euler angles in degrees to a WXYZ quaternion using m_RotationOrder."""
    if not 0 <= rotation_order < len(UNITY_ROTATION_ORDERS):
        raise ValueError(f"Unsupported Unity Euler rotation_order: {rotation_order}")
    half_x, half_y, half_z = (radians(angle) / 2 for angle in (x_deg, y_deg, z_deg))
    axes = {
        "X": (cos(half_x), sin(half_x), 0.0, 0.0),
        "Y": (cos(half_y), 0.0, sin(half_y), 0.0),
        "Z": (cos(half_z), 0.0, 0.0, sin(half_z)),
    }
    first, second, third = UNITY_ROTATION_ORDERS[rotation_order]
    return quat_mul(quat_mul(axes[third], axes[second]), axes[first])


_AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}


def quat_to_unity_euler(q: Quat, rotation_order: int = 4) -> Vec3:
    """Return equivalent Unity Euler angles in degrees for the requested rotation_order."""
    if not 0 <= rotation_order < len(UNITY_ROTATION_ORDERS):
        raise ValueError(f"Unsupported Unity Euler rotation_order: {rotation_order}")
    matrix = quat_to_mat3(q)
    first, second, third = UNITY_ROTATION_ORDERS[rotation_order]
    i, j, k = _AXIS_INDEX[first], _AXIS_INDEX[second], _AXIS_INDEX[third]
    parity = 1.0 if (i + 1) % 3 == j else -1.0
    cos_beta = hypot(matrix[k][j], matrix[k][k])
    beta = atan2(-parity * matrix[k][i], cos_beta)
    if cos_beta > 1e-12:
        gamma = atan2(parity * matrix[j][i], matrix[i][i])
        alpha = atan2(parity * matrix[k][j], matrix[k][k])
    else:
        gamma = atan2(-parity * matrix[i][j], matrix[j][j])
        alpha = 0.0
    by_axis = {i: degrees(alpha), j: degrees(beta), k: degrees(gamma)}
    return by_axis[0], by_axis[1], by_axis[2]


def unity_pos_to_blender(p: Vec3) -> Vec3:
    """Map a Unity position to Blender coordinates."""
    return -p[0], -p[2], p[1]


def blender_pos_to_unity(p: Vec3) -> Vec3:
    """Map a Blender position to Unity coordinates."""
    return -p[0], p[2], -p[1]


def unity_scale_to_blender(s: Vec3) -> Vec3:
    """Reorder Unity scale axes for Blender."""
    return s[0], s[2], s[1]


def blender_scale_to_unity(s: Vec3) -> Vec3:
    """Reorder Blender scale axes for Unity."""
    return s[0], s[2], s[1]


def unity_quat_to_blender(q: Quat) -> Quat:
    """Convert a Unity WXYZ rotation by the reflected change of basis."""
    return q[0], q[1], q[3], -q[2]


def blender_quat_to_unity(q: Quat) -> Quat:
    """Convert a Blender WXYZ rotation to Unity coordinates."""
    return q[0], q[1], -q[3], q[2]


def blender_mat4_to_unity(m: Mat4) -> Mat4:
    """Apply the Blender-to-Unity similarity transformation."""
    return mat4_mul(mat4_mul(_BASIS_INV, m), _BASIS)


def local_transform_to_pose_basis(local_mat: Mat4, bone_rest_local: Mat4, parent_rest_local: Mat4 | None) -> Mat4:
    """Convert a parent-relative local transform to Blender pose basis."""
    inverse = mat4_inv_trs(bone_rest_local)
    return mat4_mul(mat4_mul(inverse, parent_rest_local) if parent_rest_local else inverse, local_mat)


def pose_basis_to_local_transform(basis_mat: Mat4, bone_rest_local: Mat4, parent_rest_local: Mat4 | None) -> Mat4:
    """Convert Blender pose basis to a parent-relative local transform."""
    relative = mat4_mul(mat4_inv_trs(parent_rest_local), bone_rest_local) if parent_rest_local else bone_rest_local
    return mat4_mul(relative, basis_mat)


def ensure_quat_continuity(quats: list[Quat]) -> list[Quat]:
    """Return equivalent rotations with consecutive quaternions on the same hemisphere."""
    result: list[Quat] = []
    for quat in quats:
        if result and quat_dot(result[-1], quat) < 0:
            quat = cast(Quat, tuple(-value for value in quat))
        result.append(quat)
    return result


@dataclass(slots=True)
class BezierPoint:
    """One Blender F-Curve key and its two-dimensional handles."""

    frame: float
    value: float
    handle_left: tuple[float, float]
    handle_right: tuple[float, float]
    interpolation: str = "BEZIER"
    handle_left_type: str = "FREE"
    handle_right_type: str = "FREE"


def cubic_bezier_controls(start: float, first_third: float, last_third: float, end: float) -> tuple[float, float]:
    """Recover cubic Hermite handles from four equally spaced values on one smooth interval.

    The one-sided cubic derivatives times a third of the span give the handle
    offsets. All samples lie inside the interval, even next to broken tangents.
    """
    rise, fall, span = first_third - start, last_third - end, end - start
    return (start + 3.0 * rise - 1.5 * fall - 7.0 * span / 6.0, end + 3.0 * fall - 1.5 * rise + 7.0 * span / 6.0)


def float32(value: float) -> float:
    return unpack("<f", pack("<f", value))[0]


def unity_handle(dx: float, dy: float, span: float) -> tuple[float, float]:
    """Return weight and slope, retaining the height of vertical Bezier handles."""
    if dx == 0 and dy:
        dx = max(1e-6 * span, abs(dy) / float.fromhex("0x1.fffffep127"))
        if dx > span:
            raise ValueError("Vertical handle exceeds Unity's finite slope range")
    return dx / span, dy / dx if dx else 0.0


def key_weight(key: Keyframe, side: int) -> float:
    if key.weighted_mode & side:
        return key.in_weight if side == 1 else key.out_weight
    return _UNWEIGHTED


def _neighbor_spans(times: list[float], index: int, fallback: float) -> tuple[float, float]:
    before = times[index] - times[index - 1] if index else None
    after = times[index + 1] - times[index] if index + 1 < len(times) else None
    return before or after or fallback, after or before or fallback


def _validate_curve_units(fps: float, value_scale: float) -> None:
    if not isfinite(fps) or fps <= 0 or not isfinite(value_scale) or value_scale == 0:
        raise ValueError("FPS must be positive and value scale must be nonzero (both finite)")


def split_bezier(controls: _Controls, fraction: float) -> tuple[_Controls, _Controls]:
    """Return exact cubic control polygons on either side of a parameter value."""

    def mix(left: _Point, right: _Point) -> _Point:
        return left[0] + (right[0] - left[0]) * fraction, left[1] + (right[1] - left[1]) * fraction

    outer_left, middle, outer_right = (mix(left, right) for left, right in pairwise(controls))
    inner_left, inner_right = mix(outer_left, middle), mix(middle, outer_right)
    center = mix(inner_left, inner_right)
    return (controls[0], outer_left, inner_left, center), (center, inner_right, outer_right, controls[3])


def _subdivide_handles(left: BezierPoint, right: BezierPoint, depth: int = 0) -> list[BezierPoint]:
    """Split crossed controls at u=0.5, retaining both original outer handles."""
    if depth >= 8 or left.handle_right[0] <= right.handle_left[0]:
        return []
    before, after = split_bezier(
        ((left.frame, left.value), left.handle_right, right.handle_left, (right.frame, right.value)), 0.5
    )
    left.handle_right, right.handle_left = before[1], after[2]
    middle = BezierPoint(*before[3], before[2], after[1])
    return [*_subdivide_handles(left, middle, depth + 1), middle, *_subdivide_handles(middle, right, depth + 1)]


def unity_keyframes_to_blender_bezier(
    keyframes: list[Keyframe], fps: float, frame_start: float = 1.0, value_scale: float = 1.0
) -> list[BezierPoint]:
    """Convert sorted Unity keys into Blender frame/value points and handles."""
    _validate_curve_units(fps, value_scale)
    times = [key.time for key in keyframes]
    points = []
    for index, key in enumerate(keyframes):
        before, after = _neighbor_spans(times, index, 1 / fps)
        frame, value = frame_start + key.time * fps, key.value * value_scale
        left_delta = -before * key_weight(key, 1)
        right_delta = after * key_weight(key, 2)
        left_slope = key.in_slope if not isinf(key.in_slope) else 0.0
        right_slope = key.out_slope if not isinf(key.out_slope) else 0.0
        stepped = isinf(key.out_slope) or (index + 1 < len(keyframes) and isinf(keyframes[index + 1].in_slope))
        point = BezierPoint(
            frame,
            value,
            (frame + left_delta * fps, value + left_delta * left_slope * value_scale),
            (frame + right_delta * fps, value + right_delta * right_slope * value_scale),
            "CONSTANT" if stepped else "BEZIER",
        )
        if (
            points
            and points[-1].interpolation == "BEZIER"
            and frame > points[-1].frame
            and key_weight(keyframes[index - 1], 2) + key_weight(key, 1) > 1.0 + 1e-6
        ):
            points.extend(_subdivide_handles(points[-1], point))
        points.append(point)
    return points


def blender_bezier_to_unity_keyframes(
    points: list[BezierPoint], fps: float, frame_start: float = 1.0, value_scale: float = 1.0
) -> list[Keyframe]:
    """Recover sorted Unity keys, inferring active weights from handle widths."""
    _validate_curve_units(fps, value_scale)
    frames = [point.frame for point in points]
    keys = []
    for index, point in enumerate(points):
        previous = points[index - 1] if index else None
        following = points[index + 1] if index + 1 < len(points) else None
        before, after = _neighbor_spans(frames, index, 1.0)
        left_width = point.frame - point.handle_left[0]
        right_width = point.handle_right[0] - point.frame
        left_weight, in_slope = unity_handle(
            left_width / fps, (point.value - point.handle_left[1]) / value_scale, before / fps
        )
        right_weight, out_slope = unity_handle(
            right_width / fps, (point.handle_right[1] - point.value) / value_scale, after / fps
        )
        if previous is not None:
            if previous.interpolation == "CONSTANT":
                in_slope = inf
            elif previous.interpolation == "LINEAR":
                in_slope = (point.value - previous.value) * fps / (before * value_scale)
                left_weight = _UNWEIGHTED
        if point.interpolation == "CONSTANT":
            out_slope = inf
        elif point.interpolation == "LINEAR" and following is not None:
            out_slope = (following.value - point.value) * fps / (after * value_scale)
            right_weight = _UNWEIGHTED
        weighted_mode = 0
        if abs(left_weight - _UNWEIGHTED) > 1e-6:
            weighted_mode |= 1
        else:
            left_weight = _UNWEIGHTED
        if abs(right_weight - _UNWEIGHTED) > 1e-6:
            weighted_mode |= 2
        else:
            right_weight = _UNWEIGHTED
        keys.append(
            Keyframe(
                (point.frame - frame_start) / fps,
                point.value / value_scale,
                in_slope,
                out_slope,
                weighted_mode=weighted_mode,
                in_weight=left_weight,
                out_weight=right_weight,
            )
        )
    return keys
