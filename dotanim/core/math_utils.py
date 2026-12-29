# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Unity and Blender coordinate, rotation, and curve conversion math."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import atan2, cos, degrees, hypot, inf, isfinite, isinf, radians, sin, sqrt
from struct import pack, unpack

from .ir import Keyframe

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]
Mat4 = tuple[Quat, Quat, Quat, Quat]
_Mat3 = tuple[Vec3, Vec3, Vec3]
_IDENTITY_QUAT: Quat = (1.0, 0.0, 0.0, 0.0)
_AFFINE_ROW: Quat = (0.0, 0.0, 0.0, 1.0)
IDENTITY_MAT4: Mat4 = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), _AFFINE_ROW)
_BASIS: Mat4 = ((-1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), _AFFINE_ROW)
_BASIS_INV: Mat4 = ((-1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), _AFFINE_ROW)
CAMERA_LOCAL_OFFSET_MAT4: Mat4 = (
    (-1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    _AFFINE_ROW,
)
CAMERA_LOCAL_OFFSET_QUAT: Quat = (0.0, 0.0, sqrt(0.5), sqrt(0.5))
_UNWEIGHTED = 1.0 / 3.0
_Point = tuple[float, float]
_Controls = tuple[_Point, _Point, _Point, _Point]


def quat_normalize(q: Quat) -> Quat:
    """Normalize a WXYZ quaternion, using identity for a zero quaternion."""
    w, x, y, z = q
    length = hypot(w, x, y, z)
    if not length:
        return _IDENTITY_QUAT
    # Preserve component rounding for calibration digests and near-singular
    # limb solves. A rounded reciprocal changes exported subframe tangents.
    return w / length, x / length, y / length, z / length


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
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]


def quat_to_mat3(q: Quat) -> _Mat3:
    """Convert a WXYZ quaternion to a row-major rotation matrix."""
    w, x, y, z = quat_normalize(q)
    xx, yy, zz = x**2, y**2, z**2
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        (1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)),
        (2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)),
        (2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)),
    )


def mat3_to_quat(m: _Mat3) -> Quat:
    """Convert a proper rotation matrix to a unit WXYZ quaternion."""
    (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = m
    trace = xx + yy + zz
    if trace > 0:
        f = 2 * sqrt(1 + trace)
        result = (f / 4, (zy - yz) / f, (xz - zx) / f, (yx - xy) / f)
    elif xx >= yy and xx >= zz:
        f = 2 * sqrt(1 + xx - yy - zz)
        result = ((zy - yz) / f, f / 4, (xy + yx) / f, (xz + zx) / f)
    elif yy >= zz:
        f = 2 * sqrt(1 + yy - zz - xx)
        result = ((xz - zx) / f, (yx + xy) / f, f / 4, (yz + zy) / f)
    else:
        f = 2 * sqrt(1 + zz - xx - yy)
        result = ((yx - xy) / f, (zx + xz) / f, (zy + yz) / f, f / 4)
    return quat_normalize(result)


def _mul_row(row: Quat, b: Mat4) -> Quat:
    x, y, z, w = row
    first, second, third, fourth = b
    return (
        sum((x * first[0], y * second[0], z * third[0], w * fourth[0])),
        sum((x * first[1], y * second[1], z * third[1], w * fourth[1])),
        sum((x * first[2], y * second[2], z * third[2], w * fourth[2])),
        sum((x * first[3], y * second[3], z * third[3], w * fourth[3])),
    )


def mat4_mul(a: Mat4, b: Mat4) -> Mat4:
    """Multiply two row-major 4×4 matrices."""
    return _mul_row(a[0], b), _mul_row(a[1], b), _mul_row(a[2], b), _mul_row(a[3], b)


def cross(left: Vec3, right: Vec3) -> Vec3:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def dot(left: Vec3, right: Vec3) -> float:
    return sum((left[0] * right[0], left[1] * right[1], left[2] * right[2]))


def divide(vector: Vec3, divisor: float) -> Vec3:
    return vector[0] / divisor, vector[1] / divisor, vector[2] / divisor


def _linear_columns(m: Mat4) -> _Mat3:
    a, b, c, _ = m
    return (a[0], b[0], c[0]), (a[1], b[1], c[1]), (a[2], b[2], c[2])


def mat4_inv_trs(m: Mat4) -> Mat4:
    """Invert a nonsingular affine transform, including nonuniform scale."""
    first, second, third = _linear_columns(m)
    first_row = cross(second, third)
    determinant = dot(first, first_row)
    if determinant == 0:
        raise ValueError("Cannot invert a singular transform")
    position = (m[0][3], m[1][3], m[2][3])
    a = divide(first_row, determinant)
    b = divide(cross(third, first), determinant)
    c = divide(cross(first, second), determinant)
    return (*a, -dot(a, position)), (*b, -dot(b, position)), (*c, -dot(c, position)), _AFFINE_ROW


def compose_trs(pos: Vec3, quat: Quat, scale: Vec3) -> Mat4:
    """Compose translation, rotation, and local-axis scale into a matrix."""
    a, b, c = quat_to_mat3(quat)
    x, y, z = scale
    return (
        (a[0] * x, a[1] * y, a[2] * z, pos[0]),
        (b[0] * x, b[1] * y, b[2] * z, pos[1]),
        (c[0] * x, c[1] * y, c[2] * z, pos[2]),
        _AFFINE_ROW,
    )


_CARDINALS: _Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def decompose_trs(m: Mat4) -> tuple[Vec3, Quat, Vec3]:
    """Decompose a shear-free affine matrix, putting any reflection on X."""
    position = (m[0][3], m[1][3], m[2][3])
    a, b, c = _linear_columns(m)
    sx, sy, sz = hypot(*a), hypot(*b), hypot(*c)
    if dot(a, cross(b, c)) < 0:
        sx = -sx
    if sx and sy and sz:
        x, y, z = divide(a, sx), divide(b, sy), divide(c, sz)
    else:
        axes = [divide(a, sx) if sx else a, divide(b, sy) if sy else b, divide(c, sz) if sz else c]
        present = [i for i, scale in enumerate((sx, sy, sz)) if scale]
        if not present:
            return position, _IDENTITY_QUAT, (0.0, 0.0, 0.0)
        if len(present) == 1:
            axis = present[0]
            cardinal = min(range(3), key=lambda index: abs(axes[axis][index]))
            perpendicular = cross(axes[axis], _CARDINALS[cardinal])
            axes[(axis + 1) % 3] = divide(perpendicular, hypot(*perpendicular))
            present.append((axis + 1) % 3)
        missing = 3 - sum(present)
        axes[missing] = cross(axes[(missing + 1) % 3], axes[(missing + 2) % 3])
        x, y, z = axes
    rotation = (x[0], y[0], z[0]), (x[1], y[1], z[1]), (x[2], y[2], z[2])
    return position, mat3_to_quat(rotation), (sx, sy, sz)


UNITY_ROTATION_ORDERS: tuple[str, ...] = ("XYZ", "XZY", "YZX", "YXZ", "ZXY", "ZYX")


def unity_euler_to_quat(x_deg: float, y_deg: float, z_deg: float, rotation_order: int = 4) -> Quat:
    """Convert Unity Euler angles in degrees to a WXYZ quaternion using m_RotationOrder."""
    if not 0 <= rotation_order < len(UNITY_ROTATION_ORDERS):
        raise ValueError(f"Unsupported Unity Euler rotation_order: {rotation_order}")
    half_x, half_y, half_z = radians(x_deg) / 2, radians(y_deg) / 2, radians(z_deg) / 2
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


# FBX carries the up-axis rotation on the object above the skeleton.
def unity_bone_pos_to_blender(p: Vec3) -> Vec3:
    """Map a Unity FBX bone-local position to Blender by X-axis mirror."""
    return -p[0], p[1], p[2]


def blender_bone_pos_to_unity(p: Vec3) -> Vec3:
    """Map a Blender bone-local position to Unity FBX by X-axis mirror."""
    return -p[0], p[1], p[2]


def unity_bone_scale_to_blender(s: Vec3) -> Vec3:
    """Preserve bone-local scale axes across X-axis mirror."""
    return s[0], s[1], s[2]


def blender_bone_scale_to_unity(s: Vec3) -> Vec3:
    """Preserve bone-local scale axes across X-axis mirror."""
    return s[0], s[1], s[2]


def unity_bone_quat_to_blender(q: Quat) -> Quat:
    """Map a Unity FBX bone-local WXYZ rotation to Blender by X-axis mirror."""
    return q[0], q[1], -q[2], -q[3]


def blender_bone_quat_to_unity(q: Quat) -> Quat:
    """Map a Blender bone-local WXYZ rotation to Unity FBX by X-axis mirror."""
    return q[0], q[1], -q[2], -q[3]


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


def unity_local_trs_to_blender(
    pos: Vec3, quat: Quat, scale: Vec3, *, is_camera: bool = False, parent_is_camera: bool = False
) -> tuple[Vec3, Quat, Vec3]:
    """Cancel the parent's camera frame on the left and apply the child's on the right."""
    pos, quat, scale = unity_pos_to_blender(pos), unity_quat_to_blender(quat), unity_scale_to_blender(scale)
    if parent_is_camera:
        pos = -pos[0], pos[2], pos[1]
        quat = quat_mul(quat_conjugate(CAMERA_LOCAL_OFFSET_QUAT), quat)
    if is_camera:
        quat = quat_mul(quat, CAMERA_LOCAL_OFFSET_QUAT)
        # Moving the offset through the diagonal scale exchanges Y and Z, including their signs.
        scale = scale[0], scale[2], scale[1]
    return pos, quat, scale


def blender_local_trs_to_unity(
    pos: Vec3, quat: Quat, scale: Vec3, *, is_camera: bool = False, parent_is_camera: bool = False
) -> tuple[Vec3, Quat, Vec3]:
    """Undo camera frames without decomposing a matrix or losing negative scales."""
    if is_camera:
        quat = quat_mul(quat, quat_conjugate(CAMERA_LOCAL_OFFSET_QUAT))
        scale = scale[0], scale[2], scale[1]
    if parent_is_camera:
        pos = -pos[0], pos[2], pos[1]
        quat = quat_mul(CAMERA_LOCAL_OFFSET_QUAT, quat)
    return blender_pos_to_unity(pos), blender_quat_to_unity(quat), blender_scale_to_unity(scale)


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
            quat = -quat[0], -quat[1], -quat[2], -quat[3]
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


def float32_ulp(value: float) -> float:
    """Return the spacing at the magnitude of a binary32 value, including subnormals."""
    if not isfinite(value):
        return abs(value)
    try:
        bits = unpack("<I", pack("<f", abs(value)))[0]
    except OverflowError:
        return inf
    exponent = bits >> 23
    return 2.0 ** (max(1, exponent) - 127 - 23)


def _integer_frame_candidate(frame: float, fps: float | None, frame_start: float) -> float:
    if not isfinite(frame):
        return frame
    rounded = float(round(frame))
    distance = abs(frame - rounded)
    if not 0.0 < distance <= 0.01:
        return frame
    step = float32_ulp(max(1.0, abs(rounded)))
    tolerance = min(0.01, 4.0 * step)
    if distance <= tolerance:
        return rounded

    # A decimal Unity time can round one ULP farther out than the binary32
    # time projected to a binary32 frame (16.950005 at 60 Hz).
    if not fps or not isfinite(fps):
        return frame
    if distance <= 0.002:
        decimal_time = float(f"{(rounded - frame_start) / fps:.7g}")
        if abs(frame_start + decimal_time * fps - frame) <= tolerance:
            return rounded
    if distance > tolerance + step:
        return frame
    try:
        time = float32((frame - frame_start) / fps)
        projected = float32(frame_start + time * fps)
    except OverflowError:
        return frame
    return rounded if abs(projected - rounded) <= tolerance else frame


def snap_near_integer_frames(
    frames: Sequence[float], *, fps: float | None = None, frame_start: float = 1.0
) -> list[float]:
    """Snap sorted frame coordinates within four ULPs, preserving distinct knots.

    With a Unity time base, also check the binary32 projection of decimal
    timestamps at the tolerance boundary. Keep the original sampling times.
    """
    result = list(frames)
    winners = {}
    for index, frame in enumerate(frames):
        if index and frame == frames[index - 1]:
            continue
        rounded = _integer_frame_candidate(frame, fps, frame_start)
        if rounded == frame:
            continue
        distance = abs(frame - rounded)
        if rounded not in winners or distance <= winners[rounded][0]:
            winners[rounded] = distance, index

    for rounded, (_, index) in winners.items():
        following = index + 1
        while following < len(frames) and frames[following] == frames[index]:
            following += 1
        try:
            if index and float32(result[index - 1]) >= rounded:
                continue
            if following < len(frames) and float32(frames[following]) <= rounded:
                continue
        except OverflowError:
            continue
        for i in range(index, following):
            result[i] = rounded
    return result


def unity_handle(dx: float, dy: float, span: float) -> tuple[float, float]:
    """Return weight and slope, retaining the height of vertical Bezier handles."""
    if dx == 0 and dy:
        dx = max(1e-6 * span, abs(dy) / float.fromhex("0x1.fffffep127"))
        if dx > span:
            raise ValueError("Vertical handle exceeds Unity's finite slope range")
    return dx / span, dy / dx if dx else 0.0


def key_weight(key: Keyframe, side: int) -> float:
    if key.weighted_mode & side:
        weight = key.in_weight if side == 1 else key.out_weight
        return min(1.0, max(0.0, weight))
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

    a, b, c, d = controls
    outer_left, middle, outer_right = mix(a, b), mix(b, c), mix(c, d)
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
    raw_frames = [frame_start + key.time * fps for key in keyframes]
    frames = snap_near_integer_frames(raw_frames, fps=fps, frame_start=frame_start)
    points = []
    for index, key in enumerate(keyframes):
        before, after = _neighbor_spans(frames, index, 1.0)
        frame, value = frames[index], key.value * value_scale
        left_delta = -before * key_weight(key, 1)
        right_delta = after * key_weight(key, 2)
        left_slope = key.in_slope if not isinf(key.in_slope) else 0.0
        right_slope = key.out_slope if not isinf(key.out_slope) else 0.0
        stepped = isinf(key.out_slope) or (index + 1 < len(keyframes) and isinf(keyframes[index + 1].in_slope))
        point = BezierPoint(
            frame,
            value,
            (frame + left_delta, value + left_delta / fps * left_slope * value_scale),
            (frame + right_delta, value + right_delta / fps * right_slope * value_scale),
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


def _correct_handle(dx: float, dy: float, span: float) -> _Point:
    # Blender correct_bezpart shortens each overlong vector proportionally.
    # Crossing handles inside the segment are valid, even with two unit weights.
    if dx > span:
        return span, dy * (span / dx)
    return max(0.0, dx), dy


def _split_at_frame(controls: _Controls, frame: float) -> tuple[_Controls, _Controls]:
    # With an inverted handle the outer loop lies outside the key interval.
    # Each interior frame still has a unique parameter on the visible branch.
    low, high = 0.0, 1.0
    for _ in range(52):
        middle = (low + high) / 2
        before, after = split_bezier(controls, middle)
        if before[-1][0] < frame:
            low = middle
        else:
            high = middle
    return before, after


def _visible_bezier_points(points: list[BezierPoint], origin: float) -> list[BezierPoint]:
    """Retain endpoint jumps for raw inverted FREE handles before FCurve.update()."""
    result = []
    for right in points:
        if not result or result[-1].interpolation != "BEZIER":
            result.append(right)
            continue
        left = result[-1]
        invert_left = left.handle_right[0] < left.frame
        invert_right = right.handle_left[0] > right.frame
        if not (invert_left or invert_right):
            result.append(right)
            continue

        # Trim just inside the keys so both endpoint values survive conversion
        # to float32 timestamps alongside the visible cubic.
        span = right.frame - left.frame
        gap = max(span * 1e-6, 2 * float32_ulp(max(abs(left.frame - origin), abs(right.frame - origin))))
        if gap * 2 >= span:
            result.append(right)
            continue
        a, d = (left.frame, left.value), (right.frame, right.value)
        b, c = left.handle_right, right.handle_left
        if b[0] > d[0]:
            b = d[0], a[1] + (b[1] - a[1]) * span / (b[0] - a[0])
        if c[0] < a[0]:
            c = a[0], d[1] + (c[1] - d[1]) * span / (d[0] - c[0])
        controls = a, b, c, d
        if invert_left:
            _, controls = _split_at_frame(controls, left.frame + gap)
            result[-1] = replace(left, interpolation="LINEAR")
            result.append(BezierPoint(*controls[0], controls[0], controls[1]))
        if invert_right:
            controls, _ = _split_at_frame(controls, right.frame - gap)
            result[-1] = replace(result[-1], handle_right=controls[1])
            result.append(BezierPoint(*controls[3], controls[2], controls[3], "LINEAR"))
        else:
            right = replace(right, handle_left=controls[2])
        result.append(right)
    return result


def blender_bezier_to_unity_keyframes(
    points: list[BezierPoint], fps: float, frame_start: float = 1.0, value_scale: float = 1.0
) -> list[Keyframe]:
    """Recover sorted Unity keys, inferring active weights from handle widths."""
    _validate_curve_units(fps, value_scale)
    points = _visible_bezier_points(points, frame_start)
    frames = [point.frame for point in points]
    keys = []
    for index, point in enumerate(points):
        previous = points[index - 1] if index else None
        following = points[index + 1] if index + 1 < len(points) else None
        before, after = _neighbor_spans(frames, index, 1.0)
        left_width, left_height = _correct_handle(
            point.frame - point.handle_left[0], point.value - point.handle_left[1], before
        )
        right_width, right_height = _correct_handle(
            point.handle_right[0] - point.frame, point.handle_right[1] - point.value, after
        )
        left_weight, in_slope = unity_handle(left_width / fps, left_height / value_scale, before / fps)
        right_weight, out_slope = unity_handle(right_width / fps, right_height / value_scale, after / fps)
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
