# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Extract proper rotations from evaluated poses. Quaternions use core WXYZ order."""

from collections.abc import Iterable, Sequence
from math import hypot, isfinite, sqrt

from ..math_utils import (
    Quat,
    Vec3,
    cross,
    divide,
    dot,
    mat3_to_quat,
    quat_conjugate,
    quat_mul,
    quat_normalize,
)

_Mat3 = tuple[Vec3, Vec3, Vec3]
_IDENTITY: _Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _complete_frame(rows: _Mat3) -> _Mat3:
    """Recover a right-handed frame from the best-conditioned surviving columns."""
    columns = list(zip(*rows, strict=True))
    i = max(range(3), key=lambda k: hypot(*columns[k]))
    first = divide(columns[i], hypot(*columns[i]))
    j = max(((i + 1) % 3, (i + 2) % 3), key=lambda k: hypot(*cross(first, columns[k])))
    normal = cross(first, columns[j])
    if hypot(*normal) < 1e-14:
        normal = cross(first, _IDENTITY[min(range(3), key=lambda k: abs(first[k]))])
    normal = divide(normal, hypot(*normal))
    columns[i], columns[j] = first, cross(normal, first)
    columns[3 - i - j] = normal if j == (i + 1) % 3 else tuple(-v for v in normal)
    return tuple(zip(*columns, strict=True))


def mat3_polar_rotation(matrix: Sequence[Sequence[float]]) -> _Mat3:
    """Return the orthogonal polar factor of a 3×3 or affine 4×4, assigning reflection to X."""
    rows = tuple(tuple(matrix[i][j] for j in range(3)) for i in range(3))
    magnitude = max(abs(v) for row in rows for v in row)
    if not magnitude or not all(isfinite(v) for row in rows for v in row):
        return _IDENTITY
    rows = tuple(divide(row, magnitude) for row in rows)
    if dot(rows[0], cross(rows[1], rows[2])) < 0.0:
        rows = tuple((-x, y, z) for x, y, z in rows)

    for _ in range(32):
        cofactors = tuple(cross(rows[(i + 1) % 3], rows[(i + 2) % 3]) for i in range(3))
        determinant = dot(rows[0], cofactors[0])
        if determinant <= 1e-14:
            return _complete_frame(rows)
        inverse_t = tuple(divide(row, determinant) for row in cofactors)
        gamma = sqrt(hypot(*(v for row in inverse_t for v in row)) / hypot(*(v for row in rows for v in row)))
        update = tuple(
            tuple(0.5 * (gamma * v + w / gamma) for v, w in zip(a, b, strict=True))
            for a, b in zip(rows, inverse_t, strict=True)
        )
        error = max(abs(v - w) for a, b in zip(rows, update, strict=True) for v, w in zip(a, b, strict=True))
        rows = update
        if error <= 1e-12:
            break
    return rows


def visual_rotation_quat(matrix: Sequence[Sequence[float]]) -> Quat:
    """Extract a unit WXYZ quaternion from an evaluated linear or affine matrix."""
    return mat3_to_quat(mat3_polar_rotation(matrix))


def compose_visual_chain_quats(local_rotations: Iterable[Quat]) -> Quat:
    """Compose parent-to-child local orientations, including intermediate roll bones."""
    result = (1.0, 0.0, 0.0, 0.0)
    for rotation in local_rotations:
        result = quat_mul(result, rotation)
    return quat_normalize(result)


def fold_limb_twist_quats(
    primary: Quat, helper_pose: Quat, helper_rest: Quat, *, axis: Vec3 = (1.0, 0.0, 0.0), fold_limb_twist: bool = True,
) -> Quat:
    """Remove helper rest rotation and keep only twist about the primary's local unit axis."""
    if not fold_limb_twist:
        return primary
    delta = quat_mul(helper_pose, quat_conjugate(helper_rest))
    axial = dot(delta[1:], axis)
    if hypot(delta[0], axial) < 1e-12:
        return primary
    twist = (delta[0], axis[0] * axial, axis[1] * axial, axis[2] * axial)
    return quat_normalize(quat_mul(primary, twist))
