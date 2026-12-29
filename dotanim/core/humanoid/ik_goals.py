# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Convert posed Unity limb endpoints to normalized Humanoid IK goals."""

from typing import cast

from ..math_utils import Quat, Vec3, quat_conjugate, quat_mul, quat_normalize
from .calibration import rotate_vector


def posed_body_rotation(root_q: Quat, body_rest_q: Quat) -> Quat:
    """Restore the rig-world Body orientation from Unity's rest-relative RootQ."""
    return quat_mul(root_q, body_rest_q)


def get_ik_goal_tq(
    skeleton: tuple[Vec3, Quat],
    body_frame: tuple[Vec3, Quat],
    human_scale: float,
    post_q: Quat,
    axis_length: float = 0.0,
) -> tuple[Vec3, Quat]:
    """Use the posed rig-world Body frame to encode a canonical +Z Body-local goal."""
    skeleton_pos, skeleton_q = skeleton
    body_pos, body_q = body_frame
    goal_q = quat_normalize(quat_mul(skeleton_q, post_q))
    inverse_body_q = quat_conjugate(quat_normalize(body_q))
    offset = rotate_vector(goal_q, (axis_length, 0.0, 0.0))
    delta = cast(
        Vec3,
        tuple(
            (origin + shift - center) / human_scale
            for origin, shift, center in zip(skeleton_pos, offset, body_pos, strict=True)
        ),
    )
    return rotate_vector(inverse_body_q, delta), quat_normalize(quat_mul(inverse_body_q, goal_q))


def ik_goal_tq_to_world(
    goal_t: Vec3,
    goal_q: Quat,
    body_frame: tuple[Vec3, Quat],
    human_scale: float,
    post_q: Quat,
    axis_length: float = 0.0,
) -> tuple[Vec3, Quat]:
    """Recover the FK joint using the same posed rig-world Body frame as encoding."""
    center, body_q = body_frame
    body_q = quat_normalize(body_q)
    world_q = quat_normalize(quat_mul(body_q, quat_normalize(goal_q)))
    offset = rotate_vector(world_q, (axis_length, 0.0, 0.0))
    delta = rotate_vector(body_q, cast(Vec3, tuple(value * human_scale for value in goal_t)))
    position = cast(
        Vec3, tuple(origin + shift - sole for origin, shift, sole in zip(center, delta, offset, strict=True))
    )
    return position, quat_normalize(quat_mul(world_q, quat_conjugate(post_q)))
