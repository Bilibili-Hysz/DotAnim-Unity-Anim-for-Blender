# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Allocate parallel wrist roll in calibrated Unity WXYZ rotation space."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import (
    acos,
    atan2,
    copysign,
    cos,
    degrees,
    hypot,
    pi,
    radians,
    remainder,
    sin,
    tau,
)

from ..math_utils import Quat, quat_conjugate, quat_dot, quat_mul, quat_normalize
from .calibration import BoneCalibration, HumanoidCalibration, rotate_vector
from .human_trait import BONE_MUSCLES
from .muscle_solver import (
    angle_deg_to_muscle,
    bone_local_quat_to_muscles,
    dof_angles_to_muscle_quat,
    muscle_quat_to_dof_angles,
    muscle_to_angle_deg,
    posed_humanoid_world,
    prepare_humanoid_inverse,
    solve_humanoid_frame_forward,
    twist_links,
)
from .visual_pose import fold_limb_twist_quats

_IDENTITY: Quat = (1.0, 0.0, 0.0, 0.0)
_HANDS = ("LeftHand", "RightHand")
_ANGLE_EPS = 1e-7


def _relative(parent: Quat, child: Quat) -> Quat:
    return quat_normalize(quat_mul(quat_conjugate(parent), child))


def _axial_rotation(frame: Quat, angle: float) -> Quat:
    half = 0.5 * angle
    return quat_mul(quat_mul(frame, (cos(half), sin(half), 0.0, 0.0)), quat_conjugate(frame))


def _neutral_axes(bone: BoneCalibration, share: float = 1.0) -> Quat:
    x, y, z = (value * sign for value, sign in zip(bone.center_deg, bone.limit_sign, strict=True))
    center = dof_angles_to_muscle_quat(x * share, y, z)
    neutral = quat_mul(quat_mul(bone.pre_q, center), quat_conjugate(bone.neutral_frame_q))
    return quat_mul(neutral, bone.post_q)


def _carry_angle(bone: BoneCalibration, share: float, muscle: float) -> float:
    angle = muscle_to_angle_deg(muscle, bone.min_deg[0], bone.max_deg[0], bone.center_deg[0])
    return radians(angle * bone.limit_sign[0] * (1.0 - share))


def _carry_rotation(parent: BoneCalibration, child: BoneCalibration, share: float, muscle: float) -> Quat:
    frame = quat_mul(quat_conjugate(child.parent_rest_offset_q), parent.post_q)
    return _axial_rotation(frame, _carry_angle(parent, share, muscle))


def _roll_terms(local: Quat, parent: BoneCalibration, child: BoneCalibration, child_share: float) -> tuple[Quat, Quat]:
    frame = quat_mul(quat_conjugate(child.parent_rest_offset_q), parent.post_q)
    axis = rotate_vector(frame, (1.0, 0.0, 0.0))
    before = quat_conjugate(_neutral_axes(child, child_share))
    after = quat_mul(local, child.post_q)
    return quat_mul(before, after), quat_mul(quat_mul(before, (0.0, *axis)), after)


def _wrist_roll(parent_world: Quat, child_world: Quat, parent: BoneCalibration, child: BoneCalibration) -> float | None:
    """Total roll to remove about the forearm axis for zero calibrated wrist X."""
    local = _relative(quat_mul(parent_world, child.parent_rest_offset_q), child_world)
    cosine, sine = _roll_terms(local, parent, child, 1.0)
    # X of the unwound excursion is C cos(roll/2) - S sin(roll/2).
    x, w = cosine[1], sine[1]
    if hypot(x, w) < 1e-12:
        return None
    # Antipodal input quaternions negate both coefficients. Use the same
    # half-angle representative, including the nonsingular axial half-turn.
    if (w, x) < (0.0, 0.0):
        w, x = -w, -x
    return 2.0 * atan2(x, w)


def _forearm_update(parent_local: Quat, parent: BoneCalibration, share: float, roll: float) -> tuple[float, float]:
    """Return the currently unallocated roll and the required physical forearm update."""
    if share == 1.0:
        return roll, roll
    muscle = bone_local_quat_to_muscles(parent.human_bone, parent_local, parent, twist_fraction=share)[0]
    residual = remainder(roll - _carry_angle(parent, share, muscle), tau)
    if abs(residual) <= _ANGLE_EPS:
        return residual, 0.0

    # Only the physical angle is principal. A total muscle excursion of 181
    # degrees at half share is recovered continuously as 90.5 degrees / .5.
    full = muscle_to_angle_deg(muscle, parent.min_deg[0], parent.max_deg[0])
    physical = radians(full * parent.limit_sign[0]) * share
    update = share * residual
    target = physical + update
    if abs(target) > pi + 1e-14:
        # Adjacent equivalent totals differ by one turn. Moving just one such
        # turn towards the interior gives the nearest recoverable solution.
        update -= copysign(tau * share, target)
    elif abs(target) >= pi - 1e-14:
        # At the physical half turn the sign of a rounded scalar decides the
        # inverse branch. Approach that same rotation from inside its interval.
        update = copysign(pi - 2e-14, target) - physical
    return residual, update


def rebalance_parallel_distal_twist(
    parent_world_q: Quat,
    child_world_q: Quat,
    parent_local_q: Quat,
    parent_calib: BoneCalibration,
    child_calib: BoneCalibration,
    share: float,
    *,
    fold_limb_twist: bool = True,
) -> Quat:
    """Return the effective forearm world rotation. Supply its carry-free local rotation.

    A representable forearm swing and an unlocked axial channel allow the
    hand to roundtrip with its swing intact. A single pose supplies roll
    modulo one turn. At an indeterminate wrist swing the forearm is retained.
    """
    if not fold_limb_twist or share <= 0.0 or child_calib.human_bone not in _HANDS:
        return parent_world_q
    roll = _wrist_roll(parent_world_q, child_world_q, parent_calib, child_calib)
    if roll is None:
        return parent_world_q
    residual, update = _forearm_update(parent_local_q, parent_calib, share, roll)
    if abs(residual) <= _ANGLE_EPS:
        return parent_world_q
    return quat_normalize(quat_mul(parent_world_q, _axial_rotation(parent_calib.post_q, update)))


def _parent_frame(bone: BoneCalibration, world: Mapping[str, Quat], fallback: Callable[[str], Quat] | None) -> Quat:
    ancestor = bone.parent_human_bone
    if ancestor is not None and ancestor in world:
        return quat_mul(world[ancestor], bone.parent_rest_offset_q)
    return fallback(bone.human_bone) if fallback else _IDENTITY


def _hinge_muscle(upper: BoneCalibration, lower: BoneCalibration, local: Quat, share: float) -> float:
    """Recover the public inverse's fully propagated upper twist from the elbow hinge."""
    cosine, sine = _roll_terms(local, upper, lower, share)

    def hinge(a: Quat, b: Quat) -> float:
        return a[0] * b[2] - a[1] * b[3]

    # Unwinding the upper roll must give a lower swing about Z alone. Its
    # inactive Y vanishes when wy-xz = 0. Expand that quadratic in the two
    # half-angle terms to constant + even*cos(angle) + odd*sin(angle) = 0.
    cc, ss = hinge(cosine, cosine), hinge(sine, sine)
    even = cc - ss
    odd = -hinge(cosine, sine) - hinge(sine, cosine)
    amplitude = hypot(even, odd)
    if amplitude < 1e-12:
        return 0.0
    phase = atan2(odd, even)
    offset = acos(max(-1.0, min(1.0, -(cc + ss) / amplitude)))
    angle = min(remainder(phase + offset, tau), remainder(phase - offset, tau), key=abs)
    return angle_deg_to_muscle(
        degrees(angle) * upper.limit_sign[0], upper.min_deg[0], upper.max_deg[0], upper.center_deg[0]
    )


def _zero_upper_share_forearm(
    upper: BoneCalibration,
    lower: BoneCalibration,
    hand: BoneCalibration,
    parent_frame: Quat,
    primary: Quat,
    wrist: Quat,
    share: float,
) -> Quat:
    # A right X rotation leaves wy-xz invariant in the lower excursion frame,
    # for *every* trial upper carry. Both hinge roots therefore stay fixed in
    # exact arithmetic. Close roots, ties in absolute value, and nearly straight
    # elbows need the inverse's actual floating-point choice on the updated pose.
    def solve_axial(start: Quat) -> tuple[Quat, float]:
        roll = _wrist_roll(start, wrist, lower, hand)
        if roll is None:
            return start, 0.0
        best = candidate = start
        best_error = pi + 1.0
        angle = 0.0
        for _ in range(4):
            local = _relative(parent_frame, candidate)
            muscle = _hinge_muscle(upper, lower, local, share)
            carry = _carry_rotation(upper, lower, 0.0, muscle)
            residual, update = _forearm_update(quat_mul(quat_conjugate(carry), local), lower, share, roll - angle)
            if abs(residual) <= _ANGLE_EPS:
                return candidate, abs(residual)
            if abs(residual) < best_error:
                best, best_error = candidate, abs(residual)
            angle += update
            candidate = quat_normalize(quat_mul(start, _axial_rotation(lower.post_q, angle)))
        return best, best_error

    best, error = solve_axial(primary)
    if error <= _ANGLE_EPS:
        return best

    # At the straight-elbow cutoff the inverse can lose 0.01 degrees in the
    # subtraction of nearly equal hinge coefficients. Resolve the same wrist
    # with a minute elbow flexion and bias the selected upper root toward zero
    # to break equal-magnitude root ties. Each adjustment is 0.00001 degrees.
    epsilon = radians(0.00001)
    local = _relative(parent_frame, primary)
    muscle = _hinge_muscle(upper, lower, local, share)
    carry = _carry_rotation(upper, lower, 0.0, muscle)
    hinge_frame = quat_mul(carry, _neutral_axes(lower, share))
    bend = (cos(0.5 * epsilon), 0.0, 0.0, sin(0.5 * epsilon))
    bent = quat_mul(quat_mul(hinge_frame, bend), quat_mul(quat_conjugate(hinge_frame), local))
    upper_frame = quat_mul(quat_conjugate(lower.parent_rest_offset_q), upper.post_q)
    bias = _axial_rotation(upper_frame, -copysign(epsilon, _carry_angle(upper, 0.0, muscle)))
    stabilized = quat_normalize(quat_mul(parent_frame, quat_mul(bias, bent)))
    candidate, stabilized_error = solve_axial(stabilized)
    return candidate if stabilized_error < error else best


def resolve_effective_limb_rotations(
    calibration: HumanoidCalibration,
    mapped_world_unity: Mapping[str, Quat],
    *,
    serial_helpers_unity: Mapping[str, Quat] | None = None,
    non_mapped_parent_unity: Callable[[str], Quat] | None = None,
    fold_limb_twist: bool = True,
    rebalance_parallel_twist: bool = True,
) -> dict[str, Quat]:
    """Fold serial helpers and allocate parallel wrist roll in proximal-to-distal order."""
    effective = dict(mapped_world_unity)
    serial = serial_helpers_unity or {}
    if not fold_limb_twist or not (rebalance_parallel_twist or serial):
        return effective

    links = twist_links(calibration)
    for parent, (child, share) in links.items():
        if parent not in effective or parent not in calibration.bones:
            continue
        primary = effective[parent]
        distal = calibration.bones[child]
        if parent in serial:
            chain = quat_mul(quat_conjugate(primary), serial[parent])
            effective[parent] = fold_limb_twist_quats(primary, chain, distal.parent_rest_offset_q)
            continue
        if not rebalance_parallel_twist or child not in _HANDS or child not in effective or share <= 0.0:
            continue
        wrist = effective[child]
        bind = quat_mul(quat_mul(primary, distal.parent_rest_offset_q), distal.rest_local_q)
        if 1.0 - abs(quat_dot(bind, wrist)) <= 1e-12:
            continue

        lower = calibration.bones[parent]
        frame = _parent_frame(lower, effective, non_mapped_parent_unity)
        local = _relative(frame, primary)
        ancestor = lower.parent_human_bone
        if (
            share < 1.0
            and ancestor in effective
            and ancestor in calibration.bones
            and ancestor in links
            and links[ancestor][0] == parent
        ):
            upper = calibration.bones[ancestor]
            _, upper_share = links[ancestor]
            if upper_share == 0.0:
                effective[parent] = _zero_upper_share_forearm(upper, lower, distal, frame, primary, wrist, share)
                continue
            upper_local = _relative(_parent_frame(upper, effective, non_mapped_parent_unity), effective[ancestor])
            twist = bone_local_quat_to_muscles(ancestor, upper_local, upper, twist_fraction=upper_share)[0]
            local = quat_mul(quat_conjugate(_carry_rotation(upper, lower, upper_share, twist)), local)
        effective[parent] = rebalance_parallel_distal_twist(primary, wrist, local, lower, distal, share)
    return effective


@dataclass(frozen=True, slots=True)
class ForearmTwistMetrics:
    """Maximum sampled wrist errors in degrees."""

    before_wrist_err_deg: float
    after_wrist_err_deg: float
    max_residual_twist_deg: float


def measure_parallel_twist_error(
    calibration: HumanoidCalibration,
    mapped_world_unity: Mapping[str, Quat],
    *,
    serial_helpers_unity: Mapping[str, Quat] | None = None,
    non_mapped_parent_unity: Callable[[str], Quat] | None = None,
) -> ForearmTwistMetrics:
    """Measure public inverse/forward world errors and the remaining wrist muscle-frame X angle.

    Isolate the parallel allocation from whole-limb projection in both passes.
    Only supplied, calibrated hands contribute to the maxima.
    """
    hands = [name for name in _HANDS if name in mapped_world_unity and name in calibration.bones]
    if not hands:
        return ForearmTwistMetrics(0.0, 0.0, 0.0)
    errors = []
    residual = 0.0
    links = twist_links(calibration)
    inverse = prepare_humanoid_inverse(calibration, project_bones=set())
    for enabled in (False, True):
        effective = resolve_effective_limb_rotations(
            calibration,
            mapped_world_unity,
            serial_helpers_unity=serial_helpers_unity,
            non_mapped_parent_unity=non_mapped_parent_unity,
            rebalance_parallel_twist=enabled,
        )
        pose = {}
        for human, bone in calibration.bones.items():
            if human in effective:
                frame = (
                    calibration.hips_parent_q
                    if human == "Hips"
                    else _parent_frame(bone, effective, non_mapped_parent_unity)
                )
                pose[bone.rig_bone] = None, _relative(frame, effective[human])
        muscles, root_t, root_q = inverse(pose)
        decoded = solve_humanoid_frame_forward(muscles, root_t, root_q, calibration)
        world = {human: q for human, (_, q) in posed_humanoid_world(decoded, calibration).items()}
        # Public FK starts at Hips. A separately rooted arm is attached to
        # the evaluated rig parent supplied by the same callback as export.
        for human, bone in calibration.bones.items():
            if human not in world:
                frame = _parent_frame(bone, world, non_mapped_parent_unity)
                world[human] = quat_mul(frame, decoded[bone.rig_bone][1])

        max_error = 0.0
        for human in hands:
            w, x, y, z = _relative(world[human], mapped_world_unity[human])
            max_error = max(max_error, degrees(2.0 * atan2(hypot(x, y, z), abs(w))))
            if enabled:
                hand = calibration.bones[human]
                local = pose[hand.rig_bone][1]
                parent = hand.parent_human_bone
                if (
                    parent in links
                    and links[parent][0] == human
                    and parent in effective
                    and parent in calibration.bones
                ):
                    lower = calibration.bones[parent]
                    twist = muscles[BONE_MUSCLES[parent][0].name]
                    local = quat_mul(quat_conjugate(_carry_rotation(lower, hand, links[parent][1], twist)), local)
                excursion = _relative(_neutral_axes(hand), quat_mul(local, hand.post_q))
                residual = max(residual, abs(muscle_quat_to_dof_angles(excursion)[0]))
        errors.append(max_error)
    return ForearmTwistMetrics(errors[0], errors[1], residual)


__all__ = [
    "ForearmTwistMetrics",
    "measure_parallel_twist_error",
    "rebalance_parallel_distal_twist",
    "resolve_effective_limb_rotations",
]
