# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Unity humanoid frame solving in parent-local Unity space (WXYZ quaternions)."""

from array import array
from collections.abc import Callable, Collection
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from math import (
    acos,
    atan2,
    atanh,
    copysign,
    cos,
    degrees,
    dist,
    hypot,
    isfinite,
    pi,
    radians,
    remainder,
    sin,
    tan,
    tanh,
)
from typing import cast

from ..math_utils import (
    Quat, Vec3, cross, cubic_bezier_controls, divide, dot, quat_conjugate, quat_dot, quat_mul, quat_normalize,
)
from .body_frame import HUMAN_BONE_DEFAULT_MASS, body_frame
from .calibration import BoneCalibration, HumanoidCalibration, rotate_vector
from .human_trait import BONE_MUSCLES, TDOF_BONES, MuscleSpec
from .ik_goals import posed_body_rotation

_IDENTITY: Quat = (1.0, 0.0, 0.0, 0.0)
_ZERO: Vec3 = (0.0, 0.0, 0.0)
_FOLD_TARGETS = {
    "Chest": ("Spine",),
    "UpperChest": ("Chest", "Spine"),
    "Neck": ("Head",),
    "LeftShoulder": ("LeftUpperArm",),
    "RightShoulder": ("RightUpperArm",),
}
_SHOULDER_WEIGHTS = (0.0, 0.28125, 0.15)
_TRANSLATION_CHANNELS = {human: tuple(f"{human}TDOF.{axis}" for axis in "xyz") for human in TDOF_BONES}
_TWIST_PAIRS = tuple(
    (side + source, side + child, attribute)
    for side in ("Left", "Right")
    for source, child, attribute in (
        ("UpperArm", "LowerArm", "upper_arm_twist"),
        ("LowerArm", "Hand", "lower_arm_twist"),
        ("UpperLeg", "LowerLeg", "upper_leg_twist"),
        ("LowerLeg", "Foot", "lower_leg_twist"),
    )
)
_Pose = dict[str, tuple[Vec3 | None, Quat]]


def muscle_fold_target(source_human: str, mapped_bones: Collection[str]) -> str | None:
    """Find the nearest mapped recipient of an absent muscle group."""
    if source_human in mapped_bones:
        return None
    return next((name for name in _FOLD_TARGETS.get(source_human, ()) if name in mapped_bones), None)


def folded_muscle_sources(target_human: str, mapped_bones: Collection[str]) -> tuple[str, ...]:
    return tuple(
        source for source, targets in _FOLD_TARGETS.items()
        if target_human in targets and muscle_fold_target(source, mapped_bones) == target_human
    )


def muscle_to_angle_deg(value: float, min_deg: float, max_deg: float, center_deg: float = 0.0) -> float:
    """Return the signed excursion about center; Unity clips can exceed +/-1."""
    return center_deg + value * (max_deg if value >= 0 else abs(min_deg))


def angle_deg_to_muscle(angle_deg: float, min_deg: float, max_deg: float, center_deg: float = 0.0) -> float:
    """Invert the signed scale; a locked half-axis has no recoverable muscle."""
    delta = angle_deg - center_deg
    scale = max_deg if delta >= 0 else abs(min_deg)
    return delta / scale if scale else 0.0


_THRESHOLD = 170.0
_SPAN = 9.9
_TANGENT = tan(radians(_THRESHOLD) / 2)
_SLOPE = radians(0.5) * (1.0 + _TANGENT ** 2)


def _swing_coordinate(angle: float) -> float:
    # Continue tan(angle/2) along its tangent line before the pole. Only
    # the joint radius is bounded, so neither component clips independently.
    if abs(angle) <= _THRESHOLD:
        return tan(radians(angle) / 2)
    return copysign(_TANGENT + (abs(angle) - _THRESHOLD) * _SLOPE, angle)


def _swing_angle(coordinate: float) -> float:
    if abs(coordinate) <= _TANGENT:
        return degrees(2 * atan2(coordinate, 1.0))
    return copysign(_THRESHOLD + (abs(coordinate) - _TANGENT) / _SLOPE, coordinate)


def _twist_half_angle(angle: float) -> float:
    return radians(remainder(angle, 720.0) if abs(angle) > 360.0 else angle) / 2


@lru_cache(maxsize=256)
def dof_angles_to_muscle_quat(rx_deg: float, ry_deg: float, rz_deg: float) -> Quat:
    """Compose a homogeneous, softly bounded YZ swing with longitudinal X twist."""
    half = _twist_half_angle(rx_deg)
    if hypot(ry_deg, rz_deg) > _THRESHOLD:
        y, z = _swing_coordinate(ry_deg), _swing_coordinate(rz_deg)
        radius = hypot(y, z)
        if radius > _TANGENT:
            angle = _THRESHOLD + _SPAN * tanh((radius - _TANGENT) / (_SPAN * _SLOPE))
            scale = tan(radians(angle) / 2) / radius
            y, z = y * scale, z * scale
        real, _, y, z = quat_normalize((1.0, 0.0, y, z))
    else:
        half_y, half_z = radians(ry_deg) / 2, radians(rz_deg) / 2
        cos_y, cos_z = cos(half_y), cos(half_z)
        real, _, y, z = quat_normalize((cos_y * cos_z, 0.0, sin(half_y) * cos_z, cos_y * sin(half_z)))
    # Swing times a pure X twist.
    c, s = cos(half), sin(half)
    return real * c, real * s, y * c + z * s, z * c - y * s


def muscle_quat_to_dof_angles(q: Quat) -> Vec3:
    """Recover principal signed angles; a quaternion alone cannot encode extra turns."""
    scalar, twist, swing_y, swing_z = quat_normalize(q)
    if (scalar, twist, swing_y, swing_z) < (0.0, 0.0, 0.0, 0.0):
        scalar, twist, swing_y, swing_z = -scalar, -twist, -swing_y, -swing_z
    half = atan2(twist, scalar) if scalar or twist else 0.0
    c, s = cos(half), sin(half)
    y = swing_y * c - swing_z * s
    z = swing_z * c + swing_y * s
    real = hypot(scalar, twist)
    radius = hypot(y, z)
    if radius > _TANGENT * real:
        angle = degrees(2 * atan2(radius, real))
        ratio = min(1.0 - 1e-12, (angle - _THRESHOLD) / _SPAN)
        scale = (_TANGENT + _SPAN * _SLOPE * atanh(ratio)) / radius
        return degrees(2 * half), _swing_angle(y * scale), _swing_angle(z * scale)
    return degrees(2 * half), degrees(2 * atan2(y, real)), degrees(2 * atan2(z, real))


@lru_cache(maxsize=256)
def _neutral_frame(pre: Quat, frame: Quat, center: Vec3, signs: Vec3, share: float) -> Quat:
    angles = [angle * sign for angle, sign in zip(center, signs, strict=True)]
    angles[0] *= share
    return quat_mul(quat_mul(pre, dof_angles_to_muscle_quat(*angles)), quat_conjugate(frame))


def _neutral(bone: BoneCalibration, share: float) -> Quat:
    return _neutral_frame(bone.pre_q, bone.neutral_frame_q, bone.center_deg, bone.limit_sign, share)


@dataclass(frozen=True, slots=True, eq=False)
class _RotationFrame:
    neutral: Quat
    inverse_neutral: Quat
    post: Quat
    inverse_post: Quat
    signs: Vec3
    negative: Vec3
    positive: Vec3
    twist_fraction: float
    negative_twist: float
    positive_twist: float


@lru_cache(maxsize=256)
def _rotation_frame(
    human: str, neutral: Quat, post: Quat, signs: Vec3, minimum: Vec3, maximum: Vec3, share: float,
) -> _RotationFrame:
    # Inactive axes are locked. Keep twist sharing after the forward scale and
    # before the inverse division, including zero-share joints.
    specs = BONE_MUSCLES[human]
    negative = cast(Vec3, tuple(abs(v) if spec else 0.0 for v, spec in zip(minimum, specs, strict=True)))
    positive = cast(Vec3, tuple(v if spec else 0.0 for v, spec in zip(maximum, specs, strict=True)))
    return _RotationFrame(
        neutral, quat_conjugate(neutral), post, quat_conjugate(post), signs, negative, positive, share,
        abs(negative[0] * share), positive[0] * share,
    )


def _bone_frame(human: str, bone: BoneCalibration, share: float) -> _RotationFrame:
    return _rotation_frame(
        human, _neutral(bone, share), bone.post_q, bone.limit_sign, bone.min_deg, bone.max_deg, share,
    )


def muscles_to_bone_local_quat(
    human_bone: str, dof_muscles: Vec3, calib: BoneCalibration, *, twist_fraction: float = 1.0
) -> Quat:
    """Decode active channels in the bone's calibrated excursion frame."""
    return _decode_rotation(_bone_frame(human_bone, calib, twist_fraction), dof_muscles)


@lru_cache(maxsize=256)
def _decode_rotation(frame: _RotationFrame, muscles: Vec3) -> Quat:
    x, y, z = muscles
    signs, negative, positive = frame.signs, frame.negative, frame.positive
    angles = dof_angles_to_muscle_quat(
        signs[0] * (x * (positive[0] if x >= 0 else negative[0])) * frame.twist_fraction,
        signs[1] * (y * (positive[1] if y >= 0 else negative[1])),
        signs[2] * (z * (positive[2] if z >= 0 else negative[2])),
    )
    delta = quat_mul(quat_mul(frame.post, angles), frame.inverse_post)
    return quat_normalize(quat_mul(frame.neutral, delta))


def bone_local_quat_to_muscles(
    human_bone: str, local_quat: Quat, calib: BoneCalibration, *, twist_fraction: float = 1.0
) -> Vec3:
    """Encode active excursions after removing the neutral rotation."""
    return _encode_rotation(_bone_frame(human_bone, calib, twist_fraction), local_quat)[0]


@lru_cache(maxsize=256)
def _encode_rotation(frame: _RotationFrame, local: Quat) -> tuple[Vec3, bool]:
    delta = quat_mul(frame.inverse_neutral, local)
    angles = muscle_quat_to_dof_angles(quat_mul(quat_mul(frame.inverse_post, delta), frame.post))
    signs = frame.signs
    x, y, z = angles[0] * signs[0], angles[1] * signs[1], angles[2] * signs[2]
    sx = frame.positive_twist if x >= 0 else frame.negative_twist
    sy = frame.positive[1] if y >= 0 else frame.negative[1]
    sz = frame.positive[2] if z >= 0 else frame.negative[2]
    values = (x / sx if sx else 0.0, y / sy if sy else 0.0, z / sz if sz else 0.0)
    discarded = (
        (values[0] == 0.0 and abs(angles[0]) > 1e-7)
        or (values[1] == 0.0 and abs(angles[1]) > 1e-7)
        or (values[2] == 0.0 and abs(angles[2]) > 1e-7)
    )
    return values, discarded


def twist_links(calib: HumanoidCalibration) -> dict[str, tuple[str, float]]:
    links = {}
    for source, child, attribute in _TWIST_PAIRS:
        if child in calib.bones and calib.bones[child].parent_human_bone == source:
            links[source] = child, getattr(calib, attribute)
    return links


def limb_chains(
    calib: HumanoidCalibration, links: dict[str, tuple[str, float]], active_bones: set[str] | None = None,
) -> tuple[tuple[str, str, str], ...]:
    """Only project complete limbs whose coupled outputs belong to this sample batch."""
    chains = []
    for upper, (lower, _) in links.items():
        if lower in links:
            chain = upper, lower, links[lower][0]
            if active_bones is None or all(calib.bone_map[name] in active_bones for name in chain):
                chains.append(chain)
    return tuple(chains)


def _carry_frame(bone: BoneCalibration, child: BoneCalibration) -> Quat:
    return quat_mul(quat_conjugate(child.parent_rest_offset_q), bone.post_q)


def _carry(bone: BoneCalibration, frame: Quat, share: float, value: float) -> Quat:
    angle = muscle_to_angle_deg(value, bone.min_deg[0], bone.max_deg[0], bone.center_deg[0])
    half = _twist_half_angle(angle * bone.limit_sign[0] * (1.0 - share))
    w, x, y, z = frame
    c, s = cos(half), sin(half)
    twisted = w * c - x * s, w * s + x * c, y * c + z * s, z * c - y * s
    return quat_mul(twisted, (w, -x, -y, -z))


def propagated_twist_muscle(
    bone: BoneCalibration, child: BoneCalibration, local: Quat, child_share: float,
    terminal: tuple[BoneCalibration, Quat] | None = None,
) -> float:
    """Recover a fully propagated twist from the child's inactive DOF, preferring the principal solution."""
    hinge = BONE_MUSCLES[child.human_bone][0] is not None and child_share != 0.0
    angle = min(_child_rolls(bone, child, local, child_share, hinge, terminal=terminal), key=abs)
    return angle_deg_to_muscle(
        degrees(remainder(angle, 2 * pi)) * bone.limit_sign[0], bone.min_deg[0], bone.max_deg[0], bone.center_deg[0]
    )


def _straight_upper_roll(
    child: BoneCalibration, share: float, excursion: Quat, terminal: tuple[BoneCalibration, Quat], fallback: float,
) -> float:
    # Physical roll is upper + share * lower. The terminal's local carry
    # measures total minus physical, independent of hand swing.
    end, end_local = terminal
    (carry,) = _child_rolls(child, end, end_local, 1.0, False, float("nan"))
    if not isfinite(carry):
        return fallback
    physical = 2 * atan2(excursion[1], excursion[0])
    lower = remainder(carry, 2 * pi) / (1.0 - share) - _roll_center(child)
    # Retain parallel allocation for an isolated wrist edit that would
    # require an out-of-range counter-twist on a resting forearm.
    if abs(excursion[1]) <= 1e-12 and not child.min_deg[0] <= degrees(lower) * child.limit_sign[0] <= child.max_deg[0]:
        return fallback
    return remainder(physical - share * lower, 2 * pi)


def _child_rolls(
    bone: BoneCalibration, child: BoneCalibration, local: Quat, child_share: float, solve_hinge: bool,
    fallback: float = 0.0, terminal: tuple[BoneCalibration, Quat] | None = None,
) -> tuple[float, ...]:
    """Remove axial roll until the child has zero swing Y (hinge) or zero twist (end)."""
    frame = _carry_frame(bone, child)
    axis = rotate_vector(frame, (1.0, 0.0, 0.0))
    before = quat_conjugate(quat_mul(_neutral(child, child_share), child.post_q))
    after = quat_mul(local, child.post_q)
    cosine = quat_mul(before, after)
    sine = quat_mul(quat_mul(before, (0.0, *axis)), after)
    if not solve_hinge:
        if hypot(cosine[1], sine[1]) < 1e-12:
            return (fallback,)
        return (2 * atan2(cosine[1], sine[1]),)
    else:

        def hinge(first: Quat, second: Quat) -> float:
            return first[0] * second[2] - first[1] * second[3]

        constant = hinge(cosine, cosine) + hinge(sine, sine)
        even = hinge(cosine, cosine) - hinge(sine, sine)
        odd = -hinge(cosine, sine) - hinge(sine, cosine)
        amplitude = hypot(even, odd)
        if amplitude < 1e-12:
            if terminal and child_share < 1.0 and dist(axis, rotate_vector(after, (1.0, 0.0, 0.0))) < 1e-6:
                return (_straight_upper_roll(child, child_share, cosine, terminal, fallback),)
            return (fallback,)
        phase = atan2(odd, even)
        offset = acos(min(1.0, max(-1.0, -constant / amplitude)))
        return remainder(phase + offset, 2 * pi), remainder(phase - offset, 2 * pi)


def body_frame_bones(calib: HumanoidCalibration) -> dict[str, BoneCalibration]:
    """Keep the mass landmarks and their mapped ancestors in calibration order."""
    needed = calib.bones.keys() & HUMAN_BONE_DEFAULT_MASS.keys()
    for human in tuple(needed):
        while (parent := calib.bones[human].parent_human_bone) in calib.bones and parent not in needed:
            needed.add(parent)
            human = parent
    return {human: bone for human, bone in calib.bones.items() if human in needed}


def _add_vec3(first: Vec3, second: Vec3) -> Vec3:
    return first[0] + second[0], first[1] + second[1], first[2] + second[2]


def _forward_kinematics(
    transforms: _Pose,
    bones: dict[str, BoneCalibration],
    hips_pos: Vec3,
    hips_q: Quat,
    anchor: str = "Hips",
) -> dict[str, tuple[Vec3, Quat]]:
    world = {anchor: (hips_pos, hips_q)}
    for human, bone in bones.items():
        ancestor = bone.parent_human_bone
        if human == "Hips" or ancestor not in world:
            continue
        parent_pos, parent_q = world[ancestor]
        # Missing sparse channels use the same snapshot origin as a decoded zero TDOF.
        position, rotation = transforms.get(bone.rig_bone, (bone.tpose_local_pos, bone.rest_local_q))
        parent_frame = _child_frame(parent_q, bone)
        offset = rotate_vector(parent_q, bone.ancestor_offset)
        if position is not None and position != bone.rest_local_pos:
            rest = bone.rest_local_pos
            delta = position[0] - rest[0], position[1] - rest[1], position[2] - rest[2]
            offset = _add_vec3(offset, rotate_vector(parent_frame, delta))
        world[human] = _add_vec3(parent_pos, offset), quat_mul(parent_frame, rotation)
    return world


def posed_humanoid_world(
    transforms: _Pose, calib: HumanoidCalibration, *, bones: dict[str, BoneCalibration] | None = None,
) -> dict[str, tuple[Vec3, Quat]]:
    """Compose parent-local Humanoid transforms in Unity armature/world space."""
    hips = calib.bones["Hips"]
    position, rotation = transforms.get(hips.rig_bone, (None, hips.rest_local_q))
    if position is None:
        position = calib.hips_rest_pos_unity
    else:
        position = _add_vec3(calib.hips_parent_pos, rotate_vector(calib.hips_parent_q, position))
    return _forward_kinematics(
        transforms, calib.bones if bones is None else bones, position, quat_mul(calib.hips_parent_q, rotation),
    )


def _posed_body(
    transforms: _Pose, calib: HumanoidCalibration, bones: dict[str, BoneCalibration]
) -> tuple[Vec3, Quat]:
    """FK relative to the Hips origin with the Hips held at its rest orientation."""
    world = _forward_kinematics(transforms, bones, _ZERO, calib.hips_tpose_q or calib.hips_rest_rot_unity)
    return body_frame({human: position for human, (position, _) in world.items()})


def _translation_frame(bone: BoneCalibration, calib: HumanoidCalibration) -> Quat:
    """Express the mapped parent's post frame in the immediate rig parent's space."""
    parent = calib.bones.get(bone.parent_human_bone)
    return quat_mul(quat_conjugate(bone.parent_rest_offset_q), parent.post_q) if parent else _IDENTITY


_Specs = tuple[MuscleSpec | None, ...]
_BoneInputs = tuple[_Specs, tuple[_Specs, ...], _RotationFrame, str, float, Quat, tuple[str, ...], Quat | None]


def _bone_inputs(
    human: str,
    bone: BoneCalibration,
    calib: HumanoidCalibration,
    link: tuple[str, float],
    precompute_translation: bool,
) -> _BoneInputs:
    child, share = link
    specs = BONE_MUSCLES[human]
    folded = tuple(BONE_MUSCLES[source] for source in folded_muscle_sources(human, calib.bones))
    frame = _bone_frame(human, bone, share)
    carry_frame = _carry_frame(bone, calib.bones[child]) if child else _IDENTITY
    channels = _TRANSLATION_CHANNELS.get(human, ())
    translation_frame = _translation_frame(bone, calib) if channels and precompute_translation else None
    return specs, folded, frame, child, share, carry_frame, channels, translation_frame


def _decode_bone(
    human: str,
    bone: BoneCalibration,
    inputs: _BoneInputs,
    calib: HumanoidCalibration,
    muscles: dict[str, float],
    inherited: dict[str, Quat],
    clamp_to_limits: bool,
) -> tuple[Vec3 | None, Quat]:
    specs, folded, frame, child, share, carry_frame, channels, translation_frame = inputs
    twist, swing_y, swing_z = specs
    values = (
        muscles.get(twist.name, 0.0) if twist else 0.0,
        muscles.get(swing_y.name, 0.0) if swing_y else 0.0,
        muscles.get(swing_z.name, 0.0) if swing_z else 0.0,
    )
    if folded:
        combined = list(values)
        if human.endswith("UpperArm"):
            # Shoulder swings combine before choosing the arm's asymmetric limits.
            for axis, spec in enumerate(folded[0]):
                if spec:
                    combined[axis] += muscles.get(spec.name, 0.0) * _SHOULDER_WEIGHTS[axis]
        else:
            for axis, sources in enumerate(zip(*folded, strict=True)):
                limits = bone.min_deg[axis], bone.max_deg[axis]
                angle = muscle_to_angle_deg(values[axis], *limits)
                for spec in sources:
                    if spec:
                        excursion = muscle_to_angle_deg(muscles.get(spec.name, 0.0), spec.default_min, spec.default_max)
                        angle += excursion * spec.sign * bone.limit_sign[axis]
                combined[axis] = angle_deg_to_muscle(angle, *limits)
        values = cast(Vec3, tuple(combined))
    if clamp_to_limits:
        values = cast(Vec3, tuple(max(-1.0, min(1.0, value)) for value in values))
    rotation = _decode_rotation(frame, values)
    position = bone.tpose_local_pos
    if channels and (
        calib.has_translation_dof or channels[0] in muscles or channels[1] in muscles or channels[2] in muscles
    ):
        scale = calib.human_scale
        delta = (
            muscles.get(channels[0], 0.0) * scale,
            muscles.get(channels[1], 0.0) * scale,
            muscles.get(channels[2], 0.0) * scale,
        )
        offset = rotate_vector(translation_frame or _translation_frame(bone, calib), delta)
        position = _add_vec3(position or bone.rest_local_pos, offset)
    if child:
        inherited[child] = _carry(bone, carry_frame, share, values[0])
    carry = inherited.get(human)
    return position, quat_mul(carry, rotation) if carry else rotation


def _solve_hips(
    result: _Pose, root_t: Vec3 | None, root_q: Quat | None, calib: HumanoidCalibration, body: dict[str, BoneCalibration]
) -> None:
    center, orientation = _posed_body(result, calib, body)
    parent = calib.hips_parent_q
    body_q = posed_body_rotation(quat_normalize(root_q or _IDENTITY), calib.body_rest_q)
    delta = quat_mul(body_q, quat_conjugate(orientation))
    inverse_parent = quat_conjugate(parent)
    rotation = quat_mul(quat_mul(inverse_parent, delta), calib.hips_tpose_q or calib.hips_rest_rot_unity)
    position = calib.bones["Hips"].tpose_local_pos
    if root_t is not None:
        offset = rotate_vector(delta, center)
        origin, scale = calib.hips_parent_pos, calib.human_scale
        relative = (
            root_t[0] * scale - offset[0] - origin[0],
            root_t[1] * scale - offset[1] - origin[1],
            root_t[2] * scale - offset[2] - origin[2],
        )
        position = rotate_vector(inverse_parent, relative)
    result[calib.bone_map["Hips"]] = position, quat_normalize(rotation)


def prepare_humanoid_forward(
    calib: HumanoidCalibration,
    *,
    active_bones: set[str] | None = None,
    clamp_to_limits: bool = False,
    include_root: bool = True,
) -> Callable[[dict[str, float], Vec3 | None, Quat | None], _Pose]:
    """Bind one fixed selection for repeated probes while the calibration is unchanged."""
    links = twist_links(calib)
    bindings = [
        (human, bone, _bone_inputs(human, bone, calib, links.get(human, ("", 1.0)), True))
        for human, bone in calib.bones.items()
        if human != "Hips" and (active_bones is None or bone.rig_bone in active_bones)
    ]
    body = body_frame_bones(calib) if include_root else None

    def solve(muscles: dict[str, float], root_t: Vec3 | None, root_q: Quat | None) -> _Pose:
        inherited: dict[str, Quat] = {}
        result: _Pose = {}
        for human, bone, inputs in bindings:
            result[bone.rig_bone] = _decode_bone(human, bone, inputs, calib, muscles, inherited, clamp_to_limits)
        if body is not None:
            _solve_hips(result, root_t, root_q, calib, body)
        return result

    return solve


def solve_humanoid_frame_forward(
    muscles: dict[str, float],
    root_t: Vec3 | None,
    root_q: Quat | None,
    calib: HumanoidCalibration,
    *,
    active_bones: set[str] | None = None,
    clamp_to_limits: bool = False,
    include_root: bool = True,
) -> _Pose:
    """Decode a HumanPose with optional sparse bone selection and Hips output."""
    links = twist_links(calib)
    inherited: dict[str, Quat] = {}
    result: _Pose = {}
    for human, bone in calib.bones.items():
        if human == "Hips" or (active_bones is not None and bone.rig_bone not in active_bones):
            continue
        inputs = _bone_inputs(human, bone, calib, links.get(human, ("", 1.0)), False)
        result[bone.rig_bone] = _decode_bone(human, bone, inputs, calib, muscles, inherited, clamp_to_limits)
    if include_root:
        _solve_hips(result, root_t, root_q, calib, body_frame_bones(calib))
    return result


def _child_frame(world: Quat, child: BoneCalibration) -> Quat:
    return world if child.parent_rest_offset_q == _IDENTITY else quat_mul(world, child.parent_rest_offset_q)


@dataclass(slots=True)
class _LimbJoint:
    bone: BoneCalibration
    child: BoneCalibration
    rotation: _RotationFrame
    carry: Quat

    def pose(self, frame: Quat, values: Vec3) -> tuple[Quat, Quat]:
        """Return the physical joint and child frame with distributed twist."""
        local = _decode_rotation(self.rotation, values)
        world = local if frame is _IDENTITY else quat_mul(frame, local)
        carry = _carry(self.bone, self.carry, self.rotation.twist_fraction, values[0])
        return world, quat_mul(_child_frame(world, self.child), carry)


def _limb_joints(upper, lower, end, upper_share, lower_share):
    return (
        _LimbJoint(upper, lower, _bone_frame(upper.human_bone, upper, upper_share), _carry_frame(upper, lower)),
        _LimbJoint(lower, end, _bone_frame(lower.human_bone, lower, lower_share), _carry_frame(lower, end)),
        _bone_frame(end.human_bone, end, 1.0),
    )


def _roll_values(bone: BoneCalibration, angle: float, values: Vec3) -> Vec3:
    twist = angle_deg_to_muscle(degrees(angle) * bone.limit_sign[0], bone.min_deg[0], bone.max_deg[0])
    return twist, values[1], values[2]


def _roll_angle(bone: BoneCalibration, values: Vec3) -> float:
    return radians(muscle_to_angle_deg(values[0], bone.min_deg[0], bone.max_deg[0]) * bone.limit_sign[0])


def _reach(lower: BoneCalibration, end: BoneCalibration, upper_q: Quat, lower_q: Quat) -> Vec3:
    return _add_vec3(rotate_vector(upper_q, lower.ancestor_offset), rotate_vector(lower_q, end.ancestor_offset))


def _limb_error(
    lower: BoneCalibration, end: BoneCalibration, target: tuple[Quat, Quat, Quat],
    upper_q: Quat, lower_q: Quat, end_q: Quat, score_lower: bool,
) -> tuple[float, float]:
    """Compare joint locations and terminal orientation in the upper parent's frame."""
    joint = rotate_vector(upper_q, lower.ancestor_offset)
    goal_joint = rotate_vector(target[0], lower.ancestor_offset)
    pole = dist(joint, goal_joint)
    wrist = _add_vec3(joint, rotate_vector(lower_q, end.ancestor_offset))
    goal_wrist = _add_vec3(goal_joint, rotate_vector(target[1], end.ancestor_offset))
    delta = quat_mul(quat_conjugate(end_q), target[2])
    length = hypot(*lower.ancestor_offset) + hypot(*end.ancestor_offset)
    rotation_error = hypot(*delta[1:])
    if score_lower:
        rotation_error += hypot(*quat_mul(quat_conjugate(lower_q), target[1])[1:])
    return dist(wrist, goal_wrist) + length * rotation_error, pole


_LimbSample = tuple[float, float, Vec3, Vec3]
_ROLL_LIMIT = radians(179)
_ROLL_STEP = radians(15)
_EXTENSION_LIMIT = radians(10)


def _roll_center(bone: BoneCalibration) -> float:
    return radians(bone.center_deg[0] * bone.limit_sign[0])


def _steer_roll(
    roll: float, twist: float, authored: float, bend: float, prior: _LimbSample | None,
    center: float, distal_center: float, distal_reference: float,
) -> tuple[float, float]:
    """Intersect principal total-angle windows and step budgets before refactoring.

    Near extension the pole azimuth is ill-conditioned. Steer toward the
    authored roll, not the previous pole, which can wind around the reach.
    Swivelling adds approximately opposite amounts to the two excursions.
    """
    desired = roll
    allowance = pi * (max(0.0, bend - radians(2)) / radians(8)) ** 2
    if allowance < pi - 1e-9 and not (prior and abs(roll - prior[0]) < 1e-9):
        offset = remainder(roll - authored, 2 * pi)
        desired = authored + min(allowance, max(-allowance, offset))
    desired = min(pi, max(-pi, desired + center)) - center
    reference, last = prior[:2] if prior else (desired, distal_reference)
    combined = reference + last + remainder(roll + twist - reference - last, 2 * pi)
    total = combined + center + distal_center
    if abs(total) >= 2 * pi:
        combined -= copysign(2 * pi, total)
    limit = max(_ROLL_LIMIT, (pi + abs(combined + center + distal_center) / 2) / 2)
    low = max(-limit - center, combined + distal_center - limit)
    high = min(limit - center, combined + distal_center + limit)
    if prior:
        coupled = combined - last
        start = max(reference, coupled) - _ROLL_STEP
        stop = min(reference, coupled) + _ROLL_STEP
        desired = min(stop, max(start, desired)) if start <= stop else (start + stop) / 2
    return min(high, max(low, desired)), limit


def _terminal_swing(end: BoneCalibration, local: Quat, prior: _LimbSample | None) -> Vec3:
    """At a reversed wrist the quaternion sign must follow the approaching swing."""
    delta = quat_mul(quat_conjugate(quat_mul(_neutral(end, 1.0), end.post_q)), quat_mul(local, end.post_q))
    if hypot(delta[0], delta[1]) > 1e-10:
        return bone_local_quat_to_muscles(end.human_bone, local, end)
    direction = 1.0
    if prior and sum(prior[2][axis] * delta[axis + 1] * end.limit_sign[axis] for axis in (1, 2)) < 0:
        direction = -1.0
    angles = muscle_quat_to_dof_angles((sin(radians(.05)), 0., direction * delta[2], direction * delta[3]))
    return cast(Vec3, tuple(
        angle_deg_to_muscle(angle * end.limit_sign[axis], end.min_deg[axis], end.max_deg[axis])
        for axis, angle in enumerate(angles)
    ))


def _swivel(
    upper: BoneCalibration, share: float, swing_q: Quat, roll: float, desired: float, aim: Quat, axis: Vec3,
) -> Vec3:
    """Factor the aimed chain after spinning about its reach, before twist sharing.

    For swivel half-angle t the full proximal excursion quaternion is
    cosine*cos(t) + sine*sin(t). Its X/W ratio fixes the desired total roll.
    """
    neutral = _neutral(upper, share)
    before = quat_conjugate(quat_mul(neutral, upper.post_q))
    full = quat_mul(quat_mul(swing_q, upper.post_q), (cos(roll / 2), sin(roll / 2), 0.0, 0.0))
    aimed = quat_mul(aim, full)
    cosine = quat_mul(before, aimed)
    sine = quat_mul(before, quat_mul((0.0, *axis), aimed))
    real, axial = cos(desired / 2), sin(desired / 2)
    half = atan2(axial * cosine[0] - real * cosine[1], real * sine[1] - axial * sine[0])
    swivel = (cos(half), *[component * sin(half) for component in axis])
    local = quat_mul(quat_mul(swivel, aimed), quat_conjugate(upper.post_q))
    frame = _rotation_frame(upper.human_bone, neutral, upper.post_q, upper.limit_sign, upper.min_deg, upper.max_deg, 1.0)
    swing, _ = _encode_rotation(frame, local)
    return _roll_values(upper, desired, swing)


def _project_limb(
    upper: BoneCalibration,
    lower: BoneCalibration,
    end: BoneCalibration,
    upper_share: float,
    lower_share: float,
    transforms: _Pose,
    values: dict[str, Vec3],
    calib: HumanoidCalibration,
    prior: _LimbSample | None,
    continuous: bool,
    outside_centered_range: bool,
    branch_hint: tuple[float, float] | None = None,
    joints: tuple[_LimbJoint, _LimbJoint, _RotationFrame] | None = None,
) -> None:
    """Factor the evaluated chain into two total rolls, a hinge and a terminal swing.

    With zero proximal twist the child's frame lacks exactly one full axial
    rotation, independent of the physical share. Solve both hinge branches,
    then remove wrist/ankle roll in each. When all upper twist is carried,
    test the authored lower and terminal rotations before steering either branch.
    For a well-bent hinge, budget physical and carried steps separately when
    both local rolls corroborate the branch or only the terminal was edited.
    A float-precision match can also establish a larger unwrapped key step.
    """
    upper_joint, lower_joint, end_frame_data = joints or _limb_joints(upper, lower, end, upper_share, lower_share)
    upper_name, lower_name, end_name = upper.human_bone, lower.human_bone, end.human_bone
    upper_target = transforms[upper.rig_bone][1]
    shoulder = calib.bones.get(upper.parent_human_bone)
    if shoulder and shoulder.human_bone.endswith("Shoulder") and shoulder.human_bone in values:
        decoded = muscles_to_bone_local_quat(shoulder.human_bone, values[shoulder.human_bone], shoulder)
        actual = transforms[shoulder.rig_bone][1]
        residual = quat_mul(quat_conjugate(_child_frame(decoded, upper)), _child_frame(actual, upper))
        upper_target = quat_mul(residual, upper_target)
    lower_target = quat_mul(_child_frame(upper_target, lower), transforms[lower.rig_bone][1])
    end_target = quat_mul(_child_frame(lower_target, end), transforms[end.rig_bone][1])
    target = upper_target, lower_target, end_target
    upper_q, lower_frame = upper_joint.pose(_IDENTITY, values[upper_name])
    lower_q, end_frame = lower_joint.pose(lower_frame, values[lower_name])
    end_q = quat_mul(end_frame, _decode_rotation(end_frame_data, values[end_name]))
    split_roll = not upper_share and 0.0 < lower_share < 1.0
    baseline = _limb_error(lower, end, target, upper_q, lower_q, end_q, split_roll)
    length = hypot(*lower.ancestor_offset) + hypot(*end.ancestor_offset)
    first = rotate_vector(upper_target, lower.ancestor_offset)
    second = rotate_vector(lower_target, end.ancestor_offset)
    bend = atan2(hypot(*cross(first, second)), dot(first, second))
    center, distal_center = _roll_center(upper), _roll_center(lower)
    # The angular term in _limb_error is sin(half-angle). Only absorb sub-microdegree
    # terminal noise: a small pole error can hide a large change of hinge branch.
    if branch_hint is None and not outside_centered_range and length > 0:
        residual = sum(baseline) / length
        if residual < 1e-12:
            return
        if (
            residual <= radians(0.5e-6) / 2 and upper_share and lower_share
            and _EXTENSION_LIMIT <= bend <= pi - _EXTENSION_LIMIT
            and hypot(*quat_mul(quat_conjugate(upper_q), upper_target)[1:]) < 1e-12
            and hypot(*quat_mul(quat_conjugate(lower_q), lower_target)[1:]) < 1e-12
        ):
            roll = _roll_angle(upper, values[upper_name])
            twist = _roll_angle(lower, values[lower_name])
            if (
                max(abs(roll + center), abs(twist + distal_center)) < _ROLL_LIMIT
                and (prior is None or max(abs(roll - prior[0]), abs(twist - prior[1])) < _ROLL_STEP)
            ):
                return

    swing, lost_upper = _encode_rotation(upper_joint.rotation, upper_target)
    swing_q, base = upper_joint.pose(_IDENTITY, (0.0, swing[1], swing[2]))
    local = quat_mul(quat_conjugate(base), lower_target)
    authored = _roll_angle(upper, swing)
    if not upper_share:
        relative = quat_mul(quat_conjugate(base), _child_frame(upper_target, lower))
        axis = rotate_vector(_carry_frame(upper, lower), (1.0, 0.0, 0.0))
        authored = remainder(2 * atan2(dot(relative[1:], axis), relative[0]), 2 * pi)
    authored = min(pi, max(-pi, authored + center)) - center
    reference, last = prior[:2] if prior else (authored, 0.0)
    terminal_pose = (end, transforms[end.rig_bone][1]) if split_roll else None
    branches = _child_rolls(upper, lower, local, lower_share, True, reference, terminal_pose)
    if not upper_share and lower_share and not lost_upper:
        for branch in branches:
            proximal = _roll_values(upper, remainder(branch + center, 2 * pi) - center, swing)
            _, lower_frame = upper_joint.pose(_IDENTITY, proximal)
            local = quat_mul(quat_conjugate(lower_frame), lower_target)
            distal, lost_lower = _encode_rotation(lower_joint.rotation, local)
            if lost_lower or abs(_roll_angle(lower, distal) + distal_center) > pi:
                continue
            _, end_frame = lower_joint.pose(lower_frame, distal)
            local = quat_mul(quat_conjugate(end_frame), end_target)
            terminal, lost_end = _encode_rotation(end_frame_data, local)
            if not lost_end:
                values[upper_name], values[lower_name], values[end_name] = proximal, distal, terminal
                return
    goal = _add_vec3(first, second)
    best = None
    for roll in branches:
        roll = remainder(roll + center, 2 * pi) - center
        branch = roll
        proximal = _roll_values(upper, roll, swing)
        upper_q, lower_frame = upper_joint.pose(_IDENTITY, proximal)
        local = quat_mul(quat_conjugate(lower_frame), lower_target)
        hinge, _ = _encode_rotation(lower_joint.rotation, local)
        lower_q, base = lower_joint.pose(lower_frame, (0.0, 0.0, hinge[2]))
        local = quat_mul(quat_conjugate(base), end_target)
        (twist,) = _child_rolls(lower, end, local, 1.0, False, last)
        twist = remainder(twist + distal_center, 2 * pi) - distal_center
        inferred = _roll_angle(lower, hinge)
        matched = (
            abs(remainder(twist - inferred, 2 * pi)) < _ROLL_STEP
            and abs(inferred + distal_center) < pi + _ROLL_STEP
        )
        expected = last if prior else (inferred if matched else -distal_center)
        desired, limit = roll, pi
        preserve_pole = False
        if (
            prior is not None and _EXTENSION_LIMIT <= bend <= pi - _EXTENSION_LIMIT
            and max(abs(roll + center), abs(twist + distal_center)) <= _ROLL_LIMIT
        ):
            upper_step, lower_step = abs(roll - reference), abs(twist - last)
            fixed_hinge = upper_step < 1e-6 and dist((swing[1], swing[2], hinge[2]), prior[3]) < 1e-6
            disagreement = max(abs(roll - authored), abs(twist - inferred))
            split_step = max(upper_step * max(upper_share, 1.0 - upper_share),
                             lower_step * max(lower_share, 1.0 - lower_share))
            preserve_pole = fixed_hinge and split_step <= _ROLL_STEP
            if upper_share and lower_share and not outside_centered_range:
                preserve_pole |= (
                    (disagreement < .001 and split_step <= _ROLL_STEP)
                    or (disagreement < 1e-6 and max(upper_step, lower_step) < pi)
                )
        if branch_hint is not None:
            desired, flex = branch_hint
            if (hinge[2] * lower.max_deg[2] + lower.center_deg[2]) * flex <= 0:
                continue
        elif continuous and not preserve_pole:
            desired, limit = _steer_roll(roll, twist, authored, bend, prior, center, distal_center, expected)
        reach = _reach(lower, end, upper_q, lower_q)
        if (abs(desired - roll) > 1e-9 or dist(reach, goal) > 1e-8 * length) and min(hypot(*goal), hypot(*reach)) > 1e-10:
            ray = divide(goal, hypot(*goal))
            direction = divide(reach, hypot(*reach))
            aim = quat_normalize((1.0 + dot(direction, ray), *cross(direction, ray)))
            for _ in range(3):
                proximal = _swivel(upper, upper_share, swing_q, branch, desired, aim, ray)
                roll = _roll_angle(upper, proximal)
                upper_q, lower_frame = upper_joint.pose(_IDENTITY, proximal)
                _, base = lower_joint.pose(lower_frame, (0.0, 0.0, hinge[2]))
                local = quat_mul(quat_conjugate(base), end_target)
                (twist,) = _child_rolls(lower, end, local, 1.0, False, last)
                twist = expected + remainder(twist - expected, 2 * pi)
                total = twist + distal_center
                if not continuous or abs(total) <= limit + 1e-8:
                    break
                correction = total - copysign(limit, total)
                desired = min(limit, max(-limit, roll + center + correction)) - center
            twist = remainder(twist + distal_center, 2 * pi) - distal_center
        distal = _roll_values(lower, twist, hinge)
        lower_q, end_frame = lower_joint.pose(lower_frame, distal)
        local = quat_mul(quat_conjugate(end_frame), end_target)
        terminal = _terminal_swing(end, local, prior)
        end_q = quat_mul(end_frame, _decode_rotation(end_frame_data, terminal))
        error, pole = _limb_error(lower, end, target, upper_q, lower_q, end_q, split_roll)
        tolerance = length * 1e-6
        if error > baseline[0] + tolerance:
            continue
        if preserve_pole and max(error, pole) <= tolerance:
            values[upper_name], values[lower_name], values[end_name] = proximal, distal, terminal
            return
        change = abs(roll - reference) + abs(twist - last)
        if continuous:
            step = max(abs(roll - reference), abs(twist - last)) if prior else 0.0
            drift = abs(roll - authored) + abs(remainder(branch - authored, 2 * pi))
            edge = max(abs(roll + center), abs(twist + distal_center))
            risk = max(0., edge - pi + _ROLL_STEP) if not prior and not matched else 0.
            rank = (
                max(error, length * .001), max(step, _ROLL_STEP + radians(2)), pole > tolerance,
                risk, pole + length * .01 * drift, change,
            )
        else:
            rank = max(error, tolerance), max(pole, tolerance), change + abs(hinge[2])
        if best is None or rank < best[0]:
            best = rank, proximal, distal, terminal
    if best is not None:
        _, values[upper_name], values[lower_name], values[end_name] = best


def prepare_humanoid_inverse(
    calib: HumanoidCalibration, *, continuous: bool = False, project_bones: set[str] | None = None,
) -> Callable[[_Pose], tuple[dict[str, float], Vec3, Quat]]:
    """Bind fixed calibration. Continuous export probes prefer the preceding roll branch."""
    links = twist_links(calib)
    body = body_frame_bones(calib)
    chains = limb_chains(calib, links, project_bones)
    previous = {} if continuous else None
    bindings = _inverse_bindings(calib, links, calib.bones, chains)

    def solve(transforms: _Pose) -> tuple[dict[str, float], Vec3, Quat]:
        return _solve_inverse(transforms, calib, links, body, bindings, previous)

    return solve


def solve_humanoid_frame_inverse(
    bone_local_transforms_unity: _Pose,
    calib: HumanoidCalibration,
) -> tuple[dict[str, float], Vec3, Quat]:
    """Recover mapped channels with folded motion retained on each target bone."""
    links = twist_links(calib)
    bindings = _inverse_bindings(calib, links, calib.bones, limb_chains(calib, links))
    return _solve_inverse(bone_local_transforms_unity, calib, links, calib.bones, bindings)


def _inverse_bindings(calib, links, bones, chains):
    bindings = []
    for human, bone in bones.items():
        if human == "Hips":
            continue
        child, share = links.get(human, ("", 1.0))
        frame = _bone_frame(human, bone, share)
        carry = _carry_frame(bone, calib.bones[child]) if child else None
        channels = _TRANSLATION_CHANNELS.get(human)
        translation = quat_conjugate(_translation_frame(bone, calib)) if channels else None
        bindings.append((human, bone, frame, child, carry, channels, translation))
    limbs = [
        (upper, lower, end, _limb_joints(bones[upper], bones[lower], bones[end], links[upper][1], links[lower][1]))
        for upper, lower, end in chains
    ]
    return bindings, limbs


def _encode_local_muscles(bone_local_transforms_unity, calib, links, bindings):
    inherited: dict[str, Quat] = {}
    rotations = {}
    discarded = set()
    muscles = {}
    for human, bone, frame, child, carry, channels, translation in bindings:
        transform = bone_local_transforms_unity.get(bone.rig_bone)
        if transform is None:
            continue
        position, local = transform
        if channels and position is not None:
            rest = bone.tpose_local_pos or bone.rest_local_pos
            delta = position[0] - rest[0], position[1] - rest[1], position[2] - rest[2]
            x, y, z = rotate_vector(translation, delta)
            muscles[channels[0]] = x / calib.human_scale
            muscles[channels[1]] = y / calib.human_scale
            muscles[channels[2]] = z / calib.human_scale
        if human in inherited:
            local = quat_mul(quat_conjugate(inherited[human]), local)
        share = frame.twist_fraction
        values, lost_axis = _encode_rotation(frame, local)
        if lost_axis:
            discarded.add(human)
        if child and share == 0.0 and calib.bone_map[child] in bone_local_transforms_unity:
            child_rotation = bone_local_transforms_unity[calib.bone_map[child]][1]
            end, child_share = links.get(child, ("", 1.0))
            terminal = None
            if end and child_share < 1.0 and calib.bone_map[end] in bone_local_transforms_unity:
                terminal = calib.bones[end], bone_local_transforms_unity[calib.bone_map[end]][1]
            twist = propagated_twist_muscle(bone, calib.bones[child], child_rotation, child_share, terminal)
            values = twist, values[1], values[2]
        rotations[human] = values
        if child:
            inherited[child] = _carry(bone, carry, share, values[0])
    return muscles, rotations, discarded


def _outside_centered_range(calib, rotations, upper, lower):
    return any(
        bone.center_deg[0] and abs(_roll_angle(bone, rotations[bone.human_bone]) + _roll_center(bone)) > pi
        for bone in (calib.bones[upper], calib.bones[lower])
    )


def limb_requires_projection(local: _Pose, calib: HumanoidCalibration, links, chain) -> bool:
    """Test the inverse solver's residual after removing inherited twist."""
    bones = {name: calib.bones[name] for name in chain}
    bindings, _ = _inverse_bindings(calib, links, bones, ())
    _, rotations, discarded = _encode_local_muscles(local, calib, links, bindings)
    upper, lower, _ = chain[-3:]
    return bool(discarded) or _outside_centered_range(calib, rotations, upper, lower)


def _inverse_muscles(
    bone_local_transforms_unity: _Pose,
    calib: HumanoidCalibration,
    links: dict[str, tuple[str, float]],
    bindings,
    previous: dict[str, _LimbSample] | None,
) -> dict[str, float]:
    descriptors, limbs = bindings
    muscles, rotations, discarded = _encode_local_muscles(bone_local_transforms_unity, calib, links, descriptors)
    for upper, lower, end, joints in limbs:
        if upper not in rotations or lower not in rotations or end not in rotations:
            continue
        parent = calib.bones[upper].parent_human_bone
        outside_centered_range = _outside_centered_range(calib, rotations, upper, lower)
        if outside_centered_range or not discarded.isdisjoint((parent, upper, lower, end)):
            _project_limb(
                calib.bones[upper], calib.bones[lower], calib.bones[end], links[upper][1], links[lower][1],
                bone_local_transforms_unity, rotations, calib, previous.get(upper) if previous else None,
                previous is not None, outside_centered_range, joints=joints,
            )
        if previous is not None:
            previous[upper] = (
                _roll_angle(calib.bones[upper], rotations[upper]),
                _roll_angle(calib.bones[lower], rotations[lower]),
                rotations[end],
                (rotations[upper][1], rotations[upper][2], rotations[lower][2]),
            )
    for human, values in rotations.items():
        for spec in BONE_MUSCLES[human]:
            if spec:
                muscles[spec.name] = values[spec.dof_axis]
    return muscles


def _solve_inverse(
    bone_local_transforms_unity: _Pose,
    calib: HumanoidCalibration,
    links: dict[str, tuple[str, float]],
    body: dict[str, BoneCalibration],
    bindings,
    previous: dict[str, _LimbSample] | None = None,
) -> tuple[dict[str, float], Vec3, Quat]:
    muscles = _inverse_muscles(bone_local_transforms_unity, calib, links, bindings, previous)
    hips = calib.bones["Hips"]
    position, rotation = bone_local_transforms_unity.get(hips.rig_bone, (None, hips.rest_local_q))
    parent = calib.hips_parent_q
    delta = quat_mul(quat_mul(parent, rotation), quat_conjugate(calib.hips_tpose_q or calib.hips_rest_rot_unity))
    center, orientation = _posed_body(bone_local_transforms_unity, calib, body)
    root_q = quat_mul(quat_mul(delta, orientation), quat_conjugate(calib.body_rest_q))
    if position is None:
        world = calib.hips_rest_pos_unity
    else:
        world = _add_vec3(calib.hips_parent_pos, rotate_vector(parent, position))
    root_t = divide(_add_vec3(world, rotate_vector(delta, center)), calib.human_scale)
    return muscles, root_t, quat_normalize(root_q)


def _standard_limb_bone(bone: BoneCalibration) -> bool:
    for axis, spec in enumerate(BONE_MUSCLES[bone.human_bone]):
        actual = bone.min_deg[axis], bone.max_deg[axis], bone.center_deg[axis], bone.limit_sign[axis]
        expected = (spec.default_min, spec.default_max, spec.default_center, spec.sign) if spec else (0., 0., 0., 1.)
        if actual != expected:
            return False
    return bone.tpose_local_pos in (None, bone.rest_local_pos)


def _angle(first: Quat, second: Quat) -> float:
    return 2 * acos(min(1., abs(quat_dot(first, second))))


def _limb_deviations(chain, length, target, decoded):
    errors = [dist(target[name][0], decoded[name][0]) / length for name in chain[1:]]
    errors.extend(_angle(target[name][1], decoded[name][1]) for name in chain)
    return errors


class _LimbErrors:
    """Peak and total FK errors in chain lengths and radians, in the same parent frame."""

    def __init__(self):
        self.peak = [0.] * 5
        self.total = [0.] * 5

    def add(self, chain, length, target, decoded):
        for index, error in enumerate(_limb_deviations(chain, length, target, decoded)):
            self.peak[index] = max(self.peak[index], error)
            self.total[index] += error

    def improves(self, original, count, *, joined_cubic=False):
        if self.peak[0] > min(.075, original.peak[0] / 2) or self.total[0] > original.total[0] / 2:
            return False
        # Only between probes on an exact branch join, allow a sub-permille
        # position difference if integrated reach and both limb rotations improve.
        reach_limit = 1e-5
        if (joined_cubic and self.total[1] < original.total[1]
                and all(self.peak[i] <= original.peak[i] / 2 and self.total[i] <= original.total[i] / 2
                        for i in (2, 3))):
            reach_limit = .0002
        return all(
            self.peak[index] <= original.peak[index] + (reach_limit if index == 1 else 1e-5)
            and self.total[index] <= original.total[index] + count * 1e-5
            for index in range(1, len(self.peak))
        )


def _extension_samples(poses, original, trial, subdivisions):
    """Replay the cubic through thirds at and between the measured probes.

    Interpolate sign-aligned source quaternions as a local reference between observations.
    """
    # Lagrange basis at the four equally spaced samples of each cubic.
    basis = []
    for tick in range(3 * subdivisions):
        x = tick / subdivisions
        basis.append((
            (1 - x) * (2 - x) * (3 - x) / 6, x * (2 - x) * (3 - x) / 2,
            x * (x - 1) * (3 - x) / 2, x * (x - 1) * (x - 2) / 6,
        ))
    for first in range(0, len(poses) - 1, 3):
        for tick, weights in enumerate(basis):
            if tick % subdivisions == 0:
                index = first + tick // subdivisions
                yield poses[index], original[index], trial[index]
                continue

            def interpolate(path):
                return {name: sum(w * path[first + k][name] for k, w in enumerate(weights))
                        for name in path[first]}

            pose = {}
            for name in poses[first]:
                rotations = [sample[name][1] for sample in poses[first:first + 4]]
                aligned = [w * copysign(1., quat_dot(q, rotations[0])) for w, q in zip(weights, rotations)]
                blended = tuple(sum(w * x for w, x in zip(aligned, axis)) for axis in zip(*rotations))
                pose[name] = None, quat_normalize(blended)
            yield pose, interpolate(original), interpolate(trial)
    yield poses[-1], original[-1], trial[-1]


class LimbBranchReview:
    """Replay only a complete projected limb, never the body or other sampled channels."""

    def __init__(self, calibration, chain, bones):
        self.calibration = calibration
        self.chain = chain
        self.bones = bones
        self.bindings = _inverse_bindings(calibration, twist_links(calibration), bones, (chain,))
        self.names = {bone.rig_bone for bone in bones.values()}
        self.length = sum(hypot(*bones[name].ancestor_offset) for name in chain[1:])
        self.source = array("d")
        self.complete = True
        upper = chain[0]
        self._stationary_shoulder = bones.get(upper.removesuffix("UpperArm") + "Shoulder")
        self._reference_pose = None

    @classmethod
    def prepare(cls, calibration: HumanoidCalibration, names: set[str]) -> list["LimbBranchReview"]:
        links = twist_links(calibration)
        reviews = []
        for chain in limb_chains(calibration, links, names):
            upper, lower, end = chain
            parent = calibration.bones[upper].parent_human_bone
            if parent not in calibration.bones:
                continue
            humans = (parent, *chain) if parent and parent.endswith("Shoulder") else chain
            bones = {name: calibration.bones[name] for name in humans}
            if not all(bone.rig_bone in names and _standard_limb_bone(bone) for bone in bones.values()):
                continue
            stretch = calibration.arm_stretch if upper.endswith("Arm") else calibration.leg_stretch
            if stretch != .05 or links[upper][1] != .5 or links[lower][1] != .5:
                continue
            review = cls(calibration, chain, bones)
            if min(hypot(*bones[name].ancestor_offset) for name in (lower, end)) > max(1e-10, .05 * review.length):
                reviews.append(review)
        return reviews

    def append(self, pose: _Pose) -> None:
        if not self.complete:
            return
        for bone in self.bones.values():
            position, rotation = pose.get(bone.rig_bone, (None, ()))
            stationary = position is None or dist(position, bone.rest_local_pos) <= self.length * 1e-6
            if len(rotation) != 4 or not stationary:
                self.complete = False
                self.source = array("d")
                return
            if bone is self._stationary_shoulder:
                if self._reference_pose is None:
                    self._reference_pose = position, rotation
                else:
                    initial, reference = self._reference_pose
                    if position != initial or (rotation != reference and rotation != tuple(-v for v in reference)):
                        self._stationary_shoulder = None
            self.source.extend(rotation)

    def _pose(self, index: int) -> _Pose:
        offset = index * 4 * len(self.bones)
        pose = {}
        for bone in self.bones.values():
            rotation = cast(Quat, tuple(self.source[offset:offset + 4]))
            if not abs(hypot(*rotation) - 1.) < 1e-5:
                return {}
            pose[bone.rig_bone] = None, rotation
            offset += 4
        return pose

    def alternative(
        self, muscles: dict[str, array], count: int, *, cubic_probes: list[float] | None = None,
        emitted_bones: set[str] | None = None,
    ) -> dict[str, array]:
        """Review suspected branch errors against the measured joint positions."""
        upper, lower, _ = self.chain
        # A keyed batch can sample a stationary shoulder only as the arm's
        # reference frame. Only the dense bend review may omit that channel.
        reference_only = emitted_bones is not None and not self.names <= emitted_bones
        if reference_only:
            if self._stationary_shoulder is None or not self.complete or cubic_probes is None:
                return {}
            if any(self.bones[name].rig_bone not in emitted_bones for name in self.chain):
                return {}
        stride = 4 * len(self.bones)
        specs = [spec for name in self.bones for spec in BONE_MUSCLES[name] if spec]
        if count < 3 or len(self.source) != stride * count:
            return {}
        if any(len(muscles.get(spec.name, ())) != count for spec in specs):
            return {}
        hinge = BONE_MUSCLES[lower][2]
        stretch = muscles[hinge.name]
        jump, edge = max((abs(first - last), index) for index, (first, last) in enumerate(pairwise(stretch)))
        straight = -hinge.default_center / hinge.default_max
        reversal = (stretch[edge] - straight) * (stretch[edge + 1] - straight) < 0
        bent_flip = not reference_only and jump * hinge.default_max >= 60 and reversal
        cubic = cubic_probes is not None and len(cubic_probes) == count and count % 3 == 1
        extension = cubic and upper.endswith("Leg") and self.bones[upper].parent_human_bone == "Hips"
        # A roll pressed against the principal range can displace the pole
        # throughout a bend, even without a sudden change in hinge sign.
        winding = cubic and any(
            abs(value) * spec.default_max >= degrees(pi - _ROLL_STEP)
            for spec in (BONE_MUSCLES[upper][0], BONE_MUSCLES[lower][0]) for value in muscles[spec.name]
        )
        if not (bent_flip or extension or winding):
            return {}
        anchor = next(iter(self.bones.values())).parent_human_bone
        if anchor not in self.calibration.bones:
            return {}
        decode = prepare_humanoid_forward(self.calibration, active_bones=self.names, include_root=False)

        def world(pose):
            return _forward_kinematics(pose, self.bones, _ZERO, _IDENTITY, anchor)

        def playback(values):
            return world(decode(values, None, None))

        selected = {}
        if bent_flip:
            selected = self._reverse_path(muscles, count, specs, world, playback, edge)
        if extension and (not bent_flip or selected):
            for indices in (range(count), range(count)[::-1]):
                changes = self._extension(selected or muscles, specs, world, playback, indices, cubic_probes)
                if not changes:
                    continue
                if not selected:
                    selected = {spec.name: muscles[spec.name][:] for spec in specs}
                for index, values in changes.items():
                    for name, channel in selected.items():
                        channel[index] = values[name]
        if winding and not selected:
            return self._bend_path(muscles, specs, world, playback, cubic_probes)
        return selected

    def _bend_path(self, muscles, specs, world, playback, probes):
        """Seed each continuous bend where the pole is well determined."""
        # Bound the temporary pose dictionaries and dense cubic replay per limb.
        if len(probes) > 16_384:
            return {}
        step = probes[1] - probes[0]
        if not 0 < step <= 1 / 3 + 1e-6 or any(
            not abs((b - a) / step - 1) <= 1e-5 for a, b in pairwise(probes)
        ):
            return {}
        upper, lower, end = self.chain
        parent = self.bones[upper].parent_human_bone
        if upper.endswith("Arm"):
            torso = ("Hips", "Spine", "Chest", "UpperChest")
            if parent == upper.replace("UpperArm", "Shoulder"):
                parent = self.bones[parent].parent_human_bone
            if parent not in torso:
                return {}
        elif parent != "Hips":
            return {}
        bends, errors = array("d"), array("d")
        previous = None
        for index in range(len(probes)):
            pose = self._pose(index)
            values = {spec.name: muscles[spec.name][index] for spec in specs}
            if not pose or not all(map(isfinite, values.values())):
                return {}
            if previous and any(_angle(pose[name][1], previous[name][1]) > _EXTENSION_LIMIT for name in pose):
                return {}
            previous = pose
            target = world(pose)
            first = rotate_vector(target[upper][1], self.bones[lower].ancestor_offset)
            second = rotate_vector(target[lower][1], self.bones[end].ancestor_offset)
            bends.append(atan2(hypot(*cross(first, second)), dot(first, second)))
            errors.append(dist(target[lower][0], playback(values)[lower][0]))
        significant = .15 * self.length
        worst = max(range(len(errors)), key=errors.__getitem__)
        if errors[worst] < significant:
            return {}

        poses = [self._pose(i) for i in range(len(probes))]
        original = [{spec.name: muscles[spec.name][i] for spec in specs} for i in range(len(probes))]
        links = twist_links(self.calibration)
        shoulder = [spec.name for spec in specs if spec.bone not in self.chain]

        def solve(index, state):
            values = _inverse_muscles(poses[index], self.calibration, links, self.bindings, state)
            for name in shoulder:
                values[name] = original[index][name]
            return values

        def result(trial):
            return {spec.name: array("d", (values[spec.name] for values in trial))
                    for spec in specs if spec.bone in self.chain}

        if min(bends[0], bends[-1]) >= 1e-4:
            joined = self._joined_path(original, bends, solve, worst)
            if joined and self._extension_improves(
                poses, original, joined, specs, world, playback, full_path=True, joined=True,
            ):
                return result(joined)

        trial = original.copy()
        straight = [i for i, bend in enumerate(bends) if bend < 1e-4]
        for index in straight:
            trial[index] = solve(index, None)
        for left, right in pairwise([-1, *straight, len(poses)]):
            if right - left <= 1:
                continue
            # Re-establish the pole at the worst deviation. On an already
            # accurate excursion use maximum flexion, away from extension.
            excursion = range(left + 1, right)
            anchor = max(excursion, key=errors.__getitem__)
            if errors[anchor] < significant:
                anchor = max(excursion, key=bends.__getitem__)
            if not _EXTENSION_LIMIT <= bends[anchor] <= pi - _EXTENSION_LIMIT:
                return {}
            for indices in (range(anchor, left, -1), range(anchor, right)):
                state = {}
                for index in indices:
                    trial[index] = solve(index, state)
                if 0 <= indices.stop < len(poses) and not self._join_straight(poses, trial, indices, specs):
                    return {}

        if not self._extension_improves(poses, original, trial, specs, world, playback, full_path=True):
            return {}
        return result(trial)

    @staticmethod
    def _joined_path(original, bends, solve, worst):
        # The exporter already solved the forward path continuously. Walk back
        # independently until a cubic key and both neighbours share that branch.
        trial = original.copy()
        state = {}
        matches = 0
        for i in reversed(range(len(original))):
            values = solve(i, state)
            if (_EXTENSION_LIMIT <= bends[i] <= pi - _EXTENSION_LIMIT
                    and all(abs(values[name] - value) <= 1e-6 for name, value in original[i].items())):
                matches += 1
            else:
                matches = 0
            if matches >= 3 and i + 1 < worst and (i + 1) % 3 == 0:
                trial[i + 1] = original[i + 1]
                return trial
            trial[i] = values
        return None

    def _join_straight(self, poses, trial, indices, specs):
        """Budget opposite rolls from extension to the first reachable point on the chosen branch."""
        upper, lower, _ = self.chain
        roll = BONE_MUSCLES[upper][0]
        hinge = BONE_MUSCLES[lower][2]
        start = indices.stop
        initial = _roll_angle(self.bones[upper], (trial[start][roll.name], 0., 0.))
        flex = trial[indices.start][hinge.name] * hinge.default_max + hinge.default_center
        for goal in indices[::-1]:
            delta = _roll_angle(self.bones[upper], (trial[goal][roll.name], 0., 0.)) - initial
            bend = trial[goal][hinge.name] * hinge.default_max + hinge.default_center
            if bend * flex > 0 and abs(delta) <= abs(goal - start) * _ROLL_STEP:
                break
        else:
            return False

        for index in range(start - indices.step, goal, -indices.step):
            desired = initial + delta * (index - start) / (goal - start)
            trial[index] = self._refactor(poses[index], trial[index], specs, desired, flex)
            if not trial[index]:
                return False
        return True

    def _refactor(self, pose, values, specs, desired, flex):
        # Include the shoulder so projection accounts for any discarded axis.
        joints = {
            name: tuple(values[spec.name] if spec else 0. for spec in BONE_MUSCLES[name])
            for name in self.bones
        }
        upper, lower, end = (self.bones[name] for name in self.chain)
        _project_limb(
            upper, lower, end, .5, .5, pose, joints, self.calibration,
            prior=None, continuous=False, outside_centered_range=False, branch_hint=(desired, flex),
        )
        if abs(_roll_angle(upper, joints[upper.human_bone]) - desired) > 1e-6:
            return {}
        hinge = BONE_MUSCLES[lower.human_bone][2]
        if (joints[lower.human_bone][2] * hinge.default_max + hinge.default_center) * flex <= 0:
            return {}
        return {spec.name: joints[spec.bone][spec.dof_axis] for spec in specs}

    def _extension(self, muscles, specs, world, playback, indices, probes):
        """Follow a recovered knee branch back to a straight endpoint, within one half turn."""
        upper, lower, end = self.chain
        hinge = BONE_MUSCLES[lower][2]
        stretch = muscles[hinge.name]
        indices = indices[:1 + round(pi / _ROLL_STEP)]
        flex = [radians(hinge.default_center + stretch[i] * hinge.default_max) for i in indices]
        if abs(flex[0]) > 1e-5:
            return {}
        flip = next((j for j in range(2, len(flex)) if flex[j] * flex[j - 1] < 0), None)
        if flip is None or abs(flex[flip]) > _EXTENSION_LIMIT:
            return {}

        poses, original = [], []
        step = probes[indices[1]] - probes[indices[0]]
        if not step * indices.step > 0:
            return {}
        anchor = None
        last_bend = 0.
        last_normal = None
        for j, index in enumerate(indices):
            pose = self._pose(index)
            values = {spec.name: muscles[spec.name][index] for spec in specs}
            if not pose or not all(map(isfinite, values.values())):
                return {}
            if j and not abs((probes[index] - probes[indices[j - 1]]) / step - 1) <= 1e-5:
                return {}
            if poses and any(_angle(pose[name][1], poses[-1][name][1]) > _EXTENSION_LIMIT for name in pose):
                return {}
            poses.append(pose)
            original.append(values)
            target = world(pose)
            first = rotate_vector(target[upper][1], self.bones[lower].ancestor_offset)
            second = rotate_vector(target[lower][1], self.bones[end].ancestor_offset)
            normal = cross(first, second)
            bend = atan2(hypot(*normal), dot(first, second))
            if abs(bend - abs(flex[j])) > 1e-5 or (j and bend <= last_bend):
                return {}
            last_bend = bend
            # A real passage through straight can also change sign between
            # probes. Require a consistent source bend plane on both sides.
            if j:
                if last_normal and dot(normal, last_normal) < (
                    cos(_EXTENSION_LIMIT) * hypot(*normal) * hypot(*last_normal)
                ):
                    return {}
                last_normal = normal
            if j >= flip:
                if flex[j] * flex[flip] <= 0:
                    return {}
                if anchor is None and dist(target[lower][0], playback(values)[lower][0]) < self.length * 1e-5:
                    anchor = j
                if anchor is not None and j % 3 == 0:
                    break
        else:
            return {}

        # Approach the first accurate pole using the existing roll budget. Re-factor
        # the entire chain about its reach so that the foot keeps its orientation.
        thigh = self.bones[upper]
        roll = BONE_MUSCLES[upper][0]
        start, goal = (_roll_angle(thigh, (original[j][roll.name], 0., 0.)) for j in (0, anchor))
        if abs(goal - start) >= pi or abs(goal - start) > anchor * _ROLL_STEP + 1e-6:
            return {}
        trial = original.copy()
        for j in range(1, anchor):
            desired = start + copysign(min(j * _ROLL_STEP, abs(goal - start)), goal - start)
            trial[j] = self._refactor(poses[j], original[j], specs, desired, flex[flip])
            if not trial[j]:
                return {}
        if not self._extension_improves(poses, original, trial, specs, world, playback):
            return {}
        return {indices[j]: trial[j] for j in range(1, anchor)}

    def _boundary_errors(self, poses, path, world, playback):
        # Compare each endpoint separately and preserve closure on looping sources.
        start, end = world(poses[0]), world(poses[-1])
        first, last = playback(path[0]), playback(path[-1])
        errors = _limb_deviations(self.chain, self.length, start, first)
        errors.extend(_limb_deviations(self.chain, self.length, end, last))
        if max(_limb_deviations(self.chain, self.length, start, end)) < 1e-5:
            errors.extend(_limb_deviations(self.chain, self.length, first, last))
        return errors

    def _extension_improves(self, poses, original, trial, specs, world, playback, *, full_path=False, joined=False):
        for spec in specs:
            scale = max(-spec.default_min, spec.default_max)
            for first, last in pairwise(trial):
                if not abs(first[spec.name] - last[spec.name]) * scale <= degrees(_ROLL_STEP) + 2:
                    return False
                if spec.dof_axis == 0 and abs(last[spec.name]) * scale >= 180:
                    return False
            if full_path and spec.dof_axis == 0:
                # The convex hull bounds the entire cubic, including excursions
                # between the sampled points on either side of a key.
                for i in range(0, len(trial) - 1, 3):
                    rolls = [values[spec.name] * scale for values in trial[i:i + 4]]
                    if max(map(abs, (*rolls, *cubic_bezier_controls(*rolls)))) > degrees(_ROLL_LIMIT):
                        return False

        if full_path:
            baseline = self._boundary_errors(poses, original, world, playback)
            candidate = self._boundary_errors(poses, trial, world, playback)
            if any(new > old + 1e-5 for old, new in zip(baseline, candidate)):
                return False

        before, after = _LimbErrors(), _LimbErrors()
        measured = (_LimbErrors(), _LimbErrors())
        steps = [[0.] * len(self.chain) for _ in (before, after)]
        previous = [None, None]
        last_probe = None
        subdivisions = 8 if full_path else 2
        samples = _extension_samples(poses, original, trial, subdivisions)
        for sample, (pose, old, new) in enumerate(samples):
            target = world(pose)
            for i, (errors, values) in enumerate(((before, old), (after, new))):
                decoded = playback(values)
                if full_path and sample % subdivisions == 0:
                    measured[i].add(self.chain, self.length, target, decoded)
                # Interpolation error must never mask loss of a measured hand or foot pose.
                if i and sample % subdivisions == 0:
                    if full_path and last_probe and any(
                        _angle(last_probe[name][1], decoded[name][1]) > radians(20) for name in self.chain
                    ):
                        return False
                    last_probe = decoded
                    end = self.chain[-1]
                    if (dist(target[end][0], decoded[end][0]) > self.length * 1e-5
                            or _angle(target[end][1], decoded[end][1]) > 1e-5):
                        return False
                errors.add(self.chain, self.length, target, decoded)
                if previous[i]:
                    for axis, name in enumerate(self.chain):
                        step = _angle(previous[i][name][1], decoded[name][1])
                        steps[i][axis] = max(steps[i][axis], step)
                previous[i] = decoded

        if any(new > old + radians(.1) for old, new in zip(*steps)):
            return False
        count = subdivisions * (len(poses) - 1) + 1
        if full_path:
            return measured[1].improves(measured[0], len(poses)) and after.improves(before, count, joined_cubic=joined)
        # A short knee extension can redistribute roll earlier, but must
        # reduce both peak and integrated knee error.
        return (
            after.peak[0] < .75 * before.peak[0] and after.total[0] < before.total[0]
            and all(after.peak[i] <= before.peak[i] + 1e-5 and after.total[i] <= before.total[i] + count * 1e-5
                    for i in (1, 4))
            and all(after.peak[i] <= before.peak[i] + radians(.1)
                    and after.total[i] <= before.total[i] + count * _EXTENSION_LIMIT for i in (2, 3))
        )

    def _reverse_path(self, muscles, count, specs, world, playback, edge):
        upper, lower, end = self.chain
        targets, poles = [], []
        for index in (edge, edge + 1):
            pose = self._pose(index)
            values = {spec.name: muscles[spec.name][index] for spec in specs}
            if not pose or not all(map(isfinite, values.values())):
                return {}
            target = world(pose)
            first = rotate_vector(target[upper][1], self.bones[lower].ancestor_offset)
            second = rotate_vector(target[lower][1], self.bones[end].ancestor_offset)
            if abs(dot(first, second)) >= cos(radians(30)) * hypot(*first) * hypot(*second):
                return {}
            targets.append(target[lower][0])
            poles.append(playback(values)[lower][0])
        if dist(*targets) > .05 * self.length or dist(*poles) < .2 * self.length:
            return {}
        return self._compare_paths(muscles, count, specs, world, playback)

    def _compare_paths(self, muscles, count, specs, world, playback):
        links = twist_links(self.calibration)
        result = {spec.name: array("d") for spec in specs if spec.bone in self.chain}
        original, candidate = _LimbErrors(), _LimbErrors()
        state = {}
        last_pose = last_trial = None
        for index in reversed(range(count)):
            pose = self._pose(index)
            if not pose or (last_pose and any(_angle(pose[name][1], last_pose[name][1]) > radians(10) for name in pose)):
                return {}
            forward = {spec.name: muscles[spec.name][index] for spec in specs}
            reverse = _inverse_muscles(pose, self.calibration, links, self.bindings, state)
            if not all(isfinite(value) for value in (*forward.values(), *reverse.values())):
                return {}
            for spec in specs:
                if spec.name not in result:
                    reverse[spec.name] = forward[spec.name]
                    continue
                channel = result[spec.name]
                value = reverse[spec.name]
                scale = max(-spec.default_min, spec.default_max)
                if spec.dof_axis == 0 and abs(value) * scale >= 180:
                    return {}
                if channel and abs(value - channel[-1]) * scale > degrees(_ROLL_STEP) + 2:
                    return {}
                channel.append(value)

            target = world(pose)
            trial = playback(reverse)
            if last_trial and any(_angle(trial[name][1], last_trial[name][1]) > radians(20) for name in self.chain):
                return {}
            last_pose, last_trial = pose, trial
            original.add(self.chain, self.length, target, playback(forward))
            candidate.add(self.chain, self.length, target, trial)
        if not candidate.improves(original, count):
            return {}
        for name in self.chain[:2]:
            roll = BONE_MUSCLES[name][0]
            before, after = (
                max(abs(first - last) for first, last in pairwise(channels[roll.name]))
                for channels in (muscles, result)
            )
            if (after - before) * roll.default_max > 2:
                return {}
        for channel in result.values():
            channel.reverse()
        return result
