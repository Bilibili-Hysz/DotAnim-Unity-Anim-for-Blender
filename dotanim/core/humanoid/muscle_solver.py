# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Unity humanoid frame solving in parent-local Unity space (WXYZ quaternions)."""

from functools import lru_cache
from math import (
    acos,
    atan2,
    atanh,
    copysign,
    cos,
    degrees,
    hypot,
    pi,
    radians,
    remainder,
    sin,
    tanh,
)
from typing import cast

from ..math_utils import Quat, Vec3, quat_conjugate, quat_mul, quat_normalize
from .body_frame import body_frame
from .calibration import BoneCalibration, HumanoidCalibration, rotate_vector
from .human_trait import BONE_MUSCLES, TDOF_BONES

_IDENTITY: Quat = (1.0, 0.0, 0.0, 0.0)
_ZERO: Vec3 = (0.0, 0.0, 0.0)
_Pose = dict[str, tuple[Vec3 | None, Quat]]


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


def _soft_saturate_deg(angle: float) -> float:
    if abs(angle) <= _THRESHOLD:
        return angle
    return copysign(_THRESHOLD + _SPAN * tanh((abs(angle) - _THRESHOLD) / _SPAN), angle)


def _soft_unsaturate_deg(angle: float) -> float:
    if abs(angle) <= _THRESHOLD:
        return angle
    ratio = min(1.0 - 1e-12, (abs(angle) - _THRESHOLD) / _SPAN)
    return copysign(_THRESHOLD + _SPAN * atanh(ratio), angle)


def _twist_half_angle(angle: float) -> float:
    return radians(remainder(angle, 720.0) if abs(angle) > 360.0 else angle) / 2


@lru_cache(maxsize=256)
def dof_angles_to_muscle_quat(rx_deg: float, ry_deg: float, rz_deg: float) -> Quat:
    """Compose a homogeneous, softly bounded YZ swing with longitudinal X twist."""
    half = _twist_half_angle(rx_deg)
    half_y, half_z = radians(_soft_saturate_deg(ry_deg)) / 2, radians(_soft_saturate_deg(rz_deg)) / 2
    cos_y, cos_z = cos(half_y), cos(half_z)
    swing = quat_normalize((cos_y * cos_z, 0.0, sin(half_y) * cos_z, cos_y * sin(half_z)))
    return quat_mul(swing, (cos(half), sin(half), 0.0, 0.0))


def muscle_quat_to_dof_angles(q: Quat) -> Vec3:
    """Recover principal signed angles; a quaternion alone cannot encode extra turns."""
    scalar, twist, swing_y, swing_z = quat_normalize(q)
    if (scalar, twist, swing_y, swing_z) < (0.0, 0.0, 0.0, 0.0):
        scalar, twist, swing_y, swing_z = -scalar, -twist, -swing_y, -swing_z
    half = atan2(twist, scalar) if scalar or twist else 0.0
    swing = quat_mul((scalar, twist, swing_y, swing_z), (cos(half), -sin(half), 0.0, 0.0))
    real = hypot(scalar, twist)
    return (
        degrees(2 * half),
        _soft_unsaturate_deg(degrees(2 * atan2(swing[2], real))),
        _soft_unsaturate_deg(degrees(2 * atan2(swing[3], real))),
    )


@lru_cache(maxsize=256)
def _neutral_frame(pre: Quat, frame: Quat, center: Vec3, signs: Vec3, share: float) -> Quat:
    angles = [angle * sign for angle, sign in zip(center, signs, strict=True)]
    angles[0] *= share
    return quat_mul(quat_mul(pre, dof_angles_to_muscle_quat(*angles)), quat_conjugate(frame))


def _neutral(bone: BoneCalibration, share: float) -> Quat:
    return _neutral_frame(bone.pre_q, bone.neutral_frame_q, bone.center_deg, bone.limit_sign, share)


def muscles_to_bone_local_quat(
    human_bone: str, dof_muscles: Vec3, calib: BoneCalibration, *, twist_fraction: float = 1.0
) -> Quat:
    """Decode active channels in the bone's calibrated excursion frame."""
    return _decode_rotation(
        human_bone,
        dof_muscles,
        _neutral(calib, twist_fraction),
        calib.post_q,
        calib.limit_sign,
        calib.min_deg,
        calib.max_deg,
        twist_fraction,
    )


@lru_cache(maxsize=256)
def _decode_rotation(
    human_bone: str,
    muscles: Vec3,
    neutral: Quat,
    post: Quat,
    signs: Vec3,
    minimum: Vec3,
    maximum: Vec3,
    twist_fraction: float,
) -> Quat:
    angles = [
        signs[axis] * muscle_to_angle_deg(muscles[axis], minimum[axis], maximum[axis]) if spec else 0.0
        for axis, spec in enumerate(BONE_MUSCLES[human_bone])
    ]
    angles[0] *= twist_fraction
    delta = quat_mul(quat_mul(post, dof_angles_to_muscle_quat(*angles)), quat_conjugate(post))
    return quat_normalize(quat_mul(neutral, delta))


def bone_local_quat_to_muscles(
    human_bone: str, local_quat: Quat, calib: BoneCalibration, *, twist_fraction: float = 1.0
) -> Vec3:
    """Encode active excursions after removing the neutral rotation."""
    return _encode_rotation(
        human_bone,
        local_quat,
        _neutral(calib, twist_fraction),
        calib.post_q,
        calib.limit_sign,
        calib.min_deg,
        calib.max_deg,
        twist_fraction,
    )


@lru_cache(maxsize=256)
def _encode_rotation(
    human_bone: str,
    local: Quat,
    neutral: Quat,
    post: Quat,
    signs: Vec3,
    minimum: Vec3,
    maximum: Vec3,
    twist_fraction: float,
) -> Vec3:
    delta = quat_mul(quat_conjugate(neutral), local)
    angles = muscle_quat_to_dof_angles(quat_mul(quat_mul(quat_conjugate(post), delta), post))
    return cast(
        Vec3,
        tuple(
            angle_deg_to_muscle(
                angles[axis] * signs[axis],
                minimum[axis] * (twist_fraction if axis == 0 else 1.0),
                maximum[axis] * (twist_fraction if axis == 0 else 1.0),
            )
            if spec
            else 0.0
            for axis, spec in enumerate(BONE_MUSCLES[human_bone])
        ),
    )


def twist_links(calib: HumanoidCalibration) -> dict[str, tuple[str, float]]:
    links = {}
    for side in ("Left", "Right"):
        for source, child, share in (
            ("UpperArm", "LowerArm", calib.upper_arm_twist),
            ("LowerArm", "Hand", calib.lower_arm_twist),
            ("UpperLeg", "LowerLeg", calib.upper_leg_twist),
            ("LowerLeg", "Foot", calib.lower_leg_twist),
        ):
            source, child = side + source, side + child
            if child in calib.bones and calib.bones[child].parent_human_bone == source:
                links[source] = child, share
    return links


def _carry(bone: BoneCalibration, child: BoneCalibration, share: float, value: float) -> Quat:
    angle = muscle_to_angle_deg(value, bone.min_deg[0], bone.max_deg[0], bone.center_deg[0])
    half = _twist_half_angle(angle * bone.limit_sign[0] * (1.0 - share))
    frame = quat_mul(quat_conjugate(child.parent_rest_offset_q), bone.post_q)
    return quat_mul(quat_mul(frame, (cos(half), sin(half), 0.0, 0.0)), quat_conjugate(frame))


def _child_twist(bone: BoneCalibration, child: BoneCalibration, local: Quat, child_share: float) -> float:
    """Recover a fully propagated twist from the child's inactive DOF, preferring the principal solution."""
    frame = quat_mul(quat_conjugate(child.parent_rest_offset_q), bone.post_q)
    axis = rotate_vector(frame, (1.0, 0.0, 0.0))
    before = quat_conjugate(quat_mul(_neutral(child, child_share), child.post_q))
    after = quat_mul(local, child.post_q)
    cosine = quat_mul(before, after)
    sine = quat_mul(quat_mul(before, (0.0, *axis)), after)
    if BONE_MUSCLES[child.human_bone][0] is None or child_share == 0.0:
        if hypot(cosine[1], sine[1]) < 1e-12:
            return 0.0
        angle = 2 * atan2(cosine[1], sine[1])
    else:

        def hinge(first: Quat, second: Quat) -> float:
            return first[0] * second[2] - first[1] * second[3]

        constant = hinge(cosine, cosine) + hinge(sine, sine)
        even = hinge(cosine, cosine) - hinge(sine, sine)
        odd = -hinge(cosine, sine) - hinge(sine, cosine)
        amplitude = hypot(even, odd)
        if amplitude < 1e-12:
            return 0.0
        phase = atan2(odd, even)
        offset = acos(min(1.0, max(-1.0, -constant / amplitude)))
        angle = min((remainder(phase + offset, 2 * pi), remainder(phase - offset, 2 * pi)), key=abs)
    return angle_deg_to_muscle(
        degrees(remainder(angle, 2 * pi)) * bone.limit_sign[0], bone.min_deg[0], bone.max_deg[0], bone.center_deg[0]
    )


def _forward_kinematics(
    transforms: _Pose,
    calib: HumanoidCalibration,
    hips_pos: Vec3,
    hips_q: Quat,
) -> dict[str, tuple[Vec3, Quat]]:
    world = {"Hips": (hips_pos, hips_q)}
    for human, bone in calib.bones.items():
        ancestor = bone.parent_human_bone
        if human == "Hips" or ancestor not in world:
            continue
        parent_pos, parent_q = world[ancestor]
        position, rotation = transforms.get(bone.rig_bone, (None, bone.rest_local_q))
        parent_frame = quat_mul(parent_q, bone.parent_rest_offset_q)
        offset = rotate_vector(parent_q, bone.ancestor_offset)
        if position is not None:
            delta = cast(Vec3, tuple(value - rest for value, rest in zip(position, bone.rest_local_pos, strict=True)))
            offset = cast(
                Vec3,
                tuple(value + shift for value, shift in zip(offset, rotate_vector(parent_frame, delta), strict=True)),
            )
        world[human] = (
            cast(Vec3, tuple(origin + shift for origin, shift in zip(parent_pos, offset, strict=True))),
            quat_mul(parent_frame, rotation),
        )
    return world


def posed_humanoid_world(transforms: _Pose, calib: HumanoidCalibration) -> dict[str, tuple[Vec3, Quat]]:
    """Compose parent-local Humanoid transforms in Unity armature/world space."""
    hips = calib.bones["Hips"]
    position, rotation = transforms.get(hips.rig_bone, (None, hips.rest_local_q))
    if position is None:
        position = calib.hips_rest_pos_unity
    else:
        position = cast(
            Vec3,
            tuple(
                origin + shift
                for origin, shift in zip(
                    calib.hips_parent_pos, rotate_vector(calib.hips_parent_q, position), strict=True
                )
            ),
        )
    return _forward_kinematics(transforms, calib, position, quat_mul(calib.hips_parent_q, rotation))


def _posed_body(transforms: _Pose, calib: HumanoidCalibration) -> tuple[Vec3, Quat]:
    """FK relative to the Hips origin with the Hips held at its rest orientation."""
    return body_frame(
        {
            human: position
            for human, (position, _) in _forward_kinematics(
                transforms, calib, _ZERO, calib.hips_tpose_q or calib.hips_rest_rot_unity
            ).items()
        }
    )


def _translation_frame(bone: BoneCalibration, calib: HumanoidCalibration) -> Quat:
    """Express the mapped parent's post frame in the immediate rig parent's space."""
    parent = calib.bones.get(bone.parent_human_bone)
    return quat_mul(quat_conjugate(bone.parent_rest_offset_q), parent.post_q) if parent else _IDENTITY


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
    folded = {dest: source for dest, source in (("Chest", "UpperChest"), ("Head", "Neck")) if source not in calib.bones}
    for human, bone in calib.bones.items():
        if human == "Hips" or (active_bones is not None and bone.rig_bone not in active_bones):
            continue
        values = [muscles.get(spec.name, 0.0) if spec else 0.0 for spec in BONE_MUSCLES[human]]
        if human in folded:
            for axis, spec in enumerate(BONE_MUSCLES[folded[human]]):
                if spec:
                    excursion = muscle_to_angle_deg(muscles.get(spec.name, 0.0), spec.default_min, spec.default_max)
                    limits = bone.min_deg[axis], bone.max_deg[axis]
                    values[axis] = angle_deg_to_muscle(
                        muscle_to_angle_deg(values[axis], *limits) + excursion * spec.sign * bone.limit_sign[axis],
                        *limits,
                    )
        if clamp_to_limits:
            values = [max(-1.0, min(1.0, value)) for value in values]
        child, share = links.get(human, ("", 1.0))
        rotation = muscles_to_bone_local_quat(human, cast(Vec3, tuple(values)), bone, twist_fraction=share)
        position = bone.tpose_local_pos
        if human in TDOF_BONES:
            channels = tuple(f"{human}TDOF.{axis}" for axis in "xyz")
            if calib.has_translation_dof or any(name in muscles for name in channels):
                delta = cast(Vec3, tuple(muscles.get(name, 0.0) * calib.human_scale for name in channels))
                offset = rotate_vector(_translation_frame(bone, calib), delta)
                position = cast(
                    Vec3,
                    tuple(rest + shift for rest, shift in zip(position or bone.rest_local_pos, offset, strict=True)),
                )
        result[bone.rig_bone] = position, quat_mul(inherited.get(human, _IDENTITY), rotation)
        if child:
            inherited[child] = _carry(bone, calib.bones[child], share, values[0])
    if not include_root:
        return result
    center, orientation = _posed_body(result, calib)
    parent = calib.hips_parent_q
    delta = quat_mul(quat_mul(quat_normalize(root_q or _IDENTITY), calib.body_rest_q), quat_conjugate(orientation))
    rotation = quat_mul(quat_mul(quat_conjugate(parent), delta), calib.hips_tpose_q or calib.hips_rest_rot_unity)
    position = calib.bones["Hips"].tpose_local_pos
    if root_t is not None:
        offset = rotate_vector(delta, center)
        position = rotate_vector(
            quat_conjugate(parent),
            cast(
                Vec3,
                tuple(
                    value * calib.human_scale - shift - origin
                    for value, shift, origin in zip(root_t, offset, calib.hips_parent_pos, strict=True)
                ),
            ),
        )
    result[calib.bone_map["Hips"]] = position, quat_normalize(rotation)
    return result


def solve_humanoid_frame_inverse(
    bone_local_transforms_unity: _Pose,
    calib: HumanoidCalibration,
) -> tuple[dict[str, float], Vec3, Quat]:
    """Recover mapped channels; absent UpperChest/Neck channels are folded into Chest/Head."""
    links = twist_links(calib)
    inherited: dict[str, Quat] = {}
    muscles = {}
    for human, bone in calib.bones.items():
        if human == "Hips" or bone.rig_bone not in bone_local_transforms_unity:
            continue
        position, local = bone_local_transforms_unity[bone.rig_bone]
        if human in TDOF_BONES and position is not None:
            delta = cast(
                Vec3,
                tuple(
                    value - rest
                    for value, rest in zip(position, bone.tpose_local_pos or bone.rest_local_pos, strict=True)
                ),
            )
            for axis, value in zip(
                "xyz", rotate_vector(quat_conjugate(_translation_frame(bone, calib)), delta), strict=True
            ):
                muscles[f"{human}TDOF.{axis}"] = value / calib.human_scale
        rotation = quat_mul(quat_conjugate(inherited.get(human, _IDENTITY)), local)
        child, share = links.get(human, ("", 1.0))
        values = bone_local_quat_to_muscles(human, rotation, bone, twist_fraction=share)
        if child and share == 0.0 and calib.bone_map[child] in bone_local_transforms_unity:
            child_rotation = bone_local_transforms_unity[calib.bone_map[child]][1]
            twist = _child_twist(bone, calib.bones[child], child_rotation, links.get(child, ("", 1.0))[1])
            values = twist, values[1], values[2]
        for spec in BONE_MUSCLES[human]:
            if spec:
                muscles[spec.name] = values[spec.dof_axis]
        if child:
            inherited[child] = _carry(bone, calib.bones[child], share, values[0])
    hips = calib.bones["Hips"]
    position, rotation = bone_local_transforms_unity.get(hips.rig_bone, (None, hips.rest_local_q))
    parent = calib.hips_parent_q
    delta = quat_mul(quat_mul(parent, rotation), quat_conjugate(calib.hips_tpose_q or calib.hips_rest_rot_unity))
    center, orientation = _posed_body(bone_local_transforms_unity, calib)
    root_q = quat_mul(quat_mul(delta, orientation), quat_conjugate(calib.body_rest_q))
    if position is None:
        world = calib.hips_rest_pos_unity
    else:
        world = cast(
            Vec3,
            tuple(
                origin + shift
                for origin, shift in zip(calib.hips_parent_pos, rotate_vector(parent, position), strict=True)
            ),
        )
    root_t = cast(
        Vec3,
        tuple(
            (origin + shift) / calib.human_scale
            for origin, shift in zip(world, rotate_vector(delta, center), strict=True)
        ),
    )
    return muscles, root_t, quat_normalize(root_q)
