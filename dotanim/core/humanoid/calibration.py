# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Fit muscle frames to parent-local Unity bones using rest-world transforms."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from itertools import product
from math import atan2, cos, hypot, isfinite, radians, sin, sqrt
from typing import cast

from ..math_utils import (
    Mat4,
    Quat,
    Vec3,
    compose_trs,
    cross,
    decompose_trs,
    divide,
    dot,
    mat3_to_quat,
    mat4_inv_trs,
    mat4_mul,
    quat_conjugate,
    quat_dot,
    quat_mul,
    quat_normalize,
)
from .avatar_meta import HumanDescription, SkeletonBonePose
from .body_frame import COMPLETE_BODY_BONES, HUMAN_BONE_DEFAULT_MASS, body_frame, body_orientation
from .human_trait import (
    BONE_MUSCLES,
    CANONICAL_TPOSE_AXES,
    FINGER_BONES,
    HUMAN_BONE_PARENTS,
    REQUIRED_HUMAN_BONES,
)

_IDENTITY: Quat = (1.0, 0.0, 0.0, 0.0)
_BODY_LANDMARKS = ("LeftUpperArm", "RightUpperArm", "LeftUpperLeg", "RightUpperLeg", "Hips")
_UPRIGHT_MIN_Y = cos(radians(45.0))
# Proper cube rotations, one representative per quaternion pair (WXYZ).
_QUARTER_TURN = sqrt(0.5)
_SIGNED_COMPONENTS = (_QUARTER_TURN, -_QUARTER_TURN)
_CUBE_ROTATIONS: tuple[Quat, ...] = (
    _IDENTITY,
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
    # Quarter turns about face normals and half turns about opposite edges.
    *((_QUARTER_TURN, s, 0.0, 0.0) for s in _SIGNED_COMPONENTS),
    *((_QUARTER_TURN, 0.0, s, 0.0) for s in _SIGNED_COMPONENTS),
    *((_QUARTER_TURN, 0.0, 0.0, s) for s in _SIGNED_COMPONENTS),
    *((0.0, _QUARTER_TURN, s, 0.0) for s in _SIGNED_COMPONENTS),
    *((0.0, _QUARTER_TURN, 0.0, s) for s in _SIGNED_COMPONENTS),
    *((0.0, 0.0, _QUARTER_TURN, s) for s in _SIGNED_COMPONENTS),
    # Third turns about opposite vertices.
    *((0.5, x, y, z) for x, y, z in product((0.5, -0.5), repeat=3)),
)


@dataclass(slots=True)
class BoneCalibration:
    """Parent-local neutral and bone-local excursion frames, in WXYZ order."""

    human_bone: str
    rig_bone: str
    parent_human_bone: str | None
    pre_q: Quat
    post_q: Quat
    rest_local_q: Quat
    tpose_local_q: Quat
    min_deg: Vec3
    max_deg: Vec3
    limit_sign: Vec3
    center_deg: Vec3
    neutral_frame_q: Quat
    parent_rest_offset_q: Quat
    ancestor_offset: Vec3
    rest_local_pos: Vec3
    axis_length: float
    ik_post_q: Quat
    tpose_local_pos: Vec3 | None = None


@dataclass(slots=True)
class HumanoidCalibration:
    """Rig-specific muscle frames; hips rest position and rotation are world-space."""

    bone_map: dict[str, str]
    rig_to_human: dict[str, str]
    bones: dict[str, BoneCalibration]
    human_scale: float
    hips_rest_pos_unity: Vec3
    hips_rest_rot_unity: Quat
    has_upper_chest: bool
    has_neck: bool
    body_rest_q: Quat
    hips_parent_pos: Vec3
    hips_parent_q: Quat
    upper_arm_twist: float = 0.5
    lower_arm_twist: float = 0.5
    upper_leg_twist: float = 0.5
    lower_leg_twist: float = 0.5
    has_translation_dof: bool = False
    body_rest_pos: Vec3 = (0.0, 0.0, 0.0)
    hips_tpose_q: Quat | None = None
    leg_stretch: float = 0.05
    arm_stretch: float = 0.05


def _relative(parent: Quat, child: Quat) -> Quat:
    return quat_normalize(quat_mul(quat_conjugate(parent), child))


def rotate_vector(rotation: Quat, vector: Vec3) -> Vec3:
    # Expand q * (0, v) * conjugate(q), including the scale of non-unit q.
    w, x, y, z = rotation
    vx, vy, vz = vector
    scalar = -x * vx - y * vy - z * vz
    rx = w * vx + y * vz - z * vy
    ry = w * vy - x * vz + z * vx
    rz = w * vz + x * vy - y * vx
    return (
        -scalar * x + rx * w - ry * z + rz * y,
        -scalar * y + rx * z + ry * w - rz * x,
        -scalar * z - rx * y + ry * x + rz * w,
    )


def rest_upright_alignment(rest_world_mats_unity: Mapping[str, Mat4], bone_map: Mapping[str, str]) -> Quat | None:
    """Undo a discrete world-axis change while retaining the body's natural tilt."""
    positions = {}
    for human in _BODY_LANDMARKS:
        if human not in bone_map or bone_map[human] not in rest_world_mats_unity:
            return None
        matrix = rest_world_mats_unity[bone_map[human]]
        positions[human] = (matrix[0][3], matrix[1][3], matrix[2][3])
    q_rest = body_orientation(positions)
    if q_rest is None:
        return None
    rest_up = rotate_vector(q_rest, (0.0, 1.0, 0.0))
    if rest_up[1] >= _UPRIGHT_MIN_Y:
        return None
    align_q = max(_CUBE_ROTATIONS, key=lambda q: abs(quat_dot(quat_mul(q, q_rest), _IDENTITY)))
    return align_q if rotate_vector(align_q, rest_up)[1] >= _UPRIGHT_MIN_Y else None


def _rotate_rest(rest: Mapping[str, Mat4], align_q: Quat) -> dict[str, Mat4]:
    align_mat = compose_trs((0.0, 0.0, 0.0), align_q, (1.0, 1.0, 1.0))
    return {name: mat4_mul(align_mat, matrix) for name, matrix in rest.items()}


def _aim(source: Vec3, target: Vec3, normal: Vec3) -> Quat:
    length = hypot(*source)
    if length < 1e-10:
        return _IDENTITY
    direction = divide(source, length)
    swing_axis = cross(direction, target)
    cosine = dot(direction, target)
    if cosine < 0 and hypot(*swing_axis) < 1e-10:
        # An authored aim can be oblique to the canonical swing normal.
        if abs(dot(normal, target)) > 1e-10:
            axis = cross(target, normal)
            if hypot(*axis) < 1e-10:
                axis = cross(target, (1.0, 0.0, 0.0) if abs(target[0]) < 0.9 else (0.0, 1.0, 0.0))
            normal = divide(axis, hypot(*axis))
        return (0.0, *normal)
    return quat_normalize((1.0 + cosine, *swing_axis))


def _frame(direction: Vec3, normal: Vec3) -> Quat:
    third = cross(direction, normal)
    return mat3_to_quat(cast(tuple[Vec3, Vec3, Vec3], tuple(zip(direction, normal, third, strict=True))))


def _aligned_frame(direction: Vec3, canonical: Quat, prefer_z: bool) -> Quat:
    fixed_axis = rotate_vector(canonical, (0.0, 0.0, 1.0) if prefer_z else (0.0, 1.0, 0.0))
    perpendicular = cross(fixed_axis, direction) if prefer_z else cross(direction, fixed_axis)
    if hypot(*perpendicular) < 1e-8:
        return canonical
    perpendicular = divide(perpendicular, hypot(*perpendicular))
    return _frame(direction, perpendicular if prefer_z else cross(perpendicular, direction))


def _aim_children() -> dict[str, tuple[str, ...]]:
    chains = [("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head")]
    for side in ("Left", "Right"):
        chains += [
            tuple(side + joint for joint in chain)
            for chain in (
                ("UpperLeg", "LowerLeg", "Foot", "Toes"),
                ("Shoulder", "UpperArm", "LowerArm", "Hand"),
            )
        ]
        for digit in ("Thumb", "Index", "Middle", "Ring", "Little"):
            chains.append(tuple(side + digit + joint for joint in ("Proximal", "Intermediate", "Distal")))
    result = {bone: chain[index + 1 :] for chain in chains for index, bone in enumerate(chain[:-1])}
    for side in ("Left", "Right"):
        result[side + "Hand"] = tuple(side + digit + "Proximal" for digit in ("Middle", "Ring", "Index", "Little"))
    return result


_AIM_CHILDREN = _aim_children()
_TPOSE_LIMB_BONES = {
    side + joint for side in ("Left", "Right") for joint in ("UpperArm", "LowerArm", "UpperLeg", "LowerLeg")
}
_TPOSE_AIM_BONES = _TPOSE_LIMB_BONES | {"LeftHand", "RightHand"} | (set(FINGER_BONES) & _AIM_CHILDREN.keys())
_DEFAULT_AIM_TOLERANCE_DEG = 15.0
_HAND_ELEVATION_LIMIT_DEG = 10.0
_ARM_TOLERANCE_DEG = {
    side + joint: limit
    for side in ("Left", "Right")
    for joint, limit in (("Shoulder", 20.0), ("UpperArm", 5.0), ("LowerArm", 5.0))
}


def _arm_swing(aligned: Vec3, direction: Vec3, normal: Vec3, limit_deg: float) -> Quat:
    """Swing just inside the anatomical cone, allowing 5% of the incoming angle as margin."""
    swing = _aim(aligned, direction, normal)
    length = hypot(*swing[1:])
    half_angle = atan2(length, swing[0])
    half_limit = radians(limit_deg) / 2
    if half_angle <= half_limit + 1e-12:
        return _IDENTITY
    correction = min(half_angle, 1.05 * half_angle - half_limit)
    scale = sin(correction) / length
    return (cos(correction), swing[1] * scale, swing[2] * scale, swing[3] * scale)


def _joint_direction(positions: Mapping[str, Vec3], start: str, end: str) -> Vec3 | None:
    if start in positions and end in positions:
        offset = cast(Vec3, tuple(b - a for a, b in zip(positions[start], positions[end], strict=True)))
        if (length := hypot(*offset)) > 1e-10:
            return divide(offset, length)
    return None


def _aligned_meta_positions(
    skeleton: Mapping[str, SkeletonBonePose], bone_map: Mapping[str, str], positions: Mapping[str, Vec3]
) -> dict[str, Vec3]:
    worlds: dict[str, Mat4 | None] = {}

    def world(name: str) -> Mat4 | None:
        if name in worlds or name not in skeleton:
            return worlds.get(name)
        worlds[name] = None  # A cycle or missing parent has no world frame.
        pose = skeleton[name]
        local = compose_trs(pose.position, pose.rotation, pose.scale)
        if pose.parent_name is None:
            worlds[name] = local
        elif (parent := world(pose.parent_name)) is not None:
            worlds[name] = mat4_mul(parent, local)
        return worlds[name]

    meta = {}
    for rig in bone_map.values():
        matrix = world(rig)
        if matrix is not None:
            meta[rig] = (matrix[0][3], matrix[1][3], matrix[2][3])
    checked_vertical = False
    # The leg span also detects a heading change on a nearly vertical skeleton.
    for start, end in (
        ("Hips", "Head"),
        ("Hips", "LeftFoot"),
        ("Hips", "RightFoot"),
        ("LeftUpperLeg", "RightUpperLeg"),
    ):
        if start in bone_map and end in bone_map:
            rest_dir = _joint_direction(positions, bone_map[start], bone_map[end])
            meta_dir = _joint_direction(meta, bone_map[start], bone_map[end])
            if rest_dir and meta_dir:
                if dot(rest_dir, meta_dir) <= 0.99:
                    return {}
                if start == "Hips":
                    checked_vertical = True
    return meta if checked_vertical else {}


def _twist_fraction(description: HumanDescription | None, attribute: str) -> float:
    value = getattr(description, attribute, 0.5) if description else 0.5
    return min(1.0, max(0.0, value)) if isfinite(value) else 0.5


def _parents(bone_map: Mapping[str, str], parent_map: Mapping[str, str | None] | None) -> dict[str, str | None]:
    parents = dict(parent_map or {})
    for human, rig in bone_map.items():
        ancestor = HUMAN_BONE_PARENTS[human]
        while ancestor is not None and ancestor not in bone_map:
            ancestor = HUMAN_BONE_PARENTS[ancestor]
        parents.setdefault(rig, bone_map.get(ancestor))
    return parents


def _ground_height(
    positions: dict[str, Vec3],
    bone_map: Mapping[str, str],
    description: HumanDescription | None,
    explicit_ground: float | None,
) -> float:
    feet = {human: positions[bone_map[human]][1] for human in ("LeftFoot", "RightFoot") if human in bone_map}
    if description:
        heights = [
            height - limit.length
            for human, height in feet.items()
            if (limit := description.limits.get(human)) and limit.length > 0.0
        ]
        if heights:
            return min(heights)
    if explicit_ground is not None:
        return explicit_ground
    toes = [positions[bone_map[human]][1] for human in ("LeftToes", "RightToes") if human in bone_map]
    if toes:
        return min(toes) if feet and min(toes) < min(feet.values()) else 0.0
    if feet:
        hips = positions[bone_map["Hips"]][1]
        ankle = min(feet.values())
        hip_to_ankle = hips - ankle
        estimate = hips - 1.13 * hip_to_ankle
        # An ankle above zero is normal. Infer elevation only when the excess
        # exceeds anatomical variation (2% of the hip-to-ankle height).
        if hip_to_ankle > 0.0 and 0.02 * hip_to_ankle < estimate < ankle:
            return estimate
    return 0.0


def _supported_mesh_ground(
    rest: Mapping[str, Mat4], bone_map: Mapping[str, str], mesh_ground: float
) -> float:
    """Trust the origin only when both low toes contradict the mesh minimum.

    A toe pivot must be in the bottom third of the ankle height and within
    5% of the hip-to-ankle span. A positive sole beneath either toe remains
    evidence for an elevated rig, not a reason to snap it down.
    """
    hips = rest[bone_map["Hips"]][1][3]
    for side in ("Left", "Right"):
        toes = bone_map.get(side + "Toes")
        if toes is None:
            return mesh_ground
        ankle = rest[bone_map[side + "Foot"]][1][3]
        toe = rest[toes][1][3]
        if not (0.0 < ankle < hips and 0.0 <= toe <= min(ankle / 3.0, 0.05 * (hips - ankle))):
            return mesh_ground
        if 0.0 <= mesh_ground <= toe:
            return mesh_ground
    return 0.0


class _RigFit:
    """Fit mapped bones in parent order and retain the frames needed by their children."""

    def __init__(
        self,
        rest_world_mats_unity: Mapping[str, Mat4],
        bone_map: Mapping[str, str],
        parents: dict[str, str | None],
        human_description: HumanDescription | None,
        auto_tpose: bool,
        aim_tolerance_deg: float | None,
        ground_y_unity: float | None,
        end_sites_unity: Mapping[str, Vec3] | None,
    ) -> None:
        self.rest_world_mats_unity = rest_world_mats_unity
        self.bone_map = bone_map
        self.parents = parents
        self.human_description = human_description
        self.auto_tpose = auto_tpose
        self.anatomical_arms = auto_tpose and human_description is None and aim_tolerance_deg is None
        self.aim_tolerance_deg = _DEFAULT_AIM_TOLERANCE_DEG if aim_tolerance_deg is None else aim_tolerance_deg
        self.end_sites_unity = end_sites_unity
        self.inverse_map = {rig: human for human, rig in bone_map.items()}
        if "Hips" not in bone_map or len(self.inverse_map) != len(bone_map):
            raise ValueError("Calibration needs mapped Hips and unique rig bone names")
        self.positions = {
            rig: cast(Vec3, tuple(row[3] for row in matrix[:3])) for rig, matrix in rest_world_mats_unity.items()
        }
        self.ground = _ground_height(self.positions, bone_map, human_description, ground_y_unity)
        self.bones: dict[str, BoneCalibration] = {}
        self.rest_world: dict[str, Quat] = {}
        self.alignment: dict[str, Quat] = {}
        self.nearest_human: dict[str, str | None] = {}
        self.visiting: set[str] = set()
        self.avatar_deltas: dict[str, Quat] = {}
        self.skeleton = human_description.skeleton if human_description else {}
        self.heading = self._heading() if not self.skeleton else _IDENTITY
        self.aligned_meta_positions: dict[str, Vec3] | None = None

    def _heading(self) -> Quat:
        if not all(name in self.bone_map for name in _BODY_LANDMARKS):
            return _IDENTITY
        body = body_orientation({name: self.positions[self.bone_map[name]] for name in _BODY_LANDMARKS})
        if body is None or rotate_vector(body, (0.0, 1.0, 0.0))[1] < _UPRIGHT_MIN_Y:
            return _IDENTITY
        x, _, z = rotate_vector(body, (0.0, 0.0, 1.0))
        yaw = atan2(x, z)
        if abs(yaw) <= 1e-6:
            return _IDENTITY
        return cos(yaw / 2), 0.0, sin(yaw / 2), 0.0

    def _meta_positions(self) -> dict[str, Vec3]:
        if self.aligned_meta_positions is None:
            self.aligned_meta_positions = _aligned_meta_positions(self.skeleton, self.bone_map, self.positions)
        return self.aligned_meta_positions

    def _child_directions(
        self,
        human: str,
        meta: Mapping[str, Vec3] | None = None,
    ) -> tuple[Vec3 | None, Vec3 | None]:
        first = None
        for child in _AIM_CHILDREN.get(human, ()):
            if child in self.bone_map:
                start, end = self.bone_map[human], self.bone_map[child]
                rest_dir = _joint_direction(self.positions, start, end)
                if rest_dir:
                    meta_dir = _joint_direction(meta, start, end) if meta else None
                    if not meta or meta_dir:
                        return rest_dir, meta_dir
                    first = first or rest_dir
        return first, None

    def fit(self, rig: str) -> None:
        if rig in self.rest_world:
            return
        if rig in self.visiting:
            raise ValueError(f"Cycle in rig parent map at {rig!r}")
        self.visiting.add(rig)
        matrix = self.rest_world_mats_unity[rig]
        parent = self.parents.get(rig)
        parent_rest = parent_delta = _IDENTITY
        ancestor = None
        if parent is None:
            local = matrix
        else:
            self.fit(parent)
            local = mat4_mul(mat4_inv_trs(self.rest_world_mats_unity[parent]), matrix)
            parent_rest, parent_delta = self.rest_world[parent], self.alignment[parent]
            ancestor = self.nearest_human[parent]
        local_pos, rest_local, _ = decompose_trs(local)
        world = quat_normalize(quat_mul(parent_rest, rest_local))
        human = self.inverse_map.get(rig)
        delta = parent_delta
        pose = self.skeleton.get(rig) if self.auto_tpose else None
        avatar_delta = self.avatar_deltas.get(parent, _IDENTITY)
        compatible_pose = (
            pose is not None
            and parent == pose.parent_name
            and parent in self.skeleton
            and dot(pose.position, local_pos) > 0.9999 * hypot(*pose.position) * hypot(*local_pos)
        )
        if compatible_pose:
            avatar_world = quat_mul(quat_mul(avatar_delta, parent_rest), pose.rotation)
            avatar_delta = quat_mul(avatar_world, quat_conjugate(world))
        self.avatar_deltas[rig] = quat_normalize(avatar_delta)
        if human is not None:
            delta, canonical, muscle_frame, meta_aim = self._orientation(
                human,
                rig,
                parent,
                parent_delta,
                compatible_pose,
            )
            self._calibrate_bone(
                human,
                rig,
                ancestor,
                local_pos,
                rest_local,
                world,
                parent_rest,
                parent_delta,
                delta,
                canonical,
                muscle_frame,
                compatible_pose,
                meta_aim,
            )
        self.rest_world[rig], self.alignment[rig] = world, delta
        self.nearest_human[rig] = human if human is not None else ancestor
        self.visiting.remove(rig)

    def _orientation(
        self,
        human: str,
        rig: str,
        parent: str | None,
        parent_delta: Quat,
        compatible_pose: bool,
    ) -> tuple[Quat, Quat, Quat, Vec3 | None]:
        delta = parent_delta
        direction, normal = CANONICAL_TPOSE_AXES[human]
        if self.heading != _IDENTITY:
            direction = rotate_vector(self.heading, direction)
            normal = rotate_vector(self.heading, normal)
        virtual_aim = self.auto_tpose and not compatible_pose and human in _TPOSE_AIM_BONES
        meta = self._meta_positions() if virtual_aim and self.skeleton else None
        aim, meta_aim = self._child_directions(human, meta)
        tip_aim = None
        if aim is None and self.end_sites_unity is not None and rig in self.end_sites_unity:
            offset = cast(
                Vec3,
                tuple(tip - origin for tip, origin in zip(self.end_sites_unity[rig], self.positions[rig], strict=True)),
            )
            if (length := hypot(*offset)) > 1e-10:
                aim = tip_aim = divide(offset, length)
        if compatible_pose:
            avatar_local = _relative(self.avatar_deltas.get(parent, _IDENTITY), self.avatar_deltas[rig])
            delta = quat_mul(parent_delta, avatar_local)
        arm_aim = None
        if self.anatomical_arms and human in _ARM_TOLERANCE_DEG:
            child = self.bone_map.get(_AIM_CHILDREN[human][0])
            if child is not None:
                arm_aim = _joint_direction(self.positions, rig, child)
        if self.anatomical_arms and human.endswith("Hand"):
            middle = self.bone_map.get(human.removesuffix("Hand") + "MiddleProximal")
            hand_aim = _joint_direction(self.positions, rig, middle) if middle is not None else None
            if hand_aim:
                aligned = rotate_vector(parent_delta, hand_aim)
                lateral, _, depth = aligned
                span = hypot(lateral, depth)
                if span > 1e-10:
                    horizontal = (lateral / span, 0.0, depth / span)
                    swing = _arm_swing(aligned, horizontal, normal, _HAND_ELEVATION_LIMIT_DEG)
                    delta = quat_mul(swing, parent_delta)
        elif arm_aim:
            aligned = rotate_vector(parent_delta, arm_aim)
            delta = quat_mul(_arm_swing(aligned, direction, normal, _ARM_TOLERANCE_DEG[human]), parent_delta)
        elif compatible_pose and human in _TPOSE_LIMB_BONES and aim:
            aligned = rotate_vector(delta, aim)
            if dot(aligned, direction) < cos(radians(self.aim_tolerance_deg)):
                delta = quat_mul(_aim(aligned, direction, normal), delta)
        elif virtual_aim and aim and not (tip_aim and human in FINGER_BONES):
            aligned = rotate_vector(parent_delta, aim)
            target_dir = meta_aim or direction
            tolerance = 10.0 if human in FINGER_BONES else self.aim_tolerance_deg
            threshold = cos(radians(0.5 if meta_aim else tolerance))
            # An A-pose forearm can still need a small residual swing after the upper arm is leveled.
            bent_limb = meta_aim is None and human in _TPOSE_LIMB_BONES and dot(aim, direction) < threshold
            if bent_limb or dot(aligned, target_dir) < threshold:
                delta = quat_mul(_aim(aligned, target_dir, normal), parent_delta)
        canonical = _frame(direction, normal)
        anchor = human
        if human.endswith(("Hand", "Distal")) and tip_aim is None:
            anchor = HUMAN_BONE_PARENTS[human]
            aim = self._child_directions(anchor)[0] if anchor in self.bone_map else None
        elif human.endswith("Foot"):
            aim = None
        if aim:
            aligned = rotate_vector(self.alignment.get(self.bone_map.get(anchor), delta), aim)
            muscle_frame = _aligned_frame(aligned, canonical, human in FINGER_BONES)
        else:
            muscle_frame = canonical
        return delta, canonical, muscle_frame, meta_aim

    def _calibrate_bone(
        self,
        human: str,
        rig: str,
        ancestor: str | None,
        local_pos: Vec3,
        rest_local: Quat,
        world: Quat,
        parent_rest: Quat,
        parent_delta: Quat,
        delta: Quat,
        canonical: Quat,
        muscle_frame: Quat,
        compatible_pose: bool,
        meta_aim: Vec3 | None,
    ) -> None:
        target = quat_mul(delta, world)
        target_parent = quat_mul(parent_delta, parent_rest)
        axes = BONE_MUSCLES[human]
        minimum = cast(Vec3, tuple(spec.default_min if spec else 0.0 for spec in axes))
        maximum = cast(Vec3, tuple(spec.default_max if spec else 0.0 for spec in axes))
        center = cast(Vec3, tuple(spec.default_center if spec else 0.0 for spec in axes))
        signs = cast(Vec3, tuple(spec.sign if spec else 1.0 for spec in axes))
        limit = self.human_description.limits.get(human) if self.human_description else None
        if limit and limit.modified:
            minimum, maximum, center = limit.min, limit.max, limit.value
        parent_offset = _IDENTITY
        ancestor_offset = (0.0, 0.0, 0.0)
        if ancestor is not None:
            ancestor_rig = self.bone_map[ancestor]
            ancestor_world = self.rest_world[ancestor_rig]
            parent_offset = _relative(ancestor_world, parent_rest)
            offset = cast(
                Vec3,
                tuple(
                    value - origin
                    for value, origin in zip(self.positions[rig], self.positions[ancestor_rig], strict=True)
                ),
            )
            ancestor_offset = rotate_vector(quat_conjugate(ancestor_world), offset)
        if "Thumb" in human and human.endswith("Proximal"):
            canonical = _frame((-1.0 if human.startswith("Left") else 1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
            if self.heading != _IDENTITY:
                canonical = quat_mul(self.heading, canonical)
        elif human in ("Chest", "Spine", "Neck", "UpperChest"):
            canonical = muscle_frame
        elif human in FINGER_BONES and not compatible_pose and meta_aim is None:
            canonical = muscle_frame
        axis_length = 0.0
        if human.endswith("Foot"):
            axis_length = limit.length if limit and limit.length > 0 else max(0.0, self.positions[rig][1] - self.ground)
        post_q = _relative(target, muscle_frame)
        ik_post_q = quat_mul(post_q, (0.0, 1.0, 0.0, 0.0)) if human == "LeftHand" else post_q
        self.bones[human] = BoneCalibration(
            human_bone=human,
            rig_bone=rig,
            parent_human_bone=ancestor,
            pre_q=_relative(target_parent, canonical),
            post_q=post_q,
            rest_local_q=rest_local,
            tpose_local_q=_relative(target_parent, target),
            min_deg=minimum,
            max_deg=maximum,
            limit_sign=signs,
            center_deg=center,
            neutral_frame_q=_relative(target, canonical),
            parent_rest_offset_q=parent_offset,
            ancestor_offset=ancestor_offset,
            rest_local_pos=local_pos,
            axis_length=axis_length,
            ik_post_q=ik_post_q,
        )


def _fit_rig(
    rest_world_mats_unity: Mapping[str, Mat4],
    bone_map: Mapping[str, str],
    *,
    parents: dict[str, str | None],
    human_description: HumanDescription | None,
    auto_tpose: bool = True,
    aim_tolerance_deg: float | None = None,
    ground_y_unity: float | None = None,
    end_sites_unity: Mapping[str, Vec3] | None = None,
) -> HumanoidCalibration:
    """Fit longitudinal axes from joint positions, retaining bone roll and leaf orientation.

    parent_map uses rig names and may include unmapped intermediate bones. Those
    bones remain at rest locally. Without a map, use the closest mapped human ancestor.
    """
    fit = _RigFit(
        rest_world_mats_unity,
        bone_map,
        parents,
        human_description,
        auto_tpose,
        aim_tolerance_deg,
        ground_y_unity,
        end_sites_unity,
    )
    for rig in fit.inverse_map:
        fit.fit(rig)
    positions, ground, bones = fit.positions, fit.ground, fit.bones
    inverse_map, rest_world = fit.inverse_map, fit.rest_world
    hips = bone_map["Hips"]
    position = positions[hips]
    center, body_rotation = body_frame({human: positions[rig] for human, rig in bone_map.items()})
    parent = parents[hips]
    return HumanoidCalibration(
        dict(bone_map),
        inverse_map,
        bones,
        center[1] - ground if min(center[1], position[1]) > ground else 1.0,
        position,
        rest_world[hips],
        "UpperChest" in bones,
        "Neck" in bones,
        body_rotation,
        positions[parent] if parent else (0.0, 0.0, 0.0),
        rest_world[parent] if parent else _IDENTITY,
        _twist_fraction(human_description, "upper_arm_twist"),
        _twist_fraction(human_description, "lower_arm_twist"),
        _twist_fraction(human_description, "upper_leg_twist"),
        _twist_fraction(human_description, "lower_leg_twist"),
        bool(human_description and human_description.has_translation_dof),
        center,
        leg_stretch=human_description.leg_stretch if human_description else 0.05,
        arm_stretch=human_description.arm_stretch if human_description else 0.05,
    )


def _pose_geometry(
    rest: Mapping[str, Mat4],
    parents: Mapping[str, str | None],
    calib: HumanoidCalibration,
    snapshot: Mapping[str, Mat4],
    *,
    targets: list[str] | None = None,
) -> dict[str, Mat4]:
    @cache
    def world(name: str) -> Mat4:
        if name in snapshot:
            return snapshot[name]
        parent = parents.get(name)
        local = mat4_mul(mat4_inv_trs(rest[parent]), rest[name]) if parent else rest[name]
        if name in calib.rig_to_human:
            position, _, scale = decompose_trs(local)
            local = compose_trs(position, calib.bones[calib.rig_to_human[name]].tpose_local_q, scale)
        return mat4_mul(world(parent), local) if parent else local

    return {name: world(name) for name in (rest if targets is None else targets)}


def _standard_mass_chains(bind: HumanoidCalibration) -> bool:
    """Check nearest mapped ancestors, allowing unmapped helpers along each chain."""
    if not COMPLETE_BODY_BONES.issubset(bind.bones):
        return False
    for human in HUMAN_BONE_DEFAULT_MASS.keys() & bind.bones.keys():
        parent = HUMAN_BONE_PARENTS[human]
        if parent == "UpperChest" and not bind.has_upper_chest:
            parent = "Chest"
        bone = bind.bones[human]
        if bone.parent_human_bone != parent:
            return False
        if parent and not human.endswith("Toes") and hypot(*bone.ancestor_offset) <= 1e-10:
            return False
    return True


def _upright_snapshot(joints: dict[str, Vec3]) -> bool:
    """Check the authored landmarks, independently of the bind orientation."""
    hip = joints["Hips"][1]
    body = body_orientation(joints)
    head = _joint_direction(joints, "Hips", "Head")
    upright = cos(radians(15.0))
    if not (body and rotate_vector(body, (0.0, 1.0, 0.0))[1] >= upright):
        return False
    if not (head and head[1] >= upright and 1.25 * hip < joints["Head"][1] < 2.5 * hip):
        return False
    torso = ("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head")
    heights = [joints[joint][1] for joint in torso if joint in joints]
    if not all(lower < upper for lower, upper in zip(heights, heights[1:])):
        return False
    for joint in ("Shoulder", "UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot"):
        tolerance = 0.02 if joint == "Foot" else 0.05
        if not abs(joints["Left" + joint][1] - joints["Right" + joint][1]) <= tolerance * hip:
            return False
    for side in ("Left", "Right"):
        thigh = joints[side + "UpperLeg"][1]
        knee = joints[side + "LowerLeg"][1]
        ankle = joints[side + "Foot"][1]
        if not (0.8 * hip <= thigh <= 1.1 * hip and 0.0 < ankle <= 0.15 * hip):
            return False
        if not 0.3 <= (knee - ankle) / (thigh - ankle) <= 0.7:
            return False
        for lower, upper in (("Foot", "LowerLeg"), ("LowerLeg", "UpperLeg")):
            direction = _joint_direction(joints, side + lower, side + upper)
            if not (direction and direction[1] >= cos(radians(25.0))):
                return False
    return True


def _snapshot_mesh_ground(pose: Mapping[str, Mat4], bind: HumanoidCalibration, mesh_ground: float) -> float:
    """Reject a deep bind minimum only with independent frame and bilateral support evidence."""
    mapping = bind.bone_map
    hip = pose[mapping["Hips"]][1][3]
    depth = -mesh_ground
    if not (isfinite(depth) and depth > 0.25 * hip > 0.0 and _standard_mass_chains(bind)):
        return mesh_ground
    shift = abs(hip - bind.hips_rest_pos_unity[1])
    rest_up = rotate_vector(bind.body_rest_q, (0.0, 1.0, 0.0))[1]
    if not (depth > hip or shift >= 0.5 * depth or rest_up < cos(radians(45.0))):
        return mesh_ground
    joints = {
        human: cast(Vec3, tuple(row[3] for row in pose[name][:3]))
        for human, name in mapping.items() if human in HUMAN_BONE_DEFAULT_MASS
    }
    if not _upright_snapshot(joints):
        return mesh_ground
    return _supported_mesh_ground(pose, mapping, mesh_ground)


def _above_both_knees(rest: Mapping[str, Mat4], bind: HumanoidCalibration, mesh_ground: float) -> bool:
    """Discard a partial mesh minimum only for an upright body with plausible legs."""

    def height(joint: str) -> float:
        return rest[bind.bone_map[joint]][1][3]

    hip = bind.hips_rest_pos_unity[1]
    if not height("Head") > hip > 0.0 or rotate_vector(bind.body_rest_q, (0.0, 1.0, 0.0))[1] < cos(radians(15.0)):
        return False
    knees = []
    for side in ("Left", "Right"):
        ankle = height(side + "Foot")
        knee = height(side + "LowerLeg")
        if not (0.0 < ankle <= 0.15 * hip and ankle < knee < min(hip, height(side + "UpperLeg"), mesh_ground)):
            return False
        if not 0.3 <= (knee - ankle) / (hip - ankle) <= 0.7:
            return False
        toes = side + "Toes"
        if toes in bind.bones and not 0.0 <= height(toes) < ankle:
            return False
        knees.append(knee)
    return abs(knees[0] - knees[1]) <= 0.1 * hip


def _plausible_mesh_origin(rest: Mapping[str, Mat4], bone_map: Mapping[str, str], mesh_ground: float) -> bool:
    """Check stature at zero and reject mesh depths exceeding a positive toe clearance."""
    hip = rest[bone_map["Hips"]][1][3]
    if not 0.0 < 1.25 * hip < rest[bone_map["Head"]][1][3] < 2.5 * hip:
        return False
    for side in ("Left", "Right"):
        ankle = rest[bone_map[side + "Foot"]][1][3]
        if not 0.0 < ankle <= 0.18 * hip:
            return False
        toes = bone_map.get(side + "Toes")
        if toes is not None:
            toe = rest[toes][1][3]
            if not -0.02 * hip <= toe <= min(ankle, 0.10 * hip) or 0.0 < toe < -mesh_ground:
                return False
    return True


def _virtual_body_reference(
    rest: Mapping[str, Mat4], parents: Mapping[str, str | None], bind: HumanoidCalibration, *, measure_scale: bool
) -> tuple[Quat, float | None]:
    """Share one virtual pose between the shoulder frame and the stricter origin-scale estimate."""
    connected = {"Hips"}
    for human, bone in bind.bones.items():
        if bone.parent_human_bone in connected:
            connected.add(human)
    if not REQUIRED_HUMAN_BONES.issubset(connected):
        return bind.body_rest_q, None

    original = {human: cast(Vec3, tuple(row[3] for row in rest[bind.bone_map[human]][:3])) for human in _BODY_LANDMARKS}
    if body_orientation(original) is None:
        return bind.body_rest_q, None

    names = HUMAN_BONE_DEFAULT_MASS if measure_scale else _BODY_LANDMARKS
    targets = [bind.bone_map[human] for human in names if human in bind.bone_map]
    pose = _pose_geometry(rest, parents, bind, {}, targets=targets)
    joints = {bind.rig_to_human[name]: cast(Vec3, tuple(row[3] for row in matrix[:3])) for name, matrix in pose.items()}
    rotation = body_orientation(joints)
    if rotation is None:
        return bind.body_rest_q, None
    rotation = rotation if abs(quat_dot(rotation, bind.body_rest_q)) < 1.0 - 1e-10 else bind.body_rest_q
    if measure_scale and joints["Head"][1] > joints["Hips"][1]:
        height = body_frame(joints)[0][1]
        if isfinite(height) and 0.0 < height < joints["Head"][1]:
            return rotation, height
    return rotation, None


def _scale_center_y(
    rest: Mapping[str, Mat4], parents: Mapping[str, str | None], bind: HumanoidCalibration, *, anatomical_arms: bool
) -> float:
    """Measure a bilateral A-pose without baking the virtual arm cone into HumanScale."""
    targets = []
    for side in ("Left", "Right"):
        arm = bind.bones[side + "UpperArm"]
        elbow = bind.bone_map[side + "LowerArm"]
        unchanged = abs(quat_dot(arm.rest_local_q, arm.tpose_local_q)) >= 1.0 - 1e-10
        if unchanged or rest[elbow][1][3] >= rest[arm.rig_bone][1][3]:
            return bind.body_rest_pos[1]
        targets.extend((elbow, bind.bone_map[side + "Hand"]))
    neutral = {} if anatomical_arms else _pose_geometry(rest, parents, bind, {}, targets=targets)
    joints = {
        human: cast(Vec3, tuple(row[3] for row in neutral.get(name, rest[name])[:3]))
        for human, name in bind.bone_map.items()
    }
    if anatomical_arms:
        for side in ("Left", "Right"):
            upper, elbow, hand = side + "UpperArm", side + "LowerArm", side + "Hand"
            if bind.bones[elbow].parent_human_bone != upper or bind.bones[hand].parent_human_bone != elbow:
                return bind.body_rest_pos[1]
            for joint in (elbow, hand):
                lateral, _, depth = joints[joint]
                joints[joint] = lateral, joints[upper][1], depth
    return body_frame(joints)[0][1]


def estimate_tpose_world_mats_unity(
    rest_world_mats_unity: Mapping[str, Mat4],
    bone_map: Mapping[str, str],
    *,
    parent_map: Mapping[str, str | None] | None = None,
    human_description: HumanDescription | None = None,
    aim_tolerance_deg: float | None = None,
) -> dict[str, Mat4]:
    """Compose estimated T-pose locals; an explicit tolerance overrides anatomical arm fitting."""
    parents = _parents(bone_map, parent_map)
    if not (human_description and human_description.skeleton):
        align_q = rest_upright_alignment(rest_world_mats_unity, bone_map)
        if align_q is not None:
            rest_world_mats_unity = _rotate_rest(rest_world_mats_unity, align_q)
    fitted = _fit_rig(
        rest_world_mats_unity,
        bone_map,
        parents=parents,
        human_description=human_description,
        aim_tolerance_deg=aim_tolerance_deg,
    )
    return _pose_geometry(rest_world_mats_unity, parents, fitted, {})


def _set_tpose_local(bone: BoneCalibration, local: Mat4) -> None:
    position, bone.tpose_local_q, _ = decompose_trs(local)
    moved = hypot(*(a - b for a, b in zip(position, bone.rest_local_pos, strict=True))) > 1e-7
    bone.tpose_local_pos = position if moved else None


def _restore_hips_anchor(
    bind: HumanoidCalibration,
    rest: Mapping[str, Mat4],
    aligned_rest: Mapping[str, Mat4],
    parents: Mapping[str, str | None],
) -> None:
    """Keep the upright reference relative to the actual, unposed rig parent."""
    hips = bind.bone_map["Hips"]
    parent = parents.get(hips)
    bind.hips_tpose_q = bind.hips_rest_rot_unity
    bind.hips_rest_pos_unity, bind.hips_rest_rot_unity, _ = decompose_trs(rest[hips])
    if parent is not None:
        bind.hips_parent_pos, bind.hips_parent_q, _ = decompose_trs(rest[parent])
        inverse = mat4_inv_trs(rest[parent])
        actual_local = mat4_mul(inverse, rest[hips])
        tpose_local = mat4_mul(inverse, aligned_rest[hips])
    else:
        bind.hips_parent_pos, bind.hips_parent_q = (0.0, 0.0, 0.0), _IDENTITY
        actual_local, tpose_local = rest[hips], aligned_rest[hips]
    bone = bind.bones["Hips"]
    bone.rest_local_pos, bone.rest_local_q, _ = decompose_trs(actual_local)
    _set_tpose_local(bone, tpose_local)


def calibrate_humanoid_rig(
    rest_world_mats_unity: Mapping[str, Mat4],
    bone_map: Mapping[str, str],
    *,
    parent_map: Mapping[str, str | None] | None = None,
    human_description: HumanDescription | None = None,
    auto_tpose: bool = True,
    tpose_world_mats_unity: Mapping[str, Mat4] | None = None,
    ground_y_unity: float | None = None,
    mesh_ground_y_unity: float | None = None,
    mesh_origin_y_unity: float | None = None,
    end_sites_unity: Mapping[str, Vec3] | None = None,
) -> HumanoidCalibration:
    """Fit excursion axes in virtual pose space, optionally using bind-world leaf tip positions.

    Pass vertex minima as mesh_ground_y_unity, never as authored ground_y_unity.
    A corroborated zero mesh origin supports virtual scale only, not foot fitting.
    Avatar foot heights and explicit ground retain precedence over mesh evidence.
    """
    rest = rest_world_mats_unity
    parents = _parents(bone_map, parent_map)
    align_q = None
    if tpose_world_mats_unity is None and not (human_description and human_description.skeleton):
        align_q = rest_upright_alignment(rest, bone_map)
        if align_q is not None:
            rest = _rotate_rest(rest, align_q)
            if end_sites_unity is not None:
                end_sites_unity = {name: rotate_vector(align_q, tip) for name, tip in end_sites_unity.items()}
    estimate_scale = False
    snapshot_mesh_ground = None
    if ground_y_unity is None and mesh_ground_y_unity is not None:
        ground_y_unity = mesh_ground_y_unity
        if (
            (human_description is None or human_description == HumanDescription())
            and REQUIRED_HUMAN_BONES.issubset(bone_map)
        ):
            if tpose_world_mats_unity is None:
                estimate_scale = True
                ground_y_unity = _supported_mesh_ground(rest, bone_map, mesh_ground_y_unity)
            elif all(name in tpose_world_mats_unity for name in bone_map.values()):
                snapshot_mesh_ground = mesh_ground_y_unity
    bind = _fit_rig(
        rest,
        bone_map,
        parents=parents,
        human_description=human_description,
        auto_tpose=auto_tpose,
        aim_tolerance_deg=_DEFAULT_AIM_TOLERANCE_DEG if tpose_world_mats_unity is not None else None,
        ground_y_unity=ground_y_unity,
        end_sites_unity=end_sites_unity,
    )
    reference_height = None
    repair_feet = False
    if auto_tpose and human_description is None and tpose_world_mats_unity is None:
        measure_scale = False
        if estimate_scale and ground_y_unity is not None and isfinite(ground_y_unity) and _standard_mass_chains(bind):
            if ground_y_unity == 0.0:
                measure_scale = all(
                    0.0 < bind.bones[foot].axis_length < bind.hips_rest_pos_unity[1]
                    for foot in ("LeftFoot", "RightFoot")
                )
            else:
                repair_feet = _above_both_knees(rest, bind, ground_y_unity)
                measure_scale = repair_feet or (
                    mesh_origin_y_unity == 0.0 and _plausible_mesh_origin(rest, bone_map, ground_y_unity)
                )
        bind.body_rest_q, reference_height = _virtual_body_reference(rest, parents, bind, measure_scale=measure_scale)
    if reference_height is not None:
        bind.human_scale = reference_height
        if repair_feet:
            for foot in ("LeftFoot", "RightFoot"):
                bind.bones[foot].axis_length = rest[bone_map[foot]][1][3]
    elif estimate_scale and ground_y_unity is not None:
        height = bind.body_rest_pos[1]
        if auto_tpose:
            height = _scale_center_y(rest, parents, bind, anatomical_arms=human_description is None)
        if min(height, bind.hips_rest_pos_unity[1]) > ground_y_unity and all(
            bind.bones[foot].axis_length > 0.0 for foot in ("LeftFoot", "RightFoot")
        ):
            bind.human_scale = height - ground_y_unity
    if align_q is not None:
        _restore_hips_anchor(bind, rest_world_mats_unity, rest, parents)
    if not tpose_world_mats_unity:
        return bind
    pose = _pose_geometry(rest, parents, bind, tpose_world_mats_unity)
    if snapshot_mesh_ground is not None:
        ground_y_unity = _snapshot_mesh_ground(pose, bind, snapshot_mesh_ground)
    fitted = _fit_rig(
        pose,
        bone_map,
        parents=parents,
        human_description=human_description,
        auto_tpose=False,
        ground_y_unity=ground_y_unity,
    )
    bind.body_rest_pos, bind.body_rest_q = fitted.body_rest_pos, fitted.body_rest_q
    bind.human_scale, bind.hips_tpose_q = fitted.human_scale, fitted.hips_rest_rot_unity
    for human, bone in bind.bones.items():
        name = bone.rig_bone
        parent = parents.get(name)
        effective_parent = rest[parent] if parent else None
        if parent and bone.parent_human_bone:
            ancestor = bone_map[bone.parent_human_bone]
            effective_parent = mat4_mul(pose[ancestor], mat4_mul(mat4_inv_trs(rest[ancestor]), rest[parent]))
        local = mat4_mul(mat4_inv_trs(effective_parent), pose[name]) if effective_parent else pose[name]
        _set_tpose_local(bone, local)
        reference = fitted.bones[human]
        bone.post_q = reference.post_q
        bone.neutral_frame_q = reference.neutral_frame_q
        bone.pre_q = quat_mul(bone.tpose_local_q, bone.neutral_frame_q)
        bone.ik_post_q = reference.ik_post_q
        bone.axis_length = reference.axis_length
    return bind
