# SPDX-License-Identifier: GPL-3.0-or-later
"""Virtual upright references retain actual rig-space Hips anchors."""

from math import dist
import unittest
from unittest.mock import patch

import _core_import  # noqa: F401
from test_h9_rest_basis import skeletons

from dotanim.core.humanoid import (
    IK_GOALS,
    HumanDescription,
    SkeletonBonePose,
    calibrate_humanoid_rig,
    calibration,
    estimate_tpose_world_mats_unity,
    get_ik_goal_tq,
    posed_humanoid_world,
    rest_upright_alignment,
    solve_humanoid_frame_forward,
    solve_humanoid_frame_inverse,
)
from dotanim.core.humanoid.calibration import rotate_vector
from dotanim.core.math_utils import (
    compose_trs,
    decompose_trs,
    mat4_inv_trs,
    mat4_mul,
    quat_mul,
    unity_euler_to_quat,
)

ZERO = (0.0, 0.0, 0.0)
UNIT = (1.0, 1.0, 1.0)
IDENTITY = (1.0, 0.0, 0.0, 0.0)
EPS = 1e-10


def rotated(rest, rotation):
    matrix = compose_trs(ZERO, rotation, UNIT)
    return {name: mat4_mul(matrix, bone) for name, bone in rest.items()}


class RestUpright(unittest.TestCase):
    def setUp(self):
        _, self.neutral, self.mapping = skeletons(0, 0)

    def assert_rotation(self, actual, expected, message=None):
        opposite = tuple(-value for value in expected)
        self.assertLess(min(dist(actual, expected), dist(actual, opposite)), EPS, message)

    def assert_transform(self, actual, expected, message=None):
        self.assertLess(dist(actual[0], expected[0]), EPS, message)
        self.assert_rotation(actual[1], expected[1], message)

    def test_upright_guard_preserves_calibration_exactly(self):
        for tilt in (0, -8, 15, 40):
            for angles in ((tilt, 0, 0), (0, 0, tilt)):
                with self.subTest(angles=angles):
                    rest = rotated(self.neutral, unity_euler_to_quat(*angles))
                    self.assertIsNone(rest_upright_alignment(rest, self.mapping))
                    with patch.object(calibration, "rest_upright_alignment", return_value=None):
                        baseline = calibrate_humanoid_rig(rest, self.mapping, mesh_ground_y_unity=0.0)
                    self.assertEqual(calibrate_humanoid_rig(rest, self.mapping, mesh_ground_y_unity=0.0), baseline)

    def test_missing_and_degenerate_landmarks(self):
        rest = rotated(self.neutral, unity_euler_to_quat(-90, 0, 0))
        for name in ("Hips", "LeftUpperLeg", "RightUpperLeg", "LeftUpperArm", "RightUpperArm"):
            missing = self.mapping.copy()
            del missing[name]
            self.assertIsNone(rest_upright_alignment(rest, missing))
            self.assertIsNone(rest_upright_alignment({key: rest[key] for key in missing}, self.mapping))
        for side in ("Left", "Right"):
            rest[side + "UpperArm"] = rest[side + "UpperLeg"]
        self.assertIsNone(rest_upright_alignment(rest, self.mapping))

    def test_diagonal_up_cannot_be_corrected_by_an_axis_swap(self):
        rest = rotated(self.neutral, unity_euler_to_quat(45, 0, 35))
        self.assertIsNone(rest_upright_alignment(rest, self.mapping))

    def test_all_cube_orientations_preserve_upright_headings(self):
        for pitch, roll in ((0, 0), (90, 0), (-90, 0), (180, 0), (0, 90), (0, -90)):
            for yaw in (0, 90, 180, 270):
                with self.subTest(pitch=pitch, roll=roll, yaw=yaw):
                    rotation = quat_mul(unity_euler_to_quat(pitch, 0, roll), unity_euler_to_quat(0, yaw, 0))
                    alignment = rest_upright_alignment(rotated(self.neutral, rotation), self.mapping)
                    if pitch == roll == 0:
                        self.assertIsNone(alignment)
                    else:
                        self.assertGreaterEqual(alignment[0], 0.0)
                        self.assert_rotation(quat_mul(alignment, rotation), IDENTITY)

    def test_upright_reference_and_local_frames(self):
        for pitch, roll, slouch in ((-90, 0, 0), (90, 0, 0), (0, 90, 0), (0, -90, 0), (180, 0, 0), (-90, 0, 4)):
            with self.subTest(pitch=pitch, roll=roll, slouch=slouch):
                tilt = unity_euler_to_quat(slouch, 0, 0)
                basis = unity_euler_to_quat(pitch, 0, roll)
                reference = rotated(self.neutral, tilt)
                rest = rotated(reference, basis)
                tips = {"LeftHand": rotate_vector(tilt, (-0.85, 1.48, 0.03))}
                actual = calibrate_humanoid_rig(
                    rest, self.mapping, mesh_ground_y_unity=0.0,
                    end_sites_unity={name: rotate_vector(basis, tip) for name, tip in tips.items()},
                )
                expected = calibrate_humanoid_rig(reference, self.mapping, mesh_ground_y_unity=0.0, end_sites_unity=tips)
                self.assertLess(abs(actual.human_scale - expected.human_scale), EPS)
                self.assert_rotation(actual.body_rest_q, expected.body_rest_q)
                self.assertLess(dist(actual.body_rest_pos, expected.body_rest_pos), EPS)
                for name, bone in expected.bones.items():
                    if name == "Hips":
                        continue
                    observed = actual.bones[name]
                    for field in ("pre_q", "post_q", "tpose_local_q", "neutral_frame_q", "ik_post_q",
                                  "rest_local_q", "parent_rest_offset_q"):
                        self.assert_rotation(getattr(observed, field), getattr(bone, field), (name, field))
                    self.assertLess(dist(observed.rest_local_pos, bone.rest_local_pos), EPS, name)
                    self.assertLess(dist(observed.ancestor_offset, bone.ancestor_offset), EPS, name)
                    self.assertLess(abs(observed.axis_length - bone.axis_length), EPS, name)
                pose = estimate_tpose_world_mats_unity(rest, self.mapping)
                for name, matrix in estimate_tpose_world_mats_unity(reference, self.mapping).items():
                    for row, target in zip(pose[name], matrix, strict=True):
                        self.assertLess(dist(row, target), EPS, name)

    def test_explicit_references_take_precedence(self):
        rest = rotated(self.neutral, unity_euler_to_quat(-90, 0, 0))
        snapshot_q = unity_euler_to_quat(20, 0, 0)
        snapshot = rotated(self.neutral, snapshot_q)
        description = HumanDescription(skeleton={"Hips": SkeletonBonePose("Hips", (0, 1, 0), IDENTITY, UNIT)})
        with patch.object(calibration, "rest_upright_alignment", side_effect=AssertionError("explicit reference")):
            manual = calibrate_humanoid_rig(rest, self.mapping, tpose_world_mats_unity=snapshot)
            avatar = calibrate_humanoid_rig(rest, self.mapping, human_description=description)
            pose = estimate_tpose_world_mats_unity(rest, self.mapping, human_description=description)
        self.assert_rotation(manual.hips_tpose_q, snapshot_q)
        self.assert_rotation(manual.body_rest_q, snapshot_q)
        self.assertIsNone(avatar.hips_tpose_q)
        self.assert_rotation(avatar.body_rest_q, unity_euler_to_quat(-90, 0, 0))
        self.assertLess(dist(decompose_trs(pose["Hips"])[0], (0, 0, -1)), EPS)

    def test_roundtrip_standing_flat_and_rootless_with_optional_parent(self):
        flat = unity_euler_to_quat(-90, 0, 0)
        target = calibrate_humanoid_rig(self.neutral, self.mapping, ground_y_unity=0.0)
        for parent in (None, "Root"):
            rest = rotated(self.neutral, flat)
            if parent:
                rest[parent] = compose_trs((0.1, 0.2, -0.3), unity_euler_to_quat(25, 12, 0), UNIT)
            source = calibrate_humanoid_rig(rest, self.mapping, parent_map={"Hips": parent}, ground_y_unity=0.0)
            hips = source.bones["Hips"]
            rootless = solve_humanoid_frame_forward({}, None, None, source)
            self.assert_transform(rootless["Hips"], (hips.tpose_local_pos, hips.tpose_local_q))
            self.assert_transform(posed_humanoid_world(rootless, source)["Hips"], ((0, 1, 0), IDENTITY))
            for standing in (True, False):
                with self.subTest(parent=parent, standing=standing):
                    pose = {name: (None, bone.rest_local_q) for name, bone in source.bones.items()}
                    if standing:
                        world = compose_trs((0, 1, 2), IDENTITY, UNIT)
                        local = mat4_mul(mat4_inv_trs(rest[parent]), world) if parent else world
                        pose["Hips"] = decompose_trs(local)[:2]
                    expected = posed_humanoid_world(pose, source)
                    self.assert_transform(expected["Hips"], ((0, 1, 2), IDENTITY) if standing else ((0, 0, -1), flat))
                    channels = solve_humanoid_frame_inverse(pose, source)
                    _, root_t, root_q = channels
                    self.assert_rotation(root_q, IDENTITY if standing else flat)
                    if standing:
                        self.assertAlmostEqual(root_t[1], 1.0, delta=EPS)
                    body = (tuple(v * source.human_scale for v in root_t), root_q)
                    for rig in (target, source):
                        actual = posed_humanoid_world(solve_humanoid_frame_forward(*channels, rig), rig)
                        for name, transform in expected.items():
                            self.assert_transform(actual[name], transform, name)
                        for name in IK_GOALS:
                            a, b = source.bones[name], rig.bones[name]
                            goal = get_ik_goal_tq(expected[name], body, source.human_scale, a.ik_post_q, a.axis_length)
                            decoded = get_ik_goal_tq(actual[name], body, rig.human_scale, b.ik_post_q, b.axis_length)
                            self.assert_transform(decoded, goal, name)
