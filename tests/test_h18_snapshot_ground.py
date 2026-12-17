# SPDX-License-Identifier: GPL-3.0-or-later
"""Manual snapshot ground must be supported in the snapshot's own frame."""

import unittest
from copy import deepcopy
from math import cos, radians, sin

from test_h11_partial import set_height
from test_h11_reference_scale import calibrate, skeleton

from dotanim.core.humanoid import HumanDescription, HumanLimit
from dotanim.core.math_utils import compose_trs, mat4_mul


def transform(world, units=1.0, shift=0.0, pitch=0.0):
    half = radians(pitch) / 2
    offset = (0, units * (shift + 1 - cos(2 * half)), -units * sin(2 * half))
    frame = compose_trs(offset, (cos(half), sin(half), 0, 0), (1, 1, 1))
    return {name: mat4_mul(frame, matrix) for name, matrix in world.items()}


class SnapshotGround(unittest.TestCase):
    def test_shift_tilt_and_detached_mesh_use_snapshot_origin(self):
        for shift, pitch, minimum in ((-0.38, 0, -0.4), (0, 90, -0.4), (0, 0, -12)):
            for units in (0.1, 1.0, 100.0):
                with self.subTest(shift=shift, pitch=pitch, units=units):
                    pose, mapping, parents = skeleton((0, 0), units=units, upper_chest=units != 1.0)
                    rig = transform(pose, units, shift, pitch), mapping, parents
                    pose.pop("helper")
                    options = dict(tpose_world_mats_unity=pose, auto_tpose=False, human_description=HumanDescription())
                    before = deepcopy((rig, options))
                    fit = calibrate(rig, minimum * units, **options)
                    self.assertEqual((rig, options), before)
                    self.assertAlmostEqual(fit.human_scale, fit.body_rest_pos[1])
                    for side in ("Left", "Right"):
                        self.assertAlmostEqual(fit.bones[side + "Foot"].axis_length / units, 0.12)
                    self.assertEqual(fit, calibrate(rig, None, ground_y_unity=0.0, **options))

    def test_authored_rotation_and_axes_survive(self):
        rig = skeleton((0, 0))
        pose = rig[0].copy()
        hand = rig[1]["LeftHand"]
        roll = (cos(0.3), sin(0.3), 0, 0)
        pose[hand] = mat4_mul(pose[hand], compose_trs((0, 0, 0), roll, (1, 1, 1)))
        fit = calibrate(rig, -2.0, tpose_world_mats_unity=pose)
        raw = calibrate(rig, None, ground_y_unity=-2.0, tpose_world_mats_unity=pose)
        self.assertAlmostEqual(fit.bones["LeftHand"].tpose_local_q[1], roll[1])
        self.assertAlmostEqual(fit.human_scale, fit.body_rest_pos[1])
        raw.human_scale = fit.human_scale
        for foot in ("LeftFoot", "RightFoot"):
            raw.bones[foot].axis_length = fit.bones[foot].axis_length
        self.assertEqual(fit, raw)

    def assert_retained(self, rig, pose, mesh=-2.0, **options):
        options["tpose_world_mats_unity"] = pose
        expected = calibrate(rig, None, ground_y_unity=mesh, **options)
        self.assertEqual(calibrate(rig, mesh, **options), expected)

    def test_explicit_metadata_and_missing_mesh(self):
        rig = skeleton((0, 0))
        pose = rig[0]
        for ground in (-0.6, 0.0, 0.02):
            options = dict(ground_y_unity=ground, tpose_world_mats_unity=pose)
            self.assertEqual(calibrate(rig, -2.0, **options), calibrate(rig, None, **options))
        self.assert_retained(rig, pose, human_description=HumanDescription(arm_stretch=0.2))
        avatar = HumanDescription(limits={"LeftFoot": HumanLimit(length=0.16), "RightFoot": HumanLimit(length=0.18)})
        fit = calibrate(rig, -2.0, human_description=avatar, ground_y_unity=0.0, tpose_world_mats_unity=pose)
        self.assertEqual(fit, calibrate(rig, -2.0, human_description=avatar, tpose_world_mats_unity=pose))
        self.assertAlmostEqual(fit.human_scale, fit.body_rest_pos[1] + 0.06)
        self.assertEqual((fit.bones["LeftFoot"].axis_length, fit.bones["RightFoot"].axis_length), (0.16, 0.18))
        fallback = calibrate(rig, None, tpose_world_mats_unity=pose)
        self.assertAlmostEqual(fallback.human_scale, fallback.body_rest_pos[1] - 0.03)

    def test_requires_severe_depth_and_independent_frame_change(self):
        pose, mapping, parents = skeleton((0, 0))
        for shift, pitch, mesh in (
            (-0.5, 0, 0.06), (-0.5, 0, -0.25), (0, 90, -0.1), (0, 0, -1.0),
            (0, 0, -0.4), (-0.04, 0, -0.4), (0, 20, -0.4), (0, 0, -float("inf")),
        ):
            with self.subTest(shift=shift, pitch=pitch, mesh=mesh):
                rig = transform(pose, shift=shift, pitch=pitch), mapping, parents
                self.assert_retained(rig, pose, mesh)

    def test_requires_all_mapped_bones_and_standard_chains(self):
        rig = skeleton((0, 0))
        rig[1]["Jaw"] = "jaw"
        rig[0]["jaw"] = compose_trs((0, 1.73, 0.05), (1, 0, 0, 0), (1, 1, 1))
        self.assert_retained(rig, {name: matrix for name, matrix in rig[0].items() if name != "jaw"})
        for missing in ("LeftToes", "RightToes", "Chest", "LeftShoulder", "RightHand"):
            with self.subTest(missing=missing):
                rig = skeleton((0, 0))
                partial = rig[0].copy()
                del partial[rig[1][missing]]
                self.assert_retained(rig, partial)
                del rig[1][missing]
                self.assert_retained(rig, rig[0])
        rig = skeleton((0, 0))
        rig[2][rig[1]["LeftFoot"]] = rig[1]["RightLowerLeg"]
        self.assert_retained(rig, rig[0])

    def test_upright_head_body_and_legs_with_low_toes(self):
        rig = skeleton((0, 0))
        self.assert_retained(rig, transform(rig[0], shift=0.2))
        self.assert_retained(rig, transform(rig[0], pitch=35))
        for joint in ("Head", "UpperArm", "LowerLeg"):
            with self.subTest(tilted=joint):
                pose = rig[0].copy()
                for name, matrix in rig[0].items():
                    if name.endswith(joint):
                        pose[name] = mat4_mul(compose_trs((0, 0, 0.4), (1, 0, 0, 0), (1, 1, 1)), matrix)
                self.assert_retained(rig, pose)

    def test_snapshot_proportions_symmetry_and_toe_clearance(self):
        rig = skeleton((0, 0))
        for joint, height in (("UpperLeg", 0.65), ("LowerLeg", 0.23), ("Foot", 0.21)):
            with self.subTest(disproportionate=joint):
                snapshot = skeleton((0, 0))
                for side in ("Left", "Right"):
                    set_height(snapshot, side + joint, height)
                self.assert_retained(rig, snapshot[0])
        for joint, height in (
            ("Head", 1.1), ("Head", 2.7), ("Chest", 1.9), ("RightUpperLeg", 0.82), ("LeftLowerLeg", 0.38),
            ("RightFoot", 0.15), ("LeftToes", -0.01), ("RightToes", 0.05), ("LeftHand", 1.1),
        ):
            with self.subTest(joint=joint, height=height):
                snapshot = skeleton((0, 0))
                set_height(snapshot, joint, height)
                self.assert_retained(rig, snapshot[0])
