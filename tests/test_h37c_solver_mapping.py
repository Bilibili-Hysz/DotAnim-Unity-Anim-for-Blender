# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""H37-C calibration, inverse and mapping regressions."""

from math import atan2, degrees, dist, hypot
import unittest

from test_h11_reference_scale import IDENTITY, reference_height, skeleton
from test_limb_projection import limb, rotation

from dotanim.core.humanoid import (
    HumanDescription, SkeletonBonePose, calibrate_humanoid_rig, posed_humanoid_world,
    resolve_effective_limb_rotations, solve_humanoid_frame_forward, solve_humanoid_frame_inverse,
)
from dotanim.core.humanoid.bone_mapper import auto_map_humanoid_bones
from dotanim.core.humanoid.calibration import rest_upright_alignment, rotate_vector
from dotanim.core.humanoid.muscle_solver import (
    dof_angles_to_muscle_quat, folded_muscle_sources, muscle_fold_target, muscle_quat_to_dof_angles,
    prepare_humanoid_inverse,
)
from dotanim.core.math_utils import compose_trs, mat4_mul, quat_conjugate, quat_mul, quat_normalize

UNIT = (1.0, 1.0, 1.0)


def rotated(rest, q):
    matrix = compose_trs((0, 0, 0), q, UNIT)
    return {name: mat4_mul(matrix, value) for name, value in rest.items()}


def error_deg(first, second=IDENTITY):
    w, x, y, z = quat_mul(quat_conjugate(first), second)
    return degrees(2 * atan2(hypot(x, y, z), abs(w)))


class ReferencePose(unittest.TestCase):
    def test_upright_headings(self):
        inputs = {"Left Arm Twist In-Out": 0.3, "Left Arm Down-Up": -0.4, "Left Forearm Stretch": 0.5}
        for slope in (0, -1):
            rest, mapping, _ = skeleton((slope, slope))
            # Use direct anatomical parents for identity local rest rotations.
            original = calibrate_humanoid_rig(rest, mapping)
            reference = solve_humanoid_frame_forward(inputs, None, None, original)
            wrist = posed_humanoid_world(reference, original)["LeftHand"][0]
            for yaw in (0, 90, 180, 270):
                with self.subTest(slope=slope, yaw=yaw):
                    heading = rotation(1, yaw)
                    matrices = rotated(rest, heading)
                    self.assertIsNone(rest_upright_alignment(matrices, mapping))
                    fit = calibrate_humanoid_rig(matrices, mapping)
                    self.assertLess(error_deg(fit.body_rest_q, heading), 1e-10)
                    pose = solve_humanoid_frame_forward(inputs, None, None, fit)
                    for joint in ("LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand"):
                        q = fit.bones[joint].tpose_local_q
                        if slope == 0:
                            self.assertEqual(error_deg(q), 0.0)
                        self.assertLess(error_deg(q, original.bones[joint].tpose_local_q), 1e-10)
                        name = mapping[joint]
                        self.assertLess(error_deg(pose[name][1], reference[name][1]), 1e-10)
                    actual = posed_humanoid_world(pose, fit)["LeftHand"][0]
                    self.assertLess(dist(actual, rotate_vector(heading, wrist)), 1e-10)
                    encoded = solve_humanoid_frame_inverse(pose, fit)[0]
                    for channel, value in inputs.items():
                        self.assertAlmostEqual(encoded[channel], value, places=12)

    def test_compatible_avatar_local_rotations(self):
        rest, mapping, _ = skeleton((0, 0))
        base = calibrate_humanoid_rig(rest, mapping)
        for joint, axis in (("LeftHand", 0), ("LeftFoot", 1), ("LeftLowerArm", 0), ("Neck", 2), ("Head", 1)):
            with self.subTest(joint=joint):
                authored = rotation(axis, 50)
                records = {
                    bone.rig_bone: SkeletonBonePose(
                        bone.rig_bone, bone.rest_local_pos, authored if name == joint else bone.rest_local_q,
                        UNIT, mapping.get(bone.parent_human_bone),
                    ) for name, bone in base.bones.items()
                }
                fit = calibrate_humanoid_rig(rest, mapping, human_description=HumanDescription(skeleton=records))
                self.assertLess(error_deg(fit.bones[joint].tpose_local_q, authored), 1e-10)

    def test_tiny_rotated_and_manual_scale(self):
        for units in (1, 0.01, 1e-5, 1e-6):
            with self.subTest(units=units):
                rest, mapping, parents = skeleton((0, 0), units=units)
                flat = rotated(rest, rotation(0, 90))
                alignment = rest_upright_alignment(flat, mapping)
                self.assertIsNotNone(alignment)
                self.assertLess(error_deg(alignment, rotation(0, -90)), 1e-10)
                for matrices, options in ((flat, {"mesh_ground_y_unity": 0}), (rest, {"ground_y_unity": 0}),
                                          (rest, {"mesh_ground_y_unity": 0, "tpose_world_mats_unity": rest})):
                    fit = calibrate_humanoid_rig(matrices, mapping, parent_map=parents, **options)
                    self.assertAlmostEqual(fit.human_scale / units, reference_height((0, 0)), places=11)


class Solver(unittest.TestCase):
    def test_spine_only_unity_degrees(self):
        rest, mapping, _ = skeleton((0, 0), upper_chest=False)
        self.assertEqual(muscle_fold_target("UpperChest", mapping), "Chest")
        del mapping["Chest"]
        fit = calibrate_humanoid_rig(rest, mapping)
        self.assertEqual(folded_muscle_sources("Spine", fit.bones), ("Chest", "UpperChest"))
        for axis in ("Front-Back", "Left-Right", "Twist Left-Right"):
            for sources, angle in ((["Chest"], 40), (["UpperChest"], 20), (["Spine", "Chest", "UpperChest"], 100)):
                with self.subTest(axis=axis, sources=sources):
                    inputs = {name + " " + axis: 1 for name in sources}
                    for clamp in (False, True):
                        pose = solve_humanoid_frame_forward(inputs, None, None, fit, clamp_to_limits=clamp)
                        expected = min(angle, 40) if clamp else angle
                        self.assertAlmostEqual(error_deg(pose[mapping["Spine"]][1]), expected)
                        values = solve_humanoid_frame_inverse(pose, fit)[0]
                        self.assertAlmostEqual(values["Spine " + axis], expected / 40)

    def test_straight_elbow_split(self):
        for side in ("Left", "Right"):
            for share in (0.0, 0.25, 0.5, 0.75):
                with self.subTest(side=side, share=share):
                    fit, (_, lower, hand) = limb(side, "Arm", 0.0, share)
                    inputs = {side + " Arm Twist In-Out": 0.6, side + " Forearm Twist In-Out": -0.2,
                              side + " Forearm Stretch": 1.0}
                    pose = solve_humanoid_frame_forward(inputs, None, None, fit)
                    world = {name: q for name, (_, q) in posed_humanoid_world(pose, fit).items()}
                    effective = resolve_effective_limb_rotations(fit, world)
                    self.assertLess(error_deg(world[lower], effective[lower]), 1e-6)
                    for result in (solve_humanoid_frame_inverse(pose, fit),
                                   prepare_humanoid_inverse(fit, continuous=True)(pose)):
                        for name, value in inputs.items():
                            self.assertAlmostEqual(result[0][name], value, places=10)
                        decoded = posed_humanoid_world(solve_humanoid_frame_forward(*result, fit), fit)
                        for joint in (lower, hand):
                            self.assertLess(error_deg(world[joint], decoded[joint][1]), 1e-6)

    def test_serial_helper_only_contributes_axial_rotation(self):
        fit, (_, lower, hand) = limb("Left", "Arm", 0.5, 0.5)
        offset = rotation(1, 45)
        fit.bones[hand].parent_rest_offset_q = offset
        primary = rotation(1, 30)
        for axis in (0, 2):
            helper = quat_mul(primary, quat_mul(rotation(axis, 60), offset))
            effective = resolve_effective_limb_rotations(fit, {lower: primary}, serial_helpers_unity={lower: helper})
            expected = quat_mul(primary, rotation(0, 60)) if axis == 0 else primary
            self.assertLess(error_deg(effective[lower], expected), 1e-12)

    def test_radial_swing_limit(self):
        for raw in ((0, 0, 2, 1), (1e-6, 0, 1, 0.01), (0, 0, -1, 2)):
            q = quat_normalize(raw)
            decoded = dof_angles_to_muscle_quat(*muscle_quat_to_dof_angles(q))
            self.assertLess(error_deg(q, decoded), 0.2)
            self.assertAlmostEqual(q[2] / q[3], decoded[2] / decoded[3], places=10)
        for angles in ((15, 170, 0), (30, 102, -136), (-90, 0, 170)):
            self.assertLess(dist(angles, muscle_quat_to_dof_angles(dof_angles_to_muscle_quat(*angles))), 1e-10)


class Mapping(unittest.TestCase):
    def test_digit_tokens(self):
        for stem in ("Spring", "String", "Earring", "Ring", "Ring_0", "Finger_Ring_", "fingerRing"):
            with self.subTest(stem=stem):
                chain = [stem + str(i) for i in range(1, 4)]
                parents = dict(zip(chain, ["LeftHand", *chain[:2]], strict=True))
                result = auto_map_humanoid_bones(["LeftHand", *chain], parent_map=parents)
                slots = ["LeftRing" + suffix for suffix in ("Proximal", "Intermediate", "Distal")]
                expected = chain if "Ring" in stem else [None] * 3
                self.assertEqual([result.get(name) for name in slots], expected)

    def test_duplicate_foot_ancestry(self):
        bones = ["Hips", "Spine", "Head", "LeftUpLeg", "LeftLeg", "A:LeftFoot", "B:LeftFoot"]
        for parent in ("LeftLeg", "Helper"):
            parents = {"A:LeftFoot": "Head", "B:LeftFoot": parent, "Helper": "LeftLeg"}
            mapping = auto_map_humanoid_bones(bones, parent_map=parents)
            self.assertEqual(mapping["LeftFoot"], "B:LeftFoot")
