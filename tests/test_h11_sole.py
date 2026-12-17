# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Toe clearance limits when a shared mesh origin can corroborate zero ground."""

import unittest

from test_h11_partial import set_height
from test_h11_reference_scale import IDENTITY, calibrate, skeleton

from dotanim.core.humanoid import HumanDescription, HumanLimit, solve_humanoid_frame_inverse


def sole_rig(units=1.0):
    rig = skeleton(units=units)
    for side in ("Left", "Right"):
        set_height(rig, side + "Toes", 0.05 * units)
    return rig


class SoleClearance(unittest.TestCase):
    def test_deep_minimum_keeps_vertex_scale_and_root_travel(self):
        for units in (0.01, 1.0, 100.0):
            with self.subTest(units=units):
                rig = sole_rig(units)
                minimum = -0.065 * units
                vertex = calibrate(rig, minimum)
                fit = calibrate(rig, minimum, mesh_origin_y_unity=0.0)
                self.assertNotAlmostEqual(vertex.human_scale / units, calibrate(rig).human_scale / units)
                self.assertEqual(fit, vertex)
                moved = {fit.bone_map["Hips"]: ((0, units, 2 * units), IDENTITY)}
                start = solve_humanoid_frame_inverse({}, fit)[1]
                end = solve_humanoid_frame_inverse(moved, fit)[1]
                self.assertAlmostEqual((end[2] - start[2]) * vertex.human_scale / units, 2.0)

    def test_either_lower_toe_can_contradict_origin(self):
        for side in ("Left", "Right"):
            with self.subTest(side=side):
                rig = sole_rig()
                set_height(rig, side + "Toes", 0.025)
                self.assertEqual(calibrate(rig, -0.035, mesh_origin_y_unity=0.0), calibrate(rig, -0.035))

    def test_supported_origin_changes_only_scale(self):
        for units in (0.01, 1.0, 100.0):
            for toes, minimum in ((True, -0.001), (True, -0.05), (True, 0.02), (False, -0.065)):
                with self.subTest(units=units, toes=toes, minimum=minimum):
                    rig = sole_rig(units) if toes else skeleton(units=units, toes=False)
                    vertex = calibrate(rig, minimum * units)
                    fit = calibrate(rig, minimum * units, mesh_origin_y_unity=0.0)
                    self.assertEqual(fit.human_scale, calibrate(rig).human_scale)
                    self.assertNotAlmostEqual(fit.human_scale / units, vertex.human_scale / units)
                    self.assertEqual(fit.bones, vertex.bones)
                    self.assertEqual(fit.body_rest_q, vertex.body_rest_q)

    def test_explicit_inputs_take_precedence(self):
        rig = sole_rig()
        for options in (
            {"ground_y_unity": -0.08}, {"auto_tpose": False}, {"tpose_world_mats_unity": rig[0]},
            {"human_description": HumanDescription()},
            {"human_description": HumanDescription(limits={"LeftFoot": HumanLimit(length=0.16)})},
        ):
            with self.subTest(source=list(options)):
                baseline = calibrate(rig, -0.01, **options)
                self.assertEqual(calibrate(rig, -0.01, mesh_origin_y_unity=0.0, **options), baseline)
