# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesh-origin evidence for boots and heels in automatic Humanoid calibration."""

import unittest

from test_h11_reference_scale import IDENTITY, calibrate, skeleton

from dotanim.core.math_utils import compose_trs


def boot_rig(ankle, toe):
    rest, mapping, parents = skeleton((0, 0))
    for side, x in (("Left", -0.1), ("Right", 0.1)):
        rest[mapping[side + "Foot"]] = compose_trs((x, ankle, 0), IDENTITY, (1, 1, 1))
        rest[mapping[side + "Toes"]] = compose_trs((x, toe, 0.15), IDENTITY, (1, 1, 1))
    return rest, mapping, parents


class BootOriginScale(unittest.TestCase):
    def test_corroborated_origin_through_ten_percent(self):
        for ankle, toe in ((0.15, 0.076), (0.15, 0.095), (0.15, 0.10), (0.09, 0.09)):
            with self.subTest(ankle=ankle, toe=toe):
                rig = boot_rig(ankle, toe)
                fit = calibrate(rig, mesh=-0.04, mesh_origin_y_unity=0.0)
                self.assertAlmostEqual(fit.human_scale, calibrate(rig, mesh=0.0).human_scale)
                self.assertAlmostEqual(fit.bones["LeftFoot"].axis_length, ankle + 0.04)

    def test_excessive_toe_height_or_mesh_depth_keeps_mesh_scale(self):
        for ankle, toe, ground in ((0.15, 0.11, -0.04), (0.08, 0.095, -0.04), (0.15, 0.095, -0.10)):
            with self.subTest(ankle=ankle, toe=toe, ground=ground):
                rig = boot_rig(ankle, toe)
                fit = calibrate(rig, mesh=ground, mesh_origin_y_unity=0.0)
                self.assertAlmostEqual(fit.human_scale, fit.body_rest_pos[1] - ground)
