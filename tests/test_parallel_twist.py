# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Parallel wrist roll on a straight arm with no serial twist helper."""

from math import cos, radians, sin
import unittest

import _core_import  # noqa: F401 - expose standalone modules before importing dotanim

from dotanim.core.humanoid import (
    ForearmTwistMetrics, calibrate_humanoid_rig, measure_parallel_twist_error, rebalance_parallel_distal_twist,
    resolve_effective_limb_rotations,
)
from dotanim.core.math_utils import compose_trs, quat_dot


class ParallelTwist(unittest.TestCase):
    def test_wrist_roll_allocation(self):
        identity = (1., 0., 0., 0.)
        positions = {'Hips': (0., 1., 0.), 'LeftUpperArm': (-.2, 1.4, 0.),
                     'LeftLowerArm': (-.5, 1.4, 0.), 'LeftHand': (-.8, 1.4, 0.)}
        calibration = calibrate_humanoid_rig(
            {name: compose_trs(pos, identity, (1., 1., 1.)) for name, pos in positions.items()},
            {name: name for name in positions}, auto_tpose=False,
            parent_map=dict(zip(positions, (None, 'Hips', 'LeftUpperArm', 'LeftLowerArm'), strict=True)),
        )
        calibration.lower_arm_twist = .5
        world = dict.fromkeys(positions, identity)
        world['LeftHand'] = (cos(radians(36)), sin(radians(36)), 0., 0.)
        expected_forearm = (cos(radians(18)), sin(radians(18)), 0., 0.)
        for upper_share in (0., .5):
            with self.subTest(upper_share=upper_share):
                calibration.upper_arm_twist = upper_share
                metrics = measure_parallel_twist_error(calibration, world)
                self.assertIsInstance(metrics, ForearmTwistMetrics)
                self.assertGreater(metrics.before_wrist_err_deg, 20.)
                self.assertLess(metrics.after_wrist_err_deg, .01)
                self.assertLess(metrics.max_residual_twist_deg, .01)

                local_update = rebalance_parallel_distal_twist(
                    identity, world['LeftHand'], identity, calibration.bones['LeftLowerArm'],
                    calibration.bones['LeftHand'], calibration.lower_arm_twist,
                )
                effective = resolve_effective_limb_rotations(calibration, world)
                self.assertAlmostEqual(abs(quat_dot(local_update, expected_forearm)), 1.)
                self.assertAlmostEqual(abs(quat_dot(effective['LeftLowerArm'], expected_forearm)), 1.)
                self.assertEqual(effective['LeftHand'], world['LeftHand'])
                self.assertEqual(world['LeftLowerArm'], identity)
                self.assertEqual(resolve_effective_limb_rotations(calibration, world, rebalance_parallel_twist=False), world)
