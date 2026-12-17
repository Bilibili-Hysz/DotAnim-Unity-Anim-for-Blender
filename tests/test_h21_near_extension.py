# SPDX-License-Identifier: GPL-3.0-or-later
"""End-of-clip knee branch selection through sampled Humanoid export."""

import unittest
from dataclasses import replace
from itertools import pairwise, product
from math import acos, cos, degrees, dist, radians, sin

from test_h19_limb_branch import sampling
from test_limb_projection import authored, euler, limb, rotation

from dotanim.core.evaluator import evaluate_curve
from dotanim.core.humanoid import muscle_solver
from dotanim.core.humanoid.human_trait import BONE_MUSCLES
from dotanim.core.math_utils import quat_dot


def angle(a, b):
    return degrees(2 * acos(min(1., abs(quat_dot(a, b)))))


class NearExtensionTests(unittest.TestCase):
    def setUp(self):
        self.grid = sampling.ExportGrid.from_knots(list(range(21)), set(), cubic=True, rate=24, start=0)
        self.configure('Right', True)

    def configure(self, side, reverse):
        self.calibration, self.chain = limb(side, 'Leg', .5, .5)
        self.names = set(self.chain)
        self.side = -1 if side == 'Left' else 1
        self.reverse = reverse

    def pose(self, frame):
        # Grow a bend in an oblique plane, then turn the plane on a well-bent knee.
        # In forward order this also exercises the large flip handled by H19.
        time = 3 * (self.grid.frames[-1] - frame if self.reverse else frame)
        plane = radians(35 + min(170, max(0, (time - 11) * 4)))
        bend = -.85 * time
        shin = euler(bend * cos(plane), 0, self.side * bend * sin(plane))
        return authored(self.calibration, self.chain, (rotation(1, 0), shin, rotation(1, 0)))

    def sample(self, poses=None, **options):
        samples = sampling.HumanoidSamples(self.calibration, self.names, set(), False, **options)
        for pose in poses if poses is not None else map(self.pose, self.grid.probes):
            samples.append(pose)
        return samples

    def replay(self, curves):
        upper, knee, foot = self.chain
        errors = []
        previous = None
        for tick in range(8 * self.grid.frames[-1] + 1):
            frame = tick / 8
            target = muscle_solver.posed_humanoid_world(self.pose(frame), self.calibration)
            values = {name: evaluate_curve(keys, frame / 24) for name, keys in curves.items()}
            local = muscle_solver.solve_humanoid_frame_forward(values, None, None, self.calibration)
            decoded = muscle_solver.posed_humanoid_world(local, self.calibration)
            errors.append((
                dist(target[knee][0], decoded[knee][0]), dist(target[foot][0], decoded[foot][0]),
                angle(target[foot][1], decoded[foot][1]), angle(target[upper][1], decoded[upper][1]),
                angle(previous, decoded[upper][1]) if previous else 0.,
            ))
            previous = decoded[upper][1]
        return tuple(map(max, zip(*errors))), sum(row[0] for row in errors)

    def test_mirrored_cubic_playback_and_bent_flip(self):
        for side, reverse in product(('Right', 'Left'), (True, False)):
            with self.subTest(side=side, reverse=reverse):
                self.configure(side, reverse)
                samples = self.sample()
                review, = muscle_solver.LimbBranchReview.prepare(self.calibration, self.names)
                for frame in self.grid.probes:
                    review.append(self.pose(frame))
                macro = review.alternative(samples.muscles, self.grid.main_len)
                self.assertEqual(bool(macro), not reverse)
                baseline = macro or samples.muscles
                before = {name: sampling.encode_scalar(self.grid, values, 24, 0) for name, values in baseline.items()}
                tracks = sampling.encode_humanoid_curves(samples, self.names, set(), self.grid, 24, 0)
                after = {track.attribute: track.keyframes for track in tracks if track.attribute in before}
                self.assertEqual(after.keys(), before.keys())
                for name, keys in after.items():
                    self.assertEqual(keys[0].value, before[name][0].value)
                    self.assertEqual(keys[-1].value, before[name][-1].value)
                    middle = len(keys) // 2
                    self.assertEqual(keys[:middle] if reverse else keys[middle:],
                                     before[name][:middle] if reverse else before[name][middle:])
                old, total = self.replay(before)
                new, corrected = self.replay(after)
                self.assertGreater(old[0], .025)
                self.assertLess(new[0], .7 * old[0])
                self.assertLess(corrected, total)
                for result, prior in zip(new[1:], old[1:]):
                    self.assertLessEqual(result, prior + 1e-5)

    def test_intentional_crossing_and_fast_roll(self):
        poses = [authored(self.calibration, self.chain, (
            rotation(1, 0), rotation(0, .1 * j * (7.5 - j) if j < 12 else -5.4), rotation(1, 0),
        )) for j in range(self.grid.main_len)]
        samples = self.sample(poses)
        stretch = samples.muscles[BONE_MUSCLES[self.chain[1]][2].name]
        self.assertTrue(any((a - 1) * (b - 1) < 0 for a, b in pairwise(stretch)))
        self.assertFalse(samples.limb_overrides(self.names, self.grid))
        poses = list(map(self.pose, self.grid.probes))
        poses[-4][self.chain[-1]] = None, rotation(1, 25)
        self.assertFalse(self.sample(poses).limb_overrides(self.names, self.grid))

    def test_requires_dense_complete_default_projection(self):
        samples = self.sample()
        self.assertTrue(samples.limb_overrides(self.names, self.grid))
        linear = sampling.ExportGrid.from_knots(self.grid.probes, set(), cubic=False, rate=24, start=0)
        sparse = sampling.ExportGrid.from_knots([3 * t for t in self.grid.frames], set(), cubic=True, rate=24, start=0)
        for grid in (linear, sparse, replace(self.grid, guard_probe={0: 1}),
                     replace(self.grid, probes=self.grid.probes[::-1])):
            self.assertFalse(samples.limb_overrides(self.names, grid))
        self.assertFalse(samples.limb_overrides(self.names - {self.chain[-1]}, self.grid))
        review, = muscle_solver.LimbBranchReview.prepare(self.calibration, self.names)
        for frame in self.grid.probes:
            pose = self.pose(frame)
            if frame == 1:
                del pose[self.chain[0]]
            review.append(pose)
        self.assertFalse(review.alternative(samples.muscles, self.grid.main_len, cubic_probes=self.grid.probes))
        self.assertFalse(self.sample(review_limbs=False).limb_overrides(self.names, self.grid))
        self.calibration.lower_leg_twist = .3
        self.assertFalse(self.sample().limb_overrides(self.names, self.grid))
