# SPDX-License-Identifier: GPL-3.0-or-later
"""Cubic export of a rotating bend plane through straight and back."""

import unittest
from dataclasses import replace
from itertools import product
from math import dist, pi, sin

from test_h19_limb_branch import sampling
from test_h21_near_extension import angle
from test_limb_projection import authored, limb, rotation

from dotanim.core.evaluator import evaluate_curve
from dotanim.core.humanoid import calibrate_humanoid_rig, muscle_solver
from dotanim.core.humanoid.human_trait import BONE_MUSCLES
from dotanim.core.math_utils import compose_trs, quat_conjugate, quat_mul


class LimbPathTests(unittest.TestCase):
    def configure(self, side, kind):
        self.calibration, self.chain = limb(side, kind, .5, .5)
        self.names = set(self.chain)
        self.sign = 1 if side == 'Left' else -1
        self.arm = kind == 'Arm'
        self.rate = 30 if self.arm else 15
        frames = list(range(65 if self.arm else 33))
        self.grid = sampling.ExportGrid.from_knots(frames, set(), cubic=True, rate=self.rate, start=0)

    def pose(self, frame):
        # Conjugate a hinge by a moving plane. The second reach turns the
        # opposite way after passing through a fully extended arm.
        phase = sin(pi * (frame % 32) / 32) ** 2
        plane = 155 - 180 * phase if self.arm else 140 - 200 * phase
        axis = 0 if self.arm else 1
        swivel = rotation(axis, self.sign * (plane if frame < 32 else -plane))
        bend = rotation(1 - axis, 60 * phase * (self.sign if self.arm else 1))
        middle = quat_mul(quat_mul(swivel, bend), quat_conjugate(swivel))
        return authored(self.calibration, self.chain, (rotation(0, 0), middle, rotation(0, 0)))

    def sample(self, poses=None, **options):
        samples = sampling.HumanoidSamples(self.calibration, self.names, set(), False, **options)
        for pose in poses if poses is not None else map(self.pose, self.grid.probes):
            samples.append(pose)
        return samples

    def shoulder_poses(self, side):
        self.configure(side, 'Arm')
        self.shoulder = side + 'Shoulder'
        bones = ('Hips', self.shoulder, *self.chain)
        mapping = {name: name for name in bones}
        mapping[self.shoulder] = 'clavicle'
        rest = {
            mapping[name]: compose_trs((-self.sign * x, 1.5 if x else 1., 0.), rotation(0, 0), (1., 1., 1.))
            for name, x in zip(bones, (0., .1, .2, .5, .8), strict=True)
        }
        parents = {mapping[child]: mapping[parent] for parent, child in zip(bones, bones[1:])}
        parents['Hips'] = None
        self.calibration = calibrate_humanoid_rig(rest, mapping, parent_map=parents, auto_tpose=False)
        self.names.add('clavicle')
        return [self.pose(frame) | {'clavicle': (None, rotation(0, 0))} for frame in self.grid.probes]

    def keyed_curves(self, samples, emitted):
        tracks = sampling.encode_humanoid_curves(
            samples, self.names | {'Hips'}, {'Hips'}, self.grid, self.rate, 0, emitted_bones=emitted,
        )
        return {track.attribute: track.keyframes for track in tracks}

    def test_keyed_arm_with_stationary_reference_shoulder(self):
        for side in ('Left', 'Right'):
            with self.subTest(side=side):
                poses = self.shoulder_poses(side)
                poses[2]['clavicle'] = None, (-1., 0., 0., 0.)
                groups = {'bone:' + name for name in (*self.chain, self.shoulder)}
                samples = self.sample(poses, groups=groups)
                baseline = self.keyed_curves(self.sample(poses, review_limbs=False), set(self.chain))
                curves = self.keyed_curves(samples, set(self.chain))
                self.assertEqual(curves.keys(), baseline.keys())
                arm = {spec.name for name in self.chain for spec in BONE_MUSCLES[name] if spec}
                for name in curves.keys() - arm:
                    self.assertEqual(curves[name], baseline[name])
                frames = [tick / 8 for tick in range(8 * self.grid.frames[-1] + 1)]
                self.assertGreater(self.replay(baseline, frames)[0], .2)
                peak = self.replay({name: curves[name] for name in arm}, frames)
                self.assertLess(peak[0], .02)
                self.assertLess(peak[1], .001)
                self.assertLess(peak[2], .1)
                for missing in self.chain:
                    self.assertEqual(self.keyed_curves(samples, self.names - {missing}), baseline)

    def test_omitted_shoulder_must_be_observed_and_stationary(self):
        poses = self.shoulder_poses('Right')
        for change in ((None, rotation(0, .1)), ((.11, .5, 0.), rotation(0, 0))):
            with self.subTest(change=change):
                altered = [pose.copy() for pose in poses]
                altered[4]['clavicle'] = change
                baseline = self.sample(altered, review_limbs=False)
                self.assertEqual(self.keyed_curves(self.sample(altered), set(self.chain)),
                                 self.keyed_curves(baseline, set(self.chain)))

        self.names.remove('clavicle')
        baseline = self.keyed_curves(self.sample(review_limbs=False), self.names)
        self.assertEqual(self.keyed_curves(self.sample(), self.names), baseline)

    def replay(self, curves, frames, pose=None):
        pose = pose or self.pose
        upper, middle, end = self.chain
        rolls = [BONE_MUSCLES[name][0] for name in (upper, middle)]
        previous = None
        errors = []
        for frame in frames:
            target = muscle_solver.posed_humanoid_world(pose(frame), self.calibration)
            values = {name: evaluate_curve(keys, frame / self.rate) for name, keys in curves.items()}
            local = muscle_solver.solve_humanoid_frame_forward(values, None, None, self.calibration)
            decoded = muscle_solver.posed_humanoid_world(local, self.calibration)
            errors.append((
                dist(target[middle][0], decoded[middle][0]), dist(target[end][0], decoded[end][0]),
                angle(target[end][1], decoded[end][1]),
                max(angle(previous[n][1], decoded[n][1]) for n in self.chain) if previous else 0.,
                max(abs(values[spec.name]) * spec.default_max for spec in rolls),
            ))
            previous = decoded
        return tuple(map(max, zip(*errors)))

    def test_mirrored_reaches_and_low_rate_knees(self):
        for side, kind in product(('Left', 'Right'), ('Arm', 'Leg')):
            with self.subTest(side=side, kind=kind):
                self.configure(side, kind)
                samples = self.sample()
                baseline = {name: sampling.encode_scalar(self.grid, channel, self.rate, 0)
                            for name, channel in samples.muscles.items()}
                tracks = sampling.encode_humanoid_curves(samples, self.names, set(), self.grid, self.rate, 0)
                curves = {track.attribute: track.keyframes for track in tracks}
                self.assertEqual(curves.keys(), baseline.keys())
                probes = self.replay(curves, self.grid.probes)
                self.assertLess(probes[0], .02)
                self.assertLess(probes[1], 1e-6)
                self.assertLess(probes[2], .001)
                self.assertLess(probes[3], 12)
                frames = [tick / 8 for tick in range(8 * self.grid.frames[-1] + 1)]
                old = self.replay(baseline, frames)
                new = self.replay(curves, frames)
                self.assertGreater(old[0], .2)
                self.assertLess(new[0], .02)
                self.assertLess(new[1], .001)
                self.assertLess(new[2], .1)
                self.assertLess(new[3], 5)
                self.assertLess(new[4], 150)

    def test_common_branch_with_nonzero_neutral_bend(self):
        for side in ('Left', 'Right'):
            with self.subTest(side=side):
                self.configure(side, 'Arm')
                neutral = quat_mul(rotation(2, -.02 * self.sign), rotation(1, .2 * self.sign))

                def reach(frame):
                    phase = abs(sin(pi * frame / 32))
                    plane = 120 * phase ** 2 - 75 if frame < 32 else 90 - 140 * phase ** 2
                    swivel = rotation(0, plane)
                    bend = rotation(1, 80 * phase * self.sign)
                    middle = quat_mul(neutral, quat_mul(quat_mul(swivel, bend), quat_conjugate(swivel)))
                    return authored(self.calibration, self.chain, (rotation(0, 0), middle, rotation(0, 0)))

                samples = self.sample(map(reach, self.grid.probes))
                baseline = {name: sampling.encode_scalar(self.grid, channel, self.rate, 0)
                            for name, channel in samples.muscles.items()}
                self.assertGreater(self.replay(baseline, self.grid.probes, reach)[0], .2)
                tracks = sampling.encode_humanoid_curves(samples, self.names, set(), self.grid, self.rate, 0)
                curves = {track.attribute: track.keyframes for track in tracks}
                for name, keys in curves.items():
                    first = evaluate_curve(keys, 0)
                    self.assertEqual(first, samples.muscles[name][0])
                    self.assertAlmostEqual(first, evaluate_curve(keys, self.grid.frames[-1] / self.rate), places=6)
                probes = self.replay(curves, self.grid.probes, reach)
                self.assertLess(probes[0], .03)
                self.assertLess(probes[1], 1e-6)
                self.assertLess(probes[2], .001)
                frames = [tick / 8 for tick in range(8 * self.grid.frames[-1] + 1)]
                peak = self.replay(curves, frames, reach)
                self.assertLess(peak[0], .03)
                self.assertLess(peak[3], 5)
                self.assertLess(peak[4], 100)

    def test_requires_complete_regular_sampling(self):
        self.configure('Right', 'Leg')
        samples = self.sample()
        self.assertTrue(samples.limb_overrides(self.names, self.grid))
        irregular = self.grid.probes.copy()
        irregular[4] += .05
        sparse = sampling.ExportGrid.from_knots([2 * t for t in self.grid.frames], set(), cubic=True,
                                                 rate=self.rate, start=0)
        for grid in (sparse, replace(self.grid, probes=irregular), replace(self.grid, guard_probe={0: 1}),
                     replace(self.grid, pre_jump_probe={1: 2}), replace(self.grid, held_values={1: {}})):
            self.assertFalse(samples.limb_overrides(self.names, grid))
        self.assertFalse(samples.limb_overrides(self.names - {self.chain[-1]}, self.grid))
        self.assertFalse(self.sample(review_limbs=False).limb_overrides(self.names, self.grid))
        self.calibration.lower_leg_twist = .3
        self.assertFalse(self.sample().limb_overrides(self.names, self.grid))

    def test_authored_roll_and_discontinuity(self):
        self.configure('Left', 'Arm')
        poses = list(map(self.pose, self.grid.probes))
        poses[-2][self.chain[-1]] = None, rotation(0, 35)
        self.assertFalse(self.sample(poses).limb_overrides(self.names, self.grid))
        roll = BONE_MUSCLES[self.chain[0]][0]
        poses = [muscle_solver.solve_humanoid_frame_forward(
            {roll.name: 1.95 * t / self.grid.frames[-1]}, None, None, self.calibration,
        ) for t in self.grid.probes]
        samples = self.sample(poses)
        self.assertAlmostEqual(samples.muscles[roll.name][-1], 1.95)
        self.assertFalse(samples.limb_overrides(self.names, self.grid))
