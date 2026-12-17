# SPDX-License-Identifier: GPL-3.0-or-later
"""Sampled branch selection with independent, smooth local rotations."""

import sys
import unittest
from dataclasses import replace
from itertools import pairwise, product
from math import dist
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from test_limb_projection import authored, euler, limb, rotation

from dotanim.core.humanoid import muscle_solver
from dotanim.core.humanoid.human_trait import BONE_MUSCLES
from dotanim.core.math_utils import quat_conjugate, quat_dot, quat_mul


def sampled_pipeline():
    pipeline = ModuleType('dotanim.pipeline')
    pipeline.__path__ = [str(Path(__file__).resolve().parents[1] / 'dotanim' / 'pipeline')]
    stubs = {f'dotanim.pipeline.{name}': MagicMock() for name in (
        'clip_metadata', 'curve_import', 'curve_infinity', 'humanoid_calibration', 'track_codec', 'visual_binding',
    )}
    stubs['dotanim.pipeline'] = pipeline
    stubs['dotanim.platform.action_io'] = MagicMock()
    stubs['bpy'] = SimpleNamespace(types=SimpleNamespace(FCurve=object))
    with patch.dict(sys.modules, stubs):
        from dotanim.pipeline import humanoid_samples
        return humanoid_samples


sampling = sampled_pipeline()


def trajectory(calibration, chain):
    basis = rotation(2, -90 if chain[0].endswith('Leg') else 0)
    for step in range(40):
        time = step / 39
        rotations = (
            rotation(0, -50 + 140 * time),
            euler(-10 - 50 * time, -80 + 40 * time, 80 - 30 * time),
            rotation(0, 100),
        )
        yield authored(calibration, chain, (
            quat_mul(quat_mul(basis, local), quat_conjugate(basis)) for local in rotations
        ))


class LimbBranchTests(unittest.TestCase):
    def setUp(self):
        self.grid = sampling.ExportGrid.from_knots(list(range(14)), set(), cubic=True, rate=30, start=0)
        self.calibration, self.chain = limb('Right', 'Arm', .5, .5)
        self.poses = list(trajectory(self.calibration, self.chain))

    def sample(self, poses, **options):
        samples = sampling.HumanoidSamples(self.calibration, set(self.chain), set(), True, **options)
        for pose in poses:
            samples.append(pose)
        return samples

    def test_false_pole_jump_replaced_by_complete_reverse_path(self):
        for side, kind in product(('Right', 'Left'), ('Arm', 'Leg')):
            with self.subTest(side=side, kind=kind):
                self.calibration, self.chain = limb(side, kind, .5, .5)
                names = set(self.chain)
                poses = list(trajectory(self.calibration, self.chain))
                samples = self.sample(poses)
                reverse = self.sample(reversed(poses))
                fixed = samples.limb_overrides(names, self.grid)
                self.assertEqual(fixed, {key: values[::-1] for key, values in reverse.muscles.items()})
                self.assertFalse(reverse.limb_overrides(names, self.grid))
                hinge = BONE_MUSCLES[self.chain[1]][2].name
                self.assertGreater(max(abs(old - new) for old, new in pairwise(samples.muscles[hinge])), 1.)
                self.assertLess(max(abs(old - new) for old, new in pairwise(fixed[hinge])), .05)
                for index, pose in enumerate(poses):
                    target = muscle_solver.posed_humanoid_world(pose, self.calibration)
                    values = {name: channel[index] for name, channel in fixed.items()}
                    local = muscle_solver.solve_humanoid_frame_forward(values, None, None, self.calibration)
                    world = muscle_solver.posed_humanoid_world(local, self.calibration)
                    for name in self.chain[1:]:
                        self.assertLess(dist(target[name][0], world[name][0]), 1e-7)
                    end = self.chain[-1]
                    self.assertAlmostEqual(abs(quat_dot(target[end][1], world[end][1])), 1.)

    def test_cubic_probes_and_other_channels(self):
        samples = self.sample(self.poses)
        names = set(self.chain) | {'Hips'}
        before = {key: channel.tobytes() for key, channel in samples.muscles.items()}
        tracks = sampling.encode_humanoid_curves(samples, names, {'Hips'}, self.grid, 30, 0)
        baseline = sampling.encode_humanoid_curves(
            samples, names, {'Hips'}, self.grid, 30, 0, emitted_bones=names - {self.chain[-1]},
        )
        reverse = self.sample(reversed(self.poses))
        self.assertNotEqual(tracks, baseline)
        self.assertGreater(len(tracks), len(before))
        for track, original in zip(tracks, baseline, strict=True):
            if track.attribute in before:
                expected = sampling.encode_scalar(self.grid, reverse.muscles[track.attribute][::-1], 30, 0)
                self.assertEqual(track.keyframes, expected)
            else:
                self.assertEqual(track, original)
        self.assertEqual(before, {key: channel.tobytes() for key, channel in samples.muscles.items()})

    def test_opposite_limb_and_reverse_jump_are_not_selected(self):
        opposite, other = limb('Left', 'Arm', .5, .5)
        self.calibration.bones.update(opposite.bones)
        self.calibration.bone_map.update(opposite.bone_map)
        self.calibration.rig_to_human.update(opposite.rig_to_human)
        names = set(self.chain + other)
        samples = sampling.HumanoidSamples(self.calibration, names, set(), False)
        left = list(trajectory(opposite, other))
        for first, second in zip(self.poses, reversed(left), strict=True):
            samples.append(first | second)
        fixed = samples.limb_overrides(names, self.grid)
        self.assertEqual(set(fixed), {spec.name for name in self.chain for spec in BONE_MUSCLES[name] if spec})

        palindrome = self.sample(self.poses + self.poses[::-1])
        grid = sampling.ExportGrid.from_knots(list(range(80)), set(), cubic=False, rate=24, start=0)
        hinge = palindrome.muscles[BONE_MUSCLES[self.chain[1]][2].name]
        self.assertGreater(max(abs(old - new) for old, new in pairwise(hinge)), 1.)
        self.assertFalse(palindrome.limb_overrides(names, grid))

    def test_stretch_spike_alone_is_not_evidence(self):
        names = set(self.chain)
        straight = authored(self.calibration, self.chain, (rotation(0, 0),) * 3)
        samples = self.sample([straight] * len(self.poses))
        stretch = samples.muscles[BONE_MUSCLES[self.chain[1]][2].name]
        stretch[10], stretch[11] = 1.7, .3
        self.assertFalse(samples.limb_overrides(names, self.grid))
        self.calibration.bones[self.chain[1]].ancestor_offset = (0., 0., 0.)
        self.assertFalse(muscle_solver.LimbBranchReview.prepare(self.calibration, names))

    def test_skipped_projection_incomplete_input_and_discontinuities(self):
        names = set(self.chain)
        groups = {'bone:' + name for name in self.chain[:-1]}
        for options in ({'project_limbs': False}, {'groups': groups}, {'review_limbs': False}):
            self.assertFalse(self.sample(self.poses, **options).limb_overrides(names, self.grid))
        samples = self.sample(self.poses)
        self.assertFalse(samples.limb_overrides(names - {self.chain[1]}, self.grid))
        for grid in (replace(self.grid, pre_jump_probe={1: 2}), replace(self.grid, held_values={1: {}}),
                     replace(self.grid, probes=self.grid.probes[::-1])):
            self.assertFalse(samples.limb_overrides(names, grid))
        review = muscle_solver.LimbBranchReview.prepare(self.calibration, names)[0]
        for index, pose in enumerate(self.poses):
            review.append({} if index == 10 else pose)
        self.assertFalse(review.alternative(samples.muscles, len(self.poses)))

    def test_authored_fast_roll_and_explicit_calibration(self):
        names = set(self.chain)
        self.poses[-1][self.chain[-1]] = None, rotation(0, 150)
        self.assertFalse(self.sample(self.poses).limb_overrides(names, self.grid))
        self.calibration.upper_arm_twist = .3
        self.assertFalse(muscle_solver.LimbBranchReview.prepare(self.calibration, names))
        self.calibration.upper_arm_twist = .5
        middle = self.calibration.bones[self.chain[1]]
        middle.max_deg = (90., 0., 75.)
        self.assertFalse(muscle_solver.LimbBranchReview.prepare(self.calibration, names))
