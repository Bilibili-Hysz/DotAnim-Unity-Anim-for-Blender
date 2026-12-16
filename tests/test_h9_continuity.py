# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Trajectory checks using authored local rotations, not decoder-generated goals."""

from itertools import product
from math import acos, degrees, dist, isfinite, remainder
import unittest

from test_limb_projection import authored, limb, rotation

from dotanim.core.humanoid import muscle_solver, resolve_effective_limb_rotations
from dotanim.core.humanoid.human_trait import BONE_MUSCLES
from dotanim.core.math_utils import quat_conjugate, quat_dot, quat_mul


def angle(first, second):
    return degrees(2 * acos(min(1., abs(quat_dot(first, second)))))


def trajectory(calibration, chain, time, seam=False):
    arm = chain[0].endswith('Arm')
    axis, hinge = (0, 1) if arm else (1, 0)
    sign = 1 if chain[0] == 'RightUpperArm' else -1
    upper = calibration.upper_arm_twist if arm else calibration.upper_leg_twist
    lower = calibration.lower_arm_twist if arm else calibration.lower_leg_twist
    roll = (180 if seam else 8) + time * .8
    twist = (-154 if seam else -12) + time * .25
    bend = 2.5 + time * .1 if seam else time
    flex = quat_mul(rotation(2, .035 if bend else 0.), rotation(hinge, bend))
    proximal = rotation(axis, sign * upper * roll)
    middle = quat_mul(rotation(axis, sign * (1 - upper) * roll), quat_mul(flex, rotation(axis, sign * lower * twist)))
    terminal = quat_mul(rotation(axis, sign * ((1 - lower) * twist + .5)), rotation(hinge, 12 + time))
    return authored(calibration, chain, (proximal, middle, terminal))


def playback(calibration, chain, values):
    """Model principal-angle selection before splitting the roll between bones."""
    muscles = values.copy()
    for name in chain[:2]:
        bone = calibration.bones[name]
        channel = BONE_MUSCLES[name][0].name
        value = values[channel]
        raw = bone.center_deg[0] + value * (bone.max_deg[0] if value >= 0 else -bone.min_deg[0])
        excursion = remainder(raw, 360) - bone.center_deg[0]
        muscles[channel] = excursion / (bone.max_deg[0] if excursion >= 0 else -bone.min_deg[0])
    local = muscle_solver.solve_humanoid_frame_forward(muscles, None, None, calibration, include_root=False)
    return muscle_solver.posed_humanoid_world(local, calibration)


class LimbContinuity(unittest.TestCase):
    def check_trajectory(self, calibration, chain, seam=False, visual=None):
        solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True, project_bones=set(chain))
        previous = world = None
        for frame in range(-6, 7):
            pose = trajectory(calibration, chain, frame, seam)
            if visual:
                mapped = {key: value[1] for key, value in muscle_solver.posed_humanoid_world(pose, calibration).items()}
                serial = None
                if visual == 'serial':
                    serial = {chain[1]: mapped[chain[1]]}
                    mapped[chain[1]] = quat_mul(mapped[chain[1]], rotation(0, 25 + frame))
                effective = resolve_effective_limb_rotations(calibration, mapped, serial_helpers_unity=serial)
                for parent, child in zip(('Hips', *chain[:2]), chain, strict=True):
                    pose[child] = None, quat_mul(quat_conjugate(effective[parent]), effective[child])
            if frame % 2:
                pose[chain[1]] = None, tuple(-value for value in pose[chain[1]][1])
            current = solve(pose)[0]
            self.assertTrue(all(isfinite(value) for value in current.values()))
            for offset in ((-.5, 0.) if previous else (0.,)):
                values = {key: (previous[key] + value) / 2 for key, value in current.items()} if offset else current
                target = muscle_solver.posed_humanoid_world(trajectory(calibration, chain, frame + offset, seam), calibration)
                decoded = playback(calibration, chain, values)
                for name in chain:
                    if world:
                        self.assertLess(angle(world[name][1], decoded[name][1]), 4., (name, frame, offset))
                    self.assertLess(angle(target[name][1], decoded[name][1]), .15 if name == chain[2] else 6., name)
                    self.assertLess(dist(target[name][0], decoded[name][0]), .004, name)
                world = decoded
            previous = current

    def test_straight_overextension_and_half_turn(self):
        for side, kind, seam in product(('Left', 'Right'), ('Arm', 'Leg'), (False, True)):
            with self.subTest(side=side, kind=kind, seam=seam):
                self.check_trajectory(*limb(side, kind, .5, .5), seam)

    def test_asymmetric_limits_and_shares(self):
        for kind, shares in product(('Arm', 'Leg'), ((.3, .7), (.8, .4))):
            calibration, chain = limb('Right', kind, *shares)
            for name in chain[:2]:
                bone = calibration.bones[name]
                bone.min_deg = -49., *bone.min_deg[1:]
                bone.max_deg = 73., *bone.max_deg[1:]
            self.check_trajectory(calibration, chain, True)

    def test_visual_twist_paths(self):
        for mode in ('parallel', 'serial'):
            self.check_trajectory(*limb('Left', 'Arm', .5, .5), visual=mode)

    def test_fast_shared_roll_preserves_the_authored_pole_and_key(self):
        calibration, chain = limb('Left', 'Arm', .5, .5)
        for direction in (-1, 1):
            solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
            for roll, residual in ((6, 0), (19, .005), (43, -.005), (56, .000003), (31, .004), (6, -.000003)):
                half = rotation(0, -direction * roll / 2)
                hinge = quat_mul(rotation(2, residual), rotation(1, 63))
                pose = authored(calibration, chain, (half, quat_mul(half, hinge), rotation(0, 0)))
                values = solve(pose)[0]
                self.assertAlmostEqual(
                    values['Left Arm Twist In-Out'], direction * roll / 90, delta=abs(residual) / 90 + 1e-8,
                )
                target = muscle_solver.posed_humanoid_world(pose, calibration)
                actual = playback(calibration, chain, values)
                for name in chain:
                    self.assertLess(dist(actual[name][0], target[name][0]), 1e-7)
                    self.assertLess(angle(actual[name][1], target[name][1]), .01)

    def test_distal_wrap_with_cubic_probes_in_both_directions(self):
        calibration, chain = limb('Right', 'Arm', .5, .5)

        def local_pose(time):
            twist = rotation(0, 90 + time * .5)
            return authored(calibration, chain, (
                rotation(0, 0), quat_mul(rotation(1, 4), twist), quat_mul(twist, rotation(0, .5)),
            ))

        for direction in (-1, 1):
            solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
            previous = None
            samples = [solve(local_pose(direction * step / 3))[0] for step in range(-18, 19)]
            for frame in range(-6, 6):
                start = (frame + 6) * 3
                probes = samples[start:start + 4]
                middle = {
                    key: (-probes[0][key] + 9 * probes[1][key] + 9 * probes[2][key] - probes[3][key]) / 16
                    for key in probes[0]
                }
                for offset, values in ((0., probes[0]), (.5, middle), (1., probes[3])):
                    current = playback(calibration, chain, values)
                    target = muscle_solver.posed_humanoid_world(local_pose(direction * (frame + offset)), calibration)
                    for name in chain:
                        self.assertLess(angle(target[name][1], current[name][1]), .4 if name == chain[-1] else 6.)
                        if previous:
                            self.assertLess(angle(previous[name][1], current[name][1]), 3.)
                    previous = current

    def test_reversed_wrist_keeps_approach_branch(self):
        calibration, chain = limb('Right', 'Arm', .5, .5)
        for direction in (-1, 1):
            solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
            previous = None
            for swing in (179, 180, 179):
                pose = authored(calibration, chain, (
                    rotation(0, 0), quat_mul(rotation(1, 5), rotation(0, 35)),
                    quat_mul(rotation(0, 35.5), rotation(1, swing * direction)),
                ))
                current = solve(pose)[0]
                target = muscle_solver.posed_humanoid_world(pose, calibration)
                for values in (current, {key: (value + (previous or current)[key]) / 2 for key, value in current.items()}):
                    world = playback(calibration, chain, values)
                    for name in chain:
                        self.assertLess(angle(world[name][1], target[name][1]), 1.1)
                previous = current

    def test_exact_unbounded_source_and_sparse_batches(self):
        calibration, chain = limb('Right', 'Arm', .5, .5)
        plain = muscle_solver.prepare_humanoid_inverse(calibration, project_bones=set())
        solve = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True)
        for twist in (1.95, 2., 2.05):
            source = {'Right Arm Twist In-Out': twist, 'Right Forearm Twist In-Out': -twist, 'Right Forearm Stretch': .5}
            pose = muscle_solver.solve_humanoid_frame_forward(source, None, None, calibration)
            self.assertEqual(solve(pose), plain(pose))
        pose = trajectory(calibration, chain, .01)
        for omitted in chain:
            sparse = muscle_solver.prepare_humanoid_inverse(calibration, continuous=True, project_bones=set(chain) - {omitted})
            self.assertEqual(sparse(pose), plain(pose))
