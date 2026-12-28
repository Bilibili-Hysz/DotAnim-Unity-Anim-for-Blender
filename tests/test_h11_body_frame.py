# SPDX-License-Identifier: GPL-3.0-or-later
"""Analytic checks for Unity Humanoid body-position landmarks."""

import unittest

import _core_import

from dotanim.core.humanoid.body_frame import body_frame

del _core_import

TOTAL_MASS = 82.5
ORIGIN = (0.0, 0.0, 0.0)
IDENTITY = (1.0, 0.0, 0.0, 0.0)


def complete_body():
    positions = dict.fromkeys(('Hips', 'Spine', 'Chest', 'Neck', 'Head'), ORIGIN)
    for side in ('Left', 'Right'):
        for joint in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand', 'UpperLeg', 'LowerLeg', 'Foot'):
            positions[side + joint] = ORIGIN
    return positions


class BodyFrame(unittest.TestCase):
    def assert_vector(self, actual, expected):
        for value, target in zip(actual, expected, strict=True):
            self.assertAlmostEqual(value, target, places=12)

    def assert_numerator(self, positions, expected):
        center, _ = body_frame(positions)
        self.assert_vector(tuple(value * TOTAL_MASS for value in center), expected)

    def test_independent_arm_landmarks(self):
        for side, weights in (('Left', (2.0, 1.0, 1.25)), ('Right', (1.25, 1.75, 1.25))):
            with self.subTest(side=side):
                positions = complete_body()
                positions[side + 'UpperArm'] = (1, 0, 0)
                positions[side + 'LowerArm'] = (0, 1, 0)
                positions[side + 'Hand'] = (0, 0, 1)
                self.assert_numerator(positions, weights)

    def test_ankles_and_optional_toes(self):
        positions = complete_body()
        positions['LeftFoot'] = (1, 0, 0)
        positions['RightFoot'] = (0, 1, 0)
        self.assert_numerator(positions, (3, 3, 0))
        positions['RightToes'] = (0, 0, 1)
        self.assert_numerator(positions, (3, 2.8, 0.2))
        positions['LeftToes'] = (0, 0, 2)
        self.assert_numerator(positions, (2.8, 2.8, 0.6))

    def test_upper_chest_and_torso_landmarks(self):
        positions = complete_body()
        positions['Neck'] = (1, 0, 0)
        positions['LeftShoulder'] = (0, 1, 0)
        positions['RightShoulder'] = (0, 0, 1)
        self.assert_numerator(positions, (6.5, 6.25, 6.25))
        positions['UpperChest'] = ORIGIN
        self.assert_numerator(positions, (3.5, 3.25, 3.25))
        positions['UpperChest'] = (1, 1, 1)
        self.assert_numerator(positions, (12.5, 12.25, 12.25))

    def test_incomplete_body_uses_local_limb_landmarks(self):
        for missing in complete_body():
            with self.subTest(missing=missing):
                positions = complete_body()
                positions['LeftToes'] = (1, 0, 0)
                positions['LeftLowerArm'] = (0, 1, 0)
                positions['UpperChest'] = (0, 0, 1)
                del positions[missing]
                if missing == 'Hips':
                    with self.assertRaisesRegex(KeyError, 'Hips'):
                        body_frame(positions)
                    continue
                if missing in ('LeftUpperArm', 'RightUpperArm', 'LeftUpperLeg', 'RightUpperLeg'):
                    self.assertEqual(body_frame(positions), (ORIGIN, IDENTITY))
                    continue
                elbow = {'LeftLowerArm': 0, 'LeftHand': 3}.get(missing, 1)
                toe = 0.6 if missing == 'LeftFoot' else 0.2
                chest = {'Chest': 0, 'Neck': 6 + 13/3, 'LeftShoulder': 6 + 12.5/3,
                         'RightShoulder': 6 + 12.5/3}.get(missing, 6)
                self.assert_numerator(positions, (toe, elbow, chest))

    def test_translation_rotation_and_unit_scale(self):
        positions = complete_body()
        positions.update(
            LeftUpperLeg=(-1, 1, 0), RightUpperLeg=(1, 1, 0),
            LeftUpperArm=(-2, 4, 0), RightUpperArm=(2, 4, 0),
            LeftLowerArm=(-3, 3, 1), RightLowerArm=(3, 4, -1),
            UpperChest=(0, 3, 1), LeftToes=(-1, 0, 1), RightFoot=(1, 0, 0),
        )
        original = positions.copy()
        center, rotation = body_frame(positions)
        self.assert_vector(rotation, IDENTITY)
        self.assertEqual(positions, original)
        for units in (0.01, 1.0, 100.0):
            with self.subTest(units=units):
                def transform(point):
                    lateral, height, depth = point
                    return (3 - height * units, 2 + lateral * units, depth * units - 1)

                moved = {name: transform(point) for name, point in positions.items()}
                moved_center, moved_rotation = body_frame(moved)
                self.assert_vector(moved_center, transform(center))
                self.assert_vector(moved_rotation, (0.5**0.5, 0, 0, 0.5**0.5))
