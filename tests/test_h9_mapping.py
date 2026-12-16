# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Topology constraints for numbered foot and toe pairs."""

import unittest

import _core_import  # noqa: F401

from dotanim.core.humanoid.avatar_meta import HumanDescription
from dotanim.core.humanoid.bone_mapper import auto_map_humanoid_bones


def leg(short="L"):
    upper = f"Upper Leg.{short}"
    lower = f"Lower Leg.{short}"
    foot = f"Foot.{short}.001"
    return {upper: None, lower: upper, foot: lower, f"Foot.{short}.002": foot}


class NumberedFeet(unittest.TestCase):
    def test_both_sides_ignore_helpers(self):
        parents = leg() | leg("R") | {
            "Foot.L.IK": "Lower Leg.L",
            "Foot.R.Twist": "Lower Leg.R",
            "Foot.L.Helper": "Foot.L.001",
        }
        mapping = auto_map_humanoid_bones(parents, parent_map=parents, deform_bones=parents)
        for side, short in (("Left", "L"), ("Right", "R")):
            self.assertEqual(mapping[side + "Foot"], f"Foot.{short}.001")
            self.assertEqual(mapping[side + "Toes"], f"Foot.{short}.002")

    def test_requires_unique_anatomical_chain(self):
        for changes in (
            {"other:Foot.L.001": "Lower Leg.L"},
            {"other:Foot.L.002": "Foot.L.001"},
            {"Foot.L.001": "Lower Leg.R", "Lower Leg.R": None},
            {"Foot.L.002": "Lower Leg.L"},
            {"Foot.L.002": None, "Foot.R.002": "Foot.L.001"},
            {"Foot.L.002": None, "Foot.L.002.IK": "Foot.L.001"},
        ):
            with self.subTest(changes=changes):
                parents = leg() | changes
                mapping = auto_map_humanoid_bones(parents, parent_map=parents)
                self.assertTrue({"LeftFoot", "LeftToes", "RightFoot", "RightToes"}.isdisjoint(mapping))

    def test_no_names_only_or_non_deforming_fallback(self):
        parents = leg()
        for options in ({}, {"parent_map": parents, "deform_bones": parents.keys() - {"Foot.L.002"}}):
            mapping = auto_map_humanoid_bones(parents, **options)
            self.assertNotIn("LeftFoot", mapping)
            self.assertNotIn("LeftToes", mapping)

    def test_preserve_aliases_and_explicit_claims(self):
        parents = leg() | {"LeftToes": None}
        mapping = auto_map_humanoid_bones(parents, parent_map=parents)
        self.assertEqual(mapping["LeftToes"], "LeftToes")
        self.assertNotIn("LeftFoot", mapping)
        parents = leg() | {"custom": None}
        for slot, bone in (("LeftFoot", "custom"), ("LeftToes", "Foot.L.001"), ("RightFoot", "Foot.L.002")):
            with self.subTest(slot=slot):
                description = HumanDescription(bone_map={slot: bone})
                mapping = auto_map_humanoid_bones(parents, parent_map=parents, human_description=description)
                self.assertEqual(mapping[slot], bone)
                self.assertEqual(set(mapping) & {"LeftFoot", "LeftToes", "RightFoot"}, {slot})
