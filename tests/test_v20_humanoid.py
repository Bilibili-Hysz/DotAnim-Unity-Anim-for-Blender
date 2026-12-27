# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Resolve conflicting Humanoid aliases from the rig hierarchy."""

import unittest

import _core_import  # noqa: F401

from dotanim.core.humanoid.avatar_meta import HumanDescription
from dotanim.core.humanoid.bone_mapper import auto_map_humanoid_bones, find_suspicious_bindings


def mapped(parents, **options):
    return auto_map_humanoid_bones(parents, parent_map=parents, **options)


class AnatomicalBranches(unittest.TestCase):
    def test_direct_pelvis_below_outer_hips(self):
        parents = {
            "Root": None, "Hips": "Root", "Bip001 Pelvis": "Hips", "Spine": "Bip001 Pelvis",
            "LeftUpperLeg": "Bip001 Pelvis", "RightUpperLeg": "Bip001 Pelvis",
        }
        for order in (parents, dict(reversed(parents.items()))):
            self.assertEqual(mapped(order)["Hips"], "Bip001 Pelvis")
        for root in ("Root", "Armature", "root_bone", "Bip001"):
            self.assertEqual(mapped({root: None, "Bip001 Pelvis": root})["Hips"], "Bip001 Pelvis")
        self.assertEqual(mapped(parents | {"LeftUpperLeg": "Hips"})["Hips"], "Hips")
        self.assertEqual(mapped(parents, deform_bones=parents.keys() - {"Bip001 Pelvis"})["Hips"], "Hips")
        self.assertEqual(auto_map_humanoid_bones(parents)["Hips"], "Hips")
        explicit = HumanDescription(bone_map={"Hips": "Hips"})
        self.assertEqual(mapped(parents, human_description=explicit)["Hips"], "Hips")

    def test_jaw_alias_on_hair_branch(self):
        parents = {
            "Head": None, "Hair_Front": "Head", "Jaw_Hair": "Hair_Front", "Mouth": "Head", "Jaw": "Jaw_Hair",
        }
        self.assertNotIn("Jaw", mapped(parents))
        self.assertEqual(mapped(parents | {"Face": "Head", "LowerJaw": "Face"})["Jaw"], "LowerJaw")
        self.assertEqual(mapped({"Hair:Head": None, "Hair:Jaw": "Hair:Head"})["Jaw"], "Hair:Jaw")
        explicit = HumanDescription(bone_map={"Jaw": "Jaw"})
        self.assertEqual(mapped(parents, human_description=explicit)["Jaw"], "Jaw")

    def test_numbered_accessory_branches(self):
        for accessory in ("Hair01", "Bangs01", "Ponytail1", "Ear01", "Ribbon2"):
            with self.subTest(accessory=accessory):
                self.assertEqual(find_suspicious_bindings({"Jaw": accessory}), [("Jaw", accessory)])
                for jaw in ("Chin", "Jaw"):
                    self.assertNotIn("Jaw", mapped({"Head": None, accessory: "Head", jaw: accessory}))

    def test_chinese_hair_branches(self):
        for accessory in ("刘海", "头发", "劉海", "頭髮"):
            with self.subTest(accessory=accessory):
                self.assertNotIn("Jaw", mapped({"头": None, accessory: "头", "下巴": accessory}))

    def test_numbered_shoulder_helpers(self):
        for left, right in (("Clavicle_Helper01", "Clavicle_Helper02"),
                            ("Left_Shoulder_Twist01", "Right_Shoulder_Twist01"),
                            ("Deltoid1", "Deltoid2")):
            with self.subTest(helper=left):
                mapping = mapped({
                    "Hips": None, "Spine01": "Hips", "Spine02": "Spine01", "Chest": "Spine02", "Neck": "Chest",
                    left: "Chest", "LeftShoulder": left, right: "Chest", "RightShoulder": right,
                })
                self.assertEqual((mapping["Chest"], mapping["UpperChest"]), ("Spine02", "Chest"))

    def test_numbered_chest_with_clavicle_helpers(self):
        parents = {
            "Hips": None, "Spine01": "Hips", "Spine02": "Spine01", "Chest": "Spine02", "Neck": "Chest",
            "LeftShoulder": "ClavicleHelper", "ClavicleHelper": "Clavicle_Twist", "Clavicle_Twist": "Chest",
            "RightShoulder": "Chest",
        }
        mapping = mapped(parents)
        self.assertEqual((mapping["Chest"], mapping["UpperChest"]), ("Spine02", "Chest"))
        for parent in ("Neck", "Spine02", "ClavicleHelper", "Unknown"):
            with self.subTest(parent=parent):
                self.assertNotIn("UpperChest", mapped(parents | {"Clavicle_Twist": parent, "Unknown": "Chest"}))
        explicit = HumanDescription(bone_map={"Chest": "Chest"})
        self.assertNotIn("UpperChest", mapped(parents, human_description=explicit))
