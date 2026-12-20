# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Standard humanoid aliases and exclusions, with and without topology."""

import unittest

import _core_import  # noqa: F401

from dotanim.core.humanoid.bone_mapper import auto_map_humanoid_bones, is_control_or_helper_bone, validate_bone_map
from dotanim.core.humanoid.human_trait import HUMAN_BONES, HUMAN_BONE_PARENTS


SIDES = (("Left", "l"), ("Right", "r"))
JOINTS = ("Proximal", "Intermediate", "Distal")


def limbs():
    result = {}
    for side, suffix in SIDES:
        for slot, name in (
            ("Shoulder", "clavicle"), ("UpperArm", "upperarm"), ("LowerArm", "lowerarm"), ("Hand", "hand"),
            ("UpperLeg", "thigh"), ("LowerLeg", "calf"), ("Foot", "foot"), ("Toes", "ball"),
        ):
            result[side + slot] = f"{name}_{suffix}"
        for digit in ("Thumb", "Index", "Middle", "Ring", "Little"):
            label = "pinky" if digit == "Little" else digit.lower()
            for i, joint in enumerate(JOINTS, 1):
                result[side + digit + joint] = f"{label}_{i:02d}_{suffix}"
    return result


class StandardRigs(unittest.TestCase):
    def test_manny_quinn(self):
        expected = limbs() | {
            "Hips": "pelvis", "Spine": "spine_01", "Chest": "spine_02", "UpperChest": "spine_05",
            "Neck": "neck_01", "Head": "head", "LeftEye": "FACIAL_L_Eye", "RightEye": "FACIAL_R_Eye",
            "Jaw": "FACIAL_C_Jaw",
        }
        self.assertEqual(set(expected), set(HUMAN_BONES))
        parents = {bone: expected.get(HUMAN_BONE_PARENTS.get(slot)) for slot, bone in expected.items()}
        parents.update(spine_03="spine_02", spine_04="spine_03", spine_05="spine_04", neck_02="neck_01", head="neck_02")
        helpers = {"VB hand_l", "weapon_r", "interaction", "ik_foot_l", "ik_hand_r", "neck_twist_01"}
        for _, suffix in SIDES:
            for digit in ("index", "middle", "ring", "pinky"):
                helper = f"{digit}_metacarpal_{suffix}"
                helpers.add(helper)
                parents[helper] = "hand_" + suffix
                parents[f"{digit}_01_{suffix}"] = helper
            for label in ("twist_01", "correctiveRoot", "out", "in", "bicep", "tricep", "pec", "lat", "deltoid", "fwd", "bck"):
                helpers.add(f"upperarm_{label}_{suffix}")
        for helper in helpers:
            self.assertTrue(is_control_or_helper_bone(helper), helper)
            parents.setdefault(helper, "upperarm_l")
        self.assertEqual(auto_map_humanoid_bones(helpers), {})
        self.assertEqual(auto_map_humanoid_bones(parents), expected)
        actual = auto_map_humanoid_bones(parents, parent_map=parents, deform_bones=parents)
        self.assertEqual(actual, expected)
        self.assertEqual(validate_bone_map(actual, parents, parent_map=parents), ([], []))

    def test_ue4_spine(self):
        chain = ("pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "head")
        parents = dict(zip(chain, (None, *chain[:-1]), strict=True))
        expected = dict(zip(("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head"), chain, strict=True))
        self.assertEqual(auto_map_humanoid_bones(parents, parent_map=parents), expected)

    def test_vrm_thumbs_are_side_specific(self):
        expected = {slot: slot[0].lower() + slot[1:] for slot in HUMAN_BONES}
        for side, _ in SIDES:
            expected[side + "ThumbProximal"] = side.lower() + "ThumbMetacarpal"
            expected[side + "ThumbIntermediate"] = side.lower() + "ThumbProximal"
        parents = {bone: expected.get(HUMAN_BONE_PARENTS.get(slot)) for slot, bone in expected.items()}
        parents["index_metacarpal_l"] = "leftHand"
        self.assertEqual(auto_map_humanoid_bones(parents), expected)
        self.assertEqual(auto_map_humanoid_bones(parents, parent_map=parents), expected)
        parents["leftThumbIntermediate"] = "leftThumbProximal"
        expected.update(LeftThumbProximal="leftThumbProximal", LeftThumbIntermediate="leftThumbIntermediate")
        self.assertEqual(auto_map_humanoid_bones(parents), expected)
        self.assertEqual(auto_map_humanoid_bones(["leftThumbMetacarpal", "index_metacarpal_l"]), {})

    def test_cascadeur(self):
        expected = limbs() | {"Hips": "pelvis", "Spine": "stomach", "Chest": "chest", "Neck": "neck", "Head": "head"}
        for side, suffix in SIDES:
            expected[side + "UpperArm"] = "arm_" + suffix
            expected[side + "LowerArm"] = "forearm_" + suffix
            expected[side + "Toes"] = "toe_" + suffix
        self.assertEqual(auto_map_humanoid_bones(expected.values()), expected)

    def test_mmd_thumb_numbering_and_helpers(self):
        expected = {
            "Hips": "下半身", "Spine": "上半身", "Chest": "上半身2", "UpperChest": "上半身3", "Neck": "首", "Head": "頭",
            "LeftShoulder": "左肩", "LeftUpperArm": "左腕", "LeftLowerArm": "左ひじ", "LeftHand": "左手首",
            "LeftUpperLeg": "左足", "LeftLowerLeg": "左ひざ", "LeftFoot": "左足首", "LeftToes": "左つま先",
            "LeftEye": "左目", "RightEye": "右目",
        }
        helpers = "左腕捩 左肩P 左肩C 左足D 左ひざD 左足首D 左足先EX 左足ＩＫ 左親指先 ダミー 全ての親 操作中心 両目 グルーブ".split()
        for helper in helpers:
            self.assertTrue(is_control_or_helper_bone(helper), helper)
        for hips in ("センター", "腰", "下半身"):
            self.assertEqual(auto_map_humanoid_bones([hips]), {"Hips": hips})
        for digits in ("０１２", "012", "123", "１２３"):
            with self.subTest(digits=digits):
                for joint, digit in zip(JOINTS, digits, strict=True):
                    expected["LeftThumb" + joint] = "左親指" + digit
                bones = [*expected.values(), "腰", "センター", *helpers]
                self.assertEqual(auto_map_humanoid_bones(bones), expected)
