# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Conservative resolution of a numbered spine below the shoulder branch."""

import unittest

import _core_import  # noqa: F401

from dotanim.core.humanoid.avatar_meta import HumanDescription
from dotanim.core.humanoid.bone_mapper import auto_map_humanoid_bones


def torso(*segments):
    chain = (*segments, "neck")
    return dict(zip(chain, (None, *segments), strict=True)) | {
        "LeftShoulder": segments[-1],
        "RightShoulder": segments[-1],
    }


PARENTS = torso("hip", "spine01", "spine02", "chest")
BASE = {
    "Hips": "hip",
    "Spine": "spine01",
    "Chest": "chest",
    "Neck": "neck",
    "LeftShoulder": "LeftShoulder",
    "RightShoulder": "RightShoulder",
}
RESOLVED = BASE | {"Chest": "spine02", "UpperChest": "chest"}


class NumberedTorso(unittest.TestCase):
    def test_order_and_deform_information(self):
        names = list(PARENTS)
        for order in (names, names[::-1], names[1::2] + names[::2]):
            parents = {bone: PARENTS[bone] for bone in order}
            for deform in (None, set(), set(names)):
                with self.subTest(order=order, deform=deform):
                    mapping = auto_map_humanoid_bones(order, parent_map=parents, deform_bones=deform)
                    self.assertEqual(mapping, RESOLVED)

    def test_normalized_names_preserve_namespace_and_other_slots(self):
        def qualify(bone):
            return "Hero:Rig|" + bone.replace("spine", "Spine_")

        parents = {qualify(bone): qualify(parent) if parent else None for bone, parent in PARENTS.items()}
        parents["Hero:Rig|Head"] = qualify("neck")
        expected = {slot: qualify(bone) for slot, bone in RESOLVED.items()}
        self.assertEqual(auto_map_humanoid_bones(parents, parent_map=parents), expected | {"Head": "Hero:Rig|Head"})

    def test_missing_anchors_or_parent_evidence(self):
        self.assertEqual(auto_map_humanoid_bones(PARENTS), BASE)
        for bone in PARENTS:
            with self.subTest(bone=bone):
                partial = PARENTS.copy()
                del partial[bone]
                self.assertEqual(auto_map_humanoid_bones(PARENTS, parent_map=partial), BASE)
                expected = {slot: name for slot, name in BASE.items() if name != bone}
                if bone == "chest":
                    expected["Chest"] = "spine02"
                self.assertEqual(auto_map_humanoid_bones(partial, parent_map=PARENTS), expected)

    def test_contradictions_ambiguity_and_cycles(self):
        for changes in (
            {"spine01": None},
            {"spine02": "hip"},
            {"chest": "spine01"},
            {"neck": "spine02"},
            {"LeftShoulder": "neck"},
            {"RightShoulder": "spine01"},
            {"z:spine01": "hip"},
            {"other:spine02": "spine01"},
            {"other:chest": "spine02"},
            {"spine1": "spine01"},
            {"hip": "neck"},
            {"hip": "root", "root": "root"},
        ):
            with self.subTest(changes=changes):
                parents = PARENTS | changes
                self.assertEqual(auto_map_humanoid_bones(parents, parent_map=parents), BASE)

    def test_no_helper_non_numbered_or_non_deforming_intermediate(self):
        for middle in ("helper", "Spine02_twist", "ORG-spine02", "Torso", "ChestLower", "spine07"):
            with self.subTest(middle=middle):
                parents = torso("hip", "spine01", middle, "chest")
                self.assertEqual(auto_map_humanoid_bones(parents, parent_map=parents), BASE)
        deform = PARENTS.keys() - {"spine02"}
        self.assertEqual(auto_map_humanoid_bones(PARENTS, parent_map=PARENTS, deform_bones=deform), BASE)

    def test_metadata_precedence_and_claimed_middle(self):
        for bindings in (
            {"Chest": "chest"},
            {"Chest": "spine02"},
            {"Head": "spine02"},
            {"UpperChest": "spine02"},
        ):
            with self.subTest(bindings=bindings):
                description = HumanDescription(bone_map=bindings.copy())
                options = {"parent_map": PARENTS, "human_description": description}
                self.assertEqual(auto_map_humanoid_bones(PARENTS, **options), BASE | bindings)
                self.assertEqual(auto_map_humanoid_bones(PARENTS, fill_missing=False, **options), bindings)
                self.assertEqual(description.bone_map, bindings)

    def test_unrelated_metadata_and_root_above_hips(self):
        parents = PARENTS | {"root": None, "hip": "root", "custom": "neck"}
        description = HumanDescription(bone_map={"Head": "custom"})
        mapping = auto_map_humanoid_bones(parents, parent_map=parents, human_description=description)
        self.assertEqual(mapping, RESOLVED | {"Head": "custom"})

    def test_existing_segment_choices(self):
        soma = RESOLVED | {"Hips": "hips", "Spine": "spine1", "Chest": "spine2"}
        for segments, expected in (
            (("hip", "spine01", "chest"), BASE),
            (("hip", "spine01", "spine02", "spine03"), RESOLVED | {"UpperChest": "spine03"}),
            (("hip", "spine01", "spine02", "extra", "chest"), BASE),
            (("hip", "spine01", "spine02", "spine03", "chest"), BASE | {"UpperChest": "spine03"}),
            (("hips", "spine1", "spine2", "chest"), soma),
        ):
            with self.subTest(segments=segments):
                parents = torso(*segments)
                self.assertEqual(auto_map_humanoid_bones(parents, parent_map=parents), expected)

    def test_rig_specific_chains(self):
        slots = ("Hips", "Spine", "Chest", "UpperChest")
        for segments in (
            ("root.x", "spine_01.x", "spine_02.x", "spine_03.x"),
            ("CC_Base_Hip", "CC_Base_Waist", "CC_Base_Spine01", "CC_Base_Spine02"),
            ("DEF-spine", "DEF-spine.001", "DEF-spine.002", "DEF-spine.003"),
        ):
            with self.subTest(segments=segments):
                parents = torso(*segments)
                expected = BASE | dict(zip(slots, segments, strict=True))
                if segments[0] == "DEF-spine":
                    del parents["neck"]
                    parents["DEF-spine.004"] = segments[-1]
                    parents["DEF-spine.005"] = "DEF-spine.004"
                    parents["DEF-spine.006"] = "DEF-spine.005"
                    expected.update(Neck="DEF-spine.004", Head="DEF-spine.006")
                self.assertEqual(auto_map_humanoid_bones(parents, parent_map=parents), expected)
