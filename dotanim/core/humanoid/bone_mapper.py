# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Resolve Unity HumanBodyBones against common rigs and portable JSON presets."""

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from os import PathLike
from unicodedata import normalize

from .avatar_meta import HumanDescription
from .human_trait import HUMAN_BONE_PARENTS, HUMAN_BONES, REQUIRED_HUMAN_BONES
from ..i18n_catalog import Message

_PREFIX = re.compile(r"^(?:mixamorig\d*:|bip\d+[_ .:-]+|valvebiped[.:]|j_bip_[clr]_|def[_.-])")
_ORG_PREFIXES = ("org-", "org_")
_CONTROL_PREFIXES = ("c_", "cc_", "mch-", "mch_", "wgt-", "wgt_", "ctrl_", "ctrl-", "ctl_", "ctl-",
                     "ik_", "fk_", "tgt_", "trg_", *_ORG_PREFIXES)
_HELPER_SEGMENTS = frozenset(("ik", "fk", "pole", "target", "ctrl", "ctl", "wgt", "widget", "mch", "twist",
                              "roll", "offset", "ref", "pin", "aim", "snap", "helper", "driver", "mech"))
_SIDES = (("Left", "L", "左"), ("Right", "R", "右"))
_DIGITS = (("Thumb", "親指"), ("Index", "人指"), ("Middle", "中指"), ("Ring", "薬指"), ("Little", "小指"))
_JOINTS = ("Proximal", "Intermediate", "Distal")


def _bone_leaf(name: str) -> str:
    return normalize("NFKC", name).rsplit(":", 1)[-1].strip().casefold()


def is_control_or_helper_bone(name: str) -> bool:
    """Recognize control and helper markers in the bone's unqualified name."""
    leaf = _bone_leaf(name)
    return leaf.startswith(_CONTROL_PREFIXES) or not _HELPER_SEGMENTS.isdisjoint(re.split(r"[\W_]+", leaf))


def _alias_key(name: str) -> str:
    name = normalize("NFKC", name).strip().casefold()
    if name == "root.x":  # Only the literal ARP root is a Hips fallback.
        return name
    while match := _PREFIX.match(name):
        prefix = match[0]
        name = name[match.end():]
        if prefix.startswith("j_bip_") and prefix[-2] != 'c':
            name += prefix[-2]
    if name.startswith(_ORG_PREFIXES):
        name = name[4:]
    return "".join(char for char in name if char.isalnum())


def _aliases() -> dict[str, tuple[str, ...]]:
    names = {human: [human] for human in HUMAN_BONES}
    names["Hips"] += ["Pelvis", "下半身", "Lower Body", "腰", "Waist", "センター", "Center", "Centre", "root.x"]
    names["Spine"] += ["上半身", "Upper Body"]
    names["Chest"] += ["Spine1", "上半身2", "Upper Body 2"]
    names["UpperChest"] += ["Spine2", "上半身3", "Upper Body 3"]
    names["Neck"] += ["Neck1", "首"]
    names["Head"] += ["頭"]
    names["Jaw"] += ["あご", "顎"]
    names["Spine"].append("Spine_01")
    names["Chest"].append("Spine_02")
    # UE5 branches to the clavicles and neck at spine_05; UE4 does so at spine_03.
    names["UpperChest"] += ["Spine_05", "Spine_03"]
    names["Neck"].append("Neck_01")
    names["Jaw"].append("LowerJaw")
    for human, alias in (("Spine", "spine_01.x"), ("Chest", "spine_02.x"), ("UpperChest", "spine_03.x"),
                         ("Neck", "neck.x"), ("Head", "head.x"), ("Jaw", "jaw.x"), ("Jaw", "jawbone.x")):
        names[human].append(alias)
    for side, short, jp in _SIDES:
        for joint, japanese, *alternates in (
            ("Shoulder", "肩", "Clavicle", "Collar"), ("UpperArm", "腕", "Arm"),
            ("LowerArm", "ひじ", "ForeArm", "Elbow", "肘"), ("Hand", "手首", "Wrist"),
            ("UpperLeg", "足", "UpLeg", "Thigh"), ("LowerLeg", "ひざ", "Leg", "Shin", "Knee", "膝"),
            ("Foot", "足首", "Ankle"), ("Toes", "つま先", "Toe", "ToeBase", "Toe0"), ("Eye", "目"),
        ):
            for alias in (joint, *alternates):
                names[side + joint] += [side + alias, alias + short, short + alias, alias + side]
            names[side + joint] += [jp + japanese, *(jp + alias for alias in alternates if not alias.isascii())]
        for joint, alias in (("LowerLeg", "Calf"), ("Toes", "Ball")):
            names[side + joint] += [side + alias, alias + short, short + alias, alias + side]
        for joint, alias in (("UpperArm", "arm_stretch"), ("LowerArm", "forearm_stretch"),
                             ("UpperLeg", "thigh_stretch"), ("LowerLeg", "leg_stretch"), ("Toes", "toes_01")):
            names[side + joint].append(f"{alias}.{short}")
        for digit, japanese in _DIGITS:
            for index, joint in enumerate(_JOINTS, 1):
                stem = digit + joint
                number_jp = index - 1 if digit == "Thumb" else index
                aliases = names[side + stem]
                aliases += [stem + short, short + stem, stem + side, f"{side}Hand{digit}{index}",
                            f"{side}{digit}{index}", f"{digit}{index}{short}", f"{short}{digit}{index}",
                            f"{digit}{index:02d}{short}", f"f{digit}{index:02d}{short}", f"{jp}{japanese}{number_jp}"]
                if digit == "Index":
                    aliases.append(f"{jp}人差指{number_jp}")
                if digit == "Little":
                    aliases += [f"{side}HandPinky{index}", f"{side}Pinky{index}", f"Pinky{index}{short}"]
                    aliases += [f"{side}HandPinky{index:02d}", f"{side}Pinky{index:02d}",
                                f"Pinky{index:02d}{short}", f"{short}Pinky{index:02d}"]
    return {human: tuple(dict.fromkeys(map(_alias_key, aliases))) for human, aliases in names.items()}


_ALIASES = _aliases()


def _infer_joints(
    mapping: dict[str, str], used: set[str], existing: set[str], parents: dict[str, str | None], deform_set: set[str],
) -> None:
    anatomical = {bone for bone in (deform_set & existing if deform_set else existing)
                  if not is_control_or_helper_bone(bone)}

    def fill(humans: tuple[str, ...], bones: list[str]) -> None:
        if any(mapping[human] != bone if human in mapping else bone in used
               for human, bone in zip(humans, bones, strict=True)):
            return
        mapping.update(zip(humans, bones, strict=True))
        used.update(bones)

    def fill_gap(start: str, middle: str, end: str) -> None:
        if start not in mapping or end not in mapping or middle in mapping:
            return
        between = parents.get(mapping[end])
        if between is not None and between in anatomical and parents.get(between) == mapping[start]:
            fill((middle,), [between])

    fill_gap("Hips", "Spine", "Chest")
    fill_gap("Spine", "Chest", "Neck")
    fill_gap("Chest", "Neck", "Head")
    children: dict[str, list[str]] = defaultdict(list)
    for bone, parent in parents.items():
        if bone in anatomical and parent is not None and parent in existing:
            children[parent].append(bone)

    for side, _, _ in _SIDES:
        fill_gap(side + "UpperArm", side + "LowerArm", side + "Hand")
        fill_gap(side + "UpperLeg", side + "LowerLeg", side + "Foot")
        hand = mapping.get(side + "Hand")
        if hand is None:
            continue
        digits = {digit: tuple(side + digit + joint for joint in _JOINTS) for digit, _ in _DIGITS}
        unlabelled = []
        for first in children[hand]:
            if len(children[first]) != 1:
                continue
            second = children[first][0]
            if len(children[second]) != 1:
                continue
            chain = [first, second, children[second][0]]
            if len(set(chain)) != 3 or hand in chain:
                continue
            anchored = [digit for digit, joints in digits.items()
                        if any(mapping.get(joint) in chain for joint in joints)]
            hints = anchored or [digit for digit, jp in _DIGITS
                                 if any(digit.casefold() in _alias_key(bone) or jp in bone
                                        or (digit == "Little" and "pinky" in _alias_key(bone)) for bone in chain)]
            if len(hints) == 1:
                fill(digits[hints[0]], chain)
            elif not hints and not used.intersection(chain):
                unlabelled.append(chain)
        remaining = [joints for joints in digits.values() if not any(joint in mapping for joint in joints)]
        if len(unlabelled) == len(remaining) == 1:
            fill(remaining[0], unlabelled[0])


def auto_map_humanoid_bones(
    bone_names: Iterable[str], *, parent_map: dict[str, str | None] | None = None,
    human_description: HumanDescription | None = None, fill_missing: bool = True,
    deform_bones: Iterable[str] | None = None,
) -> dict[str, str]:
    """Apply metadata bindings and optionally fill gaps using aliases and topology."""
    existing = set(bone_names)
    mapping: dict[str, str] = {}
    used: set[str] = set()
    if human_description is not None:
        for human in HUMAN_BONES:
            bone = human_description.bone_map.get(human)
            if bone is not None and bone in existing and bone not in used:
                mapping[human] = bone
                used.add(bone)
        if not fill_missing:
            return mapping

    deform_set = set(deform_bones or ())
    candidates: dict[str, list[tuple[bool, int, str]]] = defaultdict(list)
    for bone in existing:
        non_deform = bool(deform_set) and bone not in deform_set
        helper = is_control_or_helper_bone(bone)
        if non_deform and helper:
            continue
        helper_rank = 0
        if helper:
            helper_rank = 1 if _bone_leaf(bone).startswith(_ORG_PREFIXES) else 2
        candidates[_alias_key(bone)].append((non_deform, helper_rank, bone))
    for human, aliases in _ALIASES.items():
        if human in mapping:
            continue
        options = [(alias == "root.x", non_deform, helper_rank, index, bone.casefold() != human.casefold(),
                    bone.casefold(), bone)
                   for index, alias in enumerate(aliases) for non_deform, helper_rank, bone in candidates.get(alias, ())
                   if bone not in used]
        if options:
            bone = min(options)[-1]
            mapping[human] = bone
            used.add(bone)
    if parent_map:
        _infer_joints(mapping, used, existing, parent_map, deform_set)
    return mapping


_TEMPLATE_PREFIX = re.compile(r'^bip\d+[_ .:-]+', re.IGNORECASE)


def _template_leaf(name: str) -> str:
    return _TEMPLATE_PREFIX.sub('', name.rsplit('/', 1)[-1].rsplit(':', 1)[-1])


def resolve_template_bones(template: dict[str, str], rig_bones: Iterable[str],
                           ) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Prefer exact bindings, then unique leaves, then unique case-insensitive matches."""
    existing = set(rig_bones)
    leaves = {bone: _template_leaf(bone) for bone in existing}
    claims: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for human, name in template.items():
        leaf = _template_leaf(name)
        if name in existing:
            claims[name].append((0, human))
            continue
        candidates = [bone for bone, stripped in leaves.items() if stripped == leaf]
        tier = 1
        if not candidates:
            tier = 2
            candidates = [bone for bone, stripped in leaves.items() if bone.casefold() == name.casefold()
                          or stripped.casefold() == leaf.casefold()]
        if len(candidates) == 1:
            claims[candidates[0]].append((tier, human))
    resolved = {}
    for bone, options in claims.items():
        best = min(tier for tier, _ in options)
        winners = [human for tier, human in options if tier == best]
        if len(winners) == 1:
            resolved[winners[0]] = bone
    return resolved, [(human, name) for human, name in template.items() if human not in resolved]


def validate_bone_map(bone_map: dict[str, str], rig_bones: Iterable[str], *,
                      parent_map: dict[str, str | None] | None = None) -> tuple[list[str], list[str]]:
    """Return missing required names and invalid bindings (including optional ancestry checks)."""
    existing = set(rig_bones)
    missing = sorted(human for human in REQUIRED_HUMAN_BONES if bone_map.get(human) not in existing)
    invalid = sorted(set(bone_map.values()) - existing)
    if parent_map is not None:
        for human, bone in bone_map.items():
            ancestor = HUMAN_BONE_PARENTS.get(human)
            while ancestor and ancestor not in bone_map:
                ancestor = HUMAN_BONE_PARENTS[ancestor]
            if ancestor:
                parent = parent_map.get(bone)
                visited = {bone}
                while parent and parent not in visited and parent != bone_map[ancestor]:
                    visited.add(parent)
                    parent = parent_map.get(parent)
                if parent != bone_map[ancestor] or parent in visited:
                    invalid.append(Message('{human} ({bone}) must descend from {ancestor} ({parent})',
                                           human=human, bone=bone, ancestor=ancestor, parent=bone_map[ancestor]))
    return missing, invalid


def save_bone_map_preset(bone_map: dict[str, str], path: str | PathLike[str], *, rig_name: str = "") -> None:
    """Write a portable, UTF-8 JSON mapping preset."""
    with open(path, "w", encoding="utf-8", newline="\n") as target:
        json.dump({"rig_name": rig_name, "bone_map": bone_map}, target, ensure_ascii=False, indent=2, sort_keys=True)
        target.write("\n")


def load_bone_map_preset(path: str | PathLike[str]) -> dict[str, str]:
    """Read and validate the mapping in a JSON preset."""
    with open(path, encoding="utf-8-sig") as source:
        preset = json.load(source)
    mapping = preset.get("bone_map") if isinstance(preset, dict) else None
    if not isinstance(mapping, dict) or any(human not in HUMAN_BONES or not isinstance(bone, str) or not bone
                                            for human, bone in mapping.items()):
        raise ValueError("Expected a JSON preset with a bone_map of human names to rig bone names")
    return mapping
