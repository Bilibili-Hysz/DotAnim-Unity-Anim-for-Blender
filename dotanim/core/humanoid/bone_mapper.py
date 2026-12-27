# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Resolve Unity HumanBodyBones against common rigs and portable JSON presets."""

import json
import re
from collections import Counter
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from os import PathLike, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from unicodedata import normalize

from ..yaml_lexer import read_bounded_text
from .avatar_meta import HumanDescription
from .human_trait import HUMAN_BONE_PARENTS, HUMAN_BONES, REQUIRED_HUMAN_BONES

_MAX_PRESET_BYTES = 16 * 1024 * 1024
_PREFIX = re.compile(
    r"^(?:mixamorig\d*:|bip\d+[_ .:-]+|valvebiped[.:]|j_(?:bip|adj)_([clr])_|def[_.-]|"
    r"cc_base_|rl_|b_|bn_|bone_|jnt_|sk_)"
)
_ORG_PREFIXES = ("org-", "org_")
_CONTROL_PREFIXES = (
    "c_",
    "cc_",
    "mch-",
    "mch_",
    "wgt-",
    "wgt_",
    "ctrl_",
    "ctrl-",
    "ctl_",
    "ctl-",
    "ik_",
    "fk_",
    "tgt_",
    "trg_",
    "j_sec_",
    *_ORG_PREFIXES,
)
_HELPER_SEGMENTS = frozenset(
    (
        "ik",
        "fk",
        "pole",
        "target",
        "ctrl",
        "ctl",
        "wgt",
        "widget",
        "mch",
        "twist",
        "roll",
        "offset",
        "ref",
        "pin",
        "aim",
        "snap",
        "helper",
        "driver",
        "mech",
        "vb",
        "interaction",
        "out",
        "in",
        "bicep",
        "tricep",
        "pec",
        "lat",
        "deltoid",
        "fwd",
        "bck",
        "scap",
        "weapon",
        "prop",
        "attach",
        "socket",
        "palm",
        "breast",
        "boob",
        "skirt",
        "hair",
        "tail",
        "ear",
        "wing",
        "dummy",
    )
)
_COMPOUND_HELPER = re.compile(r"twist|metacarpal|corrective|eyelid|eyebrow|eyelash|^facial_.*(?:teeth|tongue)")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_NAME_BOUNDARIES = re.compile(r"[\W_]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_ACCESSORY_TOKENS = {
    "hair",
    "bang",
    "bangs",
    "ahoge",
    "ribbon",
    "skirt",
    "coat",
    "cloak",
    "cape",
    "dress",
    "apron",
    "tail",
    "wing",
    "wings",
    "cloth",
    "sleeve",
    "frill",
    "scarf",
    "hairpin",
    "ponytail",
    "twintail",
    "ear",
    "ears",
    "bow",
    "hat",
}
_CJK_ACCESSORY_TERMS = (
    "髪", "スカート", "リボン", "尻尾", "しっぽ", "ケモミミ", "羽根", "マント",
    "头发", "刘海", "頭髮", "劉海",
)
_SEGMENT_SEPARATOR = re.compile(r"[\W_\d]+")
_MMD_HELPER = re.compile(
    r"捩|肩[pc]|足d|(?:ひざ|膝)d|足首d|足先ex"
    r"|[^\W\d_a-z]ik|ダミー|全ての親|操作中心|両目|グルーブ"
)
_MMD_TIP = re.compile(r"先(?:[lr])?\d*$")
_MMD_TOE = re.compile(r"つま先(?:[lr])?\d*$")
_RIGIFY_SPLIT = re.compile(r"(def[_.-](?:upper_arm|forearm|thigh|shin)\.[lr])\.00[12]")
_RIGIFY_SPINE = {
    "def-spine": "Hips",
    "def-spine.001": "Spine",
    "def-spine.002": "Chest",
    "def-spine.003": "UpperChest",
    "def-spine.004": "Neck",
    "def-spine.006": "Head",
}
_RIGIFY_SPINE_CHAIN = {"def-spine.005", *_RIGIFY_SPINE}
_CC_SPINE = {"waist": "Spine", "spine01": "Chest", "spine02": "UpperChest"}
_NECK_TWIST = re.compile(r"(?:(?:cc_base|rl)_)?neck[_. -]?twist[_. -]?01")
_SIDES = (("Left", "L", "左"), ("Right", "R", "右"))
_DIGITS = (("Thumb", "親指"), ("Index", "人指"), ("Middle", "中指"), ("Ring", "薬指"), ("Little", "小指"))
_JOINTS = ("Proximal", "Intermediate", "Distal")
_DIGIT_ALIASES = {"Index": ("Fore",), "Middle": ("Mid",), "Ring": ("Third",), "Little": ("Pinky", "Small")}
_LOCAL_DIGIT_ALIASES = {"Thumb": ("拇指", "大拇指"), "Index": ("人差指", "食指"), "Ring": ("无名指",)}


def _bone_leaf(name: str) -> str:
    return re.split(r"[:|]", normalize("NFKC", name))[-1].strip()


def _strip_prefixes(name: str) -> str:
    sides = []
    while match := _PREFIX.match(name):
        name = name[match.end() :]
        if match[1] in ("l", "r"):
            sides.append(match[1])
    return name + "".join(f"_{side}" for side in reversed(sides))


def _compact(name: str) -> str:
    return "".join(char for char in name if char.isalnum())


def _is_helper_leaf(leaf: str) -> bool:
    folded = leaf.casefold()
    stripped = _strip_prefixes(folded)
    segments = _SEGMENT_SEPARATOR.split(_CAMEL_BOUNDARY.sub("_", leaf).casefold())
    compact = _compact(stripped)
    return (
        stripped.startswith(_CONTROL_PREFIXES)
        or not _HELPER_SEGMENTS.isdisjoint(segments)
        or _COMPOUND_HELPER.search(stripped) is not None
        or _RIGIFY_SPLIT.fullmatch(folded) is not None
        or _MMD_HELPER.search(compact) is not None
        or (_MMD_TIP.search(compact) is not None and _MMD_TOE.search(compact) is None)
    )


def is_control_or_helper_bone(name: str) -> bool:
    """Recognize control and helper markers in the bone's unqualified name."""
    return _is_helper_leaf(_bone_leaf(name))


def _alias_key(name: str) -> str:
    name = normalize("NFKC", name).strip().casefold()
    if name == "root.x":  # Only the literal ARP root is a Hips fallback.
        return name
    name = _strip_prefixes(name)
    if name.startswith(_ORG_PREFIXES):
        name = name[4:]
    return _compact(name)


def _sided(stem: str, side: str, short: str) -> tuple[str, ...]:
    return side + stem, stem + short, short + stem, stem + side


def _localized(stem: str, short: str, east_asian_side: str) -> tuple[str, ...]:
    return east_asian_side + stem, stem + short, short + stem


def _numbered_fingers(digit: str, index: int, side: str, short: str, east_asian_side: str) -> list[str]:
    aliases = []
    for stem in (digit, *_DIGIT_ALIASES.get(digit, ())):
        for number in (str(index), f"{index:02d}"):
            for label in (stem, stem + "Finger", "Hand" + stem, "Finger" + stem, "f" + stem):
                aliases.extend(_sided(label + number, side, short))
    for stem in _LOCAL_DIGIT_ALIASES.get(digit, ()):
        aliases.extend(_localized(stem + str(index), short, east_asian_side))
    return aliases


def _aliases() -> dict[str, tuple[str, ...]]:
    names = {human: [human] for human in HUMAN_BONES}
    names["Hips"] += ["Pelvis", "下半身", "Lower Body", "Hip", "腰", "Waist", "センター", "Center", "Centre", "root.x"]
    names["Spine"] += ["上半身", "Upper Body", "Spine0", "Spine01", "AbdomenLower", "Stomach"]
    names["Chest"] += [
        "Spine1",
        "上半身2",
        "Upper Body 2",
        "Spine02",
        "Torso",
        "UpperTorso",
        "ChestLower",
        "AbdomenUpper",
    ]
    # UE5 branches to the clavicles and neck at spine_05; UE4 does so at spine_03.
    names["UpperChest"] += [
        "Spine2",
        "上半身3",
        "Upper Body 3",
        "Spine05",
        "Spine04",
        "Spine03",
        "Chest1",
        "Chest2",
        "Chest02",
        "ChestUpper",
    ]
    names["Neck"] += ["Neck1", "首", "Neck01", "Neck0", "NeckLower", "脖子", "颈", "颈部", "Neck02", "NeckTwist01"]
    names["Head"] += ["頭", "Head01", "头", "头部"]
    names["Jaw"] += ["あご", "顎", "LowerJaw", "Chin", "下顎", "下あご", "下巴", "下颌", "FACIAL_C_Jaw", "JawRoot"]
    for human, alias in (
        ("Spine", "spine_01.x"),
        ("Chest", "spine_02.x"),
        ("UpperChest", "spine_03.x"),
        ("Neck", "neck.x"),
        ("Head", "head.x"),
        ("Jaw", "jaw.x"),
        ("Jaw", "jawbone.x"),
    ):
        names[human].append(alias)
    for side, short, east_asian_side in _SIDES:
        for joint, latin, localized in (
            ("Shoulder", ("Clavicle", "Collar", "Collarbone", "Sholder"), ("肩",)),
            ("UpperArm", ("Arm", "ArmUpper", "Humerus", "ShldrBend"), ("腕", "臂", "上臂", "大臂")),
            ("LowerArm", ("ForeArm", "Elbow", "ArmLower", "Radius", "ForearmBend"), ("ひじ", "肘", "前臂", "小臂")),
            ("Hand", ("Wrist", "Palm"), ("手首", "手", "手腕")),
            ("UpperLeg", ("UpLeg", "Thigh", "LegUpper", "Femur", "ThighBend"), ("足", "腿", "大腿")),
            ("LowerLeg", ("Leg", "Shin", "Knee", "Calf", "LegLower", "Tibia"), ("ひざ", "膝", "小腿")),
            ("Foot", ("Ankle",), ("足首", "脚", "脚踝")),
            ("Toes", ("Toe", "ToeBase", "Toe0", "Ball", "FootToe", "ForeFoot"), ("つま先", "脚趾", "脚尖")),
            ("Eye", ("FaceEye", "Eyes", "Eyeball"), ("目", "眼", "眼球")),
        ):
            for alias in (joint, *latin):
                names[side + joint].extend(_sided(alias, side, short))
            for alias in localized:
                names[side + joint].extend(_localized(alias, short, east_asian_side))
        names[side + "Eye"].append(f"FACIAL_{short}_Eye")
        for joint, alias in (
            ("UpperArm", "arm_stretch"),
            ("LowerArm", "forearm_stretch"),
            ("UpperLeg", "thigh_stretch"),
            ("LowerLeg", "leg_stretch"),
            ("Toes", "toes_01"),
        ):
            names[side + joint].append(f"{alias}.{short}")
        for digit, japanese in _DIGITS:
            for index, joint in enumerate(_JOINTS, 1):
                stem = digit + joint
                number_jp = index - 1 if digit == "Thumb" else index
                aliases = names[side + stem]
                aliases.extend(_sided(stem, side, short))
                aliases += [
                    f"{side}Hand{digit}{index}",
                    f"{side}{digit}{index}",
                    f"{digit}{index}{short}",
                    f"{short}{digit}{index}",
                    f"{digit}{index:02d}{short}",
                    f"f{digit}{index:02d}{short}",
                ]
                aliases.extend(_localized(japanese + str(number_jp), short, east_asian_side))
                aliases.extend(_numbered_fingers(digit, index, side, short, east_asian_side))
                letter = "abc"[index - 1]
                for label in (digit, digit + "Finger", *_DIGIT_ALIASES.get(digit, ())):
                    aliases.extend(_sided(label + letter, side, short))
                    aliases.extend(_sided(label + joint, side, short))
    return {human: tuple(dict.fromkeys(map(_alias_key, aliases))) for human, aliases in names.items()}


_ALIASES = _aliases()
_PALM_KEYS = {_alias_key(name) for side, short, _ in _SIDES for name in _sided("Palm", side, short)}
_THUMB_KEYS = {
    side: tuple(
        frozenset(
            map(
                _alias_key,
                _numbered_fingers("Thumb", i, side, short, east_asian_side)
                + list(_localized(f"親指{i}", short, east_asian_side)),
            )
        )
        for i in range(4)
    )
    for side, short, east_asian_side in _SIDES
}


def _candidate_key(leaf: str, rigify_spine: bool) -> tuple[str, bool, bool] | None:
    # Return the alias key, whether it is a last resort, and whether it is an ORG bone.
    key = _alias_key(leaf)
    folded = leaf.casefold()
    if rigify_spine and (human := _RIGIFY_SPINE.get(folded)):
        return _alias_key(human), False, False
    if folded.startswith(("cc_base_", "rl_")) and (human := _CC_SPINE.get(key)):
        return _alias_key(human), False, False
    if split := _RIGIFY_SPLIT.fullmatch(folded):
        return _alias_key(split[1]), True, False
    # Preserve Character Creator's neck fallback, excluding UE corrective names.
    if _NECK_TWIST.fullmatch(folded) and not folded.startswith("neck_twist_"):
        return key, True, False
    # Only the VRM spelling is eligible for the contextual thumb rule below.
    if folded in ("leftthumbmetacarpal", "rightthumbmetacarpal"):
        return folded, False, False
    # Generic rigs can name their hand Palm. Rigify's DEF-palm bones are metacarpals.
    if key in _PALM_KEYS and not folded.startswith((*_CONTROL_PREFIXES, "def-", "def_", "def.")):
        return key, True, False
    if folded.startswith(_ORG_PREFIXES) and not _is_helper_leaf(leaf[4:]):
        return key, False, True
    if not _is_helper_leaf(leaf):
        return key, key == "root.x", False
    return None


_Candidates = dict[str, list[tuple[bool, bool, bool, str]]]


def _unique_candidates(candidates: _Candidates) -> dict[str, str]:
    unique = {}
    for key, options in candidates.items():
        best = min(options)
        if sum(option[:3] == best[:3] for option in options) == 1:
            unique[key] = best[-1]
    return unique


def _disambiguate_aliases(
    keys: set[str], unique: dict[str, str], parents: dict[str, str | None], mapping: dict[str, str]
) -> dict[str, str | None]:
    """Resolve overlapping names against the original candidates before moving any aliases."""

    def chain(names: tuple[str, ...], *, signature: bool = False) -> bool:
        if not all(name in unique for name in names):
            return False
        bones = [unique[name] for name in names]
        for parent, child in zip(bones, bones[1:]):
            if child in parents:
                if parents[child] != parent:
                    return False
            elif not signature or parent.removesuffix(_bone_leaf(parent)) != child.removesuffix(_bone_leaf(child)):
                return False
        return True

    overrides: dict[str, str | None] = {}
    torso = ("hips", "spine1", "spine2", "chest")
    numbered = keys.isdisjoint(_ALIASES["Spine"]) and keys.intersection(_ALIASES["UpperChest"]) == {"spine2"}
    soma = numbered and chain((*torso, "neck1", "neck2", "head"), signature=True)
    if numbered and (soma or chain(torso)) and mapping.get("Chest") != unique["chest"]:
        overrides.update(spine1="spine", spine2="chest", chest="upperchest")

    for side, short, east_asian_side in _SIDES:
        upper_leg = side + "UpperLeg"
        leg_keys = set(map(_alias_key, _sided("Leg", side, short)))
        knee_keys = set(map(_alias_key, _sided("Knee", side, short)))
        prefix = side.casefold()
        leg, shin, foot = (prefix + joint for joint in ("leg", "shin", "foot"))
        if keys.isdisjoint(_ALIASES[upper_leg]):
            if keys & knee_keys:
                overrides.update(dict.fromkeys(keys & leg_keys, _alias_key(upper_leg)))
            elif (
                upper_leg not in mapping
                and chain(("hips", leg, shin, foot), signature=soma)
                and mapping.get(side + "LowerLeg") != unique[leg]
            ):
                overrides[leg] = _alias_key(upper_leg)

        thumb = prefix + "thumb"
        metacarpal = thumb + "metacarpal"
        proximal = thumb + "proximal"
        intermediate = thumb + "intermediate"
        distal = thumb + "distal"
        if intermediate not in keys and chain((metacarpal, proximal, distal), signature=True):
            overrides[metacarpal] = proximal
            overrides[proximal] = intermediate

        *zero_based, fourth = _THUMB_KEYS[side]
        if all(keys & forms for forms in zero_based) and not keys & fourth:
            for joint, forms in zip(_JOINTS, zero_based, strict=True):
                overrides.update(dict.fromkeys(forms, _alias_key(side + "Thumb" + joint)))
        elif keys & fourth:
            # Existing PMX aliases use 0..2. Shift only a complete 1..3 chain.
            japanese = [set(map(_alias_key, _localized(f"親指{i}", short, east_asian_side))) for i in range(4)]
            if keys.isdisjoint(japanese[0]) and all(keys & forms for forms in japanese[1:]):
                for joint, forms in zip(_JOINTS, japanese[1:], strict=True):
                    overrides.update(dict.fromkeys(keys & forms, _alias_key(side + "Thumb" + joint)))

        if not soma:
            continue
        hand = prefix + "hand"
        for digit in ("Index", "Middle", "Ring", "Little"):
            label = "pinky" if digit == "Little" else digit.casefold()
            stem = hand + label if hand + label + "1" in keys else prefix + label
            links = tuple(stem + str(index) for index in range(1, 5))
            end = stem + "end"
            sequence = (hand, *links, end) if end in keys else (hand, *links)
            if not chain(sequence, signature=end in keys) or keys.intersection((stem + "0", stem + "5")):
                continue
            humans = tuple(side + digit + joint for joint in _JOINTS)
            if any(
                keys.intersection(_ALIASES[human]) != {key} or mapping.get(human) == unique[key]
                for human, key in zip(humans, links[:3], strict=True)
            ):
                continue
            overrides[links[0]] = None
            for key, human in zip(links[1:], humans, strict=True):
                overrides[key] = _alias_key(human)
    return overrides


def _shoulder_branch_parent(shoulder: str, parents: Mapping[str, str | None]) -> str | None:
    """Ignore only explicitly labelled intermediates above a mapped clavicle."""
    parent = parents.get(shoulder)
    visited = {shoulder}
    while parent and parent not in visited:
        tokens = _NAME_BOUNDARIES.split(_bone_leaf(parent))
        if not {token.casefold().rstrip("0123456789") for token in tokens} & {"helper", "twist", "deltoid"}:
            return parent
        visited.add(parent)
        parent = parents.get(parent)
    return None


def _resolve_numbered_chest(
    mapping: dict[str, str],
    used: set[str],
    parents: dict[str, str | None],
    unique: dict[str, str],
    anatomical: set[str],
) -> None:
    """Recover a skipped numbered Chest immediately below the neck and shoulder branch."""
    anchors = ("Hips", "Spine", "Chest", "Neck", "LeftShoulder", "RightShoulder")
    if "UpperChest" in mapping or not all(slot in mapping for slot in anchors):
        return
    hips, spine, chest, neck, left, right = (mapping[slot] for slot in anchors)
    if chest != unique.get("chest") or parents.get(spine) != hips:
        return
    if parents.get(neck) != chest or any(_shoulder_branch_parent(bone, parents) != chest for bone in (left, right)):
        return
    middle = parents.get(chest)
    if middle is None or middle in used or middle not in anatomical or parents.get(middle) != spine:
        return
    numbered = [
        unique[key]
        for key in _ALIASES["Chest"]
        if re.fullmatch(r"spine\d+", key) and key in unique and parents.get(unique[key]) == spine
    ]
    if numbered != [middle] or not {hips, spine, neck, left, right}.issubset(unique.values()):
        return
    visited = set()
    ancestor = hips
    while ancestor is not None:
        if ancestor in visited or ancestor not in parents:
            return
        visited.add(ancestor)
        ancestor = parents[ancestor]
    mapping.update(Chest=middle, UpperChest=chest)
    used.add(middle)


def _infer_fingers(side, hand, children, mapping, used, fill):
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
        anchored = [digit for digit, joints in digits.items() if any(mapping.get(joint) in chain for joint in joints)]
        tokens = {
            token.casefold().rstrip("0123456789")
            for bone in chain for token in _NAME_BOUNDARIES.split(_bone_leaf(bone))
        }
        hints = anchored or [
            digit
            for digit, jp in _DIGITS
            if digit.casefold() in tokens or (digit == "Little" and "pinky" in tokens)
            or any(jp in bone for bone in chain)
        ]
        if len(hints) == 1:
            fill(digits[hints[0]], chain)
        elif not hints and not used.intersection(chain) and tokens.isdisjoint({"spring", "string", "earring"}):
            unlabelled.append(chain)
    remaining = [joints for joints in digits.values() if not any(joint in mapping for joint in joints)]
    if len(unlabelled) == len(remaining) == 1:
        fill(remaining[0], unlabelled[0])


def _infer_joints(
    mapping: dict[str, str],
    used: set[str],
    existing: set[str],
    parents: dict[str, str | None],
    anatomical: set[str],
) -> None:
    def fill(humans: tuple[str, ...], bones: list[str]) -> None:
        if any(
            mapping[human] != bone if human in mapping else bone in used
            for human, bone in zip(humans, bones, strict=True)
        ):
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

    def fill_numbered_foot(side: str, short: str) -> None:
        lower_leg = mapping.get(side + "LowerLeg")
        if lower_leg is None or len(children[lower_leg]) != 1:
            return
        foot = children[lower_leg][0]
        stem = f"foot.{short.casefold()}."
        if _bone_leaf(foot).casefold() != stem + "001" or len(children[foot]) != 1:
            return
        toes = children[foot][0]
        if _bone_leaf(toes).casefold() == stem + "002":
            fill((side + "Foot", side + "Toes"), [foot, toes])

    for side, short, _ in _SIDES:
        fill_gap(side + "UpperArm", side + "LowerArm", side + "Hand")
        fill_gap(side + "UpperLeg", side + "LowerLeg", side + "Foot")
        fill_numbered_foot(side, short)
        hand = mapping.get(side + "Hand")
        if hand is None:
            continue
        _infer_fingers(side, hand, children, mapping, used, fill)


def _mapped_ancestor(human, mapping):
    ancestor = HUMAN_BONE_PARENTS.get(human)
    while ancestor and ancestor not in mapping:
        ancestor = HUMAN_BONE_PARENTS[ancestor]
    return ancestor


def _descends_from(bone, ancestor, parents):
    visited = {bone}
    parent = parents.get(bone)
    while parent and parent not in visited:
        if parent == ancestor:
            return True
        visited.add(parent)
        parent = parents.get(parent)
    return False


def _jaw_on_accessory(bone: str, head: str, parents: Mapping[str, str | None]) -> bool:
    visited = {bone}
    parent = parents.get(bone)
    while parent and parent != head and parent not in visited:
        if _accessory_name(_bone_leaf(parent)):
            return True
        visited.add(parent)
        parent = parents.get(parent)
    return False


def auto_map_humanoid_bones(
    bone_names: Iterable[str],
    *,
    parent_map: dict[str, str | None] | None = None,
    human_description: HumanDescription | None = None,
    fill_missing: bool = True,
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
    leaves = {bone: _bone_leaf(bone) for bone in existing}
    rigify_spine = _RIGIFY_SPINE_CHAIN.issubset(leaf.casefold() for leaf in leaves.values())
    candidates: _Candidates = defaultdict(list)
    for bone, leaf in leaves.items():
        candidate = _candidate_key(leaf, rigify_spine)
        if candidate is None:
            continue
        key, fallback, org = candidate
        non_deform = bool(deform_set) and bone not in deform_set
        if not (non_deform and org):
            candidates[key].append((fallback, non_deform, org, bone))
    unique = _unique_candidates(candidates)
    overrides = _disambiguate_aliases(set(candidates), unique, parent_map or {}, mapping)
    moved = [(target, candidates.pop(key, ())) for key, target in overrides.items()]
    for target, options in moved:
        if target is not None:
            candidates[target].extend(options)
    hip_candidates = []
    for human, aliases in _ALIASES.items():
        if human in mapping:
            continue
        # Preserve alias priority. Among duplicate names prefer mapped ancestry
        # before breaking ties by exact spelling and lexical order.
        ancestor = _mapped_ancestor(human, mapping) if parent_map else None
        options = [
            (
                fallback, non_deform, org, index,
                bool(ancestor) and not _descends_from(bone, mapping[ancestor], parent_map),
                bone.casefold() != human.casefold(), bone.casefold(), bone,
            )
            for index, alias in enumerate(aliases)
            for fallback, non_deform, org, bone in candidates.get(alias, ())
            if bone not in used
            and not (
                human == "Jaw" and parent_map and "Head" in mapping
                and _jaw_on_accessory(bone, mapping["Head"], parent_map)
            )
        ]
        if options:
            bone = min(options)[-1]
            mapping[human] = bone
            used.add(bone)
            if human == "Hips" and parent_map and len(options) > 1:
                hip_candidates = [option[-1] for option in sorted(options)]
    if parent_map:
        branches = [mapping[key] for key in ("Spine", "LeftUpperLeg", "RightUpperLeg") if key in mapping]
        # An outer Hips alias can contain the entire rig, including the actual pelvis.
        pelvis = parent_map.get(branches[0]) if len(branches) == 3 else None
        if (
            pelvis is not None and pelvis in hip_candidates and pelvis not in used
            and _alias_key(leaves[pelvis]) in {"hips", "pelvis", "hip"}
            and (not deform_set or pelvis in deform_set)
            and _descends_from(pelvis, mapping["Hips"], parent_map)
            and all(parent_map.get(branch) == pelvis for branch in branches)
        ):
            used.remove(mapping["Hips"])
            mapping["Hips"] = pelvis
            used.add(pelvis)
        elif hip_candidates and any(not _descends_from(branch, mapping["Hips"], parent_map) for branch in branches):
            # MMD upper and lower bodies can be siblings under a common waist or center.
            for candidate in hip_candidates:
                if candidate not in used and all(_descends_from(branch, candidate, parent_map) for branch in branches):
                    used.remove(mapping["Hips"])
                    mapping["Hips"] = candidate
                    used.add(candidate)
                    break
        anatomical = {
            bone for bone in (deform_set & existing if deform_set else existing) if not is_control_or_helper_bone(bone)
        }
        if human_description is None or "Chest" not in human_description.bone_map:
            _resolve_numbered_chest(mapping, used, parent_map, unique, anatomical)
        _infer_joints(mapping, used, existing, parent_map, anatomical)
    return mapping


_TEMPLATE_PREFIX = re.compile(r"^bip\d+[_ .:-]+", re.IGNORECASE)


def _template_leaf(name: str) -> str:
    return _TEMPLATE_PREFIX.sub("", name.rsplit("/", 1)[-1].rsplit(":", 1)[-1])


def resolve_template_bones(
    template: dict[str, str],
    rig_bones: Iterable[str],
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
            candidates = [
                bone
                for bone, stripped in leaves.items()
                if bone.casefold() == name.casefold() or stripped.casefold() == leaf.casefold()
            ]
        if len(candidates) == 1:
            claims[candidates[0]].append((tier, human))
    resolved = {}
    for bone, options in claims.items():
        best = min(tier for tier, _ in options)
        winners = [human for tier, human in options if tier == best]
        if len(winners) == 1:
            resolved[winners[0]] = bone
    return resolved, [(human, name) for human, name in template.items() if human not in resolved]


def _accessory_name(name: str) -> bool:
    tokens = (token.lower().rstrip("0123456789") for token in _NAME_BOUNDARIES.split(name))
    return bool(_ACCESSORY_TOKENS.intersection(tokens)) or any(term in name for term in _CJK_ACCESSORY_TERMS)


def find_suspicious_bindings(bone_map: Mapping[str, str]) -> list[tuple[str, str]]:
    """Return bindings to accessory-named bones in human-bone order."""
    suspicious = []
    for human, bone in sorted(bone_map.items()):
        name = normalize("NFKC", bone)
        if _accessory_name(name):
            suspicious.append((human, bone))
    return suspicious


@dataclass(frozen=True, slots=True)
class BoneHierarchyIssue:
    """An invalid ancestry diagnostic carrying the affected Humanoid bone."""

    human_bone: str
    message: str


@dataclass(frozen=True, slots=True)
class DuplicateBoneBinding:
    """An existing rig bone is shared by multiple Humanoid slots."""

    human_bone: str
    rig_bone: str

    @property
    def message(self) -> str:
        return f"Rig bone {self.rig_bone} is bound to multiple slots"


def validate_bone_map(
    bone_map: dict[str, str], rig_bones: Iterable[str], *, parent_map: dict[str, str | None] | None = None
) -> tuple[list[str], list[str | BoneHierarchyIssue | DuplicateBoneBinding]]:
    """Return missing required names and invalid bindings, including duplicates and ancestry issues."""
    existing = set(rig_bones)
    missing = sorted(human for human in REQUIRED_HUMAN_BONES if bone_map.get(human) not in existing)
    invalid: list[str | BoneHierarchyIssue | DuplicateBoneBinding] = sorted(set(bone_map.values()) - existing)
    known = {human: bone for human, bone in bone_map.items() if human in HUMAN_BONES and bone and bone in existing}
    counts = Counter(known.values())
    invalid.extend(DuplicateBoneBinding(human, bone) for human, bone in known.items() if counts[bone] > 1)
    if parent_map is not None:
        for human, bone in bone_map.items():
            ancestor = _mapped_ancestor(human, bone_map)
            if ancestor and not _descends_from(bone, bone_map[ancestor], parent_map):
                invalid.append(
                    BoneHierarchyIssue(
                        human, f"{human} ({bone}) must descend from {ancestor} ({bone_map[ancestor]})"
                    )
                )
    return missing, invalid


def save_bone_map_preset(bone_map: dict[str, str], path: str | PathLike[str], *, rig_name: str = "") -> None:
    """Write a portable, UTF-8 JSON mapping preset."""
    destination = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", dir=destination.parent, encoding="utf-8", newline="\n", delete=False
        ) as output:
            temporary = Path(output.name)
            json.dump(
                {"rig_name": rig_name, "bone_map": bone_map}, output, ensure_ascii=False, indent=2, sort_keys=True
            )
            output.write("\n")
        replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_bone_map_preset(path: str | PathLike[str]) -> dict[str, str]:
    """Read and validate the mapping in a JSON preset."""
    invalid = "Expected a JSON preset with a bone_map of human names to rig bone names"
    try:
        text = read_bounded_text(path, max_bytes=_MAX_PRESET_BYTES)
    except UnicodeDecodeError as error:
        raise ValueError(invalid) from error
    try:
        preset = json.loads(text)
    except (ValueError, RecursionError) as error:
        raise ValueError(invalid) from error
    mapping = preset.get("bone_map") if isinstance(preset, dict) else None
    if not isinstance(mapping, dict) or any(
        human not in HUMAN_BONES or not isinstance(bone, str) or not bone for human, bone in mapping.items()
    ):
        raise ValueError(invalid)
    return mapping
