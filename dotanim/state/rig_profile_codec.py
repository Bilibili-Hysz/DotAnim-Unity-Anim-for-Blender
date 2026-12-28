# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate portable rig profile data before applying it to Blender properties."""

from collections.abc import Mapping
from json import loads
from math import isfinite

from ..core.humanoid import HUMAN_BONES

MAX_PROFILE_CHARS = 4 * 1024 * 1024


def decode_profile(raw: object) -> dict | None:
    """Distinguish a valid empty object from data requiring a legacy read."""
    if not isinstance(raw, str) or len(raw) > MAX_PROFILE_CHARS:
        return None
    try:
        profile = loads(raw)
    except (ValueError, RecursionError):
        return None
    return profile if isinstance(profile, dict) else None


def is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def is_utf8_string(value: object) -> bool:
    if not isinstance(value, str) or "\x00" in value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def validate_utf8_string(value: str) -> None:
    if not is_utf8_string(value):
        raise ValueError("Bone mapping names must be valid UTF-8 strings")


def validate_utf8_strings(mapping: Mapping[str, str]) -> None:
    """Reject invalid names before passing them to Blender RNA or IDProperties."""
    for key, value in mapping.items():
        validate_utf8_string(key)
        validate_utf8_string(value)


def profile_bone_map(mapping: object) -> dict[str, str]:
    if not isinstance(mapping, dict):
        return {}
    return {human: bone for human, bone in mapping.items() if human in HUMAN_BONES and is_utf8_string(bone) and bone}


def profile_snapshot(profile: Mapping) -> dict[str, list[float]] | None:
    snapshots = profile.get("tpose_snapshot")
    if isinstance(snapshots, dict):
        return {
            name: matrix
            for name, matrix in snapshots.items()
            if is_utf8_string(name)
            and name
            and isinstance(matrix, list)
            and len(matrix) == 16
            and all(is_finite_number(v) for v in matrix)
        }
    return None
