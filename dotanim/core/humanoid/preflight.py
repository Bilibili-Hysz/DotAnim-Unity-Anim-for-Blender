# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Validate a snapshot of rig data without inspecting Blender or mutating the rig."""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from unicodedata import normalize

from ..i18n_catalog import Message
from .bone_mapper import validate_bone_map

_NAME_BOUNDARIES = re.compile(r'[\W_]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
_ACCESSORY_TOKENS = {
    'hair', 'bang', 'bangs', 'ahoge', 'ribbon', 'skirt', 'coat', 'cloak', 'cape', 'dress', 'apron', 'tail',
    'wing', 'wings', 'cloth', 'sleeve', 'frill', 'scarf', 'hairpin', 'ponytail', 'twintail', 'ear', 'ears', 'bow', 'hat',
}
_JAPANESE_ACCESSORY_TERMS = ('髪', 'スカート', 'リボン', '尻尾', 'しっぽ', 'ケモミミ', '羽根', 'マント')


@dataclass(frozen=True, slots=True)
class PreflightIssue:
    """One actionable rig diagnostic."""

    severity: str
    code: str
    message: str
    bone_name: str = ''


def find_suspicious_bindings(bone_map: Mapping[str, str]) -> list[tuple[str, str]]:
    """Return bindings to accessory-named bones in human-bone order."""
    suspicious = []
    for human, bone in sorted(bone_map.items()):
        name = normalize('NFKC', bone)
        tokens = (token.lower() for token in _NAME_BOUNDARIES.split(name))
        if _ACCESSORY_TOKENS.intersection(tokens) or any(term in name for term in _JAPANESE_ACCESSORY_TERMS):
            suspicious.append((human, bone))
    return suspicious


def validate_rig_preflight(bone_map: Mapping[str, str], *, rig_bones: Iterable[str] | None = None,
                           parent_map: dict[str, str | None] | None = None, zero_length_bones: Iterable[str] = (),
                           vertex_weight_counts: Iterable[tuple[str, int, int]] | None = None,
                           bone_scales: Mapping[str, Sequence[float]] | None = None,
                           has_tpose_snapshot: bool = False) -> list[PreflightIssue]:
    """Check Unity humanoid bindings, deformation limits and calibration readiness."""
    mapping = {human: name for human, name in bone_map.items() if name}
    mapped = set(mapping.values())
    missing, invalid = validate_bone_map(mapping, mapped if rig_bones is None else rig_bones, parent_map=parent_map)
    issues = [PreflightIssue('ERROR', 'MISSING_REQUIRED', Message('Missing required binding: {human}', human=human), human) for human in missing]
    for detail in invalid:
        if detail in mapped:
            issues.append(PreflightIssue('ERROR', 'INVALID_BINDING', Message('Rig bone does not exist: {detail}', detail=detail), detail))
        else:
            issues.append(PreflightIssue('ERROR', 'INVALID_HIERARCHY', detail, mapping.get(detail.partition(' ')[0], '')))
    for human, bone in find_suspicious_bindings(mapping):
        issues.append(PreflightIssue('WARNING', 'SUSPICIOUS_BINDING', Message('{human} is bound to non-anatomical bone "{bone}"', human=human, bone=bone), bone))
    for name in sorted(set(zero_length_bones)):
        issues.append(PreflightIssue('ERROR' if name in mapped else 'WARNING', 'ZERO_LENGTH', Message('Zero-length bone: {name}', name=name), name))
    for mesh, maximum, count in sorted(vertex_weight_counts or ()):
        if count and maximum > 4:
            issues.append(PreflightIssue('ERROR', 'SKIN_WEIGHTS_OVER_4', Message('{mesh}: {count} vertices exceed 4 bone weights (max {maximum})',
                       mesh=mesh, count=count, maximum=maximum)))
    for name, scale in sorted((bone_scales or {}).items()):
        if any(not isfinite(value) or abs(value - 1.) > 1e-3 for value in scale):
            issues.append(PreflightIssue('WARNING', 'NON_UNIT_SCALE', Message('{name}: non-unit scale {scale}', name=name, scale=str(tuple(scale))), name))
    message = 'Virtual T-pose snapshot active' if has_tpose_snapshot else 'No active virtual T-pose snapshot; check calibration for A-pose rigs'
    issues.append(PreflightIssue('INFO', 'TPOSE_SNAPSHOT', message))
    return issues
