# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only UI summaries built outside the drawing callbacks."""

from collections import Counter, OrderedDict
from dataclasses import dataclass
from json import loads
from textwrap import wrap

from ..core._edition import IS_PRO
from .namespace import rig_options
from ..core.humanoid import HUMAN_BONES, REQUIRED_HUMAN_BONES, validate_bone_map
from ..core.i18n_catalog import Message
from ..core.ir import ClipType
from .action_io import (action_slot_binding_key, active_action_slot, channelbag_fcurves, iter_action_slots,
                        slot_channelbag as channelbag_for_slot)
from .i18n import tr
from .rig_inspector import _rest_geometry

_TYPE = 'unity_anim_clip_type'

EXPORT_PROFILES = (
    ('AUTO', 'Automatic', 'Predict the export from the Action and clip override'),
    ('UNITY_STANDARD', 'Unity Standard', 'Export a single Unity clip using the clip type override'),
    ('VRCHAT_AV3', 'VRChat AV3', 'Export Humanoid Action and BlendShape FX clips'),
    ('GENERIC_RAW', 'Generic Raw', 'Export a single Generic transform clip'),
)
EXPORT_LABELS = {identifier: label for identifier, label, _ in EXPORT_PROFILES}
TOTAL_REQUIRED = len(REQUIRED_HUMAN_BONES)
HUD_HINT = 'Unity HUD: Click to select · Right-click to bind active bone · Shift+right-click to mirror'


@dataclass(frozen=True, slots=True)
class RigDiagnosticsSummary:
    """Validated mapping state shared by the sidebar and HUD."""

    mapping: dict[str, str]
    states: dict[str, str]
    required_mapped: int
    repairs: frozenset[str]
    mapping_issues: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ActionSlotSummary:
    """Display data for the armature's active OBJECT slot and export."""

    action_name: str = ''
    slot_name: str = ''
    curve_count: int = 0
    profile: str = 'UNITY_STANDARD'
    clip_type: ClipType = ClipType.GENERIC
    can_bind: bool = False


_CACHE_LIMIT = 16
_rig_summaries: OrderedDict[int, tuple[RigDiagnosticsSummary, int, bool]] = OrderedDict()
_action_summaries: OrderedDict[int, tuple[tuple | None, ActionSlotSummary]] = OrderedDict()
_rest_signatures: OrderedDict[int, tuple[bytes, tuple[tuple[str, str | None], ...]]] = OrderedDict()
_mapping_revision = 0


def active_armature(context):
    """Resolve an active rig from the object, its parents, or its modifier."""
    active = obj = getattr(context, 'active_object', None)
    while obj is not None and obj.type != 'ARMATURE':
        obj = obj.parent
    return obj if obj is not None or active is None else active.find_armature()


def active_bone(rig):
    """Return the mode-appropriate active bone without reading stale edit selections."""
    if rig.mode == 'EDIT':
        return rig.data.edit_bones.active
    bone = rig.data.bones.active
    return rig.pose.bones.get(bone.name) if bone else None


def resolve_export(action, settings, profile=None) -> tuple[str, ClipType]:
    """Resolve the profile and clip type identically for prediction and export."""
    profile = (profile or settings.export_target_profile) if IS_PRO else 'AUTO'
    if profile == 'VRCHAT_AV3':
        return profile, ClipType.HUMANOID
    if profile == 'GENERIC_RAW':
        return profile, ClipType.GENERIC
    selection = settings.export_clip_type
    raw_type = action.get(_TYPE, ClipType.GENERIC.value) if selection == 'AUTO' else selection.lower()
    try:
        clip_type = ClipType(raw_type)
    except ValueError:
        clip_type = ClipType.GENERIC
    if profile == 'AUTO':
        profile = 'GENERIC_RAW' if clip_type is ClipType.GENERIC else 'UNITY_STANDARD'
    return profile, clip_type


def suitable_slot(action, rig):
    """Choose a populated OBJECT slot by rig name, then by unique availability."""
    slots = [slot for slot in iter_action_slots(action) if slot.target_id_type == 'OBJECT'
             and (bag := channelbag_for_slot(action, slot)) is not None and len(channelbag_fcurves(bag))] if action else []
    return next((slot for slot in slots if slot.name_display == rig.name), slots[0] if len(slots) == 1 else None)


def proxyless_binding(name: str) -> str:
    """Strip a leading Proxy namespace or hierarchy component from a binding."""
    for prefix in ('proxy/', 'proxy:', 'proxy_', 'proxy.', 'proxy-'):
        if name.casefold().startswith(prefix):
            return name[len(prefix):].rsplit('/', 1)[-1]
    return name


def summarize_rig(rig) -> RigDiagnosticsSummary:
    """Validate the current mapping against object or Edit Mode bones."""
    settings = rig_options(rig)
    rows = {item.human_bone: item.rig_bone for item in settings.bone_mappings if item.rig_bone}
    bones = rig.data.edit_bones if rig.mode == 'EDIT' else rig.data.bones
    parents = {bone.name: bone.parent.name if bone.parent else None for bone in bones}
    mapping = {human: name for human, name in rows.items() if name in parents}
    counts = Counter(mapping.values())
    _, hierarchy = validate_bone_map(mapping, parents, parent_map=parents)
    invalid = {detail.partition(' ')[0] for detail in hierarchy}
    states = {}
    for human in HUMAN_BONES:
        name = rows.get(human)
        if not name:
            states[human] = 'MISSING'
        elif human in invalid or name not in parents or counts[name] > 1:
            states[human] = 'INVALID'
        else:
            states[human] = 'MAPPED'
    repairs = set()
    if IS_PRO:
        eyes = [rows.get(human) for human in ('LeftEye', 'RightEye')]
        eye_count = sum(name in parents for name in eyes)
        if eye_count == 1 or (eye_count == 2 and eyes[0] == eyes[1]):
            repairs.add('fix_single_eye_mapping')
        if (any(name not in parents and proxyless_binding(name) in parents for name in rows.values()) or
                (settings.export_include_armature_prefix and proxyless_binding(rig.name) != rig.name)):
            repairs.add('remove_proxy_prefix')
        if any(issue.code == 'SKIN_WEIGHTS_OVER_4' for issue in settings.preflight_issues):
            repairs.add('limit_skin_weights_4')
    missing = tuple(Message('Missing required binding: {human}', human=human) for human in HUMAN_BONES
                    if human in REQUIRED_HUMAN_BONES and states[human] == 'MISSING')
    deleted = tuple(Message('{human} is bound to a missing rig bone: {name}', human=human, name=name) for human, name in rows.items() if name not in parents)
    duplicates = tuple(Message('Rig bone has multiple Humanoid bindings: {name}', name=name) for name, count in counts.items() if count > 1)
    return RigDiagnosticsSummary(mapping, states, sum(states[human] == 'MAPPED' for human in REQUIRED_HUMAN_BONES),
                                 frozenset(repairs), (*missing, *deleted, *duplicates, *hierarchy))


def summarize_action(rig) -> ActionSlotSummary:
    """Describe an Action with or without an assigned slot or channelbag."""
    animation = rig.animation_data
    if animation is None or animation.action is None:
        return ActionSlotSummary(profile=resolve_export({}, rig_options(rig))[0])
    action = animation.action
    slot = active_action_slot(rig)
    bag = channelbag_for_slot(action, slot)
    count = len(channelbag_fcurves(bag)) if bag is not None else 0
    profile, clip_type = resolve_export(action, rig_options(rig))
    return ActionSlotSummary(action.name, slot.name_display if slot else '', count, profile, clip_type,
                             count == 0 and suitable_slot(action, rig) is not None)


def _touch(cache: OrderedDict, key: int) -> None:
    cache.move_to_end(key)
    if len(cache) > _CACHE_LIMIT:
        cache.popitem(last=False)


def refresh(rig, *, mapping=False, action=False):
    """Populate missing summaries or rebuild the explicitly invalidated parts."""
    global _mapping_revision
    if rig is None or rig.type != 'ARMATURE' or rig_options(rig) is None:
        return
    key = rig.session_uid
    previous, revision, was_editing = _rig_summaries.get(key, (None, 0, False))
    editing = rig.mode == 'EDIT'
    if mapping or previous is None or editing != was_editing:
        current = summarize_rig(rig)
        if current != previous:
            _mapping_revision += 1
            revision = _mapping_revision
        _rig_summaries[key] = current, revision, editing
    _touch(_rig_summaries, key)
    if key not in _rest_signatures:
        _rest_signatures[key] = _rest_geometry(rig)
    _touch(_rest_signatures, key)
    binding = action_slot_binding_key(rig)
    if action or key not in _action_summaries or binding != _action_summaries[key][0]:
        _action_summaries[key] = binding, summarize_action(rig)
    _touch(_action_summaries, key)


def diagnostics(rig):
    """Return the cached rig summary and its mapping revision, if populated."""
    entry = _rig_summaries.get(rig.session_uid)
    return entry[:2] if entry else (None, 0)


def action_summary(rig):
    """Return the cached Action summary without looking up channels."""
    entry = _action_summaries.get(rig.session_uid)
    return entry[1] if entry else ActionSlotSummary()


def rest_geometry_changed(rig, current: tuple[bytes, tuple[tuple[str, str | None], ...]]) -> bool:
    """Track rest edits even when the workbench and 3D overlay caches are cold."""
    key = rig.session_uid
    previous = _rest_signatures.get(key)
    _rest_signatures[key] = current
    _touch(_rest_signatures, key)
    return rig.mode == 'EDIT' or previous != current


def refresh_context(context, updates=(), *, rest_changed: bool | None = None):
    """Refresh the active rig after a depsgraph update or active object change."""
    rig = active_armature(context)
    if rig:
        action = rig.animation_data.action if rig.animation_data else None
        changed = {update.id.original for update in updates}
        mapping = rig.data in changed if rest_changed is None else rest_changed
        refresh(rig, mapping=mapping, action=action is not None and action in changed)


def clear():
    """Discard cached state on file load and extension teardown."""
    _rig_summaries.clear()
    _action_summaries.clear()
    _rest_signatures.clear()


def bone_filter_flags(rows, states, mode, query, bit):
    """Filter by mapping state and case-insensitive human or rig bone name."""
    query = query.casefold()
    return [bit if (mode == 'ALL' or states.get(row.human_bone) == mode) and
            (query in row.human_bone.casefold() or query in row.rig_bone.casefold()) else 0 for row in rows], []


def preflight_message(issue) -> str:
    """Translate the last scan's stored message in the current language."""
    if issue.message_template and issue.message_values:
        return tr(issue.message_template, **loads(issue.message_values))
    return tr(issue.message)


def label_multiline(layout, text: str, width: float, *, icon='NONE', ui_scale=1.0) -> None:
    """Wrap diagnostic text into labels that fit narrow N-Panels."""
    text = tr(text)
    characters = max(4, int(width / max(1., ui_scale) / 7) - (6 if icon == 'NONE' else 9))
    column = layout.column(align=True)
    for index, line in enumerate(wrap(text, width=characters)):
        column.label(text=line, translate=False, icon=icon if index == 0 else 'BLANK1' if icon != 'NONE' else 'NONE')
