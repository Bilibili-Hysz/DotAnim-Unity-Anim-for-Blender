# SPDX-License-Identifier: GPL-3.0-or-later
"""Common Blender context lookup and clip controls."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from textwrap import wrap

import bpy

from ..core.humanoid.bone_mapper import BoneHierarchyIssue, validate_bone_map
from ..core.ir import ClipType
from ._clip_metadata import CLIP_TYPE_KEY
from ..platform.i18n import t, tr
from ..platform.namespace import WEBSITE


def active_armature(context: bpy.types.Context) -> bpy.types.Object | None:
    """Resolve an active rig from the object, its parents, or its modifier."""
    active = obj = getattr(context, 'active_object', None)
    while obj is not None and obj.type != 'ARMATURE':
        obj = obj.parent
    return obj if obj is not None or active is None else active.find_armature()


def active_bone(rig: bpy.types.Object) -> bpy.types.EditBone | bpy.types.PoseBone | None:
    """Return the mode-appropriate active bone without reading stale edit selections."""
    if rig.mode == 'EDIT':
        return rig.data.edit_bones.active
    bone = rig.data.bones.active
    return rig.pose.bones.get(bone.name) if bone else None


def selection_bone(bone: bpy.types.EditBone | bpy.types.PoseBone) -> bpy.types.Bone:
    """Return the RNA owner of the bone's selection state."""
    return bone if hasattr(bone, 'select') else bone.bone


def export_clip_type(
    action: bpy.types.Action | None, settings: bpy.types.PropertyGroup
) -> ClipType:
    """Resolve the rig's clip type override or use the Action's saved type."""
    selection = settings.export_clip_type
    if selection == 'AUTO':
        raw_type = (
            action.get(CLIP_TYPE_KEY, ClipType.GENERIC.value)
            if action is not None
            else ClipType.GENERIC.value
        )
    else:
        raw_type = selection.lower()
    try:
        return ClipType(raw_type)
    except ValueError:
        return ClipType.GENERIC


def transform_export_label(clip_type: ClipType) -> str:
    """Label the transform switch for the selected Unity clip type."""
    if clip_type is ClipType.HUMANOID:
        return t('Include Extra Transforms')
    return t('Include Transform Animation')


def accepts_rig_drop(context: bpy.types.Context) -> bool:
    """Accept a dropped file in a 3D View with an active rig."""
    in_view = any(
        getattr(getattr(context, name, None), 'type', None) == 'VIEW_3D'
        for name in ('area', 'space_data')
    )
    return in_view and active_armature(context) is not None


def draw_properties(
    layout: bpy.types.UILayout, owner: bpy.types.bpy_struct, names: Iterable[str]
) -> None:
    """Draw RNA properties with DotAnim's translations."""
    props = owner.properties if isinstance(owner, bpy.types.Operator) else owner
    for name in names:
        label = props.bl_rna.properties[name].name
        layout.prop(owner, name, text=t(label), translate=False)


def label_multiline(
    layout: bpy.types.UILayout,
    text: str,
    width: float,
    *,
    icon: str = 'NONE',
    ui_scale: float = 1.0,
) -> None:
    """Wrap translated text into labels sized for the current panel."""
    icon_width = 6 if icon == 'NONE' else 9
    characters = max(4, int(width / max(1.0, ui_scale) / 7) - icon_width)
    column = layout.column(align=True)
    for index, line in enumerate(wrap(tr(text), width=characters)):
        line_icon = icon if index == 0 else ('BLANK1' if icon != 'NONE' else 'NONE')
        column.label(text=line, translate=False, icon=line_icon)


def mapping_states(
    rig: bpy.types.Object,
    rows: bpy.types.bpy_prop_collection,
) -> dict[str, str]:
    """Validate the list against the rig's current bone names and hierarchy."""
    bones = rig.data.edit_bones if rig.mode == 'EDIT' else rig.data.bones
    parents = {bone.name: bone.parent.name if bone.parent else None for bone in bones}
    mapping = {row.human_bone: row.rig_bone for row in rows if row.rig_bone in parents}
    _, hierarchy = validate_bone_map(mapping, parents, parent_map=parents)
    invalid = {issue.human_bone for issue in hierarchy if isinstance(issue, BoneHierarchyIssue)}
    counts = Counter(mapping.values())
    states = {}
    for row in rows:
        name = row.rig_bone
        if not name:
            state = 'MISSING'
        elif name not in parents or counts[name] > 1 or row.human_bone in invalid:
            state = 'INVALID'
        else:
            state = 'MAPPED'
        states[row.human_bone] = state
    return states


def draw_support_links(layout: bpy.types.UILayout) -> None:
    """Link to the online manual and the issue tracker."""
    row = layout.row(align=True)
    row.operator(
        'wm.url_open', text=t('Online Manual'), translate=False
    ).url = f'{WEBSITE}#readme'
    row.operator(
        'wm.url_open', text=t('Report a Bug'), translate=False
    ).url = f'{WEBSITE}/issues/new'
