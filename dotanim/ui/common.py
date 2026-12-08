# SPDX-License-Identifier: GPL-3.0-or-later
"""Common Blender context lookup and clip controls."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from textwrap import wrap

import bpy

from ..core.diagnostics import Message
from ..core.humanoid import FINGER_BONES, REQUIRED_HUMAN_BONES
from ..core.humanoid.bone_mapper import BoneHierarchyIssue, validate_bone_map
from ..core.ir import ClipType
from ..platform.i18n_catalog import CONTEXT
from ..platform.session_state import cache_revision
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


def rig_action(rig: bpy.types.Object | None) -> bpy.types.Action | None:
    return rig.animation_data.action if rig is not None and rig.animation_data else None


def scene_fps(scene: bpy.types.Scene) -> float:
    return scene.render.fps / scene.render.fps_base


def set_scene_frame_range(scene: bpy.types.Scene, start: int, end: int) -> None:
    for name, frame in (('frame_start', start), ('frame_end', end)):
        prop = scene.bl_rna.properties[name]
        setattr(scene, name, max(prop.hard_min, min(frame, prop.hard_max)))


def activate_object(context: bpy.types.Context, obj: bpy.types.Object) -> None:
    if context.view_layer.objects.get(obj.name) != obj or not obj.visible_get() or obj.hide_select:
        raise ValueError('The target object is hidden or unavailable in this view layer')
    active = context.view_layer.objects.active
    if active is not None and active.mode != 'OBJECT' and bpy.ops.object.mode_set(mode='OBJECT') != {'FINISHED'}:
        raise ValueError('Could not enter Object Mode')
    for selected in context.selected_objects:
        if selected != obj:
            selected.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj


def focus_rig_bone(context: bpy.types.Context, rig: bpy.types.Object, name: str) -> None:
    if name not in (rig.data.edit_bones if rig.mode == 'EDIT' else rig.pose.bones):
        raise ValueError('This slot has no existing rig bone')
    if context.view_layer.objects.active != rig or rig.mode == 'OBJECT':
        activate_object(context, rig)
    if rig.mode == 'OBJECT' and bpy.ops.object.mode_set(mode='POSE') != {'FINISHED'}:
        raise ValueError('Could not enter Pose Mode')
    edit = rig.mode == 'EDIT'
    bones = rig.data.edit_bones if edit else rig.pose.bones
    bone = bones[name]
    data_bone = bone if edit else bone.bone
    for collection in data_bone.collections:
        parent = collection
        while parent:
            parent.is_visible = True
            parent = parent.parent
        if not collection.is_visible_effectively:
            collection.is_solo = True
    if not edit and hasattr(bone, 'hide'):
        bone.hide = False
    else:
        data_bone.hide = False
    selection_bone(bone).select = True
    if edit:
        bone.select_head = bone.select_tail = True
        bones.active = bone
    else:
        rig.data.bones.active = data_bone


def selection_bone(
    bone: bpy.types.Bone | bpy.types.EditBone | bpy.types.PoseBone | None,
) -> bpy.types.Bone | bpy.types.EditBone | bpy.types.PoseBone | None:
    """Return the RNA owner of the bone's selection state."""
    return bone.bone if isinstance(bone, bpy.types.PoseBone) and not hasattr(bone, 'select') else bone


def transform_export_label(clip_type: ClipType) -> str:
    """Label the transform switch for the selected Unity clip type."""
    if clip_type is ClipType.HUMANOID:
        return 'Include Extra Transforms'
    return 'Include Transform Animation'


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
    for name in names:
        layout.prop(owner, name)


def message_from_error(error: Exception) -> str:
    """Keep exceptions translatable when used inside another message."""
    value = error.args[0] if len(error.args) == 1 else None
    if isinstance(value, Message):
        return value
    text = str(error)
    # Preserve literal braces in external error text.
    return text if '{' in text or '}' in text else Message(text)


def translate_message(
    message: str, translate: Callable[[str, str], str], *, params: dict[str, object] | None = None,
) -> str:
    if isinstance(message, Message):
        message, params = message.template, message.values
    text = translate(message, CONTEXT)
    if params is None:
        return text
    return text.format(**{
        name: translate_message(value, translate) if isinstance(value, Message) else value
        for name, value in params.items()
    })


def format_report(message: str | Exception) -> str:
    if isinstance(message, Exception):
        message = message_from_error(message)
    return translate_message(message, bpy.app.translations.pgettext_rpt)


def label_multiline(
    layout: bpy.types.UILayout,
    text: str | Message,
    width: float,
    *,
    icon: str = 'NONE',
    ui_scale: float = 1.0,
    translated: bool = False,
) -> None:
    """Wrap translated text into labels sized for the current panel."""
    icon_width = 6 if icon == 'NONE' else 9
    characters = max(4, int(width / max(1.0, ui_scale) / 7) - icon_width)
    column = layout.column(align=True)
    if isinstance(text, Message) or not translated:
        text = translate_message(text, bpy.app.translations.pgettext_iface)
    lines = wrap(text, width=characters)
    for index, line in enumerate(lines):
        line_icon = icon if index == 0 else ('BLANK1' if icon != 'NONE' else 'NONE')
        column.label(text=line, translate=False, icon=line_icon)


def label_path(layout: bpy.types.UILayout, path, *, width: int = 34) -> None:
    """Render every character of a resolved path, including consecutive spaces."""
    text = str(path)
    column = layout.column(align=True)
    for start in range(0, len(text), width):
        column.label(text=text[start:start + width], translate=False)


def label_joined(layout: bpy.types.UILayout, parts: list[str | Message]) -> None:
    """Draw a localized list of clip facts."""
    translate = bpy.app.translations.pgettext_iface
    layout.label(text=' · '.join(translate_message(part, translate) for part in parts), translate=False)


_parent_maps = {}
_mapping_status = {}


def clear_mapping_cache() -> None:
    _parent_maps.clear()
    _mapping_status.clear()


def mapping_status(
    rig: bpy.types.Object,
    rows: bpy.types.bpy_prop_collection,
) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    """Validate bindings and retain each invalid row's diagnostic messages."""
    bones = rig.data.edit_bones if rig.mode == 'EDIT' else rig.data.bones
    bone = active_bone(rig)
    parent = bone.parent if bone is not None else None
    key = (cache_revision(), rig.session_uid, len(rig.data.bones), bone.name if bone else '',
           parent.name if parent else '', rig.mode, len(bones))
    parents = _parent_maps.get(key)
    if parents is None:
        parents = {bone.name: bone.parent.name if bone.parent else None for bone in bones}
        _parent_maps.clear()
        _parent_maps[key] = parents
    bindings = tuple((row.human_bone, row.rig_bone) for row in rows)
    status_key = (key, bindings)
    if status_key in _mapping_status:
        return _mapping_status[status_key]
    mapping = {human: bone for human, bone in bindings if bone in parents}
    _, hierarchy = validate_bone_map(mapping, parents, parent_map=parents)
    invalid = {}
    for issue in hierarchy:
        if isinstance(issue, BoneHierarchyIssue):
            invalid.setdefault(issue.human_bone, []).append(issue)
    counts = Counter(mapping.values())
    states = {}
    reasons = {}
    for row in rows:
        name = row.rig_bone
        if not name:
            state = 'MISSING'
        else:
            messages = invalid.get(row.human_bone, []).copy()
            if name not in parents:
                messages.append(Message('Rig bone {name} does not exist', name=name))
            if counts[name] > 1:
                messages.append(Message('Rig bone {name} is bound to multiple slots', name=name))
            state = 'INVALID' if messages else 'MAPPED'
            if messages:
                reasons[row.human_bone] = tuple(messages)
        states[row.human_bone] = state
    _mapping_status.clear()
    _mapping_status[status_key] = states, reasons
    return states, reasons


def bone_in_region(human_bone: str, region: str) -> bool:
    if region == 'REQUIRED':
        return human_bone in REQUIRED_HUMAN_BONES
    if region == 'BODY':
        return human_bone not in FINGER_BONES
    if region == 'HANDS':
        return human_bone in FINGER_BONES or human_bone in ('LeftHand', 'RightHand')
    return True


def draw_support_links(layout: bpy.types.UILayout) -> None:
    """Link to the online manual and the issue tracker."""
    row = layout.row(align=True)
    row.operator(
        'wm.url_open', text='Online Manual', text_ctxt=CONTEXT
    ).url = f'{WEBSITE}#readme'
    row.operator(
        'wm.url_open', text='Report a Bug', text_ctxt=CONTEXT
    ).url = f'{WEBSITE}/issues/new'
