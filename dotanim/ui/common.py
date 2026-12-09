# SPDX-License-Identifier: GPL-3.0-or-later
"""Common Blender context lookup and clip controls."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from textwrap import wrap

import bpy

from ..core.humanoid import FINGER_BONES, REQUIRED_HUMAN_BONES
from ..core.humanoid.bone_mapper import BoneHierarchyIssue, validate_bone_map
from ..core.ir import ClipType
from ..platform.i18n_catalog import CONTEXT
from ..platform.namespace import WEBSITE
from ..platform.session_state import cache_revision


def active_armature(context: bpy.types.Context) -> bpy.types.Object | None:
    """Resolve an active rig from the object, its parents, or its modifier."""
    active = obj = getattr(context, "active_object", None)
    while obj is not None and obj.type != "ARMATURE":
        obj = obj.parent
    return obj if obj is not None or active is None else active.find_armature()


def active_bone(rig: bpy.types.Object) -> bpy.types.EditBone | bpy.types.PoseBone | None:
    """Return the mode-appropriate active bone without reading stale edit selections."""
    if rig.mode == "EDIT":
        return rig.data.edit_bones.active
    bone = rig.data.bones.active
    return rig.pose.bones.get(bone.name) if bone else None


def rig_action(rig: bpy.types.Object | None) -> bpy.types.Action | None:
    return rig.animation_data.action if rig is not None and rig.animation_data else None


def scene_fps(scene: bpy.types.Scene) -> float:
    return scene.render.fps / scene.render.fps_base


def set_scene_frame_range(scene: bpy.types.Scene, start: int, end: int) -> None:
    for name, frame in (("frame_start", start), ("frame_end", end)):
        prop = scene.bl_rna.properties[name]
        setattr(scene, name, max(prop.hard_min, min(frame, prop.hard_max)))


def activate_object(context: bpy.types.Context, obj: bpy.types.Object) -> None:
    if context.view_layer.objects.get(obj.name) != obj or not obj.visible_get() or obj.hide_select:
        raise ValueError("The target object is hidden or unavailable in this view layer")
    active = context.view_layer.objects.active
    if active is not None and active.mode != "OBJECT" and bpy.ops.object.mode_set(mode="OBJECT") != {"FINISHED"}:
        raise ValueError("Could not enter Object Mode")
    for selected in context.selected_objects:
        if selected != obj:
            selected.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj


def focus_rig_bone(context: bpy.types.Context, rig: bpy.types.Object, name: str) -> None:
    if name not in (rig.data.edit_bones if rig.mode == "EDIT" else rig.pose.bones):
        raise ValueError("This slot has no existing rig bone")
    if context.view_layer.objects.active != rig or rig.mode == "OBJECT":
        activate_object(context, rig)
    if rig.mode == "OBJECT" and bpy.ops.object.mode_set(mode="POSE") != {"FINISHED"}:
        raise ValueError("Could not enter Pose Mode")
    edit = rig.mode == "EDIT"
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
    if not edit and hasattr(bone, "hide"):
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
    return bone.bone if isinstance(bone, bpy.types.PoseBone) and not hasattr(bone, "select") else bone


def transform_export_label(clip_type: ClipType) -> str:
    """Label the transform switch for the selected Unity clip type."""
    if clip_type is ClipType.HUMANOID:
        return "Include Extra Transforms"
    return "Include Transform Animation"


def accepts_rig_drop(context: bpy.types.Context) -> bool:
    """Accept a dropped file in a 3D View with an active rig."""
    in_view = any(getattr(getattr(context, name, None), "type", None) == "VIEW_3D" for name in ("area", "space_data"))
    return in_view and active_armature(context) is not None


def label_multiline(
    layout: bpy.types.UILayout,
    text: str,
    width: float,
    *,
    icon: str = "NONE",
    ui_scale: float = 1.0,
    translate: bool = True,
) -> None:
    """Wrap translated text into labels sized for the current panel."""
    icon_width = 6 if icon == "NONE" else 9
    characters = max(4, int(width / max(1.0, ui_scale) / 7) - icon_width)
    column = layout.column(align=True)
    if translate:
        text = bpy.app.translations.pgettext_iface(text, CONTEXT)
    lines = wrap(text, width=characters)
    for index, line in enumerate(lines):
        if index == 0:
            line_icon = icon
        elif icon != "NONE":
            line_icon = "BLANK1"
        else:
            line_icon = "NONE"
        column.label(text=line, translate=False, icon=line_icon)


def label_path(layout: bpy.types.UILayout, path, *, width: int = 34) -> None:
    """Render every character of a resolved path, including consecutive spaces."""
    text = str(path)
    column = layout.column(align=True)
    for start in range(0, len(text), width):
        column.label(text=text[start : start + width], translate=False)


def label_joined(layout: bpy.types.UILayout, parts: Iterable[str], *, translate: bool = True) -> None:
    """Draw a localized list of clip facts."""
    if translate:
        parts = (bpy.app.translations.pgettext_iface(part, CONTEXT) for part in parts)
    layout.label(text=" · ".join(parts), translate=False)


_parent_maps = {}
_mapping_status = {}


def clear_mapping_cache() -> None:
    _parent_maps.clear()
    _mapping_status.clear()


def mapping_status(
    rig: bpy.types.Object,
    rows: bpy.types.bpy_prop_collection,
    *,
    use_cache: bool = True,
) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    """Validate bindings and retain each invalid row's diagnostic messages."""
    edit = rig.mode == "EDIT"
    bones = rig.data.edit_bones if edit else rig.data.bones
    bindings = tuple((row.human_bone, row.rig_bone) for row in rows)
    if not use_cache or edit:
        if use_cache:
            clear_mapping_cache()
        return _validate_bindings(bindings, _bone_parents(bones))

    hierarchy = tuple((bone.name, bone.parent.name if bone.parent else None) for bone in bones)
    key = (cache_revision(), rig.session_uid, hierarchy)
    status_key = (key, bindings, bpy.app.translations.locale, bpy.context.preferences.view.use_translate_interface)
    if status_key not in _mapping_status:
        if key not in _parent_maps:
            _parent_maps.clear()
            _parent_maps[key] = dict(hierarchy)
        _mapping_status.clear()
        _mapping_status[status_key] = _validate_bindings(bindings, _parent_maps[key])
    return _mapping_status[status_key]


def _bone_parents(bones) -> dict[str, str | None]:
    return {bone.name: bone.parent.name if bone.parent else None for bone in bones}


def _validate_bindings(bindings, parents):
    mapping = {human: bone for human, bone in bindings if bone in parents}
    _, hierarchy = validate_bone_map(mapping, parents, parent_map=parents)
    invalid = {}
    for issue in hierarchy:
        if isinstance(issue, BoneHierarchyIssue):
            invalid.setdefault(issue.human_bone, []).append(issue.message)
    counts = Counter(mapping.values())
    states = {}
    reasons = {}
    for human, name in bindings:
        if not name:
            state = "MISSING"
        else:
            messages = invalid.get(human, []).copy()
            if name not in parents:
                messages.append(
                    bpy.app.translations.pgettext_iface("Rig bone {name} does not exist", CONTEXT).format(name=name)
                )
            if counts[name] > 1:
                messages.append(
                    bpy.app.translations.pgettext_iface("Rig bone {name} is bound to multiple slots", CONTEXT).format(
                        name=name
                    )
                )
            state = "INVALID" if messages else "MAPPED"
            if messages:
                reasons[human] = tuple(messages)
        states[human] = state
    return states, reasons


def bone_in_region(human_bone: str, region: str) -> bool:
    if region == "REQUIRED":
        return human_bone in REQUIRED_HUMAN_BONES
    if region == "BODY":
        return human_bone not in FINGER_BONES
    if region == "HANDS":
        return human_bone in FINGER_BONES or human_bone in ("LeftHand", "RightHand")
    return True


def draw_support_links(layout: bpy.types.UILayout) -> None:
    """Link to the online manual and the issue tracker."""
    row = layout.row(align=True)
    row.operator("wm.url_open", text="Online Manual", text_ctxt=CONTEXT).url = f"{WEBSITE}#readme"
    row.operator("wm.url_open", text="Report a Bug", text_ctxt=CONTEXT).url = f"{WEBSITE}/issues/new"
