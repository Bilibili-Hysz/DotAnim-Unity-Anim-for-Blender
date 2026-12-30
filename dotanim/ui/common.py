# SPDX-License-Identifier: GPL-3.0-or-later
"""Common Blender context lookup and clip controls."""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Iterable
from contextlib import contextmanager
from textwrap import wrap
from unicodedata import east_asian_width

import bpy

from ..core.humanoid import FINGER_BONES, REQUIRED_HUMAN_BONES
from ..core.humanoid.bone_mapper import (
    BoneHierarchyIssue,
    DuplicateBoneBinding,
    validate_bone_map,
)
from ..core.ir import ClipType
from ..pipeline.clip_inspector import cached_rig_keys, legacy_companion_parents
from ..platform.action_io import (
    active_action_slot,
    companion_actions,
    is_companion_action,
    object_slot_count,
    slot_binding_key,
    supports_slotted_actions,
)
from ..platform.clip_properties import SLOT_BINDINGS, as_mapping, key_slot_count
from ..platform.i18n_catalog import CONTEXT
from ..platform.namespace import WEBSITE
from ..platform.rig_inspector import SUPPORTED_OBJECT_TYPES, mesh_armatures
from ..platform.session_state import cache_revision
from ..state.session_notice import set_notice


def active_armature(context: bpy.types.Context) -> bpy.types.Object | None:
    """Resolve an active rig from the object, its parents, or its modifier."""
    active = obj = getattr(context, "active_object", None)
    while obj is not None and obj.type != "ARMATURE":
        obj = obj.parent
    return obj if obj is not None or active is None else active.find_armature()


def active_anim_target(context: bpy.types.Context) -> bpy.types.Object | None:
    """Keep character meshes on their rig and use standalone objects as prefab roots."""
    rig = active_armature(context)
    if rig is not None:
        return rig
    obj = getattr(context, "active_object", None)
    return obj if obj is not None and obj.type in SUPPORTED_OBJECT_TYPES else None


class ActiveTargetOperator:
    @classmethod
    def poll(cls, context):
        return active_anim_target(context) is not None


def report_io_messages(
    operator: bpy.types.Operator,
    warnings: tuple[str, ...],
    info: tuple[str, ...] = (),
) -> None:
    for warning in warnings:
        operator.report({"WARNING"}, warning)
    for message in info:
        operator.report({"INFO"}, message)


def set_io_notice(level: str, text: str, *, summary: str) -> None:
    # Keep English keys so the panel resolves summary and details with bpy.app.translations.pgettext_iface.
    if summary:
        set_notice(level, summary, details=text)
    else:
        set_notice(level, text)


@contextmanager
def batch_progress(context, total):
    wm = getattr(context, "window_manager", None)
    if total <= 1 or bpy.app.background or wm is None:
        yield None
        return
    wm.progress_begin(0, total)
    try:
        yield wm.progress_update
    finally:
        wm.progress_end()


def active_bone(rig: bpy.types.Object) -> bpy.types.EditBone | bpy.types.PoseBone | None:
    """Return the mode-appropriate active bone without reading stale edit selections."""
    if rig.mode == "EDIT":
        return rig.data.edit_bones.active
    bone = rig.data.bones.active
    return rig.pose.bones.get(bone.name) if bone else None


def rig_action(rig: bpy.types.Object | None) -> bpy.types.Action | None:
    return rig.animation_data.action if rig is not None and rig.animation_data else None


def _iter_rig_key_pairs(context, rig, meshes):
    scene = getattr(context, "scene", None)
    if meshes is None:
        pairs = cached_rig_keys(rig, scene)
        active = getattr(context, "active_object", None)
        if active is not None and active.type == "MESH" and (keys := active.data.shape_keys) is not None:
            pairs = (*pairs, (active, keys))
    else:
        pairs = ((mesh, mesh.data.shape_keys) for mesh in meshes)
    for mesh, keys in pairs:
        try:
            if keys is None or mesh.type != "MESH" or mesh.data.shape_keys != keys:
                continue
            if scene is not None and scene.objects.get(mesh.name) != mesh:
                continue
            if rig in mesh_armatures(mesh):
                yield mesh, keys
        except ReferenceError:
            continue  # An inspected datablock was removed.


def _live_key_bindings(context, rig, *, meshes=None):
    slotted = supports_slotted_actions()
    parents = {} if slotted else legacy_companion_parents(cached_only=meshes is None)
    for _, keys in _iter_rig_key_pairs(context, rig, meshes):
        animation = keys.animation_data
        if animation is None or (action := animation.action) is None:
            continue
        if slotted:
            if (slot := animation.action_slot) is not None and slot.target_id_type == "KEY":
                yield action, slot
        elif action.session_uid in parents:
            parent = parents[action.session_uid]
            if meshes is not None and parent is not None and action in companion_actions(parent):
                yield parent, None
        elif action.id_root == "KEY" and not is_companion_action(action, scan=False):
            yield action, None


def live_facial_action(context, rig, meshes):
    actions = {action for action, _ in _live_key_bindings(context, rig, meshes=meshes)}
    return actions.pop() if len(actions) == 1 else None


def active_clip_binding(context, rig):
    """Read the live clip binding for export controls without inspecting curves or walking the scene."""
    action, slot = rig_action(rig), active_action_slot(rig)
    if rig is None or slot is not None:
        return action, slot
    if rig.type != "ARMATURE":
        if action is None and rig.type == "MESH" and (keys := rig.data.shape_keys) is not None:
            animation = keys.animation_data
            if animation and animation.action:
                return animation.action, active_action_slot(keys)
        return action, slot
    if not supports_slotted_actions():
        actions = {target for target, _ in _live_key_bindings(context, rig)}
        return (actions.pop() if len(actions) == 1 else None), None
    if action is not None and (len(action.slots) <= 1 or object_slot_count(action)):
        return action, None
    bindings = set(_live_key_bindings(context, rig))
    if action is None:
        actions = {target for target, _ in bindings if object_slot_count(target) == 0}
        if len(actions) != 1:
            return None, None
        action = actions.pop()
    slots = {slot for target, slot in bindings if target == action}
    if len(slots) == 1 and key_slot_count(action) > 1:
        slot = slots.pop()
        if slot_binding_key(action, slot) in as_mapping(action.get(SLOT_BINDINGS)):
            return action, slot
    return action, None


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
    return in_view and active_anim_target(context) is not None


def _label_lines(text: str, width: int) -> Iterable[str]:
    """Prefer whitespace, then wide glyph boundaries, then split oversized words."""
    for paragraph in text.splitlines():
        if paragraph.isascii():
            yield from wrap(paragraph, width=width, break_on_hyphens=False)
            continue
        start = 0
        while start < len(paragraph):
            if paragraph[start].isspace():
                start += 1
                continue
            columns = 0
            space = boundary = None
            for end in range(start, len(paragraph)):
                char = paragraph[end]
                wide = east_asian_width(char) in {"W", "F"}
                if char.isspace():
                    space = end
                if wide and end > start:
                    boundary = end
                columns += 2 if wide else 1
                if columns > width:
                    stop = space or boundary or end
                    yield paragraph[start:stop].rstrip()
                    start = stop
                    break
                if wide:
                    boundary = end + 1
            else:
                yield paragraph[start:].rstrip()
                break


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
    columns = max(4, int(width / max(1.0, ui_scale) / 7) - icon_width)
    column = layout.column(align=True)
    if translate:
        text = bpy.app.translations.pgettext_iface(text, CONTEXT)
    lines = _label_lines(text, columns)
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


def draw_foldout(layout, settings, name, label, *, translated=False):
    row = layout.row(align=True)
    translation = {"translate": False} if translated else {"text_ctxt": CONTEXT}
    row.prop(
        settings, name, text=label, **translation, emboss=False,
        icon="TRIA_DOWN" if getattr(settings, name) else "TRIA_RIGHT",
    )
    return row


def draw_export_advanced(layout, settings, clip_type, *, is_rig, browser=False, show_activation=False):
    toggle = "show_advanced_options" if browser else "show_export_advanced"
    prefix = "" if browser else "export_"
    humanoid = is_rig and clip_type is ClipType.HUMANOID
    if show_activation:
        layout.prop(settings, "include_activation_tracks")
    row = draw_foldout(layout, settings, toggle, "Advanced")
    if not getattr(settings, toggle):
        tags = []
        pose = getattr(settings, prefix + "evaluation_mode")
        if pose != "AUTO":
            tags.append("Direct Keyframes" if pose == "FCURVE" else "Baked Visual Pose")
        version = getattr(settings, prefix + "yaml_version")
        if version != "V7":
            tags.append("Auto (Keep Source)" if version == "AUTO" else version.lower())
        if settings.include_activation_tracks and not show_activation:
            tags.append("Activation")
        for enabled, label in (
            (not is_rig or getattr(settings, prefix + "include_armature_prefix"), "No Prefix"),
            (getattr(settings, prefix + "include_extra_transforms"), "No Transforms"),
            (getattr(settings, prefix + "include_blendshapes"), "No BlendShapes"),
            (not humanoid or settings.include_ik_goals, "No IK Goals"),
            (not humanoid or not settings.has_translation_dof, "Bone Stretch"),
            (not humanoid or settings.rebalance_parallel_twist, "Twist Off"),
        ):
            if not enabled:
                tags.append(label)
        if tags:
            label_joined(row, tags)
        return
    box = layout.box()
    box.prop(settings, prefix + "evaluation_mode")
    box.prop(settings, prefix + "yaml_version")
    if is_rig:
        box.prop(settings, prefix + "include_armature_prefix")
    box.prop(settings, prefix + "include_extra_transforms", text=transform_export_label(clip_type), text_ctxt=CONTEXT)
    box.prop(settings, prefix + "include_blendshapes")
    if humanoid:
        for name in ("include_ik_goals", "has_translation_dof", "rebalance_parallel_twist"):
            box.prop(settings, name)
    if not show_activation:
        box.prop(settings, "include_activation_tracks")


def label_joined(layout: bpy.types.UILayout, parts: Iterable[str], *, translate: bool = True) -> None:
    """Draw a localized list of clip facts."""
    if translate:
        parts = (bpy.app.translations.pgettext_iface(part, CONTEXT) for part in parts)
    layout.label(text=" · ".join(parts), translate=False)


_mapping_status = OrderedDict()


def clear_mapping_cache() -> None:
    _mapping_status.clear()


def _mapping_key(rig, rows):
    edit = rig.mode == "EDIT"
    bones = rig.data.edit_bones if edit else rig.data.bones
    bindings = tuple((row.human_bone, row.rig_bone) for row in rows)
    present = frozenset(name for _, name in bindings if name and name in bones)
    key = (cache_revision(), rig.data.session_uid, edit, bpy.app.translations.locale,
           bpy.context.preferences.view.use_translate_interface, bindings, present)
    return key, bones


def _cache_mapping(rig, key, parents, status):
    _mapping_status[rig.session_uid] = key, parents, status
    _mapping_status.move_to_end(rig.session_uid)
    if len(_mapping_status) > 128:
        _mapping_status.popitem(last=False)
    return status


def mapping_status_cached(rig, rows):
    """Limit redraws to the fixed 55 Humanoid slots, independent of rig depth and size."""
    if not rows:
        return {}, {}
    key, _ = _mapping_key(rig, rows)
    cached = _mapping_status.get(rig.session_uid)
    if cached is not None and cached[0] == key:
        return cached[2]
    bindings, present = key[-2:]
    counts = Counter(name for _, name in bindings if name in present)
    duplicates = (DuplicateBoneBinding(human, name) for human, name in bindings if counts[name] > 1)
    return _cache_mapping(rig, key, None, _binding_status(bindings, present, duplicates))


def mapping_status(
    rig: bpy.types.Object,
    rows: bpy.types.bpy_prop_collection,
    *,
    use_cache: bool = True,
) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    """Validate bindings and retain each invalid row's diagnostic messages."""
    if not rows:
        return {}, {}
    if not use_cache:
        bindings = tuple((row.human_bone, row.rig_bone) for row in rows)
        bones = rig.data.edit_bones if rig.mode == "EDIT" else rig.data.bones
        return _validate_bindings(bindings, _mapped_bone_parents(bones, bindings))

    key, bones = _mapping_key(rig, rows)
    cached = _mapping_status.get(rig.session_uid)
    if cached is not None and cached[0] == key and cached[1] is not None:
        _, parents, status = cached
        # Renaming or reparenting a bone need not advance the add-on revision.
        if all(
            (bone := bones.get(name)) is not None and (bone.parent.name if bone.parent else None) == parent
            for name, parent in parents.items()
        ):
            return status
    bindings = key[-2]
    parents = _mapped_bone_parents(bones, bindings)
    return _cache_mapping(rig, key, parents, _validate_bindings(bindings, parents))


def _mapped_bone_parents(bones, bindings) -> dict[str, str | None]:
    parents = {}
    for name in dict.fromkeys(name for _, name in bindings if name):
        if name in parents:
            continue
        bone = bones.get(name)
        while bone is not None and (name := bone.name) not in parents:
            bone = bone.parent
            parents[name] = bone.name if bone is not None else None
    return parents


def _validate_bindings(bindings, parents):
    mapping = {human: bone for human, bone in bindings if bone in parents}
    _, hierarchy = validate_bone_map(mapping, parents, parent_map=parents)
    return _binding_status(bindings, parents, hierarchy)


def _binding_status(bindings, parents, hierarchy):
    invalid = {}
    for issue in hierarchy:
        if isinstance(issue, BoneHierarchyIssue):
            invalid.setdefault(issue.human_bone, []).append(issue.message)
        elif isinstance(issue, DuplicateBoneBinding):
            message = bpy.app.translations.pgettext_iface("Rig bone {name} is bound to multiple slots", CONTEXT)
            invalid.setdefault(issue.human_bone, []).append(message.format(name=issue.rig_bone))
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
