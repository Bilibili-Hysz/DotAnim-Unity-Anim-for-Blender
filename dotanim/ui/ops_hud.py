# SPDX-License-Identifier: GPL-3.0-or-later
"""Connect the Humanoid map to rig settings and handle viewport clicks."""

import bpy

from ..core.humanoid import (
    HUMAN_BONES,
    REQUIRED_HUMAN_BONES,
    hit_test_header_control,
    hit_test_silhouette_node,
    mirror_human_bone_name,
)
from ..platform import gpu_hud
from ..platform.gpu_hud import HudRenderSnapshot
from ..platform.i18n_catalog import CONTEXT
from ..platform.namespace import RIG_PROPERTY, rig_options
from ..state.rig_profile import get_stored_bone_map, set_stored_bone_map
from ..state.rig_settings import HUD_TAB_ITEMS
from .common import (
    active_armature,
    active_bone,
    focus_rig_bone,
    mapping_status,
    selection_bone,
)
from .ops_mapping import MappingOperator, bind_active_bone_to_slot
from .preferences import prepare_rig

_HINT = "Click: Select{sep}Shift/Ctrl: Multi{sep}Alt: Mirror{sep}Right-Click: Bind Active Bone"
_HUD_MODES = {"OBJECT", "POSE", "EDIT_ARMATURE"}


def _hud_rig(context):
    rig = active_armature(context)
    if (
        rig is None
        or not rig.is_property_set(RIG_PROPERTY)
        or not gpu_hud.is_overlay_active(rig.session_uid, context=context)
        or context.mode not in _HUD_MODES
    ):
        return None
    return rig


def _update_status_hint(context) -> None:
    hint = bpy.app.translations.pgettext_iface(_HINT, CONTEXT).format(sep=" | ") if _hud_rig(context) else ""
    gpu_hud.set_status_hint(context.workspace, hint)


def build_hud_snapshot(context: bpy.types.Context) -> HudRenderSnapshot | None:
    """Read the visible rig's current style, mappings and bone selection."""
    rig = _hud_rig(context)
    if rig is None:
        return None
    settings = rig_options(rig)
    rows = settings.bone_mappings
    mapping = tuple((row.human_bone, row.rig_bone) for row in rows if row.rig_bone)
    states = tuple(mapping_status(rig, rows)[0].items())
    bone = active_bone(rig)
    active = bone.name if bone else ""
    index = settings.bone_mapping_index
    human = (
        rows[index].human_bone
        if index < len(rows)
        else next(
            (human for human, name in mapping if name == active),
            "",
        )
    )
    bones = rig.data.edit_bones if rig.mode == "EDIT" else rig.pose.bones
    selected = []
    for name in dict.fromkeys((active, *(name for _, name in mapping))):
        candidate = bones.get(name)
        if candidate and selection_bone(candidate).select:
            selected.append(name)
    mapped = {human for human, state in states if state == "MAPPED"}
    return HudRenderSnapshot(
        rig_uid=rig.session_uid,
        rig_name=rig.name,
        rig_mode=rig.mode,
        tab=gpu_hud.overlay_tab() or settings.hud_tab,
        corner=settings.hud_dock_corner,
        scale=settings.hud_scale,
        opacity=settings.hud_opacity,
        show_labels=settings.hud_labels,
        mapping=mapping,
        states=states,
        selected_bones=tuple(selected),
        active_bone=active,
        active_human_bone=human,
        required_mapped=len(mapped & REQUIRED_HUMAN_BONES),
        required_total=len(REQUIRED_HUMAN_BONES),
        total_mapped=len(mapped),
        total_bones=len(HUMAN_BONES),
    )


def _set_selected(
    bone: bpy.types.Bone | bpy.types.EditBone | bpy.types.PoseBone, selected: bool, *, edit: bool
) -> None:
    selection_bone(bone).select = selected
    if edit:
        bone.select_head = bone.select_tail = selected


def _select_joint(context, rig, mapping, human_bone, event) -> None:
    edit = rig.mode == "EDIT"
    bones = rig.data.edit_bones if edit else rig.pose.bones
    bone = bones.get(mapping.get(human_bone, ""))
    if bone is None:
        return
    selected = not (event.ctrl and selection_bone(bone).select)
    focus_rig_bone(context, rig, bone.name)
    mirror = bones.get(mapping.get(mirror_human_bone_name(human_bone), "")) if event.alt else None
    if not (event.shift or event.ctrl):
        for other in bones:
            if other != bone and selection_bone(other).select:
                _set_selected(other, False, edit=edit)
    if mirror is not None and mirror != bone:
        if selected:
            focus_rig_bone(context, rig, mirror.name)
        else:
            _set_selected(mirror, False, edit=edit)
    _set_selected(bone, selected, edit=edit)
    active = bone if selected else next((other for other in bones if selection_bone(other).select), None)
    if edit:
        bones.active = active
    else:
        rig.data.bones.active = active.bone if active else None


class DOTANIM_OT_toggle_hud(MappingOperator, bpy.types.Operator):
    """Show or hide the current rig's 2D Humanoid map."""

    bl_idname = "dotanim.toggle_hud"
    bl_label = "DotAnim: Toggle 2D Humanoid Map"
    bl_description = __doc__
    bl_translation_context = CONTEXT

    _overlay = None

    def execute(self, context):
        if gpu_hud.overlay_handle() is not None and gpu_hud.overlay_area(context) is None:
            gpu_hud.disable_overlay()
        if gpu_hud.interactive_region(context) is None:
            return {"CANCELLED"}
        rig = active_armature(context)
        if gpu_hud.is_overlay_active(rig.session_uid, context=context):
            gpu_hud.disable_overlay()
            return {"FINISHED"}
        prepare_rig(rig)
        tab = rig_options(rig).hud_tab
        self._overlay = gpu_hud.enable_overlay(context, self, rig.session_uid, build_hud_snapshot, tab=tab)
        if self._overlay is None:
            return {"CANCELLED"}
        _update_status_hint(context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        # Own workspace/area teardown and status hints here. Send joint clicks to undoable dotanim.silhouette_picker.
        if self._overlay is None or self._overlay != gpu_hud.overlay_handle():
            return {"FINISHED"}
        area = gpu_hud.overlay_area(context)
        if area is None:
            gpu_hud.disable_overlay()
            return {"FINISHED"}
        screen = context.window.screen if context.window is not None else None
        if screen is None or area not in screen.areas[:]:
            return {"PASS_THROUGH"}
        region = next((item for item in area.regions if item.type == "WINDOW"), None)
        if region is None:
            return {"PASS_THROUGH"}
        with context.temp_override(area=area, region=region):
            _update_status_hint(context)
            if event.type not in {"LEFTMOUSE", "RIGHTMOUSE"} or event.value != "PRESS":
                return {"PASS_THROUGH"}
            hit = _hud_hit(context, event, event.mouse_x - region.x, event.mouse_y - region.y)
            if hit is None:
                return {"PASS_THROUGH"}
            control, human = hit
            if control:
                _handle_header(control, active_armature(context))
            else:
                bpy.ops.dotanim.silhouette_picker(
                    "EXEC_DEFAULT",
                    True,
                    human_bone=human,
                    bind_active=event.type == "RIGHTMOUSE",
                    shift=bool(event.shift),
                    ctrl=bool(event.ctrl),
                    alt=bool(event.alt),
                )
        return {"RUNNING_MODAL"} if gpu_hud.overlay_handle() == self._overlay else {"FINISHED"}

    def cancel(self, context):
        if self._overlay is not None and self._overlay == gpu_hud.overlay_handle():
            gpu_hud.disable_overlay()


class DOTANIM_OT_silhouette_tab(bpy.types.Operator):
    """Switch the 2D Humanoid map tab or hide the map."""

    bl_idname = "dotanim.silhouette_tab"
    bl_options = {"INTERNAL"}
    bl_label = "DotAnim: 2D Humanoid Map Tab"
    bl_description = __doc__
    bl_translation_context = CONTEXT
    tab: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name="2D Map Tab",
        default=0,
        items=(*HUD_TAB_ITEMS, ("OFF", "Off", "")),
    )

    def execute(self, context):
        if self.tab == "OFF":
            if gpu_hud.is_overlay_active():
                gpu_hud.disable_overlay()
            return {"FINISHED"}
        rig = active_armature(context)
        if rig is None or gpu_hud.interactive_region(context) is None:
            return {"CANCELLED"}
        active = gpu_hud.is_overlay_active(rig.session_uid, context=context)
        if not active and bpy.ops.dotanim.toggle_hud("EXEC_DEFAULT") != {"RUNNING_MODAL"}:
            return {"CANCELLED"}
        gpu_hud.set_overlay_tab(self.tab)
        rig_options(rig).hud_tab = self.tab
        return {"FINISHED"}


class DOTANIM_OT_silhouette_picker(bpy.types.Operator):
    """Select or bind a joint in the 2D Humanoid map."""

    bl_idname = "dotanim.silhouette_picker"
    bl_label = "Pick Humanoid Joint"
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = {"UNDO", "INTERNAL"}
    human_bone: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    bind_active: bpy.props.BoolProperty(options={"HIDDEN", "SKIP_SAVE"}, default=False)
    shift: bpy.props.BoolProperty(options={"HIDDEN", "SKIP_SAVE"}, default=False)
    ctrl: bpy.props.BoolProperty(options={"HIDDEN", "SKIP_SAVE"}, default=False)
    alt: bpy.props.BoolProperty(options={"HIDDEN", "SKIP_SAVE"}, default=False)

    def execute(self, context):
        return _pick_joint(self, context, self.human_bone, self.bind_active, self)

    def invoke(self, context, event):
        return handle_hud_pointer(self, context, event, event.mouse_region_x, event.mouse_region_y)


def handle_hud_pointer(operator, context, event, x, y):
    hit = _hud_hit(context, event, x, y)
    if hit is None:
        return {"PASS_THROUGH"}
    control, human = hit
    if control:
        _handle_header(control, active_armature(context))
        return {"FINISHED"}
    return _pick_joint(operator, context, human, event.type == "RIGHTMOUSE", event)


def _hud_hit(context, event, x, y):
    rig = active_armature(context)
    region = context.region
    if (
        rig is None
        or not rig.is_property_set(RIG_PROPERTY)
        or context.area is None
        or context.area.type != "VIEW_3D"
        or region is None
        or region.type != "WINDOW"
        or not gpu_hud.is_overlay_active(rig.session_uid, context=context)
        or context.mode not in _HUD_MODES
        or event.type not in {"LEFTMOUSE", "RIGHTMOUSE"}
    ):
        return None

    settings = rig_options(rig)
    system = context.preferences.system
    left, bottom, width, height = gpu_hud.hud_rect(
        region,
        settings.hud_scale * (system.ui_scale or 1.0),
        settings.hud_dock_corner,
        area=context.area,
        overlap=system.use_region_overlap,
    )
    if width <= 0 or height <= 0:
        return None
    u, v = (x - left) / width, (y - bottom) / height
    if not (0 <= u <= 1 and 0 <= v <= 1):
        return None
    right_click = event.type == "RIGHTMOUSE"
    if not right_click and (control := hit_test_header_control(u, v)):
        return control, ""

    node = hit_test_silhouette_node(gpu_hud.overlay_tab() or settings.hud_tab, u, v)
    if node is None or (right_click and active_bone(rig) is None):
        return None
    return "", node.human_bone


def _handle_header(control, rig):
    if control == "CLOSE":
        gpu_hud.disable_overlay()
    else:
        rig_options(rig).hud_tab = control
        gpu_hud.set_overlay_tab(control)


def _pick_joint(operator, context, human, right_click, modifiers):
    rig = active_armature(context)
    if rig is None or human not in HUMAN_BONES or context.mode not in _HUD_MODES:
        return {"CANCELLED"}
    prepare_rig(rig)
    settings = rig_options(rig)
    try:
        if right_click:
            bind_active_bone_to_slot(rig, human, mirror=bool(modifiers.shift))
        else:
            mapping = get_stored_bone_map(rig)
            if settings.bone_mappings.find(human) == -1:
                set_stored_bone_map(rig, mapping)
        settings.bone_mapping_index = settings.bone_mappings.find(human)
    except (ValueError, RuntimeError) as error:
        operator.report({"WARNING"}, str(error))
        return {"CANCELLED"}
    if not right_click:
        try:
            _select_joint(context, rig, mapping, human, modifiers)
        except (ValueError, RuntimeError) as error:
            operator.report({"WARNING"}, str(error))
    gpu_hud.redraw_viewports()
    return {"FINISHED"}


CLASSES = (DOTANIM_OT_toggle_hud, DOTANIM_OT_silhouette_tab, DOTANIM_OT_silhouette_picker)
