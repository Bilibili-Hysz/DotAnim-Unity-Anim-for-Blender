# SPDX-License-Identifier: GPL-3.0-or-later
"""Connect the Humanoid map to rig settings and handle viewport clicks."""

import bpy

from ..core.humanoid import (
    HUMAN_BONES, REQUIRED_HUMAN_BONES, hit_test_header_control, hit_test_silhouette_node, mirror_human_bone_name,
)
from ..platform import gpu_hud
from ..platform.gpu_hud import HudRenderSnapshot
from ..platform.i18n_catalog import CONTEXT
from ..platform.lifecycle import cache_revision
from ..platform.namespace import rig_options
from ..state.rig_profile import get_stored_bone_map, set_stored_bone_map
from ..state.rig_settings import HUD_TAB_ITEMS
from .common import active_armature, active_bone, focus_rig_bone, format_report, mapping_status, selection_bone
from .ops_mapping import MappingOperator, bind_active_bone_to_slot
from .preferences import prepare_rig

_HINT = 'Click: Select{sep}Shift/Ctrl: Multi{sep}Alt: Mirror{sep}Right-Click: Bind Active Bone'
_HUD_MODES = {'OBJECT', 'POSE', 'EDIT_ARMATURE'}


_cached_mapping_states = {}


def clear_hud_mapping_cache() -> None:
    _cached_mapping_states.clear()


def build_hud_snapshot(context: bpy.types.Context) -> HudRenderSnapshot | None:
    """Read the visible rig's current style, mappings and bone selection."""
    rig = active_armature(context)
    if rig is None or not gpu_hud.is_overlay_active(rig.session_uid) or context.mode not in _HUD_MODES:
        return None
    settings = rig_options(rig)
    rows = settings.bone_mappings
    bindings = tuple((row.human_bone, row.rig_bone) for row in rows)
    mapping = tuple((human, bone) for human, bone in bindings if bone)
    if rig.mode == 'EDIT':
        states = tuple(mapping_status(rig, rows)[0].items())
    else:
        key = (rig.session_uid, bindings, cache_revision())
        if key not in _cached_mapping_states:
            # The overlay displays one rig at a time. Keep only its current revision.
            clear_hud_mapping_cache()
            _cached_mapping_states[key] = tuple(mapping_status(rig, rows)[0].items())
        states = _cached_mapping_states[key]
    bone = active_bone(rig)
    active = bone.name if bone else ''
    index = settings.bone_mapping_index
    human = rows[index].human_bone if index < len(rows) else next(
        (human for human, name in mapping if name == active), '',
    )
    bones = rig.data.edit_bones if rig.mode == 'EDIT' else rig.pose.bones
    selected = tuple(name for name in dict.fromkeys((active, *(name for _, name in mapping)))
                     if (candidate := bones.get(name)) and selection_bone(candidate).select)
    mapped = {human for human, state in states if state == 'MAPPED'}
    return HudRenderSnapshot(
        rig_uid=rig.session_uid, rig_name=rig.name, rig_mode=rig.mode, tab=settings.hud_tab,
        corner=settings.hud_dock_corner, scale=settings.hud_scale, opacity=settings.hud_opacity,
        show_labels=settings.hud_labels, mapping=mapping, states=states, selected_bones=selected,
        active_bone=active, active_human_bone=human, required_mapped=len(mapped & REQUIRED_HUMAN_BONES),
        required_total=len(REQUIRED_HUMAN_BONES), total_mapped=len(mapped), total_bones=len(HUMAN_BONES),
        status_hint=bpy.app.translations.pgettext_iface(_HINT, CONTEXT).format(sep=' | '),
    )


def _set_selected(bone: bpy.types.Bone | bpy.types.EditBone | bpy.types.PoseBone, selected: bool, *, edit: bool) -> None:
    selection_bone(bone).select = selected
    if edit:
        bone.select_head = bone.select_tail = selected


def _select_joint(context, rig, mapping, human_bone, event) -> None:
    edit = rig.mode == 'EDIT'
    bones = rig.data.edit_bones if edit else rig.pose.bones
    bone = bones.get(mapping.get(human_bone, ''))
    if bone is None:
        return
    selected = not (event.ctrl and selection_bone(bone).select)
    focus_rig_bone(context, rig, bone.name)
    mirror = bones.get(mapping.get(mirror_human_bone_name(human_bone), '')) if event.alt else None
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

    bl_idname = 'dotanim.toggle_hud'
    bl_label = 'DotAnim: Toggle 2D Humanoid Map'
    bl_description = __doc__
    bl_translation_context = CONTEXT

    def execute(self, context):
        rig = prepare_rig(active_armature(context))
        if gpu_hud.is_overlay_active(rig.session_uid):
            gpu_hud.disable_overlay()
        elif not bpy.app.background and context.window is None:
            return {'CANCELLED'}
        else:
            window_ptr = context.window.as_pointer() if context.window else None
            gpu_hud.enable_overlay(rig.session_uid, build_hud_snapshot, window_ptr=window_ptr)
        return {'FINISHED'}

    def invoke(self, context, event):
        result = self.execute(context)
        if result == {'CANCELLED'}:
            return result
        rig = active_armature(context)
        if not bpy.app.background and context.window and gpu_hud.is_overlay_active(rig.session_uid):
            self._overlay = gpu_hud.overlay_handle()
            self._window_ptr = context.window.as_pointer()
            context.window_manager.modal_handler_add(self)
            return {'RUNNING_MODAL'}
        return result

    def modal(self, context, event):
        if self._overlay != gpu_hud.overlay_handle():
            return {'FINISHED'}
        # Pass ESC and navigation events through so the docked map does not block viewport edits.
        if event.type not in {'LEFTMOUSE', 'RIGHTMOUSE'} or event.value != 'PRESS':
            return {'PASS_THROUGH'}
        manager = context.window_manager
        if manager is not None and not any(window.as_pointer() == self._window_ptr for window in manager.windows):
            gpu_hud.disable_overlay()
            return {'FINISHED'}
        window = context.window
        screen = window.screen if window is not None else None
        if screen is None or not gpu_hud.is_overlay_window(window):
            return {'PASS_THROUGH'}
        for area in screen.areas:
            if area.type != 'VIEW_3D':
                continue
            for region in area.regions:
                if region.type != 'WINDOW':
                    continue
                x, y = event.mouse_x - region.x, event.mouse_y - region.y
                if 0 <= x < region.width and 0 <= y < region.height:
                    # The modal handler can receive events outside the region that invoked it.
                    if any(item.type != 'WINDOW' and item.width > 1 and item.height > 1
                           and item.x <= event.mouse_x < item.x + item.width
                           and item.y <= event.mouse_y < item.y + item.height for item in area.regions):
                        return {'PASS_THROUGH'}
                    with context.temp_override(area=area, region=region):
                        hit = _hud_hit(context, event, x, y)
                        if hit is None:
                            return {'PASS_THROUGH'}
                        settings, control, human = hit
                        if control:
                            _handle_header(settings, control)
                        else:
                            bpy.ops.dotanim.silhouette_picker(
                                'EXEC_DEFAULT', True, human_bone=human, bind_active=event.type == 'RIGHTMOUSE',
                                shift=bool(event.shift), ctrl=bool(event.ctrl), alt=bool(event.alt),
                            )
                    if not gpu_hud.is_overlay_active():
                        return {'FINISHED'}
                    return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}

    def cancel(self, context):
        if self._overlay == gpu_hud.overlay_handle():
            gpu_hud.disable_overlay()


class DOTANIM_OT_silhouette_tab(bpy.types.Operator):
    """Switch the 2D Humanoid map tab or hide the map."""

    bl_idname = 'dotanim.silhouette_tab'
    bl_label = 'DotAnim: 2D Humanoid Map Tab'
    bl_description = __doc__
    bl_translation_context = CONTEXT
    tab: bpy.props.EnumProperty(
        translation_context=CONTEXT, name='2D Map Tab', default=0,
        items=(*HUD_TAB_ITEMS, ('OFF', 'Off', '')),
    )

    def execute(self, context):
        return self._switch(context, 'EXEC_DEFAULT')

    def invoke(self, context, event):
        return self._switch(context, 'INVOKE_DEFAULT')

    def _switch(self, context, execution):
        rig = prepare_rig(active_armature(context))
        if self.tab == 'OFF':
            gpu_hud.disable_overlay()
        elif rig is not None:
            rig_options(rig).hud_tab = self.tab
            if gpu_hud.is_overlay_active(rig.session_uid):
                gpu_hud.redraw_viewports()
            else:
                bpy.ops.dotanim.toggle_hud(execution)
        else:
            return {'CANCELLED'}
        return {'FINISHED'}


class DOTANIM_OT_silhouette_picker(bpy.types.Operator):
    """Select or bind a joint in the 2D Humanoid map."""

    bl_idname = 'dotanim.silhouette_picker'
    bl_label = 'Pick Humanoid Joint'
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = {'UNDO', 'INTERNAL'}
    human_bone: bpy.props.StringProperty(options={'SKIP_SAVE'})
    bind_active: bpy.props.BoolProperty(options={'SKIP_SAVE'}, default=False)
    shift: bpy.props.BoolProperty(options={'SKIP_SAVE'}, default=False)
    ctrl: bpy.props.BoolProperty(options={'SKIP_SAVE'}, default=False)
    alt: bpy.props.BoolProperty(options={'SKIP_SAVE'}, default=False)

    def execute(self, context):
        return _pick_joint(self, context, self.human_bone, self.bind_active, self)

    def invoke(self, context, event):
        return handle_hud_pointer(self, context, event, event.mouse_region_x, event.mouse_region_y)


def handle_hud_pointer(operator, context, event, x, y):
    hit = _hud_hit(context, event, x, y)
    if hit is None:
        return {'PASS_THROUGH'}
    settings, control, human = hit
    if control:
        _handle_header(settings, control)
        return {'FINISHED'}
    return _pick_joint(operator, context, human, event.type == 'RIGHTMOUSE', event)


def _hud_hit(context, event, x, y):
    rig = active_armature(context)
    region = context.region
    if (
        rig is None or not gpu_hud.is_overlay_active(rig.session_uid)
        or not gpu_hud.is_overlay_window(context.window)
        or context.area is None or context.area.type != 'VIEW_3D'
        or region is None or region.type != 'WINDOW'
        or context.mode not in _HUD_MODES
        or event.type not in {'LEFTMOUSE', 'RIGHTMOUSE'}
    ):
        return None

    settings = rig_options(rig)
    ui_scale = context.preferences.system.ui_scale or 1.
    left, bottom, width, height = gpu_hud.hud_rect(
        region, settings.hud_scale * ui_scale, settings.hud_dock_corner,
    )
    u, v = (x - left) / width, (y - bottom) / height
    if not (0 <= u <= 1 and 0 <= v <= 1):
        return None
    right_click = event.type == 'RIGHTMOUSE'
    if not right_click and (control := hit_test_header_control(u, v)):
        return settings, control, ''

    node = hit_test_silhouette_node(settings.hud_tab, u, v)
    if node is None or (right_click and active_bone(rig) is None):
        return None
    return settings, '', node.human_bone


def _handle_header(settings, control):
    if control == 'CLOSE':
        gpu_hud.disable_overlay()
    else:
        settings.hud_tab = control
        gpu_hud.redraw_viewports()


def _pick_joint(operator, context, human, right_click, modifiers):
    rig = active_armature(context)
    if rig is None or human not in HUMAN_BONES or context.mode not in _HUD_MODES:
        return {'CANCELLED'}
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
        operator.report({'WARNING'}, format_report(error))
        return {'CANCELLED'}
    if not right_click:
        try:
            _select_joint(context, rig, mapping, human, modifiers)
        except (ValueError, RuntimeError) as error:
            operator.report({'WARNING'}, format_report(error))
    gpu_hud.redraw_viewports()
    return {'FINISHED'}


CLASSES = (DOTANIM_OT_toggle_hud, DOTANIM_OT_silhouette_tab, DOTANIM_OT_silhouette_picker)
