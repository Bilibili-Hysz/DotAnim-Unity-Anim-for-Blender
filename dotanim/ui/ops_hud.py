# SPDX-License-Identifier: GPL-3.0-or-later
"""Connect the Humanoid map to rig settings and handle viewport clicks."""

from contextlib import ExitStack

import bpy

from ..core.humanoid import (
    HUMAN_BONES, REQUIRED_HUMAN_BONES, hit_test_header_control, hit_test_silhouette_node, mirror_human_bone_name,
)
from ..platform import gpu_hud
from ..platform.gpu_hud import HudRenderSnapshot
from ..platform.i18n import CONTEXT, current_locale, localized_enum, tf, tr
from ..platform.lifecycle import scene_epoch
from ..platform.namespace import rig_options
from ..state.rig_profile import get_stored_bone_map, set_stored_bone_map
from ..state.rig_settings import HUD_TAB_ITEMS
from .common import active_armature, active_bone, focus_rig_bone, mapping_status, selection_bone
from .ops_mapping import MappingOperator, bind_active_bone_to_slot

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
    locale = current_locale()
    if rig.mode == 'EDIT':
        states = tuple(mapping_status(rig, rows)[0].items())
    else:
        key = (rig.session_uid, bindings, scene_epoch(), locale)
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
        status_hint=tf(_HINT, sep=' | '), locale=locale,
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
        rig = active_armature(context)
        if gpu_hud.is_overlay_active(rig.session_uid):
            gpu_hud.disable_overlay()
        else:
            gpu_hud.enable_overlay(rig.session_uid, build_hud_snapshot)
        return {'FINISHED'}


class DOTANIM_OT_silhouette_tab(bpy.types.Operator):
    """Switch the 2D Humanoid map tab or hide the map."""

    bl_idname = 'dotanim.silhouette_tab'
    bl_label = 'DotAnim: 2D Humanoid Map Tab'
    bl_description = __doc__
    bl_translation_context = CONTEXT
    tab: bpy.props.EnumProperty(
        translation_context=CONTEXT, name='2D Map Tab', default=0,
        items=localized_enum((*HUD_TAB_ITEMS, ('OFF', 'Off', ''))),
    )

    def execute(self, context):
        if self.tab == 'OFF':
            gpu_hud.disable_overlay()
        elif (rig := active_armature(context)) is not None:
            rig_options(rig).hud_tab = self.tab
            gpu_hud.enable_overlay(rig.session_uid, build_hud_snapshot)
        else:
            return {'CANCELLED'}
        return {'FINISHED'}


class DOTANIM_OT_silhouette_picker(bpy.types.Operator):
    """Select or bind a joint in the 2D Humanoid map."""

    bl_idname = 'dotanim.silhouette_picker'
    bl_label = 'Pick Humanoid Joint'
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO', 'INTERNAL'}

    def invoke(self, context, event):
        rig = active_armature(context)
        region = context.region
        if (
            rig is None or not gpu_hud.is_overlay_active(rig.session_uid)
            or context.area is None or context.area.type != 'VIEW_3D'
            or region is None or region.type != 'WINDOW'
            or context.mode not in _HUD_MODES
            or event.type not in {'LEFTMOUSE', 'RIGHTMOUSE'}
        ):
            return {'PASS_THROUGH'}

        settings = rig_options(rig)
        ui_scale = context.preferences.system.ui_scale or 1.
        left, bottom, width, height = gpu_hud.hud_rect(
            region, settings.hud_scale * ui_scale, settings.hud_dock_corner,
        )
        u, v = (event.mouse_region_x - left) / width, (event.mouse_region_y - bottom) / height
        if not (0 <= u <= 1 and 0 <= v <= 1):
            return {'PASS_THROUGH'}
        right_click = event.type == 'RIGHTMOUSE'
        if not right_click and (control := hit_test_header_control(u, v)):
            if control == 'CLOSE':
                gpu_hud.disable_overlay()
            else:
                settings.hud_tab = control
                gpu_hud.redraw_viewports()
            return {'FINISHED'}

        node = hit_test_silhouette_node(settings.hud_tab, u, v)
        if node is None or (right_click and active_bone(rig) is None):
            return {'PASS_THROUGH'}
        human = node.human_bone
        try:
            if right_click:
                bind_active_bone_to_slot(rig, human, mirror=bool(event.shift))
            else:
                mapping = get_stored_bone_map(rig)
                if settings.bone_mappings.find(human) == -1:
                    set_stored_bone_map(rig, mapping)
            settings.bone_mapping_index = settings.bone_mappings.find(human)
        except (ValueError, RuntimeError) as error:
            self.report({'WARNING'}, tr(error))
            return {'CANCELLED'}
        if not right_click:
            try:
                _select_joint(context, rig, mapping, human, event)
            except (ValueError, RuntimeError) as error:
                self.report({'WARNING'}, tr(error))
        gpu_hud.redraw_viewports()
        return {'FINISHED'}


def install_hud_lifecycle(teardown: ExitStack) -> None:
    """Install the click keymap and register cleanup for the overlay session."""
    manager = bpy.context.window_manager
    addon = manager.keyconfigs.addon if manager is not None else None
    teardown.callback(gpu_hud.disable_overlay)
    if addon is not None:
        # Blender dispatches mode keymaps ahead of 3D View. Let the HUD handle
        # its right-clicks before the native mode context menus can consume them.
        for name, space, keys in (
            ('3D View', 'VIEW_3D', ('LEFTMOUSE', 'RIGHTMOUSE')),
            ('Object Mode', 'EMPTY', ('RIGHTMOUSE',)),
            ('Pose', 'EMPTY', ('RIGHTMOUSE',)),
            ('Armature', 'EMPTY', ('RIGHTMOUSE',)),
        ):
            keymap = addon.keymaps.new(name=name, space_type=space, region_type='WINDOW')
            for key in keys:
                item = keymap.keymap_items.new(DOTANIM_OT_silhouette_picker.bl_idname, key, 'PRESS', any=True)
                teardown.callback(keymap.keymap_items.remove, item)


CLASSES = (DOTANIM_OT_toggle_hud, DOTANIM_OT_silhouette_tab, DOTANIM_OT_silhouette_picker)
