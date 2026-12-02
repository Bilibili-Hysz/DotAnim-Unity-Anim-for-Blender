# SPDX-License-Identifier: GPL-3.0-or-later
"""The DotAnim clip and Humanoid mapping panels."""

from __future__ import annotations

import bpy

from ..core.humanoid import REQUIRED_HUMAN_BONES
from ..core.ir import ClipType
from ..pipeline.clip_metadata import export_clip_type
from ..platform.i18n import CONTEXT, t
from ..platform.namespace import CLASS_PREFIX, rig_options
from .common import active_armature, draw_properties, mapping_states, transform_export_label

_BONE_STATES = {
    'MAPPED': (1, 'CHECKMARK'),
    'MISSING': (2, 'RADIOBUT_OFF'),
    'INVALID': (4, 'ERROR'),
}
_STATE_MASK = 7
_STATE_BY_FLAG = {flag: state for state, (flag, _) in _BONE_STATES.items()}


class DOTANIM_UL_humanoid_bones(bpy.types.UIList):
    """Filter and edit the rig's Humanoid bone mappings."""

    def draw_filter(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        row = layout.row(align=True)
        row.prop(self, 'filter_name', text='', icon='VIEWZOOM')
        rig = active_armature(context)
        if rig is not None:
            row.prop(rig_options(rig), 'bone_mapping_filter', text='')

    def filter_items(
        self,
        context: bpy.types.Context,
        data: bpy.types.PropertyGroup,
        propname: str,
    ) -> tuple[list[int], list[int]]:
        rows = getattr(data, propname)
        states = mapping_states(data.id_data, rows)
        query = self.filter_name.casefold()
        mode = data.bone_mapping_filter
        flags = []
        for row in rows:
            state = states[row.human_bone]
            flag, _ = _BONE_STATES[state]
            matches = query in row.human_bone.casefold() or query in row.rig_bone.casefold()
            if matches and (mode == 'ALL' or mode == state):
                flag |= self.bitflag_filter_item
            flags.append(flag)
        return flags, []

    def draw_item(
        self,
        context: bpy.types.Context,
        layout: bpy.types.UILayout,
        data: bpy.types.PropertyGroup,
        item: bpy.types.PropertyGroup,
        icon: int,
        active_data: bpy.types.PropertyGroup,
        active_propname: str,
        index: int,
        flt_flag: int,
    ) -> None:
        rig = data.id_data
        flag = flt_flag & _STATE_MASK
        state = _STATE_BY_FLAG.get(flag, 'MISSING')
        row = layout.row(align=True)
        row.alert = state == 'INVALID' or (
            state == 'MISSING' and item.human_bone in REQUIRED_HUMAN_BONES
        )
        row.label(translate=False, text=t(item.human_bone), icon=_BONE_STATES[state][1])
        row.prop_search(
            item, 'rig_bone', rig.data, 'edit_bones' if rig.mode == 'EDIT' else 'bones', text=''
        )


def draw_mapping(layout: bpy.types.UILayout, rig: bpy.types.Object) -> None:
    """Draw the shared mapping commands and selected bone controls."""
    settings = rig_options(rig)
    row = layout.row(align=True)
    row.operator_context = 'INVOKE_DEFAULT'
    row.operator("dotanim.auto_map_bones", translate=False, text=t('Auto-Map'))
    row.operator("dotanim.load_meta_mapping", translate=False, text=t('Load Avatar'))
    label = 'Clear' if settings.bone_mappings else 'Initialize'
    row.operator("dotanim.clear_mapping", translate=False, text=t(label))
    if not settings.bone_mappings:
        return
    layout.template_list(
        f'{CLASS_PREFIX}_UL_humanoid_bones',
        '',
        settings,
        'bone_mappings',
        settings,
        'bone_mapping_index',
        rows=8,
    )
    index = settings.bone_mapping_index
    if index >= len(settings.bone_mappings):
        return
    item = settings.bone_mappings[index]
    row = layout.row(align=True)
    row.operator_context = 'INVOKE_DEFAULT'
    pick = row.operator(
        "dotanim.pick_active_bone_for_slot", icon='EYEDROPPER',
        text=t('Pick Active Bone'), translate=False,
    )
    pick.human_bone = item.human_bone
    focus = row.row(align=True)
    focus.enabled = rig.mode in {'POSE', 'EDIT'}
    select = focus.operator(
        "dotanim.focus_mapped_bone", text='', icon='RESTRICT_SELECT_OFF'
    )
    select.human_bone = item.human_bone


class DOTANIM_PT_main(bpy.types.Panel):
    """Import clips and configure the active Action's export."""

    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'DotAnim'
    bl_label = ''
    bl_translation_context = CONTEXT
    bl_order = 0

    def draw_header(self, context: bpy.types.Context) -> None:
        self.layout.label(text=t('Import & Export'), translate=False)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        rig = active_armature(context)
        if rig is None:
            layout.label(translate=False, text=t('Select an armature'), icon='ARMATURE_DATA')
            return
        row = layout.row(align=True)
        row.operator_context = 'INVOKE_DEFAULT'
        row.operator(
            "dotanim.import_clip", translate=False, text=t('Import'), icon='IMPORT'
        )
        row.operator(
            "dotanim.export_clip", translate=False, text=t('Export'), icon='EXPORT'
        )
        settings = rig_options(rig)
        draw_properties(
            layout,
            settings,
            (
                'use_clip_fps',
                'export_clip_type',
                'export_evaluation_mode',
                'export_yaml_version',
            ),
        )
        action = rig.animation_data.action if rig.animation_data else None
        clip_type = export_clip_type(action, settings)
        layout.prop(
            settings, 'export_include_extra_transforms',
            text=transform_export_label(clip_type), translate=False,
        )
        draw_properties(
            layout,
            settings,
            (
                'export_include_blendshapes',
                'export_include_armature_prefix',
            ),
        )
        if clip_type is ClipType.HUMANOID:
            draw_properties(layout, settings, ('include_ik_goals', 'has_translation_dof'))


class DOTANIM_PT_rig_setup(bpy.types.Panel):
    """Edit, transfer and calibrate the active rig's Humanoid bindings."""

    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'DotAnim'
    bl_label = ''
    bl_translation_context = CONTEXT
    bl_options = {'DEFAULT_CLOSED'}
    bl_order = 1

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_armature(context) is not None

    def draw_header(self, context: bpy.types.Context) -> None:
        self.layout.label(text=t('Humanoid Mapping'), translate=False)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        rig = active_armature(context)
        settings = rig_options(rig)
        draw_mapping(layout, rig)
        files = layout.column(align=True)
        files.operator_context = 'INVOKE_DEFAULT'
        row = files.row(align=True)
        row.operator(
            "dotanim.save_human_template", text=t('Save Unity Template (.ht)'),
            translate=False,
        )
        row.operator(
            "dotanim.save_fbx_meta", text=t('Save FBX Metadata (.fbx.meta)'),
            translate=False,
        )
        row = files.row(align=True)
        row.operator(
            "dotanim.save_mapping_preset", translate=False, text=t('Save JSON')
        )
        row.operator(
            "dotanim.load_mapping_preset", translate=False, text=t('Load JSON')
        )
        row.operator("dotanim.delete_mapping_preset", text='', icon='TRASH')
        draw_properties(layout, settings, ('calibration_source',))
        if settings.calibration_source == 'MANUAL_SNAPSHOT':
            row = layout.row(align=True)
            row.operator(
                "dotanim.freeze_tpose_snapshot", text=t('Freeze Snapshot'), translate=False,
            )
            row.operator(
                "dotanim.clear_tpose_snapshot", text=t('Clear Snapshot'), translate=False,
            )


CLASSES = (DOTANIM_UL_humanoid_bones, DOTANIM_PT_main, DOTANIM_PT_rig_setup)
