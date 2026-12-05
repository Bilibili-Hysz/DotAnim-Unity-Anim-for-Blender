# SPDX-License-Identifier: GPL-3.0-or-later
"""The DotAnim clip and Humanoid mapping panels."""

from __future__ import annotations

from itertools import groupby

import bpy

from ..core.humanoid import HUMAN_BONES, REQUIRED_HUMAN_BONES
from ..core.ir import ClipType
from ..pipeline.clip_inspector import display_clip_summary, display_visible_actions
from ..pipeline.clip_metadata import CLIP_TYPE_KEY, export_clip_type, get_source_path
from ..pipeline.humanoid_calibration import AVATAR_DESCRIPTION_KEY
from ..pipeline.source_fidelity import inspect_source_fidelity
from ..platform.action_io import active_action_slot
from ..platform.backup_store import has_backup
from ..platform.gpu_hud import is_overlay_active
from ..platform.i18n import CONTEXT, t, tf
from ..platform.lifecycle import action_sync_status, is_action_dirty, scene_epoch
from ..platform.namespace import rig_options
from ..state.rig_settings import HUD_TAB_ITEMS
from ..state.session_notice import get_notice
from .common import (
    active_armature, bone_in_region, draw_properties, label_multiline, mapping_status,
    rig_action, scene_fps, transform_export_label,
)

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
            row = layout.row(align=True)
            settings = rig_options(rig)
            row.prop(settings, 'bone_region_filter', text='')
            row.prop(settings, 'bone_mapping_filter', text='')

    def filter_items(
        self,
        context: bpy.types.Context,
        data: bpy.types.PropertyGroup,
        propname: str,
    ) -> tuple[list[int], list[int]]:
        rows = getattr(data, propname)
        states, _ = mapping_status(data.id_data, rows)
        query = self.filter_name.casefold()
        mode = data.bone_mapping_filter
        flags = []
        for row in rows:
            state = states[row.human_bone]
            flag, _ = _BONE_STATES[state]
            matches = query in row.human_bone.casefold() or query in row.rig_bone.casefold()
            if matches and bone_in_region(row.human_bone, data.bone_region_filter) and (mode == 'ALL' or mode == state):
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


def _draw_wrapped(layout, context, message, *, icon='NONE'):
    label_multiline(layout, message, getattr(getattr(context, 'region', None), 'width', 300), icon=icon,
                    ui_scale=context.preferences.system.ui_scale)


def _draw_hud_controls(layout, rig, settings):
    active = is_overlay_active(rig.session_uid)
    row = layout.row(align=True)
    row.operator('dotanim.toggle_hud', text=t('2D Map'), translate=False, depress=active)
    for tab, label, _ in HUD_TAB_ITEMS:
        row.operator('dotanim.silhouette_tab', text=t(label), translate=False,
                     depress=active and settings.hud_tab == tab).tab = tab
    if active:
        row = layout.row(align=True)
        row.prop(settings, 'hud_dock_corner', text='')
        row.prop(settings, 'hud_labels', text='', icon='FONT_DATA', toggle=True)
        draw_properties(layout.row(align=True), settings, ('hud_scale', 'hud_opacity'))


def _draw_mapping(layout, context, rig, settings):
    states, reasons = mapping_status(rig, settings.bone_mappings)
    health = layout.box()
    health.label(text=tf('Mapped {mapped}/{total} · Required {required}/{required_total}',
                         mapped=sum(state == 'MAPPED' for state in states.values()), total=len(HUMAN_BONES),
                         required=sum(states.get(bone) == 'MAPPED' for bone in REQUIRED_HUMAN_BONES),
                         required_total=len(REQUIRED_HUMAN_BONES)), translate=False)
    if reasons:
        alert = health.row()
        alert.alert = True
        alert.label(text=tf('Invalid {count}', count=len(reasons)), icon='ERROR', translate=False)

    row = layout.row(align=True)
    row.operator_context = 'INVOKE_DEFAULT'
    row.operator('dotanim.auto_map_bones', translate=False, text=t('Auto-Map'))
    row.operator('dotanim.load_meta_mapping', translate=False, text=t('Load Avatar'))
    row.operator('dotanim.clear_mapping', translate=False, text=t('Clear' if settings.bone_mappings else 'Initialize'))
    if not settings.bone_mappings:
        return
    layout.template_list(DOTANIM_UL_humanoid_bones.__name__, '', settings, 'bone_mappings',
                         settings, 'bone_mapping_index', rows=8)
    index = settings.bone_mapping_index
    if index < len(settings.bone_mappings):
        item = settings.bone_mappings[index]
        if messages := reasons.get(item.human_bone):
            alert = layout.column(align=True)
            alert.alert = True
            for message in messages:
                _draw_wrapped(alert, context, message, icon='ERROR')
        row = layout.row(align=True)
        row.operator_context = 'INVOKE_DEFAULT'
        row.operator('dotanim.pick_active_bone_for_slot', icon='EYEDROPPER',
                     text=t('Pick Active Bone'), translate=False).human_bone = item.human_bone
        controls = row.row(align=True)
        controls.enabled = bool(item.rig_bone)
        controls.operator('dotanim.focus_mapped_bone', text='', icon='RESTRICT_SELECT_OFF').human_bone = item.human_bone
        controls.operator('dotanim.clear_slot', text='', icon='X').human_bone = item.human_bone
    row = layout.row(align=True)
    row.operator('dotanim.mirror_mapping', text=t('Mirror L→R'), translate=False).direction = 'L_TO_R'
    row.operator('dotanim.mirror_mapping', text=t('Mirror R→L'), translate=False).direction = 'R_TO_L'
    if reasons:
        row.operator('dotanim.clear_invalid_mappings', text=t('Clear Invalid'), translate=False)


def _foldout(layout, settings, name, label):
    row = layout.row(align=True)
    row.prop(settings, name, text=label, translate=False, emboss=False,
             icon='TRIA_DOWN' if getattr(settings, name) else 'TRIA_RIGHT')
    return row


def _frame_range_text(bounds):
    return tf('{start:g}–{end:g}f', start=bounds[0], end=bounds[1]) if bounds else '—'


def _draw_advanced(layout, settings, clip_type):
    advanced = _foldout(layout, settings, 'show_export_advanced', t('Advanced'))
    humanoid = clip_type is ClipType.HUMANOID
    if not settings.show_export_advanced:
        tags = []
        if settings.export_yaml_version != 'V7':
            tags.append(settings.export_yaml_version.lower())
        for enabled, label in (
            (settings.export_include_armature_prefix, 'No Prefix'),
            (settings.export_include_extra_transforms, 'No Transforms'),
            (settings.export_include_blendshapes, 'No BlendShapes'),
            (not humanoid or settings.include_ik_goals, 'No IK Goals'),
            (not humanoid or not settings.has_translation_dof, 'Translate DoF'),
        ):
            if not enabled:
                tags.append(t(label))
        if tags:
            advanced.label(text=' · '.join(tags), translate=False)
        return
    box = layout.box()
    draw_properties(box, settings, ('export_yaml_version',))
    box.prop(settings, 'export_include_extra_transforms', text=transform_export_label(clip_type), translate=False)
    draw_properties(box, settings, ('export_include_blendshapes', 'export_include_armature_prefix'))
    if humanoid:
        draw_properties(box, settings, ('include_ik_goals', 'has_translation_dof'))


def _draw_notice(layout, context):
    notice = get_notice()
    if notice is None:
        return
    box = layout.box()
    row = box.row(align=True)
    row.alert = notice.level == 'ERROR'
    row.label(text=t('Last Notice'), translate=False, icon='ERROR' if notice.level in {'WARNING', 'ERROR'} else 'INFO')
    row.operator('dotanim.dismiss_notice', text='', icon='X')
    _draw_wrapped(box, context, notice.message)
    if notice.fix_operator:
        box.operator_context = 'INVOKE_DEFAULT'
        fix = box.operator(notice.fix_operator, text=t(notice.fix_label), translate=False)
        if notice.fix_operator == 'dotanim.export_clip':
            fix.evaluation_mode = 'DEPSGRAPH'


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
            _draw_notice(layout, context)
            return
        settings = rig_options(rig)
        action = rig_action(rig)
        clip_type = export_clip_type(action, settings)
        kind = t(clip_type.value.title())
        if settings.export_clip_type == 'AUTO':
            kind = tf('Auto → {type}', type=kind)
        summary = layout.box().column(align=True)
        summary.label(text=tf('Rig: {name} · {type}', name=rig.name, type=kind), icon='ARMATURE_DATA', translate=False)
        content = display_clip_summary(rig, action, scene_fps=scene_fps(context.scene)) if action else None
        bounds = content.frame_range if content else None
        summary.label(text=tf('Action: {name} · {frames}', name=action.name,
                              frames=_frame_range_text(bounds)) if action else t('No Action'),
                      icon='ACTION', translate=False)
        source_path = get_source_path(action, active_action_slot(rig), cached_only=True) if action else None
        if source_path:
            status = summary.row(align=True)
            state = action_sync_status(action, active_action_slot(rig))
            label = {'DIRTY': 'Unsynced edits · {name}', 'SYNCED': 'Synced · {name}', 'UNKNOWN': 'Linked · {name}'}[state]
            status.alert = state == 'DIRTY'
            status.label(text=tf(label, name=source_path.name), icon='CHECKMARK' if state == 'SYNCED' else 'INFO', translate=False)
        row = layout.row(align=True)
        row.operator_context = 'INVOKE_DEFAULT'
        row.operator('dotanim.import_clip', text=t('Import'), icon='IMPORT', translate=False)
        row.operator('dotanim.export_clip', text=t('Export'), icon='EXPORT', translate=False)
        row.operator('dotanim.quick_reexport', text='', icon='FILE_REFRESH')
        if source_path:
            row.operator('dotanim.reveal_clip_folder', text='', icon='FILE_FOLDER')
            if has_backup(source_path, cached_only=True):
                row.operator('dotanim.restore_previous_export', text='', icon='LOOP_BACK')
        imports = layout.box()
        imports.label(text=t('Import'), translate=False)
        draw_properties(imports.row(align=True), settings, ('use_clip_fps', 'set_frame_range_on_import'))
        exports = layout.box()
        exports.label(text=t('Export'), translate=False)
        draw_properties(exports, settings, ('export_clip_type', 'export_evaluation_mode', 'export_loop_mode'))
        draw_properties(exports, settings, ('export_frame_range_mode',))
        if settings.export_frame_range_mode != 'ACTION':
            draw_properties(exports, settings, ('export_zero_origin',))
        _draw_advanced(exports, settings, clip_type)
        _draw_notice(layout, context)


_clip_filters = {}


class DOTANIM_UL_rig_clips(bpy.types.UIList):
    """Switch Actions directly from Blender's native data list."""

    def draw_filter(self, context, layout):
        layout.prop(self, 'filter_name', text='', icon='VIEWZOOM')

    def filter_items(self, context, data, propname):
        rig = active_armature(context)
        actions = getattr(data, propname)
        if rig is None:
            return [0] * len(actions), []
        mode = rig_options(rig).clip_list_filter
        visible = display_visible_actions(rig)
        query = self.filter_name.casefold()
        action = rig_action(rig)
        key = (rig.session_uid, len(actions), query, mode, scene_epoch(), id(visible),
               action.session_uid if action else None, self.bitflag_filter_item)
        if key not in _clip_filters:
            flags = [self.bitflag_filter_item if query in item.name.casefold()
                     and (mode != 'IMPORTED' or CLIP_TYPE_KEY in item)
                     and (visible is None or item.session_uid in visible) else 0 for item in actions]
            _clip_filters.clear()
            _clip_filters[key] = flags
        return _clip_filters[key], []

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index, flt_flag):
        rig = active_armature(context)
        if rig is None:
            return
        row = layout.row(align=True)
        row.operator_context = 'EXEC_DEFAULT'
        row.operator('dotanim.switch_clip', text=item.name, icon='ACTION', translate=False,
                     depress=item == rig_action(rig)).action_name = item.name
        summary = display_clip_summary(rig, item, scene_fps=scene_fps(context.scene))
        if summary and (summary.rig.has_root_transform or summary.rig.bones):
            row.label(text='', icon='BONE_DATA')
        if summary and summary.blendshapes:
            row.label(text='', icon='SHAPEKEY_DATA')
        if summary and summary.events:
            row.label(text=str(len(summary.events)), icon='MARKER')
        row.operator('dotanim.toggle_clip_fake_user', text='',
                     icon='FAKE_USER_ON' if item.use_fake_user else 'FAKE_USER_OFF').action_name = item.name


def _draw_armature(layout, settings, rig_summary):
    row = _foldout(layout, settings, 'show_armature_detail', t('Armature'))
    tags = [t('Root')] if rig_summary.has_root_transform else []
    tags.append(tf('{count} bones', count=len(rig_summary.bones)))
    row.label(text=' · '.join(tags), translate=False)
    if not settings.show_armature_detail:
        return
    box = layout.box()
    draw_properties(box, settings, ('bone_detail_filter',))
    query = settings.bone_detail_filter.casefold()
    for bone in rig_summary.bones:
        if query in bone.name.casefold():
            box.operator('dotanim.focus_animated_bone', text=bone.name, icon='BONE_DATA',
                         translate=False).bone_name = bone.name
    if rig_summary.unmatched_transforms:
        box.label(text=tf('Unmatched transforms: {count}', count=len(rig_summary.unmatched_transforms)),
                  translate=False, icon='INFO')


def _mute_control(layout, mesh_name, *, muted, key_name=''):
    operator = layout.operator('dotanim.toggle_shapekey_mute', text='', depress=muted,
                               icon='HIDE_ON' if muted else 'HIDE_OFF')
    operator.mesh_name = mesh_name
    operator.key_name = key_name
    operator.mute = not muted


def _draw_blendshapes(layout, settings, summary):
    if not summary.blendshapes and not summary.unmatched_blendshapes:
        layout.label(text=t('No BlendShapes'), translate=False)
        return
    _foldout(layout, settings, 'show_blendshape_detail', t('BlendShapes'))
    if not settings.show_blendshape_detail:
        return
    box = layout.box()
    draw_properties(box, settings, ('blendshape_filter',))
    query = settings.blendshape_filter.casefold()
    for mesh, entries in groupby(summary.blendshapes, key=lambda track: track.mesh_name):
        tracks = tuple(entries)
        visible = [track for track in tracks if query in mesh.casefold() or query in track.key_name.casefold()]
        if not visible:
            continue
        row = box.row(align=True)
        row.label(text=mesh, icon='MESH_DATA', translate=False)
        _mute_control(row, mesh, muted=all(track.muted for track in tracks))
        for track in visible:
            row = box.row(align=True)
            row.label(text=track.key_name, translate=False)
            row.label(text=tf('{minimum:g}% → {maximum:g}%', minimum=track.min_value * 100,
                              maximum=track.max_value * 100), translate=False)
            _mute_control(row, mesh, key_name=track.key_name, muted=track.muted)
            focus = row.operator('dotanim.focus_shapekey', text='', icon='RESTRICT_SELECT_OFF')
            focus.mesh_name, focus.key_name = mesh, track.key_name
    unmatched = [name for name in summary.unmatched_blendshapes if query in name.casefold()]
    if unmatched:
        box.label(text=t('Unmatched BlendShapes'), translate=False, icon='INFO')
        for name in unmatched:
            row = box.row(align=True)
            row.label(text=name, translate=False)
            row.operator('dotanim.copy_text', text='', icon='COPYDOWN').text = name


class DOTANIM_PT_clip_inspector(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'DotAnim'
    bl_label = ''
    bl_translation_context = CONTEXT
    bl_order = 1

    @classmethod
    def poll(cls, context):
        return active_armature(context) is not None

    def draw_header(self, context):
        self.layout.label(text=t('Clip Content'), translate=False)

    def draw(self, context):
        rig = active_armature(context)
        settings = rig_options(rig)
        action = rig_action(rig)
        layout = self.layout
        row = layout.row(align=True)
        row.operator_context = 'INVOKE_DEFAULT'
        row.prop(settings, 'clip_list_filter', text='')
        commands = row.row(align=True)
        commands.enabled = action is not None
        commands.operator('dotanim.sync_scene_range', text='', icon='PREVIEW_RANGE')
        row.operator('dotanim.reset_neutral_pose', text=t('Neutral'), translate=False)
        row.operator('dotanim.batch_export_clips', text=t('Export All…'), translate=False)
        delete = row.row(align=True)
        delete.enabled = action is not None
        delete.operator('dotanim.delete_clip', text='', icon='TRASH').action_name = action.name if action else ''
        layout.template_list(DOTANIM_UL_rig_clips.__name__, '', bpy.data, 'actions', settings, 'clip_list_index', rows=4)
        if action is None:
            return
        fps = scene_fps(context.scene)
        summary = display_clip_summary(rig, action, scene_fps=fps)
        if summary:
            layout.label(text=' · '.join((t(summary.clip_type), t('Loop' if summary.loop_time else 'Loop Off'),
                                         _frame_range_text(summary.frame_range),
                                         tf('{rate:g} FPS', rate=summary.fps or fps))), translate=False)
        snapshot = inspect_source_fidelity(action, active_action_slot(rig), is_dirty=is_action_dirty(action, active_action_slot(rig)), cached_only=True)
        row = layout.row(align=True)
        if snapshot.state == 'NONE':
            row.label(text=t('Source Snapshot: Curves'), translate=False)
        else:
            label = 'Source Snapshot: Active ({kb:.1f} KB)' if snapshot.state == 'ACTIVE' else 'Source Snapshot: Partial ({kb:.1f} KB)'
            row.label(text=tf(label, kb=snapshot.size_bytes / 1024), translate=False)
            row.operator('dotanim.clear_source_snapshot', text=t('Clear'), translate=False)
        if summary is None:
            return
        _draw_armature(layout, settings, summary.rig)
        _draw_blendshapes(layout, settings, summary)
        if summary.events:
            _foldout(layout, settings, 'show_events_detail', tf('Events ({count})', count=len(summary.events)))
            if settings.show_events_detail:
                events = layout.box().column(align=True)
                for event in summary.events:
                    events.operator('dotanim.jump_to_event_frame', icon='MARKER', translate=False,
                                    text=tf('f{frame:g} · {name}', frame=event.frame,
                                            name=event.function_name)).frame = event.frame


class DOTANIM_PT_rig_setup(bpy.types.Panel):
    """Edit, transfer and calibrate the active rig's Humanoid bindings."""

    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'DotAnim'
    bl_label = ''
    bl_translation_context = CONTEXT
    bl_options = {'DEFAULT_CLOSED'}
    bl_order = 2

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_armature(context) is not None

    def draw_header(self, context: bpy.types.Context) -> None:
        self.layout.label(text=t('Humanoid Mapping'), translate=False)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        rig = active_armature(context)
        settings = rig_options(rig)
        _draw_hud_controls(layout, rig, settings)
        _draw_mapping(layout, context, rig, settings)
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
        row.operator('dotanim.delete_mapping_preset', text='', icon='TRASH')
        row.menu('DOTANIM_MT_mapping_presets', text=t('Presets'), translate=False)
        draw_properties(layout, settings, ('calibration_source',))
        if settings.calibration_source == 'MANUAL_SNAPSHOT':
            count = len(settings.tpose_snapshot)
            row = layout.row(align=True)
            row.label(text=tf('Snapshot: {count} bones', count=count) if count else t('Not captured'), translate=False)
            preview = row.row(align=True)
            preview.enabled = count > 0
            preview.operator('dotanim.preview_tpose_snapshot', text=t('Preview Snapshot'), translate=False)
            row = layout.row(align=True)
            row.operator(
                "dotanim.freeze_tpose_snapshot", text=t('Freeze Snapshot'), translate=False,
            )
            row.operator(
                "dotanim.clear_tpose_snapshot", text=t('Clear Snapshot'), translate=False,
            )
        elif settings.calibration_source == 'EXTERNAL_AVATAR':
            layout.label(text=t('External Avatar loaded' if AVATAR_DESCRIPTION_KEY in rig else 'Not loaded'),
                         translate=False)


CLASSES = (
    DOTANIM_UL_humanoid_bones, DOTANIM_UL_rig_clips, DOTANIM_PT_main, DOTANIM_PT_clip_inspector, DOTANIM_PT_rig_setup,
)
