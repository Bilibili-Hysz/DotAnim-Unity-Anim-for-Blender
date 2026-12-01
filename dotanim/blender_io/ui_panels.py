# SPDX-License-Identifier: GPL-3.0-or-later
"""Unity AnimationClip sidebar, mapping list and file browser controls."""

from __future__ import annotations

import bpy

from ..core._edition import IS_PRO
from .namespace import CLASS_PREFIX, OPERATOR_PREFIX, pro_active, rig_options
from ..core.humanoid import REQUIRED_HUMAN_BONES
from ..core.ir import ClipType
from . import ui_state
from .rig_settings import CALIBRATION_SOURCES
from .i18n import CONTEXT, t, tf

if IS_PRO:
    from ..core.humanoid import MACRO_MUSCLE_GROUPS, MUSCLE_BY_NAME, MUSCLE_UI_REGIONS, muscle_to_angle_deg
    from . import silhouette_overlay, viewport_overlay_3d, workbench
    from .action_io import action_has_multiple_layers
    from .locomotion_io import LOOP_CACHE, PREVIEW_SOURCE, LoopQualityMetrics

_CALIBRATION_LABELS = {identifier: label for identifier, label, _ in CALIBRATION_SOURCES}
_BONE_ICONS = {'MAPPED': 'CHECKMARK', 'MISSING': 'RADIOBUT_OFF', 'INVALID': 'ERROR'}
_REPAIR_LABELS = {
    'bind_suitable_slot': 'Bind Suitable Slot',
    'fix_single_eye_mapping': 'Fix Eye Pair',
    'limit_skin_weights_4': 'Limit Skin Weights',
    'remove_proxy_prefix': 'Remove Proxy Prefix',
}


def _properties(layout, owner, names):
    for name in names:
        layout.prop(owner, name)


def draw_viewport_overlay_header(self, context):
    """Open the active armature's diagnostics from the viewport header."""
    if ui_state.active_armature(context) is not None:
        self.layout.popover(panel=f'{CLASS_PREFIX}_PT_viewport_overlay_3d_popover', text='', icon='OVERLAY')


class DOTANIM_PRO_PT_main(bpy.types.Panel):
    """Show rig readiness and entry points for clip import and export."""

    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'DotAnim'
    bl_label = 'DotAnim Pro'
    bl_translation_context = CONTEXT
    bl_order = 0

    def draw_header_preset(self, context):
        row = self.layout.row(align=True)
        rig = ui_state.active_armature(context)
        row.enabled = rig is not None
        shown = rig is not None and silhouette_overlay.is_overlay_active(rig)
        row.operator(f'{OPERATOR_PREFIX}.toggle_hud', text='', icon='HIDE_OFF' if shown else 'HIDE_ON')
        row.popover(panel=f'{CLASS_PREFIX}_PT_hud_style_popover', text='', icon='PREFERENCES')
        row.operator('dotanim_pro.toggle_overlay_3d', text='', icon='OVERLAY',
                     depress=rig is not None and viewport_overlay_3d.is_overlay_active(rig))
        row.operator(f'{OPERATOR_PREFIX}.refresh_diagnostics', text='', icon='FILE_REFRESH')

    def draw(self, context):
        layout = self.layout
        rig = ui_state.active_armature(context)
        if rig:
            settings = rig_options(rig)
            diagnostics, _ = ui_state.diagnostics(rig)
            action = ui_state.action_summary(rig)
            pills = layout.row(align=True)
            mapping = pills.box()
            if diagnostics:
                mapping.label(translate=False, text=tf('{mapped}/{total}', mapped=diagnostics.required_mapped,
                                                      total=ui_state.TOTAL_REQUIRED), icon='ARMATURE_DATA')
            else:
                mapping.label(translate=False, text=t('Mapping'), icon='ARMATURE_DATA')
            pills.box().label(translate=False, text=t(_CALIBRATION_LABELS[settings.calibration_source]))
            if ((diagnostics and diagnostics.required_mapped < ui_state.TOTAL_REQUIRED) or
                    (action.action_name and not action.curve_count)):
                alert = layout.row()
                alert.alert = True
                alert.label(translate=False, text=t('Check the Action slot' if action.action_name and not action.curve_count else
                            'Required bindings need review'), icon='ERROR')
            card = layout.box()
            card.label(translate=False, text=action.action_name or t('No Action'), icon='ACTION')
            if action.action_name:
                card.label(translate=False, text=tf('{slot} · {count} curves', slot=action.slot_name, count=action.curve_count)
                           if action.slot_name else t('No OBJECT slot'))
            card.label(translate=False, text=tf('{profile} · {clip_type}', profile=t(ui_state.EXPORT_LABELS[action.profile]),
                                                   clip_type=t(action.clip_type.value.title())), icon='EXPORT')
        else:
            layout.label(translate=False, text=t('Select an armature'), icon='ARMATURE_DATA')
        row = layout.row(align=True)
        row.operator_context = 'INVOKE_DEFAULT'
        row.scale_y = 1.35
        row.enabled = rig is not None
        row.operator(f'{OPERATOR_PREFIX}.import_clip', translate=False, text=t('Import'), icon='IMPORT')
        row.operator(f'{OPERATOR_PREFIX}.export_clip', translate=False, text=t('Export'), icon='EXPORT')
        row = layout.row(align=True)
        row.enabled = rig is not None
        row.operator(f'{OPERATOR_PREFIX}.quick_reexport', icon='FILE_REFRESH')
        row.popover(panel=f'{CLASS_PREFIX}_PT_export_settings_popover', text='', icon='PREFERENCES')


class _RigPanel:
    bl_space_type = 'VIEW_3D'

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return ui_state.active_armature(context) is not None


class _SidebarSection(_RigPanel):
    bl_region_type = 'UI'
    bl_category = 'DotAnim'
    bl_options = {'DEFAULT_CLOSED'}


class _RigSubpanel(_RigPanel):
    bl_region_type = 'UI'
    bl_category = 'DotAnim'
    bl_options = {'DEFAULT_CLOSED'}


def _active_action(rig: bpy.types.Object) -> bpy.types.Action | None:
    animation = rig.animation_data
    return animation.action if animation is not None else None


class _ActionSubpanel(_RigSubpanel):
    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        rig = ui_state.active_armature(context)
        return rig is not None and _active_action(rig) is not None


class DOTANIM_PRO_UL_humanoid_bones(bpy.types.UIList):
    """Search and filter canonical Humanoid bindings by validation state."""

    def draw_filter(self, context, layout):
        layout.prop(self, 'filter_name', text='', icon='VIEWZOOM')
        rig = ui_state.active_armature(context)
        if rig:
            layout.prop(rig_options(rig), 'bone_mapping_filter', text='')

    def filter_items(self, context, data, propname):
        diagnostics, _ = ui_state.diagnostics(data.id_data)
        return ui_state.bone_filter_flags(getattr(data, propname), diagnostics.states if diagnostics else {},
                                          data.bone_mapping_filter, self.filter_name, self.bitflag_filter_item)

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        rig = data.id_data
        diagnostics, _ = ui_state.diagnostics(rig)
        state = diagnostics.states.get(item.human_bone, 'MISSING') if diagnostics else 'MISSING'
        row = layout.row(align=True)
        row.alert = state == 'INVALID' or (state == 'MISSING' and item.human_bone in REQUIRED_HUMAN_BONES)
        row.label(translate=False, text=t(item.human_bone), icon=_BONE_ICONS[state])
        row.prop_search(item, 'rig_bone', rig.data, 'edit_bones' if rig.mode == 'EDIT' else 'bones', text='')


def _draw_mapping(layout: bpy.types.UILayout, rig: bpy.types.Object) -> None:
    settings = rig_options(rig)
    row = layout.row(align=True)
    row.operator_context = 'INVOKE_DEFAULT'
    row.operator(f'{OPERATOR_PREFIX}.auto_map_bones', translate=False, text=t('Auto-Map'))
    row.operator(f'{OPERATOR_PREFIX}.load_meta_mapping', translate=False, text=t('Load Avatar'))
    row.operator(f'{OPERATOR_PREFIX}.clear_mapping', translate=False, text=t('Clear' if settings.bone_mappings else 'Initialize'))
    if settings.bone_mappings:
        layout.template_list(f'{CLASS_PREFIX}_UL_humanoid_bones', '', settings, 'bone_mappings',
                             settings, 'bone_mapping_index', rows=8)
        if settings.bone_mapping_index < len(settings.bone_mappings):
            item = settings.bone_mappings[settings.bone_mapping_index]
            row = layout.row(align=True)
            row.operator_context = 'INVOKE_DEFAULT'
            row.operator(f'{OPERATOR_PREFIX}.pick_active_bone_for_slot', icon='EYEDROPPER').human_bone = item.human_bone
            focus = row.row(align=True)
            focus.enabled = rig.mode in {'POSE', 'EDIT'}
            focus.operator(f'{OPERATOR_PREFIX}.focus_mapped_bone', text='', icon='RESTRICT_SELECT_OFF').human_bone = item.human_bone


class DOTANIM_PRO_PT_rig_setup(_SidebarSection, bpy.types.Panel):
    """Edit the rig's Humanoid bone bindings."""

    bl_label = 'Rig Mapping'
    bl_translation_context = CONTEXT
    bl_order = 1

    def draw(self, context: bpy.types.Context) -> None:
        _draw_mapping(self.layout, ui_state.active_armature(context))


class DOTANIM_PRO_PT_mapping_tools(_RigSubpanel, bpy.types.Panel):
    """Save or load mapping presets and organize the rig's bone collections."""

    bl_parent_id = 'DOTANIM_PRO_PT_rig_setup'
    bl_label = 'Presets & Bone Collections'
    bl_translation_context = CONTEXT
    bl_order = 0

    def draw(self, context: bpy.types.Context) -> None:
        settings = rig_options(ui_state.active_armature(context))
        presets = self.layout.box()
        presets.operator_context = 'INVOKE_DEFAULT'
        presets.operator(f'{OPERATOR_PREFIX}.save_human_template')
        row = presets.row(align=True)
        row.operator(f'{OPERATOR_PREFIX}.save_mapping_preset', translate=False, text=t('Save JSON'))
        row.operator(f'{OPERATOR_PREFIX}.load_mapping_preset', translate=False, text=t('Load JSON'))
        collections = self.layout.box()
        collections.label(translate=False, text=t('Bone Collections'))
        _properties(collections, settings, ('collection_color', 'collection_solo'))
        collections.operator(f'{OPERATOR_PREFIX}.build_bone_collections')


class DOTANIM_PRO_PT_preflight(_RigSubpanel, bpy.types.Panel):
    """Run the rig scan and show diagnostics and available repairs."""

    bl_parent_id = 'DOTANIM_PRO_PT_rig_setup'
    bl_label = 'Preflight & Repairs'
    bl_translation_context = CONTEXT
    bl_order = 1

    def draw(self, context: bpy.types.Context) -> None:
        rig = ui_state.active_armature(context)
        settings = rig_options(rig)
        layout = self.layout
        layout.operator(f'{OPERATOR_PREFIX}.run_preflight_check', icon='VIEWZOOM')
        diagnostics, _ = ui_state.diagnostics(rig)
        repairs = set(diagnostics.repairs) if diagnostics else set()
        if ui_state.action_summary(rig).can_bind:
            repairs.add('bind_suitable_slot')
        for name, label in _REPAIR_LABELS.items():
            if name in repairs:
                layout.operator(f'{OPERATOR_PREFIX}.{name}', translate=False, text=t(label))
        width = context.region.width
        scale = context.preferences.system.ui_scale
        if diagnostics and settings.preflight_issues:
            for issue in diagnostics.mapping_issues:
                ui_state.label_multiline(layout, issue, width, icon='ERROR', ui_scale=scale)
        for issue in settings.preflight_issues:
            if issue.code not in {'MISSING_REQUIRED', 'INVALID_BINDING', 'INVALID_HIERARCHY'}:
                ui_state.label_multiline(layout, ui_state.preflight_message(issue), width, ui_scale=scale,
                                         icon={'ERROR': 'ERROR', 'WARNING': 'INFO'}.get(issue.severity, 'NONE'))


class DOTANIM_PRO_PT_calibration(_SidebarSection, bpy.types.Panel):
    """Choose a calibration source and manage a manual T-pose snapshot."""

    bl_label = 'T-Pose & Calibration'
    bl_translation_context = CONTEXT
    bl_order = 2

    def draw(self, context: bpy.types.Context) -> None:
        settings = rig_options(ui_state.active_armature(context))
        layout = self.layout
        layout.prop(settings, 'calibration_source')
        if settings.calibration_source == 'MANUAL_SNAPSHOT':
            snapshot = layout.box()
            snapshot.label(translate=False, text=tf('T-Pose Snapshot ({count} bones)', count=len(settings.tpose_snapshot)))
            snapshot.prop(settings, 'pose_preview_mode', expand=True)
            snapshot.operator(f'{OPERATOR_PREFIX}.estimate_tpose')
            row = snapshot.row(align=True)
            row.operator(f'{OPERATOR_PREFIX}.freeze_tpose_snapshot')
            row.operator(f'{OPERATOR_PREFIX}.clear_tpose_snapshot')


def _draw_workbench_controls(layout: bpy.types.UILayout, rig: bpy.types.Object) -> None:
    mode, conflicted = workbench.workbench_mode(rig)
    readonly = mode == 'INSPECTOR_READONLY'
    settings = rig_options(rig)
    row = layout.row(align=True)
    if readonly:
        reason = 'Constrained' if conflicted else 'Linked'
        row.label(translate=False, text=tf('Inspector (Read-Only · {reason})', reason=t(reason)), icon='VIEWZOOM')
    else:
        row.operator(f'{OPERATOR_PREFIX}.reset_muscles', translate=False, text=t('Reset'))
        row.operator(f'{OPERATOR_PREFIX}.mirror_muscles', translate=False, text=t('Mirror'))
    row.operator(f'{OPERATOR_PREFIX}.sync_muscles_from_pose', text='', icon='FILE_REFRESH')
    toggles = layout.row(align=True)
    toggles.prop(settings, 'workbench_auto_sync')
    toggles.prop(settings, 'workbench_live_monitor' if readonly else 'auto_key_workbench')
    if readonly:
        return
    body = layout.box()
    body.label(translate=False, text=t('Body Macros'))
    fingers = layout.box()
    fingers.label(translate=False, text=t('Finger Macros'))
    for group in MACRO_MUSCLE_GROUPS:
        box = fingers if group.startswith('Finger ') else body
        box.prop(settings, 'macro_' + group.lower().replace(' ', '_'), slider=True)
    keying = layout.box()
    keying.label(translate=False, text=t('Keying'))
    keying.prop(settings, 'key_scope')
    row = keying.row(align=True)
    row.operator(f'{OPERATOR_PREFIX}.key_muscle_pose')
    row.operator(f'{OPERATOR_PREFIX}.push_muscle_nla', translate=False, text=t('Additive NLA'))


def _draw_workbench_alerts(layout: bpy.types.UILayout, rig: bpy.types.Object) -> None:
    summary = workbench.inspector_summary(rig)
    can_focus = rig.mode in {'POSE', 'EDIT'}
    layout.label(translate=False, text=tf('{over} over limit, {near} near limit',
                                          over=summary.over_limit_count, near=summary.near_limit_count))
    for alert in (*summary.over_limit, *summary.near_limit):
        row = layout.row()
        row.enabled = can_focus
        row.alert = alert.severity == 'OVER_LIMIT'
        row.operator(f'{OPERATOR_PREFIX}.focus_mapped_bone', translate=False, text=tf('{muscle}: {value:+.2f}',
                      muscle=t(alert.muscle_name), value=alert.value),
                     icon='RESTRICT_SELECT_OFF').human_bone = alert.human_bone


def _draw_workbench_muscles(layout: bpy.types.UILayout, rig: bpy.types.Object) -> None:
    settings = rig_options(rig)
    readonly = workbench.is_inspector_readonly(rig)
    can_focus = rig.mode in {'POSE', 'EDIT'}
    _properties(layout.box(), settings, ('workbench_follow_selected', 'workbench_region_filter', 'workbench_search'))
    if not settings.muscles:
        layout.label(translate=False, text=t('Sync from Pose to populate muscles'))
        return
    diagnostics, _ = ui_state.diagnostics(rig)
    mapping = diagnostics.mapping if diagnostics else {}
    selected = silhouette_overlay.selected_bones(rig) if settings.workbench_follow_selected else ()
    groups = {}
    query = settings.workbench_search.casefold()
    for item in settings.muscles:
        spec = MUSCLE_BY_NAME.get(item.name)
        if (spec is None or not workbench.region_matches(item.name, settings.workbench_region_filter) or query not in item.name.casefold()
                or (settings.workbench_follow_selected and mapping.get(spec.bone) not in selected)):
            continue
        groups.setdefault(MUSCLE_UI_REGIONS[item.name], []).append((item, spec))
    for group, items in groups.items():
        header, body = layout.panel('unity_anim_muscles_' + group, default_closed=True)
        header.label(translate=False, text=t(group))
        if body:
            for item, spec in items:
                limits = (item.min_deg, item.max_deg) if item.override_limits else (spec.default_min, spec.default_max)
                angle = muscle_to_angle_deg(item.value, *limits, spec.default_center)
                row = body.row(align=True)
                row.alert = abs(item.value) > 1.0
                slider = row.split(factor=.65, align=True)
                slider.enabled = not readonly
                slider.label(translate=False, text=tf('{muscle} ({angle:.1f}\u00b0)', muscle=t(item.name), angle=angle))
                slider.prop(item, 'value', slider=True, text='')
                if readonly:
                    focus = row.row(align=True)
                    focus.enabled = can_focus and bool(mapping.get(spec.bone))
                    focus.operator(f'{OPERATOR_PREFIX}.focus_mapped_bone', text='', icon='RESTRICT_SELECT_OFF').human_bone = spec.bone
                else:
                    row.prop(item, 'override_limits', text='', icon='PREFERENCES')
                    if item.override_limits:
                        _properties(body.row(align=True), item, ('min_deg', 'max_deg'))


def _draw_workbench(layout: bpy.types.UILayout, rig: bpy.types.Object) -> None:
    workbench.mark_workbench_drawn()
    _draw_workbench_controls(layout, rig)


class DOTANIM_PRO_PT_muscle_workbench(_SidebarSection, bpy.types.Panel):
    """Pose and key the rig using muscle macros."""

    bl_label = 'Muscle Workbench'
    bl_translation_context = CONTEXT
    bl_order = 3

    def draw(self, context: bpy.types.Context) -> None:
        _draw_workbench(self.layout, ui_state.active_armature(context))


class DOTANIM_PRO_PT_muscle_alerts(_RigSubpanel, bpy.types.Panel):
    """Show muscles that approach or exceed their limits."""

    bl_parent_id = 'DOTANIM_PRO_PT_muscle_workbench'
    bl_label = 'Limit Alerts'
    bl_translation_context = CONTEXT
    bl_order = 0
    bl_options = set()

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        rig = ui_state.active_armature(context)
        if rig is None:
            return False
        summary = workbench.inspector_summary(rig)
        return workbench.is_inspector_readonly(rig) or bool(summary.over_limit or summary.near_limit)

    def draw(self, context: bpy.types.Context) -> None:
        _draw_workbench_alerts(self.layout, ui_state.active_armature(context))


class DOTANIM_PRO_PT_muscle_details(_RigSubpanel, bpy.types.Panel):
    """Filter and inspect the rig's individual muscle channels."""

    bl_parent_id = 'DOTANIM_PRO_PT_muscle_workbench'
    bl_label = 'Individual Muscles'
    bl_translation_context = CONTEXT
    bl_order = 1

    def draw(self, context: bpy.types.Context) -> None:
        workbench.mark_workbench_drawn()
        _draw_workbench_muscles(self.layout, ui_state.active_armature(context))


class DOTANIM_PRO_PT_locomotion(_SidebarSection, bpy.types.Panel):
    """Show the current Action and offer to exit Root Motion preview."""

    bl_label = 'Locomotion & Cleanup'
    bl_translation_context = CONTEXT
    bl_order = 4

    def draw(self, context: bpy.types.Context) -> None:
        action = _active_action(ui_state.active_armature(context))
        layout = self.layout
        if action is None:
            layout.label(translate=False, text=t('Assign a slotted Action'))
            return
        layout.label(translate=False, text=tf('Action: {name}', name=action.name), icon='ACTION')
        if action_has_multiple_layers(action):
            layout.label(translate=False, text=t('Multi-layer Action: use Depsgraph export'), icon='INFO')
        row = layout.row(align=True)
        row.operator(f'{OPERATOR_PREFIX}.fit_editable_bezier', text=t('Fit Curves'), translate=False)
        row.operator(f'{OPERATOR_PREFIX}.create_nla_tweak_layer', text=t('Add Tweak'), translate=False)
        row.operator(f'{OPERATOR_PREFIX}.reset_tweak_key', text=t('Reset Key'), translate=False)
        if PREVIEW_SOURCE in action:
            banner = layout.box()
            banner.label(translate=False, text=t('Root Motion preview active'), icon='INFO')
            banner.operator(f'{OPERATOR_PREFIX}.toggle_root_preview', translate=False, text=t('Restore Original'))


class DOTANIM_PRO_PT_foot_lock(_ActionSubpanel, bpy.types.Panel):
    """Stabilize feet or hands with soft IK and pin ranges."""

    bl_parent_id = 'DOTANIM_PRO_PT_locomotion'
    bl_label = 'Foot Lock & Soft-IK'
    bl_translation_context = CONTEXT
    bl_order = 0

    def draw(self, context: bpy.types.Context) -> None:
        rig = ui_state.active_armature(context)
        settings = rig_options(rig)
        layout = self.layout
        layout.enabled = PREVIEW_SOURCE not in _active_action(rig)
        _properties(layout, settings, ('soft_zone', 'max_stretch', 'stretch_mode', 'blend_frames'))
        _properties(layout.row(align=True), settings, ('lock_left', 'lock_right', 'lock_rotation'))
        layout.operator(f'{OPERATOR_PREFIX}.foot_lock')
        _properties(layout.row(align=True), settings, ('preview_pin_start', 'preview_pin_end'))
        if context.scene.use_preview_range:
            layout.label(translate=False, text=t('Using scene preview range'))
        layout.prop(settings, 'pin_arms')
        layout.operator(f'{OPERATOR_PREFIX}.pin_foot_range')
        layout.prop(settings, 'timeline_additive_mode')
        if settings.timeline_additive_mode:
            layout.label(translate=False, text=t('Disable Root and IK in the Unity Avatar Mask'), icon='INFO')


class DOTANIM_PRO_PT_root_motion(_ActionSubpanel, bpy.types.Panel):
    """Configure and toggle the Action's Root Motion preview."""

    bl_parent_id = 'DOTANIM_PRO_PT_locomotion'
    bl_label = 'Root Motion Preview'
    bl_translation_context = CONTEXT
    bl_order = 1

    def draw(self, context: bpy.types.Context) -> None:
        rig = ui_state.active_armature(context)
        settings = rig_options(rig)
        layout = self.layout
        preview = PREVIEW_SOURCE in _active_action(rig)
        options = layout.column()
        options.enabled = not preview
        options.label(translate=False, text=t('Bake Into Pose'))
        _properties(options, settings, ('loop_blend_orientation', 'loop_blend_position_y', 'loop_blend_position_xz'))
        options.label(translate=False, text=t('Based Upon'))
        _properties(options, settings, ('keep_original_orientation', 'keep_original_position_y', 'keep_original_position_xz',
                                        'height_from_feet', 'orientation_offset_y', 'level', 'in_place_xz'))
        layout.operator(f'{OPERATOR_PREFIX}.toggle_root_preview', translate=False, text=t('Restore Original' if preview else 'Preview Root Motion'))


class DOTANIM_PRO_PT_loop_match(_ActionSubpanel, bpy.types.Panel):
    """Evaluate the Action's loop seam and apply pose matching."""

    bl_parent_id = 'DOTANIM_PRO_PT_locomotion'
    bl_label = 'Loop Match'
    bl_translation_context = CONTEXT
    bl_order = 2

    def draw(self, context: bpy.types.Context) -> None:
        action = _active_action(ui_state.active_armature(context))
        layout = self.layout
        if cached := action.get(LOOP_CACHE):
            for name, status in LoopQualityMetrics(**dict(cached)).status.items():
                layout.label(translate=False, text=tf('{metric}: {value:.3f} · {status}',
                    metric=t(name.replace('_', ' ').title()), value=cached[name], status=t(status)),
                             icon={'GREEN': 'COLORSET_03_VEC', 'YELLOW': 'COLORSET_09_VEC', 'RED': 'COLORSET_01_VEC'}[status])
        else:
            layout.label(translate=False, text=t('Not evaluated'))
        layout.operator(f'{OPERATOR_PREFIX}.evaluate_loop_match')
        row = layout.row()
        row.enabled = PREVIEW_SOURCE not in action
        row.operator(f'{OPERATOR_PREFIX}.apply_loop_pose')


class DOTANIM_PRO_UL_batch_queue(bpy.types.UIList):
    """Show checkboxes independently of the active queue row."""

    def filter_items(self, context, data, propname):
        file_mode = data.pipeline_mode == 'BATCH_IMPORT'
        return [self.bitflag_filter_item if bool(row.filepath) == file_mode else 0
                for row in getattr(data, propname)], []

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, 'selected', text='')
        row.label(translate=False, text=item.action.name if item.action else item.name if item.filepath else t('(deleted)'),
                  icon='FILE' if item.filepath else 'ACTION')
        if item.clip_type_label:
            row.label(translate=False, text=t(item.clip_type_label))


class DOTANIM_PRO_PT_pipeline(_SidebarSection, bpy.types.Panel):
    """Run checked Action or file rows through the selected pipeline."""

    bl_label = 'Retarget & Batch'
    bl_translation_context = CONTEXT
    bl_order = 5

    def draw(self, context: bpy.types.Context) -> None:
        settings = rig_options(ui_state.active_armature(context))
        layout = self.layout
        layout.row(align=True).prop(settings, 'pipeline_mode', expand=True)
        options = layout.box()
        mode = settings.pipeline_mode
        if mode == 'RETARGET':
            _properties(options, settings, ('retarget_source_armature', 'root_mode', 'transfer_blendshapes', 'clamp_to_limits',
                                            'retarget_assign', 'retarget_push_to_nla', 'bake_constraints'))
            options.operator(f'{OPERATOR_PREFIX}.retarget_action')
        elif mode == 'BATCH_IMPORT':
            _properties(options, settings, ('batch_import_directory', 'use_clip_fps', 'push_to_nla', 'batch_reset_transforms'))
        else:
            _properties(options, settings, ('batch_directory', 'decimate_tolerance'))
        layout.template_list(f'{CLASS_PREFIX}_UL_batch_queue', mode, settings, 'batch_queue', settings, 'batch_index', rows=4)
        row = layout.row(align=True)
        row.operator(f'{OPERATOR_PREFIX}.refresh_batch_queue', icon='FILE_REFRESH').use_pipeline_mode = True
        row.operator(f'{OPERATOR_PREFIX}.toggle_batch_queue_selection')
        layout.operator(f'{OPERATOR_PREFIX}.execute_batch_queue', translate=False, text=t({
            'RETARGET': 'Retarget Checked', 'BATCH_IMPORT': 'Import Checked', 'BATCH_EXPORT': 'Export Checked',
        }[mode])).use_pipeline_mode = True
        if mode != 'RETARGET':
            layout.operator(f'{OPERATOR_PREFIX}.push_to_nla')


class DOTANIM_PRO_PT_batch_targets(_RigSubpanel, bpy.types.Panel):
    """Retarget a set of Actions across the selected target rigs."""

    bl_parent_id = 'DOTANIM_PRO_PT_pipeline'
    bl_label = 'Batch Retarget Matrix'
    bl_translation_context = CONTEXT
    bl_order = 0

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        rig = ui_state.active_armature(context)
        return rig is not None and rig_options(rig).pipeline_mode == 'RETARGET'

    def draw(self, context: bpy.types.Context) -> None:
        settings = rig_options(ui_state.active_armature(context))
        _properties(self.layout, settings, ('retarget_actions', 'retarget_targets'))
        self.layout.operator(f'{OPERATOR_PREFIX}.batch_retarget_actions')


class DOTANIM_PRO_PT_export_settings_popover(_RigPanel, bpy.types.Panel):
    """Edit the active rig's export defaults."""

    bl_label = 'Export Settings'
    bl_translation_context = CONTEXT
    bl_region_type = 'WINDOW'
    bl_options = {'INSTANCED'}

    def draw(self, context):
        settings = rig_options(ui_state.active_armature(context))
        _properties(self.layout, settings, ('export_target_profile', 'export_clip_type', 'export_sample_rate',
                    'export_evaluation_mode', 'export_frame_range_mode', 'export_yaml_version', 'export_fold_limb_twist',
                    'decimate_tolerance', 'export_include_extra_transforms', 'export_include_blendshapes',
                    'export_include_armature_prefix', 'include_ik_goals', 'has_translation_dof'))
        if settings.export_target_profile == 'VRCHAT_AV3':
            _properties(self.layout, settings, ('vrchat_mesh_path', 'vrchat_strip_fingers'))
        self.layout.separator()
        _properties(self.layout, settings, ('import_curve_mode', 'import_rotation_mode'))
        if settings.import_curve_mode == 'EDITABLE':
            self.layout.prop(settings, 'import_fit_tolerance_deg')
        self.layout.prop(settings, 'import_apply_ik_goals')
        if settings.import_apply_ik_goals:
            self.layout.prop(settings, 'import_ik_goal_weight')


class DOTANIM_PRO_PT_hud_style_popover(_RigPanel, bpy.types.Panel):
    """Edit the viewport HUD appearance for this rig."""

    bl_label = 'HUD Style'
    bl_translation_context = CONTEXT
    bl_region_type = 'WINDOW'
    bl_options = {'INSTANCED'}

    def draw(self, context):
        settings = rig_options(ui_state.active_armature(context))
        _properties(self.layout, settings, ('hud_tab', 'hud_dock_corner', 'hud_opacity', 'hud_scale', 'hud_line_width', 'hud_labels'))


class DOTANIM_PRO_PT_viewport_overlay_3d_popover(_RigPanel, bpy.types.Panel):
    """Configure the active rig's world-space diagnostics."""

    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_options = {'INSTANCED'}
    bl_label = '3D Humanoid Overlay'
    bl_translation_context = CONTEXT

    def draw(self, context):
        rig = ui_state.active_armature(context)
        settings = rig_options(rig)
        layout = self.layout
        active = viewport_overlay_3d.is_overlay_active(rig)
        layout.operator('dotanim_pro.toggle_overlay_3d', translate=False, text=t('Hide Overlay' if active else 'Show Overlay'),
                        icon='OVERLAY', depress=active)
        _properties(layout, settings, ('overlay_3d_layer_tpose', 'overlay_3d_layer_com', 'overlay_3d_layer_wireframe'))
        header, body = layout.panel('unity_anim_overlay3d_params', default_closed=True)
        header.label(translate=False, text=t('Parameters'))
        if body is not None:
            _properties(body, settings, ('overlay_3d_line_width', 'overlay_3d_ghost_opacity',
                                         'overlay_3d_ground_threshold', 'overlay_3d_fold_twist'))


class DOTANIM_PRO_PT_export_preset_panel(bpy.types.Panel):
    """Expose export settings and Blender's operator presets in the file browser."""

    bl_space_type = 'FILE_BROWSER'
    bl_region_type = 'TOOL_PROPS'
    bl_parent_id = 'FILE_PT_operator'
    bl_label = 'Unity Export Preset'
    bl_translation_context = CONTEXT

    @classmethod
    def poll(cls, context):
        operator = getattr(context.space_data, 'active_operator', None)
        return bool(operator and operator.bl_idname == f'{CLASS_PREFIX}_OT_export_clip')

    def draw(self, context):
        operator = context.space_data.active_operator
        row = self.layout.row(align=True)
        row.context_pointer_set('active_operator', operator)
        row.menu('WM_MT_operator_presets', translate=False, text=t('Presets'), icon='PRESET')
        row.operator('wm.operator_preset_add', text='', icon='ADD').operator = operator.bl_idname
        remove = row.operator('wm.operator_preset_add', text='', icon='REMOVE')
        remove.operator, remove.remove_active = operator.bl_idname, True
        self.layout.prop(operator, 'evaluation_mode')
        self.layout.prop(operator, 'frame_range_mode')
        self.layout.prop(operator, 'yaml_version')
        rig = ui_state.active_armature(context)
        if rig and rig.animation_data and (action := rig.animation_data.action):
            _, clip_type = ui_state.resolve_export(action, rig_options(rig), operator.export_target_profile)
            if clip_type is ClipType.HUMANOID:
                self.layout.prop(operator, 'fold_limb_twist')


CLASSES = (
    DOTANIM_PRO_UL_humanoid_bones,
    DOTANIM_PRO_UL_batch_queue,
    DOTANIM_PRO_PT_main,
    DOTANIM_PRO_PT_rig_setup,
    DOTANIM_PRO_PT_mapping_tools,
    DOTANIM_PRO_PT_preflight,
    DOTANIM_PRO_PT_calibration,
    DOTANIM_PRO_PT_muscle_workbench,
    DOTANIM_PRO_PT_muscle_alerts,
    DOTANIM_PRO_PT_muscle_details,
    DOTANIM_PRO_PT_locomotion,
    DOTANIM_PRO_PT_foot_lock,
    DOTANIM_PRO_PT_root_motion,
    DOTANIM_PRO_PT_loop_match,
    DOTANIM_PRO_PT_pipeline,
    DOTANIM_PRO_PT_batch_targets,
    DOTANIM_PRO_PT_export_settings_popover,
    DOTANIM_PRO_PT_hud_style_popover,
    DOTANIM_PRO_PT_viewport_overlay_3d_popover,
    DOTANIM_PRO_PT_export_preset_panel,
)


if not IS_PRO:
    class DOTANIM_PT_main(bpy.types.Panel):
        """Import clips and configure the active Action's export."""

        bl_space_type = 'VIEW_3D'
        bl_region_type = 'UI'
        bl_category = 'DotAnim'
        bl_label = 'Import & Export'
        bl_translation_context = CONTEXT
        bl_order = 0

        @classmethod
        def poll(cls, context: bpy.types.Context) -> bool:
            return not pro_active()

        def draw(self, context: bpy.types.Context) -> None:
            layout = self.layout
            rig = ui_state.active_armature(context)
            if rig is None:
                layout.label(translate=False, text=t('Select an armature'), icon='ARMATURE_DATA')
                return
            row = layout.row(align=True)
            row.operator_context = 'INVOKE_DEFAULT'
            row.operator(f'{OPERATOR_PREFIX}.import_clip', translate=False, text=t('Import'), icon='IMPORT')
            row.operator(f'{OPERATOR_PREFIX}.export_clip', translate=False, text=t('Export'), icon='EXPORT')
            settings = rig_options(rig)
            _properties(layout, settings, ('use_clip_fps', 'export_clip_type', 'export_evaluation_mode', 'export_yaml_version',
                                           'export_include_extra_transforms', 'export_include_blendshapes',
                                           'export_include_armature_prefix'))
            _, clip_type = ui_state.resolve_export(_active_action(rig) or {}, settings)
            if clip_type is ClipType.HUMANOID:
                _properties(layout, settings, ('include_ik_goals', 'has_translation_dof'))


    class DOTANIM_PT_rig_setup(_SidebarSection, bpy.types.Panel):
        """Edit, transfer and calibrate the active rig's Humanoid bindings."""

        bl_label = 'Humanoid Mapping'
        bl_translation_context = CONTEXT
        bl_order = 1

        @classmethod
        def poll(cls, context: bpy.types.Context) -> bool:
            return not pro_active() and ui_state.active_armature(context) is not None

        def draw(self, context: bpy.types.Context) -> None:
            layout = self.layout
            rig = ui_state.active_armature(context)
            settings = rig_options(rig)
            _draw_mapping(layout, rig)
            files = layout.column(align=True)
            files.operator_context = 'INVOKE_DEFAULT'
            row = files.row(align=True)
            row.operator(f'{OPERATOR_PREFIX}.save_human_template')
            row.operator(f'{OPERATOR_PREFIX}.save_fbx_meta')
            row = files.row(align=True)
            row.operator(f'{OPERATOR_PREFIX}.save_mapping_preset', translate=False, text=t('Save JSON'))
            row.operator(f'{OPERATOR_PREFIX}.load_mapping_preset', translate=False, text=t('Load JSON'))
            layout.prop(settings, 'calibration_source')
            if settings.calibration_source == 'MANUAL_SNAPSHOT':
                row = layout.row(align=True)
                row.operator(f'{OPERATOR_PREFIX}.freeze_tpose_snapshot')
                row.operator(f'{OPERATOR_PREFIX}.clear_tpose_snapshot')


    CLASSES = (DOTANIM_PRO_UL_humanoid_bones, DOTANIM_PT_main, DOTANIM_PT_rig_setup)
