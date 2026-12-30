# SPDX-License-Identifier: GPL-3.0-or-later
"""The DotAnim clip and Humanoid mapping panels."""

from __future__ import annotations

from itertools import groupby

import bpy

from ..core.humanoid import HUMAN_BONES, REQUIRED_HUMAN_BONES
from ..core.ir import ClipType
from ..pipeline.bind_scale_io import cached_bind_scale_count, cached_unity_name_count
from ..pipeline.clip_inspector import cached_clip_summary, cached_rig_action_mask
from ..pipeline.clip_metadata import export_clip_type, get_source_path
from ..pipeline.humanoid_calibration import AVATAR_DESCRIPTION_KEY
from ..pipeline.source_fidelity import inspect_source_fidelity
from ..platform.backup_store import has_backup
from ..platform.blend_schema import UNITY_NAME_KEY
from ..platform.gpu_hud import is_overlay_active, overlay_tab
from ..platform.i18n_catalog import CONTEXT
from ..platform.namespace import RIG_PROPERTY, rig_options
from ..platform.session_state import action_sync_status
from ..state.rig_settings import HUD_TAB_ITEMS
from ..state.session_notice import get_notice
from .common import (
    active_anim_target,
    active_armature,
    active_clip_binding,
    bone_in_region,
    label_joined,
    label_multiline,
    mapping_status_cached,
    rig_action,
    scene_fps,
    transform_export_label,
)
from .file_browser import picker_binding

_BONE_STATES = {
    "MAPPED": (1, "CHECKMARK"),
    "MISSING": (2, "RADIOBUT_OFF"),
    "INVALID": (4, "ERROR"),
}
_STATE_MASK = 7
_STATE_BY_FLAG = {flag: state for state, (flag, _) in _BONE_STATES.items()}


class DOTANIM_UL_humanoid_bones(bpy.types.UIList):
    """Filter and edit the rig's Humanoid bone mappings."""

    def draw_filter(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        row = layout.row(align=True)
        row.prop(self, "filter_name", text="", icon="VIEWZOOM")
        rig = active_armature(context)
        if rig is not None:
            row = layout.row(align=True)
            settings = rig_options(rig)
            row.prop(settings, "bone_region_filter", text="")
            row.prop(settings, "bone_mapping_filter", text="")

    def filter_items(
        self,
        context: bpy.types.Context,
        data: bpy.types.PropertyGroup,
        propname: str,
    ) -> tuple[list[int], list[int]]:
        rows = getattr(data, propname)
        states, _ = mapping_status_cached(data.id_data, rows)
        query = self.filter_name.casefold()
        mode = data.bone_mapping_filter
        flags = []
        for row in rows:
            state = states[row.human_bone]
            flag, _ = _BONE_STATES[state]
            matches = query in row.human_bone.casefold() or query in row.rig_bone.casefold()
            if matches and bone_in_region(row.human_bone, data.bone_region_filter) and (mode == "ALL" or mode == state):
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
        state = _STATE_BY_FLAG.get(flag, "MISSING")
        row = layout.row(align=True)
        row.alert = state == "INVALID" or (state == "MISSING" and item.human_bone in REQUIRED_HUMAN_BONES)
        row.label(text_ctxt=CONTEXT, text=item.human_bone, icon=_BONE_STATES[state][1])
        row.prop_search(item, "rig_bone", rig.data, "edit_bones" if rig.mode == "EDIT" else "bones", text="")


def _draw_wrapped(layout, context, message, *, icon="NONE", translate=True):
    label_multiline(
        layout,
        message,
        getattr(getattr(context, "region", None), "width", 300),
        icon=icon,
        ui_scale=context.preferences.system.ui_scale,
        translate=translate,
    )


def _draw_hud_controls(layout, context, rig, settings):
    active = is_overlay_active(rig.session_uid, context=context)
    row = layout.row(align=True)
    row.operator_context = "INVOKE_DEFAULT"
    row.operator("dotanim.toggle_hud", text="2D Map", text_ctxt=CONTEXT, depress=active)
    for tab, label, _ in HUD_TAB_ITEMS:
        row.operator(
            "dotanim.silhouette_tab", text=label, text_ctxt=CONTEXT, depress=active and overlay_tab() == tab
        ).tab = tab
    if active:
        row = layout.row(align=True)
        row.prop(settings, "hud_dock_corner", text="")
        row.prop(settings, "hud_labels", text="", icon="FONT_DATA", toggle=True)
        row = layout.row(align=True)
        for name in ("hud_scale", "hud_opacity"):
            row.prop(settings, name)


def _draw_mapping(layout, context, rig, settings):
    states, reasons = mapping_status_cached(rig, settings.bone_mappings)
    health = layout.box()
    health.label(
        text=bpy.app.translations.pgettext_iface(
            "Mapped {mapped}/{total} · Required {required}/{required_total}", CONTEXT
        ).format(
            mapped=sum(state == "MAPPED" for state in states.values()),
            total=len(HUMAN_BONES),
            required=sum(states.get(bone) == "MAPPED" for bone in REQUIRED_HUMAN_BONES),
            required_total=len(REQUIRED_HUMAN_BONES),
        ),
        translate=False,
    )
    if reasons:
        alert = health.row()
        alert.alert = True
        alert.label(
            text=bpy.app.translations.pgettext_iface("Invalid {count}", CONTEXT).format(count=len(reasons)),
            icon="ERROR",
            translate=False,
        )

    row = layout.row(align=True)
    row.operator_context = "INVOKE_DEFAULT"
    row.operator("dotanim.auto_map_bones", text_ctxt=CONTEXT, text="Auto-Map")
    row.operator("dotanim.load_meta_mapping", text_ctxt=CONTEXT, text="Load Avatar")
    row.operator("dotanim.clear_mapping", text_ctxt=CONTEXT, text="Clear" if settings.bone_mappings else "Initialize")
    if not settings.bone_mappings:
        return
    layout.template_list(
        DOTANIM_UL_humanoid_bones.__name__, "", settings, "bone_mappings", settings, "bone_mapping_index", rows=8
    )
    index = settings.bone_mapping_index
    if index < len(settings.bone_mappings):
        item = settings.bone_mappings[index]
        if messages := reasons.get(item.human_bone):
            alert = layout.column(align=True)
            alert.alert = True
            for message in messages:
                _draw_wrapped(alert, context, message, icon="ERROR", translate=False)
        row = layout.row(align=True)
        row.operator_context = "INVOKE_DEFAULT"
        row.operator(
            "dotanim.pick_active_bone_for_slot", icon="EYEDROPPER", text="Pick Active Bone", text_ctxt=CONTEXT
        ).human_bone = item.human_bone
        controls = row.row(align=True)
        controls.enabled = bool(item.rig_bone)
        controls.operator("dotanim.focus_mapped_bone", text="", icon="RESTRICT_SELECT_OFF").human_bone = item.human_bone
        controls.operator("dotanim.clear_slot", text="", icon="X").human_bone = item.human_bone
    row = layout.row(align=True)
    row.operator("dotanim.mirror_mapping", text="Mirror L→R", text_ctxt=CONTEXT).direction = "L_TO_R"
    row.operator("dotanim.mirror_mapping", text="Mirror R→L", text_ctxt=CONTEXT).direction = "R_TO_L"
    if reasons:
        row.operator("dotanim.clear_invalid_mappings", text="Clear Invalid", text_ctxt=CONTEXT)


def _foldout(layout, settings, name, label, *, translated=False):
    row = layout.row(align=True)
    translation = {"translate": False} if translated else {"text_ctxt": CONTEXT}
    row.prop(
        settings,
        name,
        text=label,
        **translation,
        emboss=False,
        icon="TRIA_DOWN" if getattr(settings, name) else "TRIA_RIGHT",
    )
    return row


def _frame_range_text(bounds):
    return (
        bpy.app.translations.pgettext_iface("{start:g}–{end:g}f", CONTEXT).format(start=bounds[0], end=bounds[1])
        if bounds
        else "—"
    )


def _draw_advanced(layout, settings, clip_type, *, is_rig=True):
    advanced = _foldout(layout, settings, "show_export_advanced", "Advanced")
    humanoid = is_rig and clip_type is ClipType.HUMANOID
    if not settings.show_export_advanced:
        tags = []
        if settings.export_yaml_version != "V7":
            tags.append(settings.export_yaml_version.lower())
        if settings.include_activation_tracks:
            tags.append("Activation")
        for enabled, label in (
            (not is_rig or settings.export_include_armature_prefix, "No Prefix"),
            (settings.export_include_extra_transforms, "No Transforms"),
            (settings.export_include_blendshapes, "No BlendShapes"),
            (not humanoid or settings.include_ik_goals, "No IK Goals"),
            (not humanoid or not settings.has_translation_dof, "Translate DoF"),
        ):
            if not enabled:
                tags.append(label)
        if tags:
            label_joined(advanced, tags)
        return
    box = layout.box()
    box.prop(settings, "export_yaml_version")
    box.prop(settings, "export_include_extra_transforms", text=transform_export_label(clip_type), text_ctxt=CONTEXT)
    box.prop(settings, "export_include_blendshapes")
    box.prop(settings, "include_activation_tracks")
    if is_rig:
        box.prop(settings, "export_include_armature_prefix")
    if humanoid:
        for name in ("include_ik_goals", "has_translation_dof"):
            box.prop(settings, name)


def _draw_notice(layout, context):
    notice = get_notice()
    if notice is None or (notice.binding is not None and notice.binding != picker_binding(context)):
        return
    box = layout.box()
    row = box.row(align=True)
    row.alert = notice.level == "ERROR"
    row.label(text="Last Notice", text_ctxt=CONTEXT, icon="ERROR" if notice.level in {"WARNING", "ERROR"} else "INFO")
    row.operator("dotanim.dismiss_notice", text="", icon="X")
    message = bpy.app.translations.pgettext_iface(notice.text, CONTEXT)
    if notice.details:
        details = bpy.app.translations.pgettext_iface(notice.details, CONTEXT)
        message = message.format(details=details)
    _draw_wrapped(box, context, message, translate=False)
    if notice.sections:
        _draw_wrapped(box, context, notice.sections, translate=False)
    for action in notice.actions:
        box.operator_context = "INVOKE_DEFAULT"
        if action == "SELECT_OBJECT" and notice.target_uid is not None:
            op = box.operator(
                "dotanim.select_notice_target", text="Select Child Armature", text_ctxt=CONTEXT, icon="ARMATURE_DATA",
            )
            op.target_uid = notice.target_uid
        elif action == "CAPTURE_BIND_SCALE":
            box.operator("dotanim.capture_bind_scale", text="Capture Bind Scale…", text_ctxt=CONTEXT, icon="EYEDROPPER")
        elif action == "CLEAR_SNAPSHOT":
            box.operator("dotanim.clear_source_snapshot", text="Clear Snapshot", text_ctxt=CONTEXT)
        elif action == "SAVE_AS_COPY":
            copy = box.operator("dotanim.export_clip", text="Save as Copy…", text_ctxt=CONTEXT)
            copy.suggest_copy = True
    diagnostics = (notice.text, notice.details)
    if "Humanoid sync requires Hips mapped to an existing rig bone" in diagnostics:
        box.operator_context = "INVOKE_DEFAULT"
        box.operator("dotanim.auto_map_bones", text="Auto-Map", text_ctxt=CONTEXT)
    elif "This armature has bone constraints. F-Curve export reads direct bone keyframes only." in diagnostics:
        box.operator_context = "INVOKE_DEFAULT"
        fix = box.operator("dotanim.export_clip", text="Export Visually", text_ctxt=CONTEXT)
        fix.evaluation_mode = "DEPSGRAPH"


def _editable_settings(layout, rig):
    """Guard PointerProperty with is_property_set so redraws skip IDProperty allocation on unset or linked rigs."""
    if rig.is_property_set(RIG_PROPERTY):
        return rig_options(rig)
    if rig.is_editable:
        layout.operator("dotanim.initialize_rig", text="Initialize", text_ctxt=CONTEXT)
    return None


def _draw_unity_names(layout, rig, *, armature):
    box = layout.box()
    box.operator_context = "INVOKE_DEFAULT"
    row = box.row(align=True)
    row.label(text="Unity Names", text_ctxt=CONTEXT)
    name = rig.get(UNITY_NAME_KEY) if hasattr(rig, "get") else None
    count = cached_unity_name_count(rig) if armature else 0
    if isinstance(name, str):
        row.label(text=name or bpy.app.translations.pgettext_iface("(synthetic)", CONTEXT), translate=False)
    if count:
        row.label(text=bpy.app.translations.pgettext_iface("{count} bones", CONTEXT).format(count=count), translate=False)
    row.operator("dotanim.edit_unity_name", text="", icon="GREASEPENCIL")
    row.operator("dotanim.clear_unity_names", text="", icon="TRASH")
    box.operator("dotanim.capture_fbx_names", text="Capture Names from FBX…", text_ctxt=CONTEXT, icon="EYEDROPPER")


class DOTANIM_PT_main(bpy.types.Panel):
    """Import clips and configure the active Action's export."""

    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DotAnim"
    bl_label = "Import & Export"
    bl_translation_context = CONTEXT
    bl_order = 0

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        rig = active_anim_target(context)
        if rig is None:
            label = "Select an armature" if context.active_object is None else "Select an animation target"
            layout.label(text_ctxt=CONTEXT, text=label, icon="OBJECT_DATA")
            layout.operator("dotanim.import_unity_fbx", text="Import Unity FBX…", text_ctxt=CONTEXT, icon="IMPORT")
            _draw_notice(layout, context)
            return
        settings = rig_options(rig) if rig.is_property_set(RIG_PROPERTY) else None
        action, slot = active_clip_binding(context, rig)
        # Use cached_only=True for constant-time clip, sync, and backup reads without disk I/O or F-Curve scans.
        is_rig = rig.type == "ARMATURE"
        if not is_rig:
            _draw_unity_names(layout, rig, armature=False)
            layout.operator("dotanim.import_unity_fbx", text="Import Unity FBX…", text_ctxt=CONTEXT, icon="IMPORT")
        selection = "export_clip_type" if is_rig else "object_clip_type"
        override = getattr(settings, selection, "AUTO")
        clip_type = export_clip_type(action, settings, slot=slot, override=override, cached_only=True)
        kind = bpy.app.translations.pgettext_iface(clip_type.value.title(), CONTEXT)
        if override == "AUTO":
            kind = bpy.app.translations.pgettext_iface("Auto → {type}", CONTEXT).format(type=kind)
        summary = layout.box().column(align=True)
        label = "Rig: {name} · {type}" if is_rig else "{name} · {type} · {kind}"
        target_type = bpy.types.Object.bl_rna.properties["type"].enum_items[rig.type].name
        summary.label(
            text=bpy.app.translations.pgettext_iface(label, CONTEXT).format(
                name=rig.name, type=kind if is_rig else bpy.app.translations.pgettext_iface(target_type), kind=kind,
            ),
            icon="ARMATURE_DATA" if is_rig else "OBJECT_DATA",
            translate=False,
        )
        if action:
            inspected = cached_clip_summary(rig, action, scene_fps=scene_fps(context.scene))
            bounds = inspected.frame_range if inspected else None
            summary.label(
                text=bpy.app.translations.pgettext_iface("Action: {name} · {frames}", CONTEXT).format(
                    name=action.name,
                    frames=_frame_range_text(bounds),
                ),
                icon="ACTION",
                translate=False,
            )
        else:
            summary.label(text="No Action", icon="ACTION", text_ctxt=CONTEXT)
        source_path = get_source_path(action, slot, cached_only=True) if action else None
        if source_path:
            status = summary.row(align=True)
            dirty = action_sync_status(action, slot, cached_only=True) == "DIRTY"
            label = "Unsynced edits · {name}" if dirty else "Linked · {name}"
            status.alert = dirty
            status.label(
                text=bpy.app.translations.pgettext_iface(label, CONTEXT).format(name=source_path.name),
                icon="INFO" if dirty else "LINKED",
                translate=False,
            )
        row = layout.row(align=True)
        row.operator_context = "INVOKE_DEFAULT"
        row.operator("dotanim.import_clip", text="Import", icon="IMPORT", text_ctxt=CONTEXT)
        row.operator("dotanim.export_clip", text="Export", icon="EXPORT", text_ctxt=CONTEXT)
        row.operator("dotanim.quick_reexport", text="", icon="FILE_REFRESH")
        if source_path:
            row.operator("dotanim.reveal_clip_folder", text="", icon="FILE_FOLDER")
            if has_backup(source_path, cached_only=True):
                row.operator("dotanim.restore_previous_export", text="", icon="LOOP_BACK")
        if settings is None:
            _editable_settings(layout, rig)
            _draw_notice(layout, context)
            return
        imports = layout.box()
        imports.label(text="Import", text_ctxt=CONTEXT)
        row = imports.row(align=True)
        for name in ("use_clip_fps", "set_frame_range_on_import"):
            row.prop(settings, name)
        imports.prop(settings, "include_activation_tracks")
        exports = layout.box()
        exports.label(text="Export", text_ctxt=CONTEXT)
        for name in (selection, "export_evaluation_mode", "export_loop_mode"):
            exports.prop(settings, name)
        exports.prop(settings, "export_frame_range_mode")
        if settings.export_frame_range_mode != "ACTION":
            exports.prop(settings, "export_zero_origin")
        _draw_advanced(exports, settings, clip_type, is_rig=is_rig)
        _draw_notice(layout, context)


class DOTANIM_UL_rig_clips(bpy.types.UIList):
    """Switch Actions directly from Blender's native data list."""

    def draw_filter(self, context, layout):
        layout.prop(self, "filter_name", text="", icon="VIEWZOOM")

    def filter_items(self, context, data, propname):
        rig = active_anim_target(context)
        actions = getattr(data, propname)
        if rig is None:
            return [0] * len(actions), []
        # Key the search by viewport area so two 3D Views of the same rig can filter independently.
        mask = cached_rig_action_mask(
            rig, actions, query=self.filter_name, scene=context.scene, area=context.area,
            active_object=context.active_object,
        )
        return [self.bitflag_filter_item if show else 0 for show in mask], []

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index, flt_flag):
        rig = active_anim_target(context)
        if rig is None:
            return
        row = layout.row(align=True)
        row.operator_context = "EXEC_DEFAULT"
        switch = row.operator(
            "dotanim.switch_clip", text=item.name, icon="ACTION", translate=False, depress=item == rig_action(rig)
        )
        switch.action_uid, switch.rig_uid = str(item.session_uid), str(rig.session_uid)
        summary = cached_clip_summary(rig, item, scene_fps=scene_fps(context.scene))
        if summary and (summary.rig.has_root_transform or summary.rig.bones):
            row.label(text="", icon="BONE_DATA")
        if summary and summary.blendshapes:
            row.label(text="", icon="SHAPEKEY_DATA")
        if summary and summary.events:
            row.label(text=str(len(summary.events)), icon="MARKER", translate=False)
        fake_user = row.operator(
            "dotanim.toggle_clip_fake_user", text="", icon="FAKE_USER_ON" if item.use_fake_user else "FAKE_USER_OFF"
        )
        fake_user.action_uid, fake_user.rig_uid = str(item.session_uid), str(rig.session_uid)


_DETAIL_LIMIT = 64


def _more_rows(layout, count):
    if count > 0:
        layout.label(text=f"… +{count}", translate=False)


def _draw_armature(layout, settings, rig_summary):
    row = _foldout(layout, settings, "show_armature_detail", "Armature")
    tags = [bpy.app.translations.pgettext_iface("Root", CONTEXT)] if rig_summary.has_root_transform else []
    tags.append(bpy.app.translations.pgettext_iface("{count} bones", CONTEXT).format(count=len(rig_summary.bones)))
    row.label(text=" · ".join(tags), translate=False)
    if not settings.show_armature_detail:
        return
    box = layout.box()
    box.prop(settings, "bone_detail_filter")
    query = settings.bone_detail_filter.casefold()
    bones = rig_summary.bones
    if query:
        bones = [bone for bone in bones if query in bone.name.casefold()]
    for bone in bones[:_DETAIL_LIMIT]:
        box.operator(
            "dotanim.focus_animated_bone", text=bone.name, icon="BONE_DATA", translate=False
        ).bone_name = bone.name
    _more_rows(box, len(bones) - _DETAIL_LIMIT)
    if rig_summary.unmatched_transforms:
        box.label(
            text=bpy.app.translations.pgettext_iface("Unmatched transforms: {count}", CONTEXT).format(
                count=len(rig_summary.unmatched_transforms)
            ),
            translate=False,
            icon="INFO",
        )


def _mute_control(layout, mesh_name, *, muted, key_name=""):
    operator = layout.operator(
        "dotanim.toggle_shapekey_mute", text="", depress=muted, icon="HIDE_ON" if muted else "HIDE_OFF"
    )
    operator.mesh_name = mesh_name
    operator.key_name = key_name
    operator.mute = not muted


def _draw_blendshapes(layout, settings, summary):
    if not summary.blendshapes and not summary.unmatched_blendshapes:
        layout.label(text="No BlendShapes", text_ctxt=CONTEXT)
        return
    _foldout(layout, settings, "show_blendshape_detail", "BlendShapes")
    if not settings.show_blendshape_detail:
        return
    box = layout.box()
    box.prop(settings, "blendshape_filter")
    query = settings.blendshape_filter.casefold()
    tracks = summary.blendshapes
    unmatched = summary.unmatched_blendshapes
    if query:
        tracks = [t for t in tracks if query in t.mesh_name.casefold() or query in t.key_name.casefold()]
        unmatched = [name for name in unmatched if query in name.casefold()]
    for mesh, entries in groupby(tracks[:_DETAIL_LIMIT], key=lambda track: track.mesh_name):
        row = box.row(align=True)
        row.label(text=mesh, icon="MESH_DATA", translate=False)
        _mute_control(row, mesh, muted=mesh in summary.muted_meshes)
        for track in entries:
            row = box.row(align=True)
            row.label(text=track.key_name, translate=False)
            row.label(
                text=bpy.app.translations.pgettext_iface("{minimum:g}% → {maximum:g}%", CONTEXT).format(
                    minimum=track.min_value * 100,
                    maximum=track.max_value * 100,
                ),
                translate=False,
            )
            _mute_control(row, mesh, key_name=track.key_name, muted=track.muted)
            focus = row.operator("dotanim.focus_shapekey", text="", icon="RESTRICT_SELECT_OFF")
            focus.mesh_name, focus.key_name = mesh, track.key_name
    remaining = max(0, _DETAIL_LIMIT - len(tracks))
    if unmatched and remaining:
        box.label(text="Unmatched BlendShapes", text_ctxt=CONTEXT, icon="INFO")
        for name in unmatched[:remaining]:
            row = box.row(align=True)
            row.label(text=name, translate=False)
            row.operator("dotanim.copy_text", text="", icon="COPYDOWN").text = name
    _more_rows(box, len(tracks) + len(unmatched) - _DETAIL_LIMIT)


def _draw_activations(layout, settings, summary):
    if not summary.activations:
        return
    label = bpy.app.translations.pgettext_iface("Activation Tracks ({count})", CONTEXT).format(
        count=len(summary.activations)
    )
    _foldout(layout, settings, "show_activation_detail", label, translated=True)
    if not settings.show_activation_detail:
        return
    box = layout.box().column(align=True)
    for track in summary.activations[:_DETAIL_LIMIT]:
        label_path = f"{track.path} → {track.object_name}" if track.path else track.object_name
        box.label(
            text=f"{label_path} ({track.keyframe_count} keys)",
            translate=False,
        )
    _more_rows(box, len(summary.activations) - _DETAIL_LIMIT)


class DOTANIM_PT_clip_inspector(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DotAnim"
    bl_label = "Clip Content"
    bl_translation_context = CONTEXT
    bl_order = 1

    @classmethod
    def poll(cls, context):
        return active_anim_target(context) is not None

    def draw(self, context):
        rig = active_anim_target(context)
        layout = self.layout
        action, slot = active_clip_binding(context, rig)
        settings = _editable_settings(layout, rig)
        if settings is None:
            if action is not None:
                layout.operator_context = "INVOKE_DEFAULT"
                layout.operator("dotanim.inspect_export_plan", text="Plan", text_ctxt=CONTEXT, icon="VIEWZOOM")
            return
        row = layout.row(align=True)
        row.operator_context = "INVOKE_DEFAULT"
        row.prop(settings, "clip_list_filter", text="")
        sync_range = row.row(align=True)
        sync_range.enabled = action is not None
        sync_range.operator("dotanim.sync_scene_range", text="", icon="PREVIEW_RANGE")
        row.operator("dotanim.refresh_clip_summary", text="Refresh", text_ctxt=CONTEXT, icon="FILE_REFRESH")
        row = layout.row(align=True)
        row.operator_context = "INVOKE_DEFAULT"
        if rig.type == "ARMATURE":
            row.operator("dotanim.reset_neutral_pose", text="Neutral", text_ctxt=CONTEXT)
        row.operator("dotanim.batch_export_clips", text="Export All…", text_ctxt=CONTEXT)
        delete = row.row(align=True)
        delete.enabled = action is not None
        delete_clip = delete.operator("dotanim.delete_clip", text="", icon="TRASH")
        delete_clip.action_uid = str(action.session_uid) if action is not None else ""
        delete_clip.rig_uid = str(rig.session_uid)
        layout.template_list(
            DOTANIM_UL_rig_clips.__name__, "", bpy.data, "actions", settings, "clip_list_index", rows=4
        )
        if action is None:
            return
        fps = scene_fps(context.scene)
        summary = cached_clip_summary(rig, action, scene_fps=fps)
        if summary is None:
            layout.operator("dotanim.refresh_clip_summary", text="Inspect Clip", text_ctxt=CONTEXT, icon="FILE_REFRESH")
        else:
            clip_type = bpy.app.translations.pgettext_iface(summary.clip_type, CONTEXT)
            loop = bpy.app.translations.pgettext_iface("Loop" if summary.loop_time else "Loop Off", CONTEXT)
            rate = bpy.app.translations.pgettext_iface("{rate:g} FPS", CONTEXT).format(rate=summary.fps or fps)
            layout.label(
                text=" · ".join((clip_type, loop, _frame_range_text(summary.frame_range), rate)), translate=False
            )
        # Read cached source fidelity so panel redraws never decompress snapshot payloads.
        snapshot = inspect_source_fidelity(
            action,
            slot,
            is_dirty=action_sync_status(action, slot, cached_only=True) == "DIRTY",
            cached_only=True,
        )
        row = layout.row(align=True)
        row.operator_context = "INVOKE_DEFAULT"
        row.operator("dotanim.inspect_export_plan", text="Plan", text_ctxt=CONTEXT, icon="VIEWZOOM")
        if snapshot.state == "NONE":
            row.label(text="Source Snapshot: Curves", text_ctxt=CONTEXT)
        elif snapshot.state == "INVALID":
            row.label(text="Source Snapshot: Invalid", text_ctxt=CONTEXT, icon="ERROR")
            row.operator("dotanim.clear_source_snapshot", text="Clear", text_ctxt=CONTEXT)
        elif snapshot.state == "UNCHECKED":
            row.label(text="Source Snapshot: Unchecked", text_ctxt=CONTEXT)
            row.operator("dotanim.clear_source_snapshot", text="Clear", text_ctxt=CONTEXT)
        else:
            label = (
                "Source Snapshot: Active ({kb:.1f} KB)"
                if snapshot.state == "ACTIVE"
                else "Source Snapshot: Partial ({kb:.1f} KB)"
            )
            row.label(
                text=bpy.app.translations.pgettext_iface(label, CONTEXT).format(kb=snapshot.size_bytes / 1024),
                translate=False,
            )
            row.operator("dotanim.clear_source_snapshot", text="Clear", text_ctxt=CONTEXT)
        if summary is None:
            return
        _draw_activations(layout, settings, summary)
        if rig.type != "ARMATURE":
            for label, count in (
                ("{count} BlendShapes", len(summary.blendshapes)),
                ("{count} events", len(summary.events)),
            ):
                if count:
                    text = bpy.app.translations.pgettext_iface(label, CONTEXT).format(count=count)
                    layout.label(text=text, translate=False)
            return
        _draw_armature(layout, settings, summary.rig)
        _draw_blendshapes(layout, settings, summary)
        if summary.events:
            label = bpy.app.translations.pgettext_iface("Events ({count})", CONTEXT).format(count=len(summary.events))
            _foldout(layout, settings, "show_events_detail", label, translated=True)
            if settings.show_events_detail:
                events = layout.box().column(align=True)
                for event in summary.events[:_DETAIL_LIMIT]:
                    events.operator(
                        "dotanim.jump_to_event_frame",
                        icon="MARKER",
                        translate=False,
                        text=bpy.app.translations.pgettext_iface("f{frame:g} · {name}", CONTEXT).format(
                            frame=event.frame,
                            name=event.function_name,
                        ),
                    ).frame = event.frame
                _more_rows(events, len(summary.events) - _DETAIL_LIMIT)


class DOTANIM_PT_rig_setup(bpy.types.Panel):
    """Edit, transfer and calibrate the active rig's Humanoid bindings."""

    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DotAnim"
    bl_label = "Humanoid Mapping"
    bl_translation_context = CONTEXT
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 2

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_armature(context) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        rig = active_armature(context)
        settings = _editable_settings(layout, rig)
        if settings is not None:
            _draw_hud_controls(layout, context, rig, settings)
        box = layout.box()
        row = box.row(align=True)
        row.label(text="Bind Scale", text_ctxt=CONTEXT)
        if count := cached_bind_scale_count(rig):
            label = bpy.app.translations.pgettext_iface("{count} bones", CONTEXT).format(count=count)
            row.label(text=label, translate=False)
            row.operator("dotanim.clear_bind_scale", text="", icon="TRASH")
        box.operator_context = "INVOKE_DEFAULT"
        box.operator("dotanim.import_unity_fbx", text="Import Unity FBX…", text_ctxt=CONTEXT, icon="IMPORT")
        box.operator("dotanim.capture_bind_scale", text="Capture Bind Scale…", text_ctxt=CONTEXT, icon="EYEDROPPER")
        _draw_unity_names(layout, rig, armature=True)
        if settings is None:
            return
        _draw_mapping(layout, context, rig, settings)
        files = layout.column(align=True)
        files.operator_context = "INVOKE_DEFAULT"
        row = files.row(align=True)
        row.operator(
            "dotanim.save_human_template",
            text="Save Unity Template (.ht)",
            text_ctxt=CONTEXT,
        )
        row.operator(
            "dotanim.save_fbx_meta",
            text="Save FBX Metadata (.fbx.meta)",
            text_ctxt=CONTEXT,
        )
        row = files.row(align=True)
        row.operator("dotanim.save_mapping_preset", text_ctxt=CONTEXT, text="Save JSON")
        row.operator("dotanim.load_mapping_preset", text_ctxt=CONTEXT, text="Load JSON")
        row.operator("dotanim.delete_mapping_preset", text="", icon="TRASH")
        row.menu("DOTANIM_MT_mapping_presets", text="Presets", text_ctxt=CONTEXT)
        layout.prop(settings, "calibration_source")
        if settings.calibration_source == "MANUAL_SNAPSHOT":
            count = len(settings.tpose_snapshot)
            row = layout.row(align=True)
            if count:
                label = bpy.app.translations.pgettext_iface("Snapshot: {count} bones", CONTEXT).format(count=count)
                row.label(text=label, translate=False)
            else:
                row.label(text="Not captured", text_ctxt=CONTEXT)
            preview = row.row(align=True)
            preview.enabled = count > 0
            preview.operator("dotanim.preview_tpose_snapshot", text="Preview Snapshot", text_ctxt=CONTEXT)
            row = layout.row(align=True)
            row.operator(
                "dotanim.freeze_tpose_snapshot",
                text="Freeze Snapshot",
                text_ctxt=CONTEXT,
            )
            row.operator(
                "dotanim.clear_tpose_snapshot",
                text="Clear Snapshot",
                text_ctxt=CONTEXT,
            )
        elif settings.calibration_source == "EXTERNAL_AVATAR":
            layout.label(
                text="External Avatar loaded" if AVATAR_DESCRIPTION_KEY in rig else "Not loaded", text_ctxt=CONTEXT
            )


CLASSES = (
    DOTANIM_UL_humanoid_bones,
    DOTANIM_UL_rig_clips,
    DOTANIM_PT_main,
    DOTANIM_PT_clip_inspector,
    DOTANIM_PT_rig_setup,
)
