# SPDX-License-Identifier: GPL-3.0-or-later
"""Export Unity AnimationClips, inspect export plans and restore backups."""

from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path

import bpy

from ..pipeline.activation_tracks import ACTIVATION_OMISSION_WARNING, has_recorded_activation_tracks
from ..pipeline import service
from ..pipeline.clip_inspector import inspect_rig_clip, refresh_clip_list_cache
from ..pipeline.clip_metadata import (
    CLIP_METADATA_SCHEMA_VERSION,
    export_clip_type,
    get_skipped_sections,
    get_source_path,
    get_sync_stamp,
    is_copied_or_renamed_action,
    is_derived_action,
    read_clip_metadata_schema_version,
    read_clip_yaml_version,
)
from ..pipeline.export_planner import ExportBlockedError, inspect_export_plan
from ..pipeline.options import ExportOptions, ExportResult
from ..platform.action_io import slot_binding_key
from ..platform.backup_store import (
    capture_sync_stamp,
    check_external_conflict,
    configured_max_anim_bytes,
    has_backup,
    latest_backup,
)
from ..platform.i18n_catalog import CONTEXT
from ..platform.namespace import stored_rig_options
from ..platform.session_state import cache_revision, is_export_path_approved, preferred_io_directory, remember_io_directory
from ..state.rig_settings import (
    ACTIVATION_TOOLTIP,
    BLENDSHAPE_TOOLTIP,
    EXPORT_CLIP_TYPES,
    EXPORT_EVALUATION_MODES,
    EXPORT_FRAME_RANGE_MODES,
    EXPORT_LOOP_MODES,
    EXPORT_YAML_VERSIONS,
    IK_TOOLTIP,
    OBJECT_CLIP_TYPES,
    PREFIX_TOOLTIP,
    TDOF_TOOLTIP,
    TRANSFORM_TOOLTIP,
    ZERO_ORIGIN_TOOLTIP,
)
from ..state.session_notice import clear_notice, get_notice, set_notice
from .common import (
    active_anim_target,
    active_clip_binding,
    label_joined,
    label_multiline,
    label_path,
    report_io_messages,
    scene_fps,
    set_io_notice,
    draw_export_advanced,
)
from .file_browser import SaveFilePicker, picker_binding, revalidate_picker
from .preferences import export_defaults, new_rig_defaults, prepare_rig
from .support import record_error


_EXPORT_OPTIONS = {
    "clip_type": "export_clip_type",
    "yaml_version": "export_yaml_version",
    "loop_mode": "export_loop_mode",
    "evaluation_mode": "export_evaluation_mode",
    "frame_range_mode": "export_frame_range_mode",
    "zero_origin": "export_zero_origin",
    "include_extra_transforms": "export_include_extra_transforms",
    "include_blendshapes": "export_include_blendshapes",
    "include_armature_prefix": "export_include_armature_prefix",
    "include_ik_goals": "include_ik_goals",
    "rebalance_parallel_twist": "rebalance_parallel_twist",
    "has_translation_dof": "has_translation_dof",
    "include_activation_tracks": "include_activation_tracks",
}
_ExportSettings = dict[str, str | bool]


def _export_options(
    armature: bpy.types.Object,
    operator: bpy.types.Operator | None = None,
) -> _ExportSettings:
    properties = _EXPORT_OPTIONS
    if armature.type != "ARMATURE":
        properties = {**properties, "clip_type": "object_clip_type"}
    defaults = export_defaults(armature, properties.values())
    values = {
        name: getattr(operator, name)
        if operator is not None and operator.properties.is_property_set(name, ghost=False)
        else defaults[property_name]
        for name, property_name in properties.items()
    }
    if armature.type != "ARMATURE" and operator and operator.properties.is_property_set("object_clip_type", ghost=False):
        values["clip_type"] = operator.object_clip_type
    return values


def _poll_export(operator: type[bpy.types.Operator], context: bpy.types.Context) -> bool:
    armature = active_anim_target(context)
    if armature is None:
        operator.poll_message_set("Select an animation target")
        return False
    if active_clip_binding(context, armature)[0] is None:
        operator.poll_message_set("Assign an Action to the target")
        return False
    return True


def make_export_options(armature: bpy.types.Object, operator: bpy.types.Operator | None = None) -> ExportOptions:
    values = _export_options(armature, operator)
    settings = stored_rig_options(armature)
    if not (
        values["has_translation_dof"]
        or (settings and settings.is_property_set("has_translation_dof"))
        or (operator and operator.properties.is_property_set("has_translation_dof", ghost=False))
    ):
        # Leave translation inference enabled until the user chooses a value.
        values.pop("has_translation_dof")
    version = values.pop("yaml_version")
    return ExportOptions(**values, yaml_version=None if version == "AUTO" else int(version[1:]))


def _blocked_notice(plan, context, *, quick=False):
    blocker = plan.blockers[0]
    sections = ", ".join(blocker.sections[:16])
    if len(blocker.sections) > 16:
        sections += f" … +{len(blocker.sections) - 16}"
    reason = blocker.reason
    if quick and blocker.code == "SKIPPED_SECTIONS":
        reason = "Cannot Quick Re-Export: the original clip had skipped sections. Export to a new file."
    set_notice(
        "ERROR", reason, actions=plan.suggested_actions, sections=sections,
        binding=picker_binding(context) if context is not None else None,
    )


def report_export_messages(
    operator: bpy.types.Operator,
    warnings: tuple[str, ...],
    *,
    error: Exception | None = None,
    context=None,
) -> None:
    report_io_messages(operator, warnings)
    if error is not None:
        record_error("Export", error)
        if isinstance(error, ExportBlockedError) and error.plan is not None:
            _blocked_notice(error.plan, context)
            blocker = error.blockers[0]
            reason = bpy.app.translations.pgettext_iface(blocker.reason, CONTEXT)
            operator.report({"ERROR"}, f"{reason} {', '.join(blocker.sections)}")
            return
        message = bpy.app.translations.pgettext_rpt(str(error), CONTEXT)
        operator.report({"ERROR"}, message)
    constraint_warning = "This armature has bone constraints. F-Curve export reads direct bone keyframes only."
    if error is not None:
        set_io_notice("ERROR", str(error), summary="Export failed\n{details}")
    elif warnings:
        text = constraint_warning if constraint_warning in warnings else warnings[0]
        if service.INT_CURVE_DOWNGRADE_WARNING in warnings:
            text = service.INT_CURVE_DOWNGRADE_WARNING
        set_io_notice("WARNING", text, summary="Export warning\n{details}")


def _refresh_copy_warnings(self, context, armature, action, slot):
    """Preview copy loss without rebuilding the plan on filename edits."""
    options = make_export_options(armature, self)
    key = picker_binding(context), cache_revision(), options
    if getattr(self, "_copy_preview_key", None) == key:
        return False
    warnings = []
    service.check_copy_loss(
        action, slot, warnings, overwriting=False,
        skipped_template=bpy.app.translations.pgettext_iface(service.SKIPPED_COPY_WARNING, CONTEXT),
    )
    show_activation = has_recorded_activation_tracks(action, slot)
    if show_activation and not self.include_activation_tracks:
        warnings.append(ACTIVATION_OMISSION_WARNING)
    try:
        plan = inspect_export_plan(action, armature, options=options, scene=getattr(context, "scene", None))
    except (OSError, ValueError, RuntimeError):
        # Incomplete rig settings can prevent planning. Execute reports the export error.
        pass
    else:
        if service.INT_CURVE_DOWNGRADE_WARNING in plan.warnings:
            warnings.append(service.INT_CURVE_DOWNGRADE_WARNING)
        for blocker in plan.blockers:
            if blocker.code != "SKIPPED_SECTIONS":
                reason = bpy.app.translations.pgettext_iface(blocker.reason, CONTEXT)
                warnings.append(f"{reason} {', '.join(blocker.sections)}")
    changed = warnings != getattr(self, "_copy_warnings", []) or show_activation != getattr(self, "_show_activation", False)
    self._copy_preview_key = key
    self._show_activation = show_activation
    self._copy_warnings = warnings
    return changed


class DOTANIM_OT_export_anim(SaveFilePicker, bpy.types.Operator):
    """Export the active object’s Action as a Unity .anim."""

    bl_idname = "dotanim.export_clip"
    bl_label = "DotAnim: Export Unity .anim"
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = set()
    filename_ext = ".anim"
    show_advanced_options: bpy.props.BoolProperty(
        translation_context=CONTEXT, name="Advanced", default=False, options={"SKIP_SAVE"},
    )
    rebalance_parallel_twist: bpy.props.BoolProperty(
        translation_context=CONTEXT, name="Rebalance Parallel Twist", default=True,
    )
    allow_partial_copy: bpy.props.BoolProperty(
        translation_context=CONTEXT, name="Save Partial Copy (Keep Original Safe)", default=False, options={"SKIP_SAVE"},
    )
    suggest_copy: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    filepath: bpy.props.StringProperty(
        name="File Path", translation_context=CONTEXT, subtype="FILE_PATH", options={"SKIP_SAVE"}
    )
    filter_glob: bpy.props.StringProperty(default="*.anim", options={"HIDDEN", "SKIP_SAVE"})
    include_extra_transforms: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Include Transform Animation",
        default=True,
        description=TRANSFORM_TOOLTIP,
    )
    include_blendshapes: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Include BlendShapes",
        default=True,
        description=BLENDSHAPE_TOOLTIP,
    )
    include_activation_tracks: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Unity Activation Tracks",
        default=False,
        description=ACTIVATION_TOOLTIP,
    )
    include_armature_prefix: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name='Include Root Path ("Armature/...")',
        default=True,
        description=PREFIX_TOOLTIP,
    )
    include_ik_goals: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Include Humanoid IK Goals",
        default=True,
        description=IK_TOOLTIP,
    )
    object_clip_type: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name="Export Clip Type",
        items=OBJECT_CLIP_TYPES,
        default=0,
    )
    clip_type: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name="Export Clip Type",
        items=EXPORT_CLIP_TYPES,
        default=0,
    )
    loop_mode: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name="Loop Time",
        items=EXPORT_LOOP_MODES,
        default=0,
    )
    frame_range_mode: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name="Export Frame Range",
        description="Choose which Blender frames to export",
        items=EXPORT_FRAME_RANGE_MODES,
        default=0,
    )
    zero_origin: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Start Clip at 0.0s",
        default=True,
        description=ZERO_ORIGIN_TOOLTIP,
    )
    has_translation_dof: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Bone Stretch (Translate DoF)",
        default=False,
        description=TDOF_TOOLTIP,
    )
    evaluation_mode: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name="Pose Source",
        items=EXPORT_EVALUATION_MODES,
        default=0,
    )
    yaml_version: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name="Unity Format",
        items=EXPORT_YAML_VERSIONS,
        default=0,
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        """Require an animation target with an assigned Action."""
        return _poll_export(cls, context)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        """Initialize the file browser from the active rig's export preferences."""
        armature = active_anim_target(context)
        explicit_path = self.properties.is_property_set("filepath", ghost=False)
        if armature is not None:
            for name, value in _export_options(armature, self).items():
                if name == "clip_type" and armature.type != "ARMATURE":
                    name = "object_clip_type"
                if not self.properties.is_property_set(name, ghost=False):
                    setattr(self, name, value)
            action, slot = active_clip_binding(context, armature)
            if not explicit_path and action is not None:
                _refresh_copy_warnings(self, context, armature, action, slot)
                filename = f"{service.action_filename_stem(action.name)}.anim"
                source = get_source_path(action, slot)
                folder = preferred_io_directory(source)
                if getattr(self, "suggest_copy", False):
                    stem = source.stem if source else Path(filename).stem
                    filename = f"{stem}_copy.anim"
                self.filepath = str(folder / filename) if folder is not None else filename
                self._picker_binding = picker_binding(context)
                context.window_manager.fileselect_add(self)
                return {"RUNNING_MODAL"}
        return super().invoke(context, event)

    def check(self, context: bpy.types.Context) -> bool:
        """Refresh the confirmation controls as export options change."""
        normalized = super().check(context)
        armature = active_anim_target(context)
        action, slot = active_clip_binding(context, armature)
        if action is None:
            return normalized
        return _refresh_copy_warnings(self, context, armature, action, slot) or normalized

    def draw(self, context: bpy.types.Context) -> None:
        """Display per-file export options."""
        armature = active_anim_target(context)
        action, slot = active_clip_binding(context, armature)
        is_rig = armature is not None and armature.type == "ARMATURE"
        clip_type = export_clip_type(action, None, slot=slot, override=self.clip_type if is_rig else self.object_clip_type)
        for warning in getattr(self, "_copy_warnings", ()):
            label_multiline(self.layout, warning, context.region.width, icon="ERROR")
        if getattr(self, "_copy_warnings", ()):
            self.layout.prop(self, "allow_partial_copy")
        self.layout.prop(self, "clip_type" if is_rig else "object_clip_type")
        self.layout.prop(self, "frame_range_mode")
        if self.frame_range_mode != "ACTION":
            self.layout.prop(self, "zero_origin")
        self.layout.prop(self, "loop_mode")
        draw_export_advanced(
            self.layout, self, clip_type, is_rig=is_rig, browser=True,
            show_activation=getattr(self, "_show_activation", False),
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Write the active Action to a Unity YAML file."""
        if not revalidate_picker(self, context):
            return {"CANCELLED"}
        armature = active_anim_target(context)
        action, _ = active_clip_binding(context, armature)
        if not self.filepath or action is None:
            self.report({"WARNING"}, "Select an animation target and a Unity .anim export path")
            return {"CANCELLED"}
        target = Path(self._save_filepath(bpy.path.abspath(self.filepath))).absolute()
        try:
            result = service.export_anim_file(
                action, armature, target, options=make_export_options(armature, self), scene=context.scene,
                update_source_link=not getattr(self, "suggest_copy", False),
                allow_partial_copy=self.allow_partial_copy,
                report_warnings=partial(report_export_messages, self),
            )
        except service.PartialCopyConfirmationRequired as error:
            self._copy_warnings = list(error.warnings)
            # An ERROR report turns bpy.ops cancellation into a RuntimeError.
            self.report({"WARNING"}, str(error))
            set_io_notice("ERROR", str(error), summary="Export failed\n{details}")
            return {"CANCELLED"}
        except (OSError, ValueError, RuntimeError) as error:
            report_export_messages(self, (), error=error, context=context)
            return {"CANCELLED"}
        prepare_rig(armature)
        remember_io_directory(target.parent)
        inspect_rig_clip(armature, action, scene_fps=scene_fps(context.scene))
        _report_export(self, result)
        return {"FINISHED"}


def _report_export(operator, result: ExportResult):
    if (notice := get_notice()) and notice.actions:
        clear_notice()
    template = (
        "Synced {name} ({keys} keys, previous version backed up) — switch back to Unity to auto-reload"
        if result.backup_saved
        else "Exported {name} ({keys} keys) — switch back to Unity to auto-reload"
    )
    operator.report(
        {"INFO"},
        bpy.app.translations.pgettext_rpt(template, CONTEXT).format(name=result.path.name, keys=result.key_count),
    )


def _linked_export_binding(context, action, slot):
    return picker_binding(context, bind_action=False), action.session_uid, slot_binding_key(action, slot)


def _linked_options(rig, action, slot):
    options = make_export_options(rig)
    version = read_clip_yaml_version(action, slot)
    return replace(options, yaml_version=version or options.yaml_version, preserve_imported_paths=True)


class DOTANIM_OT_inspect_export_plan(bpy.types.Operator):
    bl_idname = "dotanim.inspect_export_plan"
    bl_options = {"INTERNAL"}
    bl_label = "Preview Export Plan"
    bl_description = "Inspect Exact Source group reuse, re-solved curves, and overwrite blockers before exporting"
    bl_translation_context = CONTEXT

    @classmethod
    def poll(cls, context):
        return _poll_export(cls, context)

    def execute(self, context):
        rig = active_anim_target(context)
        action, _ = active_clip_binding(context, rig)
        try:
            slot = service.resolve_export_slot(action, rig, scene=context.scene)
            target = get_source_path(action, slot)
            options = _linked_options(rig, action, slot) if target else make_export_options(rig)
            self._plan = inspect_export_plan(action, rig, target, options=options, scene=context.scene)
        except (OSError, ValueError, RuntimeError) as error:
            report_export_messages(self, (), error=error, context=context)
            return {"CANCELLED"}
        return {"FINISHED"}

    def invoke(self, context, event):
        result = self.execute(context)
        if result == {"CANCELLED"} or bpy.app.background:
            return result
        return context.window_manager.invoke_popup(self, width=480)

    def draw(self, context):
        plan = self._plan
        layout = self.layout
        layout.label(text="Preview Export Plan", icon="VIEWZOOM", text_ctxt=CONTEXT)
        mode = "Visual" if plan.evaluation_mode == "VISUAL" else "F-Curve"
        label_joined(layout, (plan.clip_type.value.title(), mode))
        if plan.groups:
            box = layout.box()
            changed = plan.resolved_groups
            for label, count in (
                ("Reused (Exact Source)", len(plan.reused_groups)),
                ("Re-solved (Curves)", len(changed)),
                ("Visual Bypass", len(plan.visual_bypass_groups)),
            ):
                row = box.row()
                row.label(text=label, text_ctxt=CONTEXT)
                row.label(text=str(count), translate=False)
            if changed:
                names = ", ".join(entry.group for entry in changed[:16])
                if len(changed) > 16:
                    names += f" … +{len(changed) - 16}"
                label_multiline(box, names, 460, translate=False)
        for blocker in plan.blockers:
            box = layout.box()
            label_multiline(box, blocker.reason, 460, icon="ERROR")
            label_multiline(box, ", ".join(blocker.sections), 460, translate=False)
        for warning in plan.warnings:
            label_multiline(layout, warning, 460, icon="INFO")


class DOTANIM_OT_quick_reexport(bpy.types.Operator):
    bl_idname = "dotanim.quick_reexport"
    bl_label = "DotAnim: Quick Re-Export"
    bl_description = "Write changes back to the linked .anim file (previous file is backed up outside Assets)"
    bl_translation_context = CONTEXT

    allow_overwrite_conflict: bpy.props.BoolProperty(options={"HIDDEN", "SKIP_SAVE"}, default=False)
    _confirmed_binding = None
    _reviewed_stamp = ...
    _warning = ""

    @classmethod
    def poll(cls, context):
        if not _poll_export(cls, context):
            return False
        rig = active_anim_target(context)
        action, slot = active_clip_binding(context, rig)
        if is_derived_action(action):
            cls.poll_message_set("Choose the original Action to re-export")
            return False
        if get_source_path(action, slot, cached_only=True) is None:
            cls.poll_message_set("No previous .anim path is saved on this Action")
            return False
        return True

    def invoke(self, context, event):
        self._confirmed_binding = None
        self._reviewed_stamp = ...
        rig = active_anim_target(context)
        action, displayed_slot = active_clip_binding(context, rig)
        try:
            slot = service.resolve_export_slot(action, rig, scene=getattr(context, "scene", None))
            if skipped := get_skipped_sections(action, slot):
                text = bpy.app.translations.pgettext_rpt(
                    "Cannot Quick Re-Export: original clip had skipped sections ({sections}); "
                    "use Export to save a new file",
                    CONTEXT,
                ).format(sections=", ".join(skipped))
                self.report({"ERROR"}, text)
                self._blocked_plan = service.skipped_export_plan(action, slot, skipped)
                _blocked_notice(self._blocked_plan, context, quick=True)
                return {"CANCELLED"}
            target = service.resolve_linked_export_path(action, slot)
            plan = inspect_export_plan(
                action, rig, target, options=_linked_options(rig, action, slot), scene=context.scene,
            )
            if not plan.can_overwrite:
                self._blocked_plan = plan
                raise ExportBlockedError(plan.blockers[0].reason, plan)
            # Confirm paths on first use each session and again for external edits or copied or renamed Actions.
            approved = is_export_path_approved(action, slot, target, rig=rig)
            displayed = get_source_path(action, displayed_slot, cached_only=True)
            if displayed is not None and Path(bpy.path.abspath(str(displayed))).resolve() != target:
                approved = False
            newer = read_clip_metadata_schema_version(action, slot) > CLIP_METADATA_SCHEMA_VERSION
            changed, live = check_external_conflict(
                target, get_sync_stamp(action, slot), verify_hash=True, max_bytes=configured_max_anim_bytes(),
            )
            copied = is_copied_or_renamed_action(action, slot)
            if approved and live is not None and not (newer or changed or copied):
                return self.execute(context)
            self._reviewed_stamp = capture_sync_stamp(target, max_bytes=configured_max_anim_bytes()) if live is None else live
        except (OSError, ValueError, RuntimeError) as error:
            report_export_messages(self, (), error=error, context=context)
            return {"CANCELLED"}
        self._confirmed_binding = _linked_export_binding(context, action, slot), target
        if newer:
            self._warning = "This Action uses a newer clip metadata version"
        elif changed:
            self._warning = "The linked file has changed or has no verified baseline"
        elif copied:
            self._warning = "This Action appears to be a copy or was renamed"
        else:
            self._warning = "Confirm the linked export destination for this Blender session"
        return context.window_manager.invoke_props_dialog(
            self, title="Quick Re-Export", confirm_text="Overwrite", cancel_default=True, text_ctxt=CONTEXT, width=560
        )

    def draw(self, context):
        self.layout.label(text=self._warning, text_ctxt=CONTEXT)
        label_path(self.layout, self._confirmed_binding[-1])

    def execute(self, context):
        armature = active_anim_target(context)
        action, _ = active_clip_binding(context, armature)
        try:
            slot = service.resolve_export_slot(action, armature, scene=context.scene)
            target = service.resolve_linked_export_path(action, slot)
            reviewed = getattr(self, "_confirmed_binding", None)
            if reviewed is not None and reviewed != (_linked_export_binding(context, action, slot), target):
                raise ValueError("The linked export destination changed; review the path again")
            if reviewed is None and not is_export_path_approved(action, slot, target, rig=armature):
                raise ValueError("Confirm the linked export destination for this Blender session")
            defaults = new_rig_defaults(armature)
            options = _linked_options(armature, action, slot)
            result = service.quick_reexport_action(
                action,
                armature,
                options=options,
                scene=context.scene,
                allow_overwrite_conflict=self.allow_overwrite_conflict and reviewed is None,
                confirmed_stamp=getattr(self, "_reviewed_stamp", ...),
                reviewed_path=target,
            )
        except (OSError, ValueError, RuntimeError) as error:
            report_export_messages(self, getattr(error, "warnings", ()), error=error, context=context)
            return {"CANCELLED"}
        prepare_rig(armature, defaults=defaults)
        remember_io_directory(result.path.parent)
        inspect_rig_clip(armature, action, scene_fps=scene_fps(context.scene))
        report_export_messages(self, result.warnings)
        _report_export(self, result)
        return {"FINISHED"}


class DOTANIM_OT_restore_previous_export(bpy.types.Operator):
    bl_idname = "dotanim.restore_previous_export"
    bl_label = "DotAnim: Restore Previous Export"
    bl_description = "Restore the previous .anim file from DotAnim backup storage outside Unity Assets"
    bl_translation_context = CONTEXT
    bl_options = set()

    _selected = None

    @classmethod
    def poll(cls, context):
        rig = active_anim_target(context)
        action, slot = active_clip_binding(context, rig)
        return action is not None and has_backup(get_source_path(action, slot, cached_only=True), cached_only=True)

    def invoke(self, context, event):
        rig = active_anim_target(context)
        action, _ = active_clip_binding(context, rig)
        try:
            slot = service.resolve_export_slot(action, rig, scene=getattr(context, "scene", None))
            target = service.resolve_linked_export_path(action, slot)
            self._selected = latest_backup(target)
            self._reviewed_stamp = capture_sync_stamp(target, max_bytes=configured_max_anim_bytes())
            if self._reviewed_stamp is None and target.exists():
                raise ValueError("The linked file has changed or has no verified baseline")
            baseline = get_sync_stamp(action, slot)
            self._changed = self._reviewed_stamp is not None and (
                baseline is None or baseline.sha256 != self._reviewed_stamp.sha256
            )
        except (OSError, ValueError, RuntimeError) as error:
            report_export_messages(self, (), error=error)
            return {"CANCELLED"}
        if self._selected is None:
            self.report({"WARNING"}, "No matching backup is available")
            return {"CANCELLED"}
        self._reviewed_binding = _linked_export_binding(context, action, slot), target
        return context.window_manager.invoke_props_dialog(
            self, title="Restore Previous Export", cancel_default=True, text_ctxt=CONTEXT
        )

    def draw(self, context):
        entry = self._selected
        try:
            timestamp = datetime.fromtimestamp(entry.created_ns / 1e9).astimezone().isoformat(timespec="seconds")
        except (OSError, OverflowError, ValueError):
            timestamp = entry.backup_id
        self.layout.label(
            text=bpy.app.translations.pgettext_iface("Restore {name} from {time}?", CONTEXT).format(
                name=Path(entry.source_path).name, time=timestamp
            ),
            translate=False,
        )
        label_path(self.layout, self._reviewed_binding[-1])
        if getattr(self, "_changed", False):
            self.layout.label(text="The linked file has changed or has no verified baseline", text_ctxt=CONTEXT)
        if getattr(self, "_reviewed_stamp", ...) is not None:
            self.layout.label(text="Current disk contents are saved as a recoverable backup", text_ctxt=CONTEXT)
        self.layout.label(text="The Blender Action keeps its current curves", text_ctxt=CONTEXT)

    def execute(self, context):
        rig = active_anim_target(context)
        action, _ = active_clip_binding(context, rig)
        try:
            slot = service.resolve_export_slot(action, rig, scene=context.scene)
            reviewed = getattr(self, "_reviewed_binding", None)
            if reviewed is not None and reviewed[0] != _linked_export_binding(context, action, slot):
                raise ValueError("The linked export destination changed; review the path again")
            target = service.restore_previous_export(
                action,
                slot,
                backup_id=self._selected.backup_id if self._selected else None,
                reviewed_path=reviewed[1] if reviewed is not None else None,
                reviewed_stamp=self._reviewed_stamp if reviewed is not None else ...,
            )
        except (OSError, ValueError, RuntimeError) as error:
            report_export_messages(self, (), error=error)
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            bpy.app.translations.pgettext_rpt(
                "Restored previous {name} — switch back to Unity to auto-reload", CONTEXT
            ).format(name=target.name),
        )
        inspect_rig_clip(rig, action, scene_fps=scene_fps(context.scene))
        refresh_clip_list_cache(rig)
        return {"FINISHED"}


def draw_export_menu(menu: bpy.types.Menu, context: bpy.types.Context) -> None:
    """Expose Unity export in Blender's File menu."""
    menu.layout.operator(
        "dotanim.export_clip",
        text="Unity AnimationClip (.anim)",
        text_ctxt=CONTEXT,
    )


CLASSES = (
    DOTANIM_OT_export_anim,
    DOTANIM_OT_quick_reexport,
    DOTANIM_OT_inspect_export_plan,
    DOTANIM_OT_restore_previous_export,
)
