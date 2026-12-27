# SPDX-License-Identifier: GPL-3.0-or-later
"""Import and export Unity AnimationClips through Blender's file browser."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from math import isfinite
from os.path import join
from pathlib import Path

import bpy

from ..core.bind_scale import load_fbx_hierarchy_from_file
from ..core.ir import ClipType
from ..pipeline import service
from ..pipeline.bind_scale_io import (
    apply_fbx_unity_names,
    clear_rig_unity_names,
    fbx_importer_available,
    fbx_importer_supports_bone_axes,
    import_unity_fbx_file,
    set_object_unity_name,
    unity_name_objects,
)
from ..pipeline.clip_inspector import (
    cached_rig_action_mask,
    inspect_rig_clip,
    refresh_clip_list_cache,
    visible_rig_action_mask,
)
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
from ..pipeline.humanoid_calibration import MissingHumanoidHipsError
from ..pipeline.options import ExportOptions, ExportResult, ImportOptions
from ..platform.action_io import active_action_slot, slot_binding_key
from ..platform.backup_store import (
    capture_sync_stamp,
    check_external_conflict,
    configured_max_anim_bytes,
    has_backup,
    latest_backup,
)
from ..platform.i18n_catalog import CONTEXT
from ..platform.namespace import rig_options, stored_rig_options
from ..platform.rig_inspector import object_unity_name
from ..platform.session_state import (
    bump_cache_revision,
    is_export_path_approved,
    preferred_io_directory,
    remember_io_directory,
)
from ..state.rig_settings import (
    ACTIVATION_TOOLTIP,
    BLENDSHAPE_TOOLTIP,
    CLIP_FPS_TOOLTIP,
    EXPORT_CLIP_TYPES,
    EXPORT_EVALUATION_MODES,
    EXPORT_FRAME_RANGE_MODES,
    EXPORT_LOOP_MODES,
    EXPORT_YAML_VERSIONS,
    FRAME_RANGE_TOOLTIP,
    IK_TOOLTIP,
    OBJECT_CLIP_TYPES,
    PREFIX_TOOLTIP,
    TDOF_TOOLTIP,
    TRANSFORM_TOOLTIP,
    ZERO_ORIGIN_TOOLTIP,
)
from ..state.session_notice import clear_notice, get_notice, set_notice
from .common import (
    accepts_rig_drop,
    activate_object,
    active_anim_target,
    active_clip_binding,
    label_joined,
    label_multiline,
    label_path,
    rig_action,
    scene_fps,
    set_scene_frame_range,
    transform_export_label,
)
from .file_browser import (
    FilePicker,
    ImportFilePicker,
    SaveFilePicker,
    picker_binding,
    revalidate_picker,
    selected_paths,
)
from .ops_mapping import load_avatar_mapping, report_negative_bind_parents
from .preferences import (
    export_defaults,
    import_frame_defaults,
    new_rig_defaults,
    prepare_rig,
)
from .support import error_detail, record_error


@dataclass(frozen=True)
class _ImportSummary:
    rig_uid: int
    actions: tuple[tuple[str, int], ...]
    keys: int


_last_import_summary: _ImportSummary | None = None


def clear_last_import_summary() -> None:
    global _last_import_summary
    _last_import_summary = None


def _draw_import_summary(layout, rig):
    summary = _last_import_summary
    if summary is None or rig is None or summary.rig_uid != rig.session_uid:
        return
    action = rig_action(rig)
    if action is None or (action.name, action.session_uid) != summary.actions[-1]:
        return
    if len(summary.actions) == 1:
        text = bpy.app.translations.pgettext_iface("Imported '{name}' · {keys} keys", CONTEXT).format(
            name=summary.actions[0][0], keys=summary.keys
        )
    else:
        text = bpy.app.translations.pgettext_iface("Imported {count} clips · {keys} keys", CONTEXT).format(
            count=len(summary.actions), keys=summary.keys
        )
    layout.box().label(text=text, icon="ACTION", translate=False)


def _report_messages(
    operator: bpy.types.Operator,
    warnings: tuple[str, ...],
    info: tuple[str, ...] = (),
) -> None:
    for warning in warnings:
        operator.report({"WARNING"}, warning)
    for message in info:
        operator.report({"INFO"}, message)


def _set_io_notice(level: str, text: str, *, summary: str) -> None:
    # Keep English keys so the panel resolves summary and details with bpy.app.translations.pgettext_iface.
    if summary:
        set_notice(level, summary, details=text)
    else:
        set_notice(level, text)


@contextmanager
def _batch_progress(context, total):
    wm = getattr(context, "window_manager", None)
    if total <= 1 or bpy.app.background or wm is None:
        yield None
        return
    wm.progress_begin(0, total)
    try:
        yield wm.progress_update
    finally:
        wm.progress_end()


def _import_paths(
    operator: bpy.types.Operator,
    context: bpy.types.Context,
    armature: bpy.types.Object | None,
    paths: list[Path],
    *,
    use_clip_fps: bool,
    frame_start: float = 1.0,
    set_frame_range: bool = False,
    keep_actions: bool = False,
    auto_map_unmapped: bool = True,
    include_activation_tracks: bool = False,
    repair_decompiler_slopes: str = "AUTO",
) -> set[str]:
    global _last_import_summary
    clear_last_import_summary()
    if not paths or not isfinite(frame_start):
        operator.report({"WARNING"}, "Select Unity .anim files and a finite start frame")
        return {"CANCELLED"}
    if armature is None:
        operator.report({"WARNING"}, "Select an animation target")
        return {"CANCELLED"}

    fps = scene_fps(context.scene)
    multiple = len(paths) > 1
    options = ImportOptions(
        use_clip_fps=use_clip_fps,
        frame_start=frame_start,
        set_frame_range=set_frame_range,
        keep_actions=keep_actions or multiple,
        auto_map_unmapped=auto_map_unmapped,
        include_activation_tracks=include_activation_tracks,
        repair_decompiler_slopes=repair_decompiler_slopes,
    )
    actions = []
    keys = 0
    imported_paths = []
    ranges = []
    notice = None
    bind_scale_warning = ""
    target_uid = None
    with _batch_progress(context, len(paths)) as progress:
        for index, path in enumerate(paths, 1):
            try:
                result = service.import_anim_file(path, armature, scene_fps=fps, options=options, scene=context.scene)
                _report_messages(operator, result.warnings, result.info)
                bind_scale_warning = bind_scale_warning or result.bind_scale_warning
                if result.suggested_armature_uid is not None and (notice is None or notice[0] != "ERROR"):
                    target_uid = result.suggested_armature_uid
                    notice = ("WARNING", service.armature_import_hint(result.suggested_armature_name))
                elif notice is None and result.warnings:
                    notice = ("WARNING", result.warnings[0])
                if not multiple:
                    details = [
                        bpy.app.translations.pgettext_rpt(label, CONTEXT).format(count=count)
                        for label, count in (
                            ("{count} bones", result.bone_count),
                            ("{count} BlendShapes", result.blendshape_count),
                            ("{count} events", result.event_count),
                        )
                        if count
                    ]
                    message = (
                        bpy.app.translations.pgettext_rpt("Imported '{name}' ({content})", CONTEXT).format(
                            name=result.action.name, content=", ".join(details)
                        )
                        if details
                        else bpy.app.translations.pgettext_rpt("Imported '{name}'", CONTEXT).format(name=result.action.name)
                    )
                    operator.report({"INFO"}, message)
                if result.frame_range is not None:
                    ranges.append(result.frame_range)
                actions.append((result.action.name, result.action.session_uid))
                keys += result.key_count
                imported_paths.append(path)
            except (OSError, ValueError, OverflowError, RuntimeError) as error:
                _report_messages(operator, getattr(error, "warnings", ()), getattr(error, "info", ()))
                record_error("Import", error)
                level = {"WARNING"} if multiple else {"ERROR"}
                operator.report(level, str(error))
                suggested_uid = getattr(error, "suggested_armature_uid", None)
                if (suggested_uid is not None or isinstance(error, MissingHumanoidHipsError)
                        or notice is None or notice[0] != "ERROR"):
                    notice = ("ERROR", str(error))
                    target_uid = suggested_uid
            if progress is not None:
                progress(index)
    if notice is not None:
        level, text = notice
        summary = "Import failed\n{details}" if level == "ERROR" else "Import warning\n{details}"
        if target_uid is not None:
            set_notice(level, summary, details=text, actions=("SELECT_OBJECT",), target_uid=target_uid)
        elif level == "WARNING" and bind_scale_warning:
            set_notice(level, summary, details=bind_scale_warning, actions=("CAPTURE_BIND_SCALE",))
        else:
            _set_io_notice(level, text, summary=summary)
    if ranges:
        set_scene_frame_range(context.scene, min(start for start, _ in ranges), max(end for _, end in ranges))
    if multiple:
        operator.report(
            {"INFO"},
            bpy.app.translations.pgettext_rpt("Imported {imported}, failed {failed}", CONTEXT).format(
                imported=len(imported_paths),
                failed=len(paths) - len(imported_paths),
            ),
        )
    if not imported_paths:
        return {"CANCELLED"}
    inspect_rig_clip(armature, rig_action(armature), scene_fps=fps)
    remember_io_directory(imported_paths[0].parent)
    _last_import_summary = _ImportSummary(armature.session_uid, tuple(actions), keys)
    return {"FINISHED"}


class _ImportSettings:
    repair_decompiler_slopes: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name="Repair Decompiler Slopes",
        description="Choose when to repair infinite slopes left by Unity asset decompilers",
        items=(
            (
                "AUTO", "Auto (Unicode ∞)",
                "Automatically repair decompiler sentinel ∞ slopes on constant channels; "
                "keep standard Unity Infinity holds intact",
            ),
            (
                "ALWAYS", "Always",
                "Repair constant-axis Infinity sentinel slopes on packed rotations and vectors (for decompiled .anim files)",
            ),
            ("OFF", "Off", "Import all infinite slopes verbatim without decompiler repair"),
        ),
        default="AUTO",
    )
    use_clip_fps: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Use Clip FPS",
        default=False,
        description=CLIP_FPS_TOOLTIP,
    )
    frame_start: bpy.props.FloatProperty(translation_context=CONTEXT, name="Start Frame", default=1.0)
    set_frame_range: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Set Scene Frame Range",
        default=False,
        description=FRAME_RANGE_TOOLTIP,
    )
    keep_action: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Keep Action in File",
        default=False,
        description="Enable Blender Fake User to keep the Action in the file when unused",
    )
    auto_map_unmapped: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Auto-Map on Import",
        default=True,
        description="Automatically detect and save Humanoid bone bindings when the active armature has no mapping",
    )
    include_activation_tracks: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Unity Activation Tracks",
        default=False,
        description=ACTIVATION_TOOLTIP,
    )

    def _read_frame_preferences(self, rig):
        if rig is not None:
            for name, value in import_frame_defaults(rig).items():
                if not self.properties.is_property_set(name, ghost=False):
                    setattr(self, name, value)
            settings = stored_rig_options(rig)
            if settings is not None and not self.properties.is_property_set("include_activation_tracks", ghost=False):
                self.include_activation_tracks = settings.include_activation_tracks

    def _draw_options(self, multiple=False, *, armature=True):
        for name in ("use_clip_fps", "frame_start", "set_frame_range"):
            self.layout.prop(self, name)
        row = self.layout.row()
        row.enabled = not multiple
        row.prop(self, "keep_action")
        if armature:
            self.layout.prop(self, "auto_map_unmapped")
        self.layout.prop(self, "repair_decompiler_slopes")
        self.layout.prop(self, "include_activation_tracks")
        if multiple:
            self.layout.label(
                text="Multiple files selected: Fake User is enabled automatically", icon="INFO", text_ctxt=CONTEXT
            )


_BONE_AXES = tuple((axis, axis, "") for axis in ["X", "Y", "Z", "-X", "-Y", "-Z"])


def _report_unity_names(operator, objects, bones):
    message = bpy.app.translations.pgettext_rpt("Recorded Unity names for {objects} objects, {bones} bones", CONTEXT)
    operator.report({"INFO"}, message.format(objects=objects, bones=bones))


class _UnityNameOperator:
    @classmethod
    def poll(cls, context):
        target = active_anim_target(context)
        return target is not None and target.is_editable


class DOTANIM_OT_capture_fbx_names(_UnityNameOperator, FilePicker, bpy.types.Operator):
    """Recover original Unity object and bone names from an FBX file."""

    bl_idname = "dotanim.capture_fbx_names"
    bl_label = "DotAnim: Capture Names from FBX"
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(
        name="File Path", translation_context=CONTEXT, subtype="FILE_PATH", options={"SKIP_SAVE"}
    )
    filter_glob: bpy.props.StringProperty(default="*.fbx", options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        target = active_anim_target(context)
        if target is None or not revalidate_picker(self, context):
            return {"CANCELLED"}
        path = Path(bpy.path.abspath(self.filepath))
        if path.suffix.lower() != ".fbx" or not path.is_file():
            message = bpy.app.translations.pgettext_rpt("Select an FBX file", CONTEXT)
            self.report({"ERROR"}, message)
            return {"CANCELLED"}
        try:
            hierarchy = load_fbx_hierarchy_from_file(path)
            result = apply_fbx_unity_names(unity_name_objects(target, include_ancestors=True), hierarchy)
        except (OSError, ValueError, RuntimeError, OverflowError, TypeError, KeyError) as error:
            record_error("Import", error)
            message = bpy.app.translations.pgettext_rpt("Could not capture Unity names: {error}", CONTEXT)
            self.report({"ERROR"}, message.format(error=error_detail(error)))
            return {"CANCELLED"}
        bump_cache_revision()
        _report_unity_names(self, result.object_count, result.bone_count)
        if result.ambiguous_count:
            message = bpy.app.translations.pgettext_rpt("Skipped {count} ambiguous matches", CONTEXT)
            self.report({"WARNING"}, message.format(count=result.ambiguous_count))
        return {"FINISHED"}


class DOTANIM_OT_edit_unity_name(_UnityNameOperator, bpy.types.Operator):
    """Set or reset the active object's Unity name. Leave blank to omit an armature wrapper."""

    bl_idname = "dotanim.edit_unity_name"
    bl_label = "DotAnim: Edit Unity Name"
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    unity_name: bpy.props.StringProperty(name="Unity Name", translation_context=CONTEXT, options={"SKIP_SAVE"})
    clear_override: bpy.props.BoolProperty(name="Clear Override", translation_context=CONTEXT, options={"SKIP_SAVE"})

    def invoke(self, context, event):
        self.unity_name = object_unity_name(active_anim_target(context))
        self._picker_binding = picker_binding(context, bind_action=False)
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        row = self.layout.row()
        row.enabled = not self.clear_override
        row.prop(self, "unity_name")
        self.layout.prop(self, "clear_override")

    def execute(self, context):
        target = active_anim_target(context)
        if target is None or not revalidate_picker(self, context, bind_action=False):
            return {"CANCELLED"}
        name = self.unity_name
        if self.clear_override or (not name and target.type != "ARMATURE"):
            name = None
        elif any(c in "/\\" or ord(c) < 32 or ord(c) == 127 for c in name):
            message = bpy.app.translations.pgettext_rpt(
                "Unity name cannot contain '/', '\\', or control characters", CONTEXT,
            )
            self.report({"ERROR"}, message)
            return {"CANCELLED"}
        set_object_unity_name(target, name)
        bump_cache_revision()
        return {"FINISHED"}


class DOTANIM_OT_clear_unity_names(_UnityNameOperator, bpy.types.Operator):
    """Clear stored Unity names on the target, its children, linked meshes and bones."""

    bl_idname = "dotanim.clear_unity_names"
    bl_label = "DotAnim: Clear Unity Names"
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        objects, bones = clear_rig_unity_names(active_anim_target(context))
        bump_cache_revision()
        message = bpy.app.translations.pgettext_rpt("Cleared Unity names for {objects} objects, {bones} bones", CONTEXT)
        self.report({"INFO"}, message.format(objects=objects, bones=bones))
        return {"FINISHED"}


class DOTANIM_OT_import_unity_fbx(FilePicker, bpy.types.Operator):
    """Import an FBX and record Unity bind scales on its armatures."""

    bl_idname = "dotanim.import_unity_fbx"
    bl_label = "DotAnim: Import Unity FBX"
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(
        name="File Path", translation_context=CONTEXT, subtype="FILE_PATH", options={"SKIP_SAVE"}
    )
    filter_glob: bpy.props.StringProperty(default="*.fbx", options={"HIDDEN", "SKIP_SAVE"})
    primary_bone_axis: bpy.props.EnumProperty(
        name="Primary Bone Axis", translation_context=CONTEXT, items=_BONE_AXES, default="Y",
    )
    secondary_bone_axis: bpy.props.EnumProperty(
        name="Secondary Bone Axis", translation_context=CONTEXT, items=_BONE_AXES, default="X",
    )
    use_anim: bpy.props.BoolProperty(name="Import Animations", translation_context=CONTEXT, default=False)

    @classmethod
    def poll(cls, context):
        if not fbx_importer_available():
            cls.poll_message_set("Blender's FBX importer is unavailable")
            return False
        return True

    def invoke(self, context, event):
        if self.properties.is_property_set("filepath") and self.filepath:
            return self.execute(context)
        if (folder := preferred_io_directory()) is not None:
            self.filepath = join(folder, "")
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def draw(self, context):
        if fbx_importer_supports_bone_axes():
            self.layout.prop(self, "primary_bone_axis")
            self.layout.prop(self, "secondary_bone_axis")
        self.layout.prop(self, "use_anim")

    def execute(self, context):
        path = Path(bpy.path.abspath(self.filepath))
        if path.suffix.lower() != ".fbx" or not path.is_file():
            message = bpy.app.translations.pgettext_rpt("Select an FBX file", CONTEXT)
            self.report({"ERROR"}, message)
            return {"CANCELLED"}
        try:
            result = import_unity_fbx_file(
                context, path, primary_bone_axis=self.primary_bone_axis,
                secondary_bone_axis=self.secondary_bone_axis, use_anim=self.use_anim,
            )
        except (RuntimeError, OSError, ValueError) as error:
            record_error("Import", error)
            message = bpy.app.translations.pgettext_rpt("FBX import failed: {error}", CONTEXT)
            self.report({"ERROR"}, message.format(error=error_detail(error)))
            return {"CANCELLED"}
        if result is None:
            return {"CANCELLED"}
        if result.unity_name_object_count or result.unity_name_bone_count:
            bump_cache_revision()
            _report_unity_names(self, result.unity_name_object_count, result.unity_name_bone_count)
        if not result.armatures:
            if result.capture_error is not None:
                record_error("Import", result.capture_error)
                message = bpy.app.translations.pgettext_rpt("Could not capture Unity names: {error}", CONTEXT)
                self.report({"WARNING"}, message.format(error=error_detail(result.capture_error)))
            self.report({"INFO"}, "Imported FBX without armatures")
            return {"FINISHED"}
        report_negative_bind_parents(self, result.non_leaf_negative_bones)
        if result.capture_error is not None:
            record_error("Import", result.capture_error)
            self.report({"WARNING"}, "FBX imported, but bind scale capture failed")
            return {"FINISHED"}
        message = bpy.app.translations.pgettext_rpt(
            "Imported {rigs} armatures. Recorded {count} bind scales ({rot} mirrored rotations)." if result.rot_offset_count
            else "Imported {rigs} armatures. Recorded {count} bind scales.", CONTEXT,
        )
        self.report({"INFO"}, message.format(
            rigs=len(result.armatures), count=result.bind_scale_count, rot=result.rot_offset_count,
        ))
        return {"FINISHED"}


class DOTANIM_OT_import_anim(_ImportSettings, ImportFilePicker, bpy.types.Operator):
    """Import a Unity .anim as an Action on the active object."""

    bl_idname = "dotanim.import_clip"
    bl_label = "DotAnim: Import Unity .anim"
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(
        name="File Path", translation_context=CONTEXT, subtype="FILE_PATH", options={"SKIP_SAVE"}
    )
    directory: bpy.props.StringProperty(subtype="DIR_PATH", options={"HIDDEN", "SKIP_SAVE"})
    files: bpy.props.CollectionProperty(
        type=bpy.types.OperatorFileListElement,
        options={"HIDDEN", "SKIP_SAVE"},
    )
    filter_glob: bpy.props.StringProperty(default="*.anim", options={"HIDDEN", "SKIP_SAVE"})
    _in_file_browser = False
    save_as_rig_default: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Save as Rig Default",
        default=False,
        options={"SKIP_SAVE"},
        description="Save these frame settings as defaults on this object",
    )
    metadata_preview: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        if active_anim_target(context) is None:
            cls.poll_message_set("Select an animation target")
            return False
        return True

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        """Use the active rig's FPS preference when opening the file browser."""
        armature = active_anim_target(context)
        self._read_frame_preferences(armature)
        if self.files or (self.properties.is_property_set("filepath", ghost=False) and self.filepath):
            return self.execute(context)
        action = rig_action(armature)
        source_path = get_source_path(action, active_action_slot(armature)) if action is not None else None
        if (folder := preferred_io_directory(source_path)) is not None:
            self.directory = self.filepath = join(folder, "")
        self._in_file_browser = True
        self._picker_binding = picker_binding(context)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def draw(self, context: bpy.types.Context) -> None:
        if self._in_file_browser:
            self.draw_preview(context)
        else:
            _draw_import_summary(self.layout, active_anim_target(context))
        self._draw_options(len(self.files) > 1, armature=getattr(active_anim_target(context), "type", None) == "ARMATURE")
        if self._in_file_browser:
            self.layout.prop(self, "save_as_rig_default")

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Import the selected Unity clips as Actions."""
        self._in_file_browser = False
        if not revalidate_picker(self, context):
            return {"CANCELLED"}
        if not self.filepath and not self.files:
            clear_last_import_summary()
            self.report({"WARNING"}, "Select a Unity .anim file to import")
            return {"CANCELLED"}
        armature = active_anim_target(context)
        self._read_frame_preferences(armature)
        defaults = new_rig_defaults(armature)
        result = _import_paths(
            self,
            context,
            armature,
            selected_paths(self.filepath, self.directory, self.files),
            frame_start=self.frame_start,
            keep_actions=self.keep_action,
            auto_map_unmapped=self.auto_map_unmapped,
            use_clip_fps=self.use_clip_fps,
            set_frame_range=self.set_frame_range,
            include_activation_tracks=self.include_activation_tracks,
            repair_decompiler_slopes=self.repair_decompiler_slopes,
        )
        if result == {"FINISHED"}:
            prepare_rig(armature, defaults=defaults)
            if self.save_as_rig_default:
                settings = rig_options(armature)
                settings.use_clip_fps = self.use_clip_fps
                settings.set_frame_range_on_import = self.set_frame_range
                settings.include_activation_tracks = self.include_activation_tracks
        return result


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


def _make_export_options(armature: bpy.types.Object, operator: bpy.types.Operator | None = None) -> ExportOptions:
    values = _export_options(armature, operator)
    settings = stored_rig_options(armature)
    if not (
        values["has_translation_dof"]
        or (settings and settings.is_property_set("has_translation_dof"))
        or (operator and operator.properties.is_property_set("has_translation_dof", ghost=False))
    ):
        # Leave translation inference enabled until the user chooses a value.
        values.pop("has_translation_dof")
    return ExportOptions(**{**values, "yaml_version": int(str(values["yaml_version"])[1:])})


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


def _export_messages(
    operator: bpy.types.Operator,
    warnings: tuple[str, ...],
    *,
    error: Exception | None = None,
    context=None,
) -> None:
    _report_messages(operator, warnings)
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
        _set_io_notice("ERROR", str(error), summary="Export failed\n{details}")
    elif warnings:
        text = constraint_warning if constraint_warning in warnings else warnings[0]
        if service.INT_CURVE_DOWNGRADE_WARNING in warnings:
            text = service.INT_CURVE_DOWNGRADE_WARNING
        _set_io_notice("WARNING", text, summary="Export warning\n{details}")


class DOTANIM_OT_export_anim(SaveFilePicker, bpy.types.Operator):
    """Export the active object’s Action as a Unity .anim."""

    bl_idname = "dotanim.export_clip"
    bl_label = "DotAnim: Export Unity .anim"
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = set()
    filename_ext = ".anim"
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
        name="Include Armature Prefix",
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
        name="Export Bone Translation",
        default=False,
        description=TDOF_TOOLTIP,
    )
    evaluation_mode: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name="Evaluation",
        items=EXPORT_EVALUATION_MODES,
        default=0,
    )
    yaml_version: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name="Unity YAML Version",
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
                self._copy_warnings = []
                service.check_copy_loss(
                    action, slot, self._copy_warnings, overwriting=False,
                    skipped_template=bpy.app.translations.pgettext_iface(service.SKIPPED_COPY_WARNING, CONTEXT),
                )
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

    def draw(self, context: bpy.types.Context) -> None:
        """Display per-file export options."""
        armature = active_anim_target(context)
        action, slot = active_clip_binding(context, armature)
        is_rig = armature is not None and armature.type == "ARMATURE"
        clip_type = export_clip_type(action, None, slot=slot, override=self.clip_type if is_rig else self.object_clip_type)
        for warning in getattr(self, "_copy_warnings", ()):
            label_multiline(self.layout, warning, context.region.width, icon="ERROR")
        for name in _EXPORT_OPTIONS:
            if not is_rig:
                if name == "clip_type":
                    name = "object_clip_type"
                if name in {"include_armature_prefix", "include_ik_goals", "has_translation_dof"}:
                    continue
            if name == "zero_origin" and self.frame_range_mode == "ACTION":
                continue
            if name in {"include_ik_goals", "has_translation_dof"} and clip_type is not ClipType.HUMANOID:
                continue
            if name == "include_extra_transforms":
                self.layout.prop(self, name, text=transform_export_label(clip_type), text_ctxt=CONTEXT)
            else:
                self.layout.prop(self, name)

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
                action, armature, target, options=_make_export_options(armature, self), scene=context.scene,
                update_source_link=not getattr(self, "suggest_copy", False),
                report_warnings=partial(_export_messages, self),
            )
        except (OSError, ValueError, RuntimeError) as error:
            _export_messages(self, (), error=error, context=context)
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
    options = _make_export_options(rig)
    version = read_clip_yaml_version(action, slot)
    return replace(options, yaml_version=version or options.yaml_version, preserve_imported_paths=True)


class DOTANIM_OT_inspect_export_plan(bpy.types.Operator):
    bl_idname = "dotanim.inspect_export_plan"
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
            options = _linked_options(rig, action, slot) if target else _make_export_options(rig)
            self._plan = inspect_export_plan(action, rig, target, options=options, scene=context.scene)
        except (OSError, ValueError, RuntimeError) as error:
            _export_messages(self, (), error=error, context=context)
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
            _export_messages(self, (), error=error, context=context)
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
            _export_messages(self, getattr(error, "warnings", ()), error=error, context=context)
            return {"CANCELLED"}
        prepare_rig(armature, defaults=defaults)
        remember_io_directory(result.path.parent)
        inspect_rig_clip(armature, action, scene_fps=scene_fps(context.scene))
        _export_messages(self, result.warnings)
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
            if self._reviewed_stamp is None:
                raise ValueError("The linked file has changed or has no verified baseline")
            baseline = get_sync_stamp(action, slot)
            self._changed = baseline is None or baseline.sha256 != self._reviewed_stamp.sha256
        except (OSError, ValueError, RuntimeError) as error:
            _export_messages(self, (), error=error)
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
            _export_messages(self, (), error=error)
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


class _TargetOperator:
    @classmethod
    def poll(cls, context):
        return active_anim_target(context) is not None


class DOTANIM_OT_batch_export_clips(_TargetOperator, bpy.types.Operator):
    bl_idname = "dotanim.batch_export_clips"
    bl_label = "DotAnim: Export All to Folder"
    bl_description = "Export every Action shown in the clip list as a Unity .anim in the chosen folder"
    bl_translation_context = CONTEXT
    directory: bpy.props.StringProperty(
        name="Export Folder",
        translation_context=CONTEXT,
        subtype="DIR_PATH",
        options={"SKIP_SAVE"},
    )

    def invoke(self, context, event):
        if self.properties.is_property_set("directory", ghost=False) and self.directory:
            return self.execute(context)
        rig = prepare_rig(active_anim_target(context))
        action = rig_action(rig)
        source_path = get_source_path(action, active_action_slot(rig)) if action is not None else None
        if (folder := preferred_io_directory(source_path)) is not None:
            self.directory = join(folder, "")
        # Capture this area's visible Action UIDs before the picker so execute can recheck live compatibility.
        self._picker_binding = picker_binding(context, bind_action=False)
        candidates = bpy.data.actions[:]
        visible = cached_rig_action_mask(rig, candidates, scene=context.scene, area=context.area)
        self._captured_action_uids = tuple(
            action.session_uid for action, show in zip(candidates, visible, strict=True) if show
        )
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        captured_uids = getattr(self, "_captured_action_uids", None)
        self._captured_action_uids = None
        if not revalidate_picker(self, context, bind_action=False):
            return {"CANCELLED"}
        rig = prepare_rig(active_anim_target(context))
        target = Path(bpy.path.abspath(self.directory))
        if not self.directory or not target.is_dir():
            self.report({"WARNING"}, "Choose an existing export folder")
            return {"CANCELLED"}
        options = _make_export_options(rig)
        candidates = bpy.data.actions[:]
        if captured_uids is None:
            visible = cached_rig_action_mask(rig, candidates, scene=context.scene, area=context.area)
        else:
            captured = set(captured_uids)
            candidates = [action for action in candidates if action.session_uid in captured]
            visible = visible_rig_action_mask(
                rig, candidates, filter_mode=rig_options(rig).clip_list_filter, scene=context.scene
            )
        actions = [action for action, show in zip(candidates, visible, strict=True) if show]
        with _batch_progress(context, len(actions)) as progress:
            result = service.batch_export_actions(
                actions, rig, target, options=options, scene=context.scene,
                report_warnings=partial(_export_messages, self), progress=progress,
            )
        for name, error in result.failed:
            self.report(
                {"WARNING"},
                bpy.app.translations.pgettext_rpt("{name}: {error}", CONTEXT).format(name=name, error=str(error)),
            )
        self.report(
            {"INFO"},
            bpy.app.translations.pgettext_rpt("Exported {exported}, failed {failed}", CONTEXT).format(
                exported=len(result.exported),
                failed=len(result.failed),
            ),
        )
        if not result.exported:
            return {"CANCELLED"}
        remember_io_directory(target)
        if (action := rig_action(rig)) is not None:
            inspect_rig_clip(rig, action, scene_fps=scene_fps(context.scene))
        return {"FINISHED"}


class DOTANIM_OT_select_notice_target(bpy.types.Operator):
    bl_idname = "dotanim.select_notice_target"
    bl_label = "Select Child Armature"
    bl_description = "Select the child Armature suggested by the last import"
    bl_translation_context = CONTEXT
    bl_options = {"INTERNAL"}

    target_uid: bpy.props.IntProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        target = next((obj for obj in context.view_layer.objects if obj.session_uid == self.target_uid), None)
        if target is None or target.type != "ARMATURE":
            message = bpy.app.translations.pgettext_rpt(
                "The suggested Armature is unavailable in this view layer", CONTEXT
            )
            self.report({"WARNING"}, message)
            return {"CANCELLED"}
        try:
            activate_object(context, target)
        except (ValueError, RuntimeError) as error:
            message = bpy.app.translations.pgettext_rpt(str(error), CONTEXT)
            self.report({"WARNING"}, message)
            return {"CANCELLED"}
        clear_notice()
        return {"FINISHED"}


class DOTANIM_OT_dismiss_notice(bpy.types.Operator):
    bl_idname = "dotanim.dismiss_notice"
    bl_label = "DotAnim: Dismiss Notice"
    bl_description = "Clear the last DotAnim notice from the panel"
    bl_translation_context = CONTEXT

    def execute(self, context):
        clear_notice()
        return {"FINISHED"}


class DOTANIM_OT_import_drop_dispatch(_ImportSettings, _TargetOperator, bpy.types.Operator):
    """Apply dropped avatar bindings before importing dropped clips."""

    bl_idname = "dotanim.import_drop_dispatch"
    bl_label = "DotAnim: Import Dropped Unity Files"
    bl_description = "Import avatar bindings before importing any clips dropped with them."
    bl_translation_context = CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH", options={"HIDDEN", "SKIP_SAVE"})
    directory: bpy.props.StringProperty(subtype="DIR_PATH", options={"HIDDEN", "SKIP_SAVE"})
    files: bpy.props.CollectionProperty(
        type=bpy.types.OperatorFileListElement,
        options={"HIDDEN", "SKIP_SAVE"},
    )

    def draw(self, context):
        _draw_import_summary(self.layout, active_anim_target(context))
        self._draw_options(
            sum(item.name.lower().endswith(".anim") for item in self.files) > 1,
            armature=getattr(active_anim_target(context), "type", None) == "ARMATURE",
        )

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        """Apply dropped files without opening the browser again."""
        return self.execute(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Load dropped mappings first, then import the clips on the same rig."""
        rig = active_anim_target(context)
        self._read_frame_preferences(rig)
        defaults = new_rig_defaults(rig, include_frames=False)
        clear_last_import_summary()
        directory = Path(bpy.path.abspath(self.directory))
        paths = list(dict.fromkeys(directory / item.name for item in self.files if item.name))
        if not paths and self.filepath:
            paths = [Path(bpy.path.abspath(self.filepath))]
        clips = [path for path in paths if path.suffix.casefold() == ".anim"]
        mappings = [path for path in paths if path.suffix.casefold() in {".ht", ".meta"}]
        mapped = False
        if rig.type != "ARMATURE" and mappings:
            self.report({"WARNING"}, "Select an armature")
            mappings = []
        for path in mappings:
            try:
                mapped = load_avatar_mapping(self, rig, path) or mapped
            except (OSError, ValueError, KeyError) as error:
                record_error("Mapping", error)
                self.report(
                    {"WARNING"},
                    bpy.app.translations.pgettext_rpt("{name}: {error}", CONTEXT).format(
                        name=path.name, error=str(error)
                    ),
                )
        if clips:
            imported = _import_paths(
                self,
                context,
                rig,
                clips,
                use_clip_fps=self.use_clip_fps,
                frame_start=self.frame_start,
                set_frame_range=self.set_frame_range,
                auto_map_unmapped=self.auto_map_unmapped,
                keep_actions=self.keep_action or mapped,
                include_activation_tracks=self.include_activation_tracks,
                repair_decompiler_slopes=self.repair_decompiler_slopes,
            )
            if imported == {"FINISHED"}:
                prepare_rig(rig, defaults=defaults)
                return imported
        if mapped:
            prepare_rig(rig, defaults=defaults)
        if not clips and not mappings:
            self.report({"WARNING"}, "Drop Unity .anim, .ht or .meta files")
        return {"FINISHED"} if mapped else {"CANCELLED"}


class DOTANIM_FH_anim_import(bpy.types.FileHandler):
    """Accept Unity clips and avatar bindings in the 3D View."""

    bl_idname = "DOTANIM_FH_anim_import"
    bl_label = "Unity AnimationClip or Avatar Mapping"
    bl_import_operator = "dotanim.import_drop_dispatch"
    bl_file_extensions = ".anim;.ht;.meta"

    @classmethod
    def poll_drop(cls, context: bpy.types.Context) -> bool:
        """Accept drops over the 3D View with a target rig."""
        return accepts_rig_drop(context)


def draw_import_menu(menu: bpy.types.Menu, context: bpy.types.Context) -> None:
    """Expose Unity import in Blender's File menu."""
    menu.layout.operator("dotanim.import_unity_fbx", text="Unity FBX (.fbx)", text_ctxt=CONTEXT)
    menu.layout.operator(
        "dotanim.import_clip",
        text="Unity AnimationClip (.anim)",
        text_ctxt=CONTEXT,
    )


def draw_export_menu(menu: bpy.types.Menu, context: bpy.types.Context) -> None:
    """Expose Unity export in Blender's File menu."""
    menu.layout.operator(
        "dotanim.export_clip",
        text="Unity AnimationClip (.anim)",
        text_ctxt=CONTEXT,
    )


CLASSES = (
    DOTANIM_OT_import_unity_fbx,
    DOTANIM_OT_capture_fbx_names,
    DOTANIM_OT_edit_unity_name,
    DOTANIM_OT_clear_unity_names,
    DOTANIM_OT_import_anim,
    DOTANIM_OT_export_anim,
    DOTANIM_OT_quick_reexport,
    DOTANIM_OT_inspect_export_plan,
    DOTANIM_OT_restore_previous_export,
    DOTANIM_OT_batch_export_clips,
    DOTANIM_OT_dismiss_notice,
    DOTANIM_OT_select_notice_target,
    DOTANIM_OT_import_drop_dispatch,
    DOTANIM_FH_anim_import,
)
