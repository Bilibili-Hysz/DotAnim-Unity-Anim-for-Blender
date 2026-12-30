# SPDX-License-Identifier: GPL-3.0-or-later
"""Import Unity AnimationClips, FBX rigs and dropped avatar bindings."""

from dataclasses import dataclass
from math import isfinite
from os.path import join
from pathlib import Path

import bpy

from ..core.bind_scale import load_fbx_hierarchy_from_file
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
from ..pipeline.clip_inspector import inspect_rig_clip
from ..pipeline.clip_metadata import get_source_path
from ..pipeline.humanoid_calibration import MissingHumanoidHipsError
from ..pipeline.options import ImportOptions
from ..platform.action_io import active_action_slot
from ..platform.i18n_catalog import CONTEXT
from ..platform.namespace import rig_options, stored_rig_options
from ..platform.rig_inspector import object_unity_name
from ..platform.session_state import bump_cache_revision, preferred_io_directory, remember_io_directory
from ..state.rig_settings import ACTIVATION_TOOLTIP, CLIP_FPS_TOOLTIP, FRAME_RANGE_TOOLTIP
from ..state.session_notice import clear_notice, set_notice
from .common import (
    ActiveTargetOperator,
    accepts_rig_drop,
    activate_object,
    active_anim_target,
    batch_progress,
    draw_foldout,
    label_joined,
    report_io_messages,
    rig_action,
    scene_fps,
    set_io_notice,
    set_scene_frame_range,
)
from .file_browser import (
    FilePicker,
    ImportFilePicker,
    picker_binding,
    revalidate_picker,
    selected_paths,
)
from .ops_mapping import load_avatar_mapping, report_negative_bind_parents
from .preferences import import_frame_defaults, new_rig_defaults, prepare_rig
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


def import_paths(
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
    with batch_progress(context, len(paths)) as progress:
        for index, path in enumerate(paths, 1):
            try:
                result = service.import_anim_file(path, armature, scene_fps=fps, options=options, scene=context.scene)
                report_io_messages(operator, result.warnings, result.info)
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
                report_io_messages(operator, getattr(error, "warnings", ()), getattr(error, "info", ()))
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
            set_io_notice(level, text, summary=summary)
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
    show_advanced_options: bpy.props.BoolProperty(
        translation_context=CONTEXT, name="Advanced", default=False, options={"SKIP_SAVE"},
    )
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
        default=True,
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
        for name in ("frame_start", "use_clip_fps", "set_frame_range"):
            self.layout.prop(self, name)
        browser = getattr(self, "_in_file_browser", False)
        if browser:
            self.layout.prop(self, "save_as_rig_default")
        activation = browser and getattr(getattr(self, "_preview_data", None), "has_activation_tracks", False)
        if activation:
            self.layout.prop(self, "include_activation_tracks")
        if multiple:
            self.layout.label(
                text="Multiple files selected: Fake User is enabled automatically", icon="INFO", text_ctxt=CONTEXT
            )
        if browser:
            header = draw_foldout(self.layout, self, "show_advanced_options", "Advanced")
            if not self.show_advanced_options:
                tags = []
                if self.keep_action and not multiple:
                    tags.append("Keep Action in File")
                if armature and not self.auto_map_unmapped:
                    tags.append("Auto-Map Off")
                if self.repair_decompiler_slopes != "AUTO":
                    tags.append("Repair Off" if self.repair_decompiler_slopes == "OFF" else "Always Repair")
                if self.include_activation_tracks and not activation:
                    tags.append("Activation")
                if tags:
                    label_joined(header, tags)
                return
        row = self.layout.row()
        row.enabled = not multiple
        row.prop(self, "keep_action")
        if armature:
            self.layout.prop(self, "auto_map_unmapped")
        self.layout.prop(self, "repair_decompiler_slopes")
        if not activation:
            self.layout.prop(self, "include_activation_tracks")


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
        result = import_paths(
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
    bl_options = {"INTERNAL"}
    bl_label = "DotAnim: Dismiss Notice"
    bl_description = "Clear the last DotAnim notice from the panel"
    bl_translation_context = CONTEXT

    def execute(self, context):
        clear_notice()
        return {"FINISHED"}


class DOTANIM_OT_import_drop_dispatch(_ImportSettings, ActiveTargetOperator, bpy.types.Operator):
    """Apply dropped avatar bindings before importing dropped clips."""

    bl_idname = "dotanim.import_drop_dispatch"
    bl_label = "DotAnim: Import Dropped Unity Files"
    bl_description = "Import avatar bindings before importing any clips dropped with them."
    bl_translation_context = CONTEXT
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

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
            imported = import_paths(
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


CLASSES = (
    DOTANIM_OT_import_unity_fbx,
    DOTANIM_OT_capture_fbx_names,
    DOTANIM_OT_edit_unity_name,
    DOTANIM_OT_clear_unity_names,
    DOTANIM_OT_import_anim,
    DOTANIM_OT_dismiss_notice,
    DOTANIM_OT_select_notice_target,
    DOTANIM_OT_import_drop_dispatch,
    DOTANIM_FH_anim_import,
)
