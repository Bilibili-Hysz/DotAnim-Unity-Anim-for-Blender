# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit Humanoid bindings, calibration snapshots, and mapping presets."""

import re
from dataclasses import asdict
from os import scandir
from os.path import join
from pathlib import Path

import bpy

from ..core.bind_scale import load_bind_scales_from_file
from ..core.humanoid import (
    HUMAN_BONES,
    REQUIRED_HUMAN_BONES,
    HumanDescription,
    auto_map_humanoid_bones,
    find_suspicious_bindings,
    load_bone_map_preset,
    parse_human_description_file,
    parse_human_template_file,
    resolve_template_bones,
    save_bone_map_preset,
    validate_bone_map,
    write_fbx_meta_file,
    write_human_template_file,
)
from ..core.humanoid.bone_mapper import BoneHierarchyIssue, DuplicateBoneBinding
from ..pipeline.bind_scale_io import apply_bind_scale_table_detailed, clear_rig_bind_scales
from ..pipeline.clip_inspector import inspect_rig_clip, refresh_clip_list_cache, visible_rig_action_mask
from ..pipeline.clip_metadata import get_source_path
from ..pipeline.clip_switcher import preview_tpose_snapshot
from ..pipeline.humanoid_calibration import (
    ARM_STRETCH_KEY,
    AVATAR_DESCRIPTION_KEY,
    FOOT_LENGTHS_KEY,
    LEG_STRETCH_KEY,
    stored_avatar_description,
)
from ..platform.action_io import active_action_slot, ensure_armature_pose
from ..platform.backup_store import has_backup
from ..platform.i18n_catalog import CONTEXT
from ..platform.namespace import RIG_PROPERTY, rig_options
from ..platform.presets import preset_directory, preset_file
from ..platform.rig_inspector import save_pose_matrices
from ..state.rig_profile import (
    ensure_mapping_rows,
    get_stored_bone_map,
    mapping_transaction,
    set_bone_binding,
    set_stored_bone_map,
    validate_utf8_strings,
)
from ..state.session_notice import clear_notice, get_notice
from . import support
from .common import (
    active_anim_target,
    active_armature,
    active_bone,
    bone_in_region,
    focus_rig_bone,
    label_multiline,
    label_path,
    mapping_status,
    rig_action,
    scene_fps,
)
from .file_browser import FilePicker, SaveFilePicker, picker_binding, revalidate_picker
from .preferences import prepare_rig
from .support import record_error


class MappingOperator:
    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if active_armature(context) is None:
            cls.poll_message_set("Select an armature")
            return False
        return True


class EditableMappingOperator(MappingOperator):
    """Require armature.is_editable for mapping edits so exports and focus commands can still use linked rigs."""

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if not super().poll(context):
            return False
        if not active_armature(context).is_editable:
            cls.poll_message_set("The armature is not editable")
            return False
        return True


def report_negative_bind_parents(operator, bones: tuple[str, ...]) -> None:
    if bones:
        message = bpy.app.translations.pgettext_rpt(
            "Negative bind scale on parent bones ({count}) may affect child orientation in Blender.", CONTEXT,
        )
        operator.report({"WARNING"}, message.format(count=len(bones)))


class _BindScaleOperator:
    @classmethod
    def poll(cls, context):
        rig = active_armature(context)
        if rig is None:
            cls.poll_message_set("Select an armature")
            return False
        if not (rig.is_editable and rig.data.is_editable):
            cls.poll_message_set("The armature is not editable")
            return False
        return True


class DOTANIM_OT_capture_bind_scale(_BindScaleOperator, FilePicker, bpy.types.Operator):
    """Replace bind scales from an FBX, Unity prefab, scene, reference clip or JSON file."""

    bl_idname = "dotanim.capture_bind_scale"
    bl_label = "DotAnim: Capture Bind Scale"
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(
        name="File Path", translation_context=CONTEXT, subtype="FILE_PATH", options={"SKIP_SAVE"}
    )
    filter_glob: bpy.props.StringProperty(default="*.fbx;*.prefab;*.unity;*.anim;*.json", options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        rig = active_armature(context)
        if rig is None or not revalidate_picker(self, context):
            return {"CANCELLED"}
        try:
            table = load_bind_scales_from_file(Path(bpy.path.abspath(self.filepath)))
            result = apply_bind_scale_table_detailed(rig, table, clear_existing=True)
        except (OSError, ValueError, RuntimeError, OverflowError, TypeError) as error:
            record_error("Mapping", error)
            message = bpy.app.translations.pgettext_rpt("Could not capture bind scales from this file: {error}", CONTEXT)
            self.report({"ERROR"}, message.format(error=support.error_detail(error)))
            return {"CANCELLED"}
        if not result.matched_bone_count:
            self.report({"WARNING"}, "No matching bones in reference file. Existing bind scale data preserved.")
            return {"CANCELLED"}
        notice = get_notice()
        if notice and "CAPTURE_BIND_SCALE" in notice.actions and notice.binding in (None, picker_binding(context)):
            clear_notice()
        if result.bind_scale_count:
            message = bpy.app.translations.pgettext_rpt(
                "Recorded bind scales for {count} bones ({rot} mirrored rotations)" if result.rot_offset_count
                else "Recorded bind scales for {count} bones", CONTEXT,
            )
            self.report({"INFO"}, message.format(count=result.bind_scale_count, rot=result.rot_offset_count))
            report_negative_bind_parents(self, result.non_leaf_negative_bones)
            if rig_action(rig) is not None or any(
                visible_rig_action_mask(rig, bpy.data.actions, filter_mode="IMPORTED", scene=context.scene)
            ):
                self.report({"INFO"}, "Re-import existing .anim clips to apply the captured bind scales.")
        else:
            self.report({"INFO"}, "No matching bones with non-unit bind scale")
        return {"FINISHED"}


class DOTANIM_OT_clear_bind_scale(_BindScaleOperator, bpy.types.Operator):
    """Remove stored bind scales from the active armature."""

    bl_idname = "dotanim.clear_bind_scale"
    bl_label = "DotAnim: Clear Bind Scale"
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        rig = active_armature(context)
        if rig is None:
            return {"CANCELLED"}
        count = clear_rig_bind_scales(rig)
        message = bpy.app.translations.pgettext_rpt("Cleared bind scales for {count} bones", CONTEXT)
        self.report({"INFO"}, message.format(count=count))
        return {"FINISHED"}


class _MappingCommand(MappingOperator):
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            self.run(prepare_rig(active_armature(context)), context)
        except (ValueError, RuntimeError) as error:
            record_error("Mapping", error)
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class _EditableMappingCommand(EditableMappingOperator, _MappingCommand):
    pass


def _rig_bones(armature: bpy.types.Object) -> bpy.types.bpy_prop_collection:
    return armature.data.edit_bones if armature.mode == "EDIT" else armature.data.bones


def _parent_map(armature: bpy.types.Object) -> dict[str, str | None]:
    return {bone.name: bone.parent.name if bone.parent else None for bone in _rig_bones(armature)}


class DOTANIM_OT_initialize_rig(_EditableMappingCommand, bpy.types.Operator):
    """Load the rig's saved settings or initialize its controls."""

    bl_idname = "dotanim.initialize_rig"
    bl_label = "Initialize Rig Settings"
    bl_description = __doc__
    bl_translation_context = CONTEXT

    @classmethod
    def poll(cls, context):
        if active_armature(context) is not None:
            return super().poll(context)
        target = active_anim_target(context)
        return target is not None and target.is_editable

    def execute(self, context):
        if active_armature(context) is not None:
            return super().execute(context)
        self.run(prepare_rig(active_anim_target(context)), context)
        return {"FINISHED"}

    def run(self, armature, context):
        if not armature.is_editable:
            raise ValueError("The armature is not editable")
        rig_options(armature)
        action = rig_action(armature)
        if action is not None:
            inspect_rig_clip(armature, action, scene_fps=scene_fps(context.scene))
            has_backup(get_source_path(action, active_action_slot(armature)), use_cache=True)
        refresh_clip_list_cache(armature)


class DOTANIM_OT_auto_map_bones(EditableMappingOperator, bpy.types.Operator):
    """Map Humanoid bones by name and hierarchy."""

    bl_idname = "dotanim.auto_map_bones"
    bl_label = "DotAnim: Auto-Map Bones"
    bl_description = "Map Humanoid bones by name and hierarchy."
    bl_translation_context = CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Replace the rig's mapping with inferred bindings."""
        armature = active_armature(context)
        if not armature.is_editable:
            self.report({"WARNING"}, "The armature is not editable")
            return {"CANCELLED"}
        prepare_rig(armature)
        parents = _parent_map(armature)
        deform_bones = {bone.name for bone in _rig_bones(armature) if bone.use_deform} or None
        mapping = auto_map_humanoid_bones(parents, parent_map=parents, deform_bones=deform_bones)
        set_stored_bone_map(armature, mapping)
        self.report(
            {"INFO"},
            bpy.app.translations.pgettext_rpt("Mapped {count} Humanoid bones", CONTEXT).format(count=len(mapping)),
        )
        return {"FINISHED"}


class _MappingFileOperator(FilePicker, MappingOperator):
    def execute(self, context: bpy.types.Context) -> set[str]:
        if not revalidate_picker(self, context):
            return {"CANCELLED"}
        if not self.filepath:
            self.report({"WARNING"}, "Select a mapping file")
            return {"CANCELLED"}
        try:
            if self._process(prepare_rig(active_armature(context)), Path(bpy.path.abspath(self.filepath))) is False:
                return {"CANCELLED"}
        except (OSError, ValueError, KeyError) as error:
            record_error("Mapping", error)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class DOTANIM_OT_save_human_template(SaveFilePicker, _MappingFileOperator, bpy.types.Operator):
    """Write the active rig's mapping as a Unity HumanTemplate."""

    bl_idname = "dotanim.save_human_template"
    bl_label = "DotAnim: Save Unity Template (.ht)"
    bl_description = "Write the active rig's mapping as a Unity HumanTemplate."
    bl_translation_context = CONTEXT
    filename_ext = ".ht"

    filepath: bpy.props.StringProperty(
        translation_context=CONTEXT, name="File Path", subtype="FILE_PATH", options={"SKIP_SAVE"}
    )
    filter_glob: bpy.props.StringProperty(default="*.ht", options={"HIDDEN", "SKIP_SAVE"})

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        target = Path(self._save_filepath(str(path)))
        write_human_template_file(get_stored_bone_map(armature), target, target.stem)


class DOTANIM_OT_save_fbx_meta(SaveFilePicker, _MappingFileOperator, bpy.types.Operator):
    """Write the active rig's mapping as Unity FBX metadata."""

    bl_idname = "dotanim.save_fbx_meta"
    bl_label = "DotAnim: Save FBX Metadata (.fbx.meta)"
    bl_description = "Write the active rig’s Humanoid mapping as Unity FBX metadata."
    bl_translation_context = CONTEXT
    filename_ext = ".fbx.meta"

    filepath: bpy.props.StringProperty(
        translation_context=CONTEXT, name="File Path", subtype="FILE_PATH", options={"SKIP_SAVE"}
    )
    filter_glob: bpy.props.StringProperty(default="*.fbx.meta", options={"HIDDEN", "SKIP_SAVE"})

    def draw(self, context: bpy.types.Context) -> None:
        label_multiline(
            self.layout,
            "Updates humanDescription and may change animationType and avatarSetup",
            context.region.width,
            icon="INFO",
            ui_scale=context.preferences.system.ui_scale,
        )

    def _save_filepath(self, filepath: str) -> str:
        if filepath.casefold().endswith(".meta"):
            filepath = filepath[: -len(".meta")]
        return bpy.path.ensure_ext(filepath, ".fbx") + ".meta"

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        write_fbx_meta_file(
            get_stored_bone_map(armature),
            self._save_filepath(str(path)),
            description=stored_avatar_description(armature),
            has_translation_dof=rig_options(armature).has_translation_dof,
        )


class _PresetFileOperator(_MappingFileOperator):
    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if not self.filepath:
            try:
                directory = preset_directory()
            except OSError as error:
                record_error("Mapping", error)
                self.report({"ERROR"}, "Could not access the user presets folder.")
                return {"CANCELLED"}
            self.filepath = join(str(directory), "")
            self._picker_binding = picker_binding(context)
            context.window_manager.fileselect_add(self)
            return {"RUNNING_MODAL"}
        return super().invoke(context, event)


class DOTANIM_OT_save_mapping_preset(SaveFilePicker, _PresetFileOperator, bpy.types.Operator):
    """Save the active rig's Humanoid mapping as JSON."""

    bl_idname = "dotanim.save_mapping_preset"
    bl_label = "DotAnim: Save Mapping Preset"
    bl_description = "Save the active rig's Humanoid mapping as JSON."
    bl_translation_context = CONTEXT
    filename_ext = ".json"

    filepath: bpy.props.StringProperty(
        translation_context=CONTEXT, name="File Path", subtype="FILE_PATH", options={"SKIP_SAVE"}
    )
    filter_glob: bpy.props.StringProperty(default="*.json", options={"HIDDEN", "SKIP_SAVE"})

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        save_bone_map_preset(
            get_stored_bone_map(armature),
            preset_file(Path(self._save_filepath(str(path)))),
            rig_name=armature.name,
        )


class DOTANIM_OT_load_mapping_preset(EditableMappingOperator, _PresetFileOperator, bpy.types.Operator):
    """Load a JSON Humanoid mapping preset into the active rig."""

    bl_idname = "dotanim.load_mapping_preset"
    bl_label = "DotAnim: Load Mapping Preset"
    bl_description = "Load a JSON Humanoid mapping preset into the active rig."
    bl_translation_context = CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(
        translation_context=CONTEXT, name="File Path", subtype="FILE_PATH", options={"SKIP_SAVE"}
    )
    filter_glob: bpy.props.StringProperty(default="*.json", options={"HIDDEN", "SKIP_SAVE"})

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        mapping = load_bone_map_preset(preset_file(path))
        with mapping_transaction(armature):
            set_stored_bone_map(armature, mapping)


class DOTANIM_OT_clear_mapping(EditableMappingOperator, bpy.types.Operator):
    """Clear the active armature's bindings, leaving editable rows."""

    bl_idname = "dotanim.clear_mapping"
    bl_label = "DotAnim: Clear Mapping"
    bl_description = "Clear the active armature's bindings, leaving editable rows."
    bl_translation_context = CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Initialize or clear the editable mapping on the active armature."""
        armature = active_armature(context)
        has_rows = armature.is_property_set(RIG_PROPERTY) and bool(rig_options(armature).bone_mappings)
        prepare_rig(armature)
        if has_rows:
            set_stored_bone_map(armature, {})
        else:
            ensure_mapping_rows(armature)
        return {"FINISHED"}


_SIDE_TOKEN = re.compile(r"(?i)(?:[._-]([lr])(?=$|[._-])|^(left|right)|(?<!^)(left|right)(?=$|[._-]))")
_OTHER_SIDE = {"l": "r", "r": "l", "left": "right", "right": "left"}


def _mirrored_bone(
    bones: bpy.types.bpy_prop_collection,
    name: str,
) -> bpy.types.Bone | bpy.types.EditBone | bpy.types.PoseBone | None:
    match = _SIDE_TOKEN.search(name)
    if not match:
        return None
    start, end = match.span(match.lastindex)
    side = name[start:end]
    other = _OTHER_SIDE[side.casefold()]
    if side.isupper():
        other = other.upper()
    elif side.istitle():
        other = other.title()
    return bones.get(name[:start] + other + name[end:])


def bind_active_bone_to_slot(armature: bpy.types.Object, human_bone: str, *, mirror: bool = False) -> str:
    """Bind the active rig bone or its counterpart and return the chosen name."""
    if human_bone not in HUMAN_BONES:
        raise ValueError("Choose a Unity Humanoid slot")
    bone = active_bone(armature)
    if bone is None:
        raise ValueError("Select an active rig bone first")
    if mirror:
        bone = _mirrored_bone(_rig_bones(armature), bone.name)
        if bone is None:
            raise ValueError("The active bone has no mirrored counterpart")
    set_bone_binding(armature, human_bone, bone.name)
    return bone.name


class DOTANIM_OT_pick_active_bone_for_slot(_EditableMappingCommand, bpy.types.Operator):
    """Bind the active bone, or its opposite-side counterpart with Shift."""

    bl_idname = "dotanim.pick_active_bone_for_slot"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}
    bl_label = "DotAnim: Pick Active Bone"
    bl_description = "Click to bind the active bone. Shift+Click to bind its mirrored bone."
    bl_translation_context = CONTEXT
    human_bone: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    mirror: bpy.props.BoolProperty(translation_context=CONTEXT, name="Use Mirrored Bone", options={"SKIP_SAVE"})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if not self.properties.is_property_set("mirror"):
            self.mirror = bool(event.shift)
        return self.execute(context)

    def run(self, armature: bpy.types.Object, context: bpy.types.Context) -> None:
        bind_active_bone_to_slot(armature, self.human_bone, mirror=self.mirror)
        settings = rig_options(armature)
        rows = settings.bone_mappings
        current = rows.find(self.human_bone)
        mode = settings.bone_mapping_filter
        if mode == "MAPPED":
            settings.bone_mapping_index = current
            return
        states, _ = mapping_status(armature, rows)
        next_state = "INVALID" if mode == "INVALID" else "MISSING"
        candidates = (
            index
            for index in (*range(current + 1, len(rows)), *range(current))
            if states[rows[index].human_bone] == next_state
            and bone_in_region(rows[index].human_bone, settings.bone_region_filter)
        )
        settings.bone_mapping_index = min(
            candidates,
            key=lambda index: rows[index].human_bone not in REQUIRED_HUMAN_BONES,
            default=current,
        )


class DOTANIM_OT_focus_mapped_bone(_MappingCommand, bpy.types.Operator):
    """Reveal and select the mapped bone, entering Pose Mode when needed."""

    bl_idname = "dotanim.focus_mapped_bone"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}
    bl_label = "DotAnim: Select Mapped Bone"
    bl_description = __doc__
    bl_translation_context = CONTEXT
    human_bone: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def run(self, armature, context):
        name = get_stored_bone_map(armature).get(self.human_bone, "")
        focus_rig_bone(context, armature, name)


class DOTANIM_OT_mirror_mapping(_EditableMappingCommand, bpy.types.Operator):
    bl_idname = "dotanim.mirror_mapping"
    bl_label = "DotAnim: Mirror Mapping"
    bl_description = "Copy Humanoid bone assignments from one side of the rig to the other"
    bl_translation_context = CONTEXT
    direction: bpy.props.EnumProperty(
        name="Direction",
        translation_context=CONTEXT,
        items=(("L_TO_R", "Left to Right", ""), ("R_TO_L", "Right to Left", "")),
        default=0,
    )

    def run(self, armature, context):
        source, target = ("Left", "Right") if self.direction == "L_TO_R" else ("Right", "Left")
        bones = _rig_bones(armature)
        binding = get_stored_bone_map(armature)
        changes = {}
        for human, name in binding.items():
            if human.startswith(source) and name in bones and (opposite := _mirrored_bone(bones, name)):
                changes[target + human[len(source) :]] = opposite.name
        if changes:
            with mapping_transaction(armature):
                for human, name in changes.items():
                    set_bone_binding(armature, human, name)
        self.report(
            {"INFO"}, bpy.app.translations.pgettext_rpt("Mirrored {count} bindings", CONTEXT).format(count=len(changes))
        )


class DOTANIM_OT_clear_slot(_EditableMappingCommand, bpy.types.Operator):
    bl_idname = "dotanim.clear_slot"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}
    bl_label = "DotAnim: Clear Slot"
    bl_description = "Remove the bone binding from the selected Humanoid slot"
    bl_translation_context = CONTEXT
    human_bone: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def run(self, armature, context):
        if self.human_bone not in HUMAN_BONES:
            raise ValueError("Choose a Unity Humanoid slot")
        set_bone_binding(armature, self.human_bone, "")


class DOTANIM_OT_clear_invalid_mappings(_EditableMappingCommand, bpy.types.Operator):
    bl_idname = "dotanim.clear_invalid_mappings"
    bl_label = "DotAnim: Clear Invalid Bindings"
    bl_description = "Remove invalid bone assignments from the active rig’s Humanoid map"
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        get_stored_bone_map(armature)
        settings = rig_options(armature)
        _, invalid = mapping_status(armature, settings.bone_mappings, use_cache=False)
        with mapping_transaction(armature):
            for human in invalid:
                set_bone_binding(armature, human, "")
        self.report(
            {"INFO"},
            bpy.app.translations.pgettext_rpt("Cleared {count} invalid bindings", CONTEXT).format(count=len(invalid)),
        )


class DOTANIM_OT_preview_tpose_snapshot(_MappingCommand, bpy.types.Operator):
    bl_idname = "dotanim.preview_tpose_snapshot"
    bl_label = "DotAnim: Preview T-Pose"
    bl_description = "Preview the custom T-pose on the active rig"
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        count = preview_tpose_snapshot(armature)
        self.report(
            {"INFO"},
            bpy.app.translations.pgettext_rpt("Previewing {count} custom T-pose bones", CONTEXT).format(count=count),
        )


class DOTANIM_MT_mapping_presets(bpy.types.Menu):
    bl_label = "Mapping Presets"
    bl_translation_context = CONTEXT

    def draw(self, context):
        paths = []
        overflow = False
        try:
            directory = preset_directory(create=False)
            with scandir(directory) as entries:
                candidates = 0
                for scanned, entry in enumerate(entries):
                    if scanned >= 4096:
                        overflow = True
                        break
                    if not entry.name.lower().endswith(".json"):
                        continue
                    if candidates == 64:
                        overflow = True
                        break
                    candidates += 1
                    path = directory / entry.name
                    try:
                        if preset_file(path, root=directory.parent, managed_only=True).is_file():
                            paths.append(path)
                    except (OSError, ValueError):
                        continue
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            self.layout.label(text="Could not access the user presets folder.", text_ctxt=CONTEXT, icon="ERROR")
            return
        self.layout.operator_context = "EXEC_DEFAULT"
        for path in sorted(paths, key=lambda path: path.name.casefold()):
            self.layout.operator("dotanim.load_mapping_preset", text=path.stem, translate=False).filepath = str(path)
        if overflow:
            self.layout.label(text="More presets may be available in the file browser", text_ctxt=CONTEXT, icon="INFO")
        elif not paths:
            self.layout.label(text="No mapping presets saved", text_ctxt=CONTEXT)


class DOTANIM_OT_copy_text(bpy.types.Operator):
    bl_idname = "dotanim.copy_text"
    bl_options = {"INTERNAL"}
    bl_label = "DotAnim: Copy Name"
    bl_description = "Copy the selected name to the clipboard"
    bl_translation_context = CONTEXT
    text: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        context.window_manager.clipboard = self.text
        self.report({"INFO"}, "Name copied to the clipboard")
        return {"FINISHED"}


class DOTANIM_OT_copy_diagnostic_info(bpy.types.Operator):
    """Copy a privacy-safe snapshot of the current DotAnim environment."""

    bl_idname = "dotanim.copy_diagnostic_info"
    bl_label = "DotAnim: Copy Diagnostic Info"
    bl_description = "Copy sanitized support information to the clipboard"
    bl_translation_context = CONTEXT

    def execute(self, context: bpy.types.Context) -> set[str]:
        context.window_manager.clipboard = support.diagnostic_markdown(context)
        self.report({"INFO"}, "Diagnostic info copied to the clipboard.")
        return {"FINISHED"}


def load_avatar_mapping(
    operator: bpy.types.Operator,
    armature: bpy.types.Object,
    path: Path,
    *,
    fill_missing: bool = True,
) -> bool:
    if path.suffix.casefold() == ".ht":
        parents = _parent_map(armature)
        template = parse_human_template_file(path, include_unknown=True)
        validate_utf8_strings(template)
        known = {human: name for human, name in template.items() if human in HUMAN_BONES}
        mapping, unresolved = resolve_template_bones(known, parents)
        unresolved.extend((human, name) for human, name in template.items() if human not in known)
        translate = bpy.app.translations.pgettext_rpt
        unmatched = ", ".join(f"{translate(human, CONTEXT)} → {name}" for human, name in unresolved)
        if not mapping:
            operator.report(
                {"ERROR"},
                bpy.app.translations.pgettext_rpt(
                    "No template bones match the active armature ({bindings})", CONTEXT
                ).format(bindings=unmatched or bpy.app.translations.pgettext_rpt("empty", CONTEXT)),
            )
            return False
        missing, hierarchy = validate_bone_map(mapping, parents, parent_map=parents)
        summary = [bpy.app.translations.pgettext_rpt("Mapped {count} bones", CONTEXT).format(count=len(mapping))]
        if unresolved:
            summary.append(
                bpy.app.translations.pgettext_rpt("{count} unmatched: {bindings}", CONTEXT).format(
                    count=len(unresolved),
                    bindings=unmatched,
                )
            )
        if missing:
            summary.append(
                bpy.app.translations.pgettext_rpt("{count} missing required: {bindings}", CONTEXT).format(
                    count=len(missing),
                    bindings=", ".join(translate(bone, CONTEXT) for bone in missing),
                )
            )
        if hierarchy:
            summary.append(
                bpy.app.translations.pgettext_rpt("{count} hierarchy issues: {issues}", CONTEXT).format(
                    count=len(hierarchy),
                    issues=", ".join(
                        issue.message if isinstance(issue, (BoneHierarchyIssue, DuplicateBoneBinding)) else issue
                        for issue in hierarchy
                    ),
                )
            )
        avatar_keys = (AVATAR_DESCRIPTION_KEY, FOOT_LENGTHS_KEY, LEG_STRETCH_KEY, ARM_STRETCH_KEY)
        with mapping_transaction(armature, *avatar_keys):
            set_stored_bone_map(armature, mapping)
            for key in avatar_keys:
                armature.pop(key, None)
            settings = rig_options(armature)
            if settings.calibration_source == "EXTERNAL_AVATAR":
                settings.calibration_source = "AUTO_VIRTUAL"
            operator.report({"WARNING"} if unresolved or missing or hierarchy else {"INFO"}, "; ".join(summary))
        return True
    _apply_avatar_description(
        operator,
        armature,
        parse_human_description_file(path),
        fill_missing=fill_missing,
    )
    return True


def _apply_avatar_description(
    operator: bpy.types.Operator,
    armature: bpy.types.Object,
    description: HumanDescription,
    *,
    fill_missing: bool,
) -> None:
    validate_utf8_strings(description.bone_map)
    validate_utf8_strings(dict.fromkeys(description.limits, ""))
    validate_utf8_strings({name: pose.name for name, pose in description.skeleton.items()})
    validate_utf8_strings(
        {name: pose.parent_name for name, pose in description.skeleton.items() if pose.parent_name is not None}
    )
    parents = _parent_map(armature)
    # Require a metadata binding before filling gaps from the rig's bone names.
    if not any(human in HUMAN_BONES and bone in parents for human, bone in description.bone_map.items()):
        raise ValueError("No Humanoid bindings in the metadata match the active armature")
    deform_bones = {bone.name for bone in _rig_bones(armature) if bone.use_deform} or None
    mapping = auto_map_humanoid_bones(
        parents,
        parent_map=parents,
        human_description=description,
        fill_missing=fill_missing,
        deform_bones=deform_bones,
    )
    if not mapping:
        raise ValueError("No Humanoid bindings in the metadata match the active armature")
    validate_utf8_strings(mapping)
    payload = asdict(description)
    for pose in payload["skeleton"].values():
        if pose["parent_name"] is None:
            del pose["parent_name"]
    properties = {
        AVATAR_DESCRIPTION_KEY: payload,
        LEG_STRETCH_KEY: description.leg_stretch,
        ARM_STRETCH_KEY: description.arm_stretch,
        FOOT_LENGTHS_KEY: {
            human: limit.length
            for human in ("LeftFoot", "RightFoot")
            if (limit := description.limits.get(human)) and limit.length > 0.0
        },
    }
    with mapping_transaction(armature, *properties):
        for key, value in properties.items():
            armature[key] = value
        set_stored_bone_map(armature, mapping)
        settings = rig_options(armature)
        settings.has_translation_dof = description.has_translation_dof
        settings.calibration_source = "EXTERNAL_AVATAR"
        if suspicious := find_suspicious_bindings(mapping):
            bindings = ", ".join(
                f"{bpy.app.translations.pgettext_rpt(human, CONTEXT)} -> {bone}" for human, bone in suspicious
            )
            operator.report(
                {"WARNING"},
                bpy.app.translations.pgettext_rpt("Suspicious Humanoid bindings ({bindings})", CONTEXT).format(
                    bindings=bindings
                ),
            )


class DOTANIM_OT_load_meta_mapping(EditableMappingOperator, _MappingFileOperator, bpy.types.Operator):
    """Load a Humanoid mapping from a Unity template or FBX metadata."""

    bl_idname = "dotanim.load_meta_mapping"
    bl_label = "DotAnim: Load Unity Bone Mapping"
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(
        name="File Path", translation_context=CONTEXT, subtype="FILE_PATH", options={"SKIP_SAVE"}
    )
    filter_glob: bpy.props.StringProperty(default="*.ht;*.meta", options={"HIDDEN", "SKIP_SAVE"})
    fill_missing: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name="Fill Missing Bones",
        default=False,
        description="Also infer bones left unmapped in Unity metadata",
    )

    def _process(self, armature: bpy.types.Object, path: Path) -> bool:
        return load_avatar_mapping(self, armature, path, fill_missing=self.fill_missing)


def _managed_preset_path(path: Path) -> Path:
    resolved = preset_file(path, managed_only=True)
    if not resolved.is_file() or resolved.suffix.casefold() != ".json":
        raise ValueError("Select a JSON mapping preset")
    load_bone_map_preset(resolved)
    return resolved


class DOTANIM_OT_delete_mapping_preset(_PresetFileOperator, bpy.types.Operator):
    """Delete the selected JSON Humanoid mapping preset."""

    bl_idname = "dotanim.delete_mapping_preset"
    bl_label = "DotAnim: Delete Mapping Preset"
    bl_description = __doc__
    bl_translation_context = CONTEXT

    filepath: bpy.props.StringProperty(
        name="File Path", translation_context=CONTEXT, subtype="FILE_PATH", options={"SKIP_SAVE"}
    )
    filter_glob: bpy.props.StringProperty(default="*.json", options={"HIDDEN", "SKIP_SAVE"})
    # File selection calls execute again before the deletion confirmation.
    _selecting = False

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if self.filepath:
            self._picker_binding = picker_binding(context)
            return self._confirm(context)
        self._selecting = True
        return super().invoke(context, event)

    def execute(self, context: bpy.types.Context) -> set[str]:
        if self._selecting:
            self._selecting = False
            return self._confirm(context)
        return super().execute(context)

    def draw(self, context: bpy.types.Context) -> None:
        """Show the exact file selected for deletion."""
        self.layout.label(
            text=bpy.app.translations.pgettext_iface("Delete the preset file {name}?", CONTEXT).format(
                name=Path(self.filepath).name
            ),
            translate=False,
        )
        label_path(self.layout, getattr(self, "_reviewed_path", self.filepath))

    def _confirm(self, context: bpy.types.Context) -> set[str]:
        if not revalidate_picker(self, context):
            return {"CANCELLED"}
        try:
            path = _managed_preset_path(Path(bpy.path.abspath(self.filepath)))
        except (OSError, ValueError) as error:
            record_error("Mapping", error)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.filepath = str(path)
        self._reviewed_path = path
        return context.window_manager.invoke_props_dialog(
            self,
            title="Delete Mapping Preset",
            cancel_default=True,
            text_ctxt=CONTEXT,
        )

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        target = _managed_preset_path(path)
        if getattr(self, "_reviewed_path", target) != target:
            raise ValueError("The preset path changed; select the preset again")
        target.unlink()


class DOTANIM_OT_freeze_tpose_snapshot(_EditableMappingCommand, bpy.types.Operator):
    """Use the currently evaluated pose as the virtual T-pose."""

    bl_idname = "dotanim.freeze_tpose_snapshot"
    bl_label = "DotAnim: Capture T-Pose"
    bl_description = __doc__
    bl_translation_context = CONTEXT

    def run(self, armature: bpy.types.Object, context: bpy.types.Context) -> None:
        ensure_armature_pose(armature)
        settings = rig_options(armature)
        if armature.mode == "EDIT":
            # Edit Mode displays the rest pose and skips evaluating pose matrices.
            save_pose_matrices(settings.tpose_snapshot, armature.data.bones, "matrix_local")
        else:
            context.view_layer.update()
            evaluated = armature.evaluated_get(context.evaluated_depsgraph_get())
            save_pose_matrices(settings.tpose_snapshot, evaluated.pose.bones, "matrix")
        settings.use_tpose_snapshot = True
        self.report(
            {"INFO"},
            bpy.app.translations.pgettext_rpt("Captured {count} bones", CONTEXT).format(
                count=len(settings.tpose_snapshot)
            ),
        )


class DOTANIM_OT_clear_tpose_snapshot(_EditableMappingCommand, bpy.types.Operator):
    """Discard the saved T-pose and resume normal calibration."""

    bl_idname = "dotanim.clear_tpose_snapshot"
    bl_label = "DotAnim: Clear T-Pose"
    bl_description = __doc__
    bl_translation_context = CONTEXT

    def run(self, armature: bpy.types.Object, context: bpy.types.Context) -> None:
        settings = rig_options(armature)
        settings.tpose_snapshot.clear()
        settings.use_tpose_snapshot = False


CLASSES = (
    DOTANIM_OT_capture_bind_scale,
    DOTANIM_OT_clear_bind_scale,
    DOTANIM_OT_initialize_rig,
    DOTANIM_OT_copy_diagnostic_info,
    DOTANIM_OT_auto_map_bones,
    DOTANIM_OT_load_meta_mapping,
    DOTANIM_OT_save_human_template,
    DOTANIM_OT_save_fbx_meta,
    DOTANIM_OT_save_mapping_preset,
    DOTANIM_OT_load_mapping_preset,
    DOTANIM_OT_delete_mapping_preset,
    DOTANIM_OT_clear_mapping,
    DOTANIM_OT_pick_active_bone_for_slot,
    DOTANIM_OT_focus_mapped_bone,
    DOTANIM_OT_mirror_mapping,
    DOTANIM_OT_clear_slot,
    DOTANIM_OT_clear_invalid_mappings,
    DOTANIM_OT_preview_tpose_snapshot,
    DOTANIM_MT_mapping_presets,
    DOTANIM_OT_copy_text,
    DOTANIM_OT_freeze_tpose_snapshot,
    DOTANIM_OT_clear_tpose_snapshot,
)
