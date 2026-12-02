# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit Humanoid bindings, calibration snapshots, and mapping presets."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import re

import bpy

from ..core.humanoid import (
    HUMAN_BONES,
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
from ..core.i18n_catalog import Message
from . import support
from ._file_browser import _FilePicker, _SaveFilePicker
from ._ui_common import active_armature as _active_armature
from ._ui_common import active_bone, selection_bone
from .humanoid_io import _AVATAR_DESCRIPTION, _FOOT_LENGTHS, _stored_avatar_description
from .i18n import CONTEXT, t, tr
from .namespace import DISPLAY_NAME, OPERATOR_PREFIX, rig_options
from .presets import preset_directory
from .rig_inspector import save_pose_matrices
from ..core.humanoid.bone_mapper import BoneHierarchyIssue
from .rig_profile import get_stored_bone_map, set_bone_binding, set_stored_bone_map
from .support import record_error


class _MappingOperator:
    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_armature(context) is not None


class _MappingCommand(_MappingOperator):
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            self.run(_active_armature(context), context)
        except (ValueError, RuntimeError) as error:
            record_error('Mapping', error)
            self.report({'WARNING'}, tr(error))
            return {'CANCELLED'}
        return {'FINISHED'}


def _parent_map(armature: bpy.types.Object) -> dict[str, str | None]:
    return {bone.name: bone.parent.name if bone.parent else None for bone in armature.data.bones}


def mapping_states(
    rig: bpy.types.Object,
    rows: bpy.types.bpy_prop_collection,
) -> dict[str, str]:
    """Validate the list against the rig's current bone names and hierarchy."""
    bones = rig.data.edit_bones if rig.mode == 'EDIT' else rig.data.bones
    parents = {bone.name: bone.parent.name if bone.parent else None for bone in bones}
    mapping = {row.human_bone: row.rig_bone for row in rows if row.rig_bone in parents}
    _, hierarchy = validate_bone_map(mapping, parents, parent_map=parents)
    invalid = {issue.human_bone for issue in hierarchy if isinstance(issue, BoneHierarchyIssue)}
    counts = Counter(mapping.values())
    states = {}
    for row in rows:
        name = row.rig_bone
        if not name:
            state = 'MISSING'
        elif name not in parents or counts[name] > 1 or row.human_bone in invalid:
            state = 'INVALID'
        else:
            state = 'MAPPED'
        states[row.human_bone] = state
    return states


class DOTANIM_OT_auto_map_bones(_MappingOperator, bpy.types.Operator):
    """Map Humanoid bones by name and hierarchy."""

    bl_idname = f"{OPERATOR_PREFIX}.auto_map_bones"
    bl_label = "Auto-Map Bones"
    bl_description = 'Map Humanoid bones by name and hierarchy.'
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Replace the rig's mapping with inferred bindings."""
        armature = _active_armature(context)
        parents = _parent_map(armature)
        deform_bones = {bone.name for bone in armature.data.bones if bone.use_deform} or None
        mapping = auto_map_humanoid_bones(parents, parent_map=parents, deform_bones=deform_bones)
        set_stored_bone_map(armature, mapping)
        self.report({'INFO'}, tr('Mapped {count} Humanoid bones', count=len(mapping)))
        return {'FINISHED'}


class _MappingFileOperator(_FilePicker, _MappingOperator):
    def execute(self, context: bpy.types.Context) -> set[str]:
        if not self.filepath:
            self.report({'WARNING'}, tr("Select a mapping file"))
            return {'CANCELLED'}
        try:
            self._process(_active_armature(context), Path(bpy.path.abspath(self.filepath)))
        except (OSError, ValueError, KeyError) as error:
            record_error('Mapping', error)
            self.report({'ERROR'}, tr(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class DOTANIM_OT_save_human_template(_SaveFilePicker, _MappingFileOperator, bpy.types.Operator):
    """Write the active rig's mapping as a Unity HumanTemplate."""

    bl_idname = f'{OPERATOR_PREFIX}.save_human_template'
    bl_label = 'Save Unity Template (.ht)'
    bl_description = "Write the active rig's mapping as a Unity HumanTemplate."
    bl_translation_context = CONTEXT
    filename_ext = '.ht'

    filepath: bpy.props.StringProperty(
        translation_context=CONTEXT, name='filepath', subtype='FILE_PATH', options={'SKIP_SAVE'}
    )
    filter_glob: bpy.props.StringProperty(default='*.ht', options={'HIDDEN'})

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        target = Path(self._save_filepath(str(path)))
        write_human_template_file(get_stored_bone_map(armature), target, target.stem)


class DOTANIM_OT_save_fbx_meta(_SaveFilePicker, _MappingFileOperator, bpy.types.Operator):
    """Write the active rig's mapping as Unity FBX metadata."""

    bl_idname = f'{OPERATOR_PREFIX}.save_fbx_meta'
    bl_label = 'Save FBX Metadata (.fbx.meta)'
    bl_description = 'Write the active rig’s Humanoid mapping as Unity FBX metadata.'
    bl_translation_context = CONTEXT
    filename_ext = '.fbx.meta'

    filepath: bpy.props.StringProperty(
        translation_context=CONTEXT, name='filepath', subtype='FILE_PATH', options={'SKIP_SAVE'}
    )
    filter_glob: bpy.props.StringProperty(default='*.fbx.meta', options={'HIDDEN'})

    def _save_filepath(self, filepath: str) -> str:
        if filepath.casefold().endswith('.meta'):
            filepath = filepath[:-len('.meta')]
        return bpy.path.ensure_ext(filepath, '.fbx') + '.meta'

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        write_fbx_meta_file(
            get_stored_bone_map(armature),
            self._save_filepath(str(path)),
            description=_stored_avatar_description(armature),
            has_translation_dof=rig_options(armature).has_translation_dof,
        )


class _PresetFileOperator(_MappingFileOperator):
    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if not self.filepath:
            try:
                directory = preset_directory()
            except OSError as error:
                record_error('Mapping', error)
                self.report({'ERROR'}, t('Could not access the user presets folder.'))
                return {'CANCELLED'}
            self.filepath = str(directory) + '/'
            context.window_manager.fileselect_add(self)
            return {'RUNNING_MODAL'}
        return super().invoke(context, event)


class DOTANIM_OT_save_mapping_preset(_SaveFilePicker, _PresetFileOperator, bpy.types.Operator):
    """Save the active rig's Humanoid mapping as JSON."""

    bl_idname = f"{OPERATOR_PREFIX}.save_mapping_preset"
    bl_label = "Save Mapping Preset"
    bl_description = "Save the active rig's Humanoid mapping as JSON."
    bl_translation_context = CONTEXT
    filename_ext = '.json'

    filepath: bpy.props.StringProperty(
        translation_context=CONTEXT, name='filepath', subtype='FILE_PATH', options={'SKIP_SAVE'}
    )
    filter_glob: bpy.props.StringProperty(default="*.json", options={'HIDDEN'})

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        save_bone_map_preset(
            get_stored_bone_map(armature),
            self._save_filepath(str(path)),
            rig_name=armature.name,
        )


class DOTANIM_OT_load_mapping_preset(_PresetFileOperator, bpy.types.Operator):
    """Load a JSON Humanoid mapping preset into the active rig."""

    bl_idname = f"{OPERATOR_PREFIX}.load_mapping_preset"
    bl_label = "Load Mapping Preset"
    bl_description = 'Load a JSON Humanoid mapping preset into the active rig.'
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(
        translation_context=CONTEXT, name='filepath', subtype='FILE_PATH', options={'SKIP_SAVE'}
    )
    filter_glob: bpy.props.StringProperty(default="*.json", options={'HIDDEN'})

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        set_stored_bone_map(armature, load_bone_map_preset(path))


class DOTANIM_OT_clear_mapping(_MappingOperator, bpy.types.Operator):
    """Clear the active armature's bindings, leaving editable rows."""

    bl_idname = f"{OPERATOR_PREFIX}.clear_mapping"
    bl_label = "Clear Mapping"
    bl_description = "Clear the active armature's bindings, leaving editable rows."
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Reset the mapping on the active armature."""
        set_stored_bone_map(_active_armature(context), {})
        return {'FINISHED'}


_SIDE_TOKEN = re.compile(
    r'(?i)(?:[._-]([lr])(?=$|[._-])|^(left|right)|(?<!^)(left|right)(?=$|[._-]))'
)
_OTHER_SIDE = {'l': 'r', 'r': 'l', 'left': 'right', 'right': 'left'}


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


class DOTANIM_OT_pick_active_bone_for_slot(_MappingCommand, bpy.types.Operator):
    """Bind the active bone, or its opposite-side counterpart with Shift."""

    bl_idname = f'{OPERATOR_PREFIX}.pick_active_bone_for_slot'
    bl_label = 'Pick Active Bone'
    bl_description = 'Bind the active bone, or its opposite-side counterpart with Shift.'
    bl_translation_context = CONTEXT
    human_bone: bpy.props.StringProperty(translation_context=CONTEXT, name='human_bone')
    mirror: bpy.props.BoolProperty(translation_context=CONTEXT, name='Use Mirrored Bone')

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.shift:
            self.mirror = True
        return self.execute(context)

    def run(self, armature: bpy.types.Object, context: bpy.types.Context) -> None:
        if self.human_bone not in HUMAN_BONES:
            raise ValueError('Choose a Unity Humanoid slot')
        bone = active_bone(armature)
        if bone is None:
            raise ValueError('Select an active rig bone first')
        if self.mirror:
            bones = armature.data.edit_bones if armature.mode == 'EDIT' else armature.pose.bones
            bone = _mirrored_bone(bones, bone.name)
            if bone is None:
                raise ValueError('The active bone has no mirrored counterpart')
        set_bone_binding(armature, self.human_bone, bone.name)


class DOTANIM_OT_focus_mapped_bone(_MappingCommand, bpy.types.Operator):
    """Reveal and select the mapped bone in Pose or Edit Mode."""

    bl_idname = f'{OPERATOR_PREFIX}.focus_mapped_bone'
    bl_label = 'Select Mapped Bone'
    bl_description = 'Reveal and select the mapped bone in Pose or Edit Mode.'
    bl_translation_context = CONTEXT
    human_bone: bpy.props.StringProperty(translation_context=CONTEXT, name='human_bone')

    def run(self, armature: bpy.types.Object, context: bpy.types.Context) -> None:
        if armature.mode not in {'POSE', 'EDIT'}:
            raise ValueError('Enter Pose or Edit Mode to select a mapped bone')
        name = get_stored_bone_map(armature).get(self.human_bone, '')
        edit = armature.mode == 'EDIT'
        bones = armature.data.edit_bones if edit else armature.pose.bones
        bone = bones.get(name)
        if bone is None:
            raise ValueError('This slot has no existing rig bone')
        data_bone = bone if edit else bone.bone
        for collection in data_bone.collections:
            parent = collection
            while parent:
                parent.is_visible = True
                parent = parent.parent
            if not collection.is_visible_effectively:
                collection.is_solo = True
        data_bone.hide = False
        selection_bone(bone).select = True
        if edit:
            bone.select_head = bone.select_tail = True
            bones.active = bone
        else:
            armature.data.bones.active = data_bone


class DOTANIM_OT_copy_diagnostic_info(bpy.types.Operator):
    """Copy a privacy-safe snapshot of the current DotAnim environment."""

    bl_idname = f'{OPERATOR_PREFIX}.copy_diagnostic_info'
    bl_label = 'Copy Diagnostic Info'
    bl_description = 'Copy sanitized support information to the clipboard'
    bl_translation_context = CONTEXT

    def execute(self, context: bpy.types.Context) -> set[str]:
        context.window_manager.clipboard = support.diagnostic_markdown(context)
        self.report({'INFO'}, t('Diagnostic info copied to the clipboard.'))
        return {'FINISHED'}


def _load_avatar_mapping(
    operator: bpy.types.Operator,
    armature: bpy.types.Object,
    path: Path,
    *,
    fill_missing: bool = True,
) -> None:
    if path.suffix.casefold() == '.ht':
        parents = _parent_map(armature)
        template = parse_human_template_file(path, include_unknown=True)
        known = {human: name for human, name in template.items() if human in HUMAN_BONES}
        mapping, unresolved = resolve_template_bones(known, parents)
        unresolved.extend((human, name) for human, name in template.items() if human not in known)
        unmatched = ', '.join(f'{t(human)} → {name}' for human, name in unresolved)
        if not mapping:
            raise ValueError(
                Message('No template bones match the active armature ({bindings})', bindings=unmatched or 'empty')
            )
        missing, hierarchy = validate_bone_map(mapping, parents, parent_map=parents)
        set_stored_bone_map(armature, mapping)
        summary = [tr('Mapped {count} bones', count=len(mapping))]
        if unresolved:
            summary.append(
                tr(
                    '{count} unmatched: {bindings}',
                    count=len(unresolved),
                    bindings=unmatched,
                )
            )
        if missing:
            summary.append(
                tr(
                    '{count} missing required: {bindings}',
                    count=len(missing),
                    bindings=', '.join(map(t, missing)),
                )
            )
        if hierarchy:
            summary.append(
                tr(
                    '{count} hierarchy issues: {issues}',
                    count=len(hierarchy),
                    issues=', '.join(map(tr, hierarchy)),
                )
            )
        if _AVATAR_DESCRIPTION in armature:
            del armature[_AVATAR_DESCRIPTION]
        rig_options(armature).calibration_source = 'EXTERNAL_AVATAR'
        operator.report(
            {'WARNING'} if unresolved or missing or hierarchy else {'INFO'}, '; '.join(summary)
        )
        return
    _apply_avatar_description(
        operator,
        armature,
        parse_human_description_file(path),
        fill_missing=fill_missing,
    )


def _apply_avatar_description(
    operator: bpy.types.Operator,
    armature: bpy.types.Object,
    description: HumanDescription,
    *,
    fill_missing: bool,
) -> None:
    parents = _parent_map(armature)
    if not parents.keys() & description.bone_map.values():
        raise ValueError("No Humanoid bindings in the metadata match the active armature")
    deform_bones = {bone.name for bone in armature.data.bones if bone.use_deform} or None
    mapping = auto_map_humanoid_bones(
        parents,
        parent_map=parents,
        human_description=description,
        fill_missing=fill_missing,
        deform_bones=deform_bones,
    )
    set_stored_bone_map(armature, mapping)
    rig_options(armature).has_translation_dof = description.has_translation_dof
    armature['unity_anim_leg_stretch'] = description.leg_stretch
    armature['unity_anim_arm_stretch'] = description.arm_stretch
    armature[_FOOT_LENGTHS] = {
        human: limit.length
        for human in ('LeftFoot', 'RightFoot')
        if (limit := description.limits.get(human)) and limit.length > 0.0
    }
    payload = asdict(description)
    for pose in payload['skeleton'].values():
        if pose['parent_name'] is None:
            del pose['parent_name']
    armature[_AVATAR_DESCRIPTION] = payload
    rig_options(armature).calibration_source = 'EXTERNAL_AVATAR'
    if suspicious := find_suspicious_bindings(mapping):
        bindings = ', '.join(f'{t(human)} -> {bone}' for human, bone in suspicious)
        operator.report(
            {'WARNING'}, tr('Suspicious Humanoid bindings ({bindings})', bindings=bindings)
        )


class DOTANIM_OT_load_meta_mapping(_MappingFileOperator, bpy.types.Operator):
    """Load a Humanoid mapping from a Unity template or FBX metadata."""

    bl_idname = f'{OPERATOR_PREFIX}.load_meta_mapping'
    bl_label = 'Load Unity Bone Mapping'
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: bpy.props.StringProperty(default='*.ht;*.meta', options={'HIDDEN'})
    fill_missing: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name='Fill Missing Bones',
        default=False,
        description='Also infer bones left unmapped in Unity metadata',
    )

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        _load_avatar_mapping(self, armature, path, fill_missing=self.fill_missing)


def _managed_preset_path(path: Path) -> Path:
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(preset_directory().resolve()):
        raise ValueError(Message(
            'Only files in the {name} user presets folder can be deleted', name=DISPLAY_NAME,
        ))
    if not resolved.is_file() or resolved.suffix.casefold() != '.json':
        raise ValueError(Message('Select a JSON mapping preset'))
    load_bone_map_preset(resolved)
    return resolved


class DOTANIM_OT_delete_mapping_preset(_PresetFileOperator, bpy.types.Operator):
    """Delete the selected JSON Humanoid mapping preset."""

    bl_idname = f'{OPERATOR_PREFIX}.delete_mapping_preset'
    bl_label = 'Delete Mapping Preset'
    bl_description = __doc__
    bl_translation_context = CONTEXT

    filepath: bpy.props.StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: bpy.props.StringProperty(default='*.json', options={'HIDDEN'})
    _selecting = False

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if self.filepath:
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
        self.layout.label(text=tr('Delete the preset file {name}?', name=Path(self.filepath).name),
                          translate=False)

    def _confirm(self, context: bpy.types.Context) -> set[str]:
        try:
            path = _managed_preset_path(Path(bpy.path.abspath(self.filepath)))
        except (OSError, ValueError) as error:
            record_error('Mapping', error)
            self.report({'ERROR'}, tr(error))
            return {'CANCELLED'}
        self.filepath = str(path)
        return context.window_manager.invoke_props_dialog(
            self, title=t('Delete Mapping Preset'), cancel_default=True, translate=False,
        )

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        _managed_preset_path(path).unlink()


class DOTANIM_OT_freeze_tpose_snapshot(_MappingCommand, bpy.types.Operator):
    """Use the currently evaluated pose as the virtual T-pose."""

    bl_idname = f'{OPERATOR_PREFIX}.freeze_tpose_snapshot'
    bl_label = 'Freeze Snapshot'
    bl_description = __doc__
    bl_translation_context = CONTEXT

    def run(self, armature: bpy.types.Object, context: bpy.types.Context) -> None:
        context.view_layer.update()
        evaluated = armature.evaluated_get(context.evaluated_depsgraph_get())
        settings = rig_options(armature)
        save_pose_matrices(settings.tpose_snapshot, evaluated.pose.bones, 'matrix')
        settings.use_tpose_snapshot = True
        self.report({'INFO'}, tr('Captured {count} bones', count=len(settings.tpose_snapshot)))


class DOTANIM_OT_clear_tpose_snapshot(_MappingCommand, bpy.types.Operator):
    """Discard the saved T-pose and resume normal calibration."""

    bl_idname = f'{OPERATOR_PREFIX}.clear_tpose_snapshot'
    bl_label = 'Clear Snapshot'
    bl_description = __doc__
    bl_translation_context = CONTEXT

    def run(self, armature: bpy.types.Object, context: bpy.types.Context) -> None:
        settings = rig_options(armature)
        settings.tpose_snapshot.clear()
        settings.use_tpose_snapshot = False


def draw_support_links(layout: bpy.types.UILayout) -> None:
    """Link to the online manual and the issue tracker."""
    repository = 'https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender'
    row = layout.row(align=True)
    row.operator(
        'wm.url_open', text=t('Online Manual'), translate=False
    ).url = f'{repository}#readme'
    row.operator(
        'wm.url_open', text=t('Report a Bug'), translate=False
    ).url = f'{repository}/issues/new'


CLASSES = (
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
    DOTANIM_OT_freeze_tpose_snapshot,
    DOTANIM_OT_clear_tpose_snapshot,
)
