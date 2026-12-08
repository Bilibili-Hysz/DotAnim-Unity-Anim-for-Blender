# SPDX-License-Identifier: GPL-3.0-or-later
"""Operators for switching clips and interacting with inspected content."""

from math import ceil, floor, isfinite
from pathlib import Path

import bpy

from ..pipeline import clip_switcher
from ..pipeline.clip_inspector import clear_inspector_cache, inspect_rig_clip, refresh_clip_list_cache
from ..pipeline.clip_metadata import get_source_path
from ..pipeline.source_fidelity import SOURCE_FIDELITY_KEY, clear_source_fidelity
from ..platform.action_io import action_frame_range, active_action_slot, other_action_users, set_shapekey_curves_mute
from ..platform.backup_store import has_backup
from ..platform.i18n_catalog import CONTEXT
from ..platform.lifecycle import bump_cache_revision, mark_action_dirty, refresh_action_sync_status
from ..platform.rig_inspector import inspect_armature
from .common import (
    activate_object, active_armature, focus_rig_bone, format_report, rig_action, scene_fps, set_scene_frame_range,
)
from .preferences import prepare_rig


class _ClipCommand:
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return active_armature(context) is not None

    def execute(self, context):
        try:
            self.run(context, prepare_rig(active_armature(context)))
        except (OSError, ValueError, OverflowError, RuntimeError) as error:
            self.report({'WARNING'}, format_report(error))
            return {'CANCELLED'}
        return {'FINISHED'}


def _named_action(name, rig):
    action = bpy.data.actions.get(name) if name else rig_action(rig)
    if action is None:
        raise ValueError('Choose an existing Action')
    return action


def _mesh_keys(context, name):
    mesh = context.view_layer.objects.get(name)
    if mesh is None or mesh.type != 'MESH' or mesh.data.shape_keys is None:
        raise ValueError('The mesh has no ShapeKeys in this view layer')
    return mesh, mesh.data.shape_keys


class DOTANIM_OT_switch_clip(_ClipCommand, bpy.types.Operator):
    bl_idname = 'dotanim.switch_clip'
    bl_label = 'DotAnim: Switch Clip'
    action_name: bpy.props.StringProperty(options={'SKIP_SAVE'})
    sync_scene_range: bpy.props.BoolProperty(name='Sync Scene Range', translation_context=CONTEXT,
                                            default=False, options={'SKIP_SAVE'})

    def run(self, context, rig):
        action = _named_action(self.action_name, rig)
        clip_switcher.switch_rig_action(rig, action, scene=context.scene,
                                        sync_scene_range=self.sync_scene_range)
        inspect_rig_clip(rig, action, scene_fps=scene_fps(context.scene))


class DOTANIM_OT_refresh_clip_summary(_ClipCommand, bpy.types.Operator):
    bl_idname = 'dotanim.refresh_clip_summary'
    bl_label = 'Refresh Clip Summary'
    bl_description = 'Rescan the active clip after editing curves in Blender'
    bl_options = {'UNDO'}

    def run(self, context, rig):
        action = rig_action(rig)
        slot = active_action_slot(rig)
        if action is not None:
            refresh_action_sync_status(action, slot)
        bump_cache_revision()
        clear_inspector_cache()
        if action is not None:
            inspect_rig_clip(rig, action, scene_fps=scene_fps(context.scene))
            if (source_path := get_source_path(action, slot)) is not None:
                has_backup(source_path)
        refresh_clip_list_cache(rig)


class DOTANIM_OT_clear_source_snapshot(_ClipCommand, bpy.types.Operator):
    bl_idname = 'dotanim.clear_source_snapshot'
    bl_label = 'DotAnim: Clear Source Snapshot'
    bl_description = 'Discard the saved original keyframe snapshot and export directly from Blender curves'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        rig = active_armature(context)
        action = rig_action(rig)
        if action is None:
            return False
        slot = active_action_slot(rig)
        if slot is None and hasattr(action, 'slots'):
            cls.poll_message_set(bpy.app.translations.pgettext_iface('Select an Action slot', CONTEXT))
            return False
        return SOURCE_FIDELITY_KEY in action

    def run(self, context, rig):
        action, slot = _named_action('', rig), active_action_slot(rig)
        if not clear_source_fidelity(action, slot):
            raise ValueError('Select an Action slot')
        mark_action_dirty(action, slot)
        bump_cache_revision()
        clear_inspector_cache()
        inspect_rig_clip(rig, action, scene_fps=scene_fps(context.scene))
        self.report({'INFO'}, bpy.app.translations.pgettext_rpt('Cleared source snapshot; export will solve directly from Blender curves', CONTEXT))


class DOTANIM_OT_delete_clip(_ClipCommand, bpy.types.Operator):
    bl_idname = 'dotanim.delete_clip'
    bl_label = 'DotAnim: Delete Clip'
    action_name: bpy.props.StringProperty(options={'SKIP_SAVE'})
    delete_for_all_users: bpy.props.BoolProperty(name='Delete from all objects', translation_context=CONTEXT,
                                               default=False, options={'SKIP_SAVE'})
    _other_users: tuple[str, ...] = ()

    def invoke(self, context, event):
        try:
            rig = prepare_rig(active_armature(context))
            action = _named_action(self.action_name, rig)
            self._other_users = tuple(other_action_users(action, rig, inspect_armature(rig).meshes.values()))
            self.action_name = action.name
        except ValueError as error:
            self.report({'WARNING'}, format_report(error))
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self, title='Delete Clip', cancel_default=True,
                                                         text_ctxt=CONTEXT)

    def draw(self, context):
        users = self._other_users
        if users:
            self.layout.label(text=bpy.app.translations.pgettext_iface('Remove the Action {name} from this rig?', CONTEXT).format(name=self.action_name),
                              translate=False)
            names = ', '.join(users[:3])
            if len(users) > 3:
                names += f' +{len(users) - 3}'
            row = self.layout.row()
            row.alert = True
            row.label(text=bpy.app.translations.pgettext_iface('Action also used by {names}', CONTEXT).format(names=names), icon='ERROR', translate=False)
            self.layout.prop(self, 'delete_for_all_users')
        else:
            self.layout.label(text=bpy.app.translations.pgettext_iface('Delete the Action {name}?', CONTEXT).format(name=self.action_name), translate=False)

    def run(self, context, rig):
        clip_switcher.delete_rig_action(rig, _named_action(self.action_name, rig),
                                        force_remove_shared=self.delete_for_all_users)


class DOTANIM_OT_sync_scene_range(_ClipCommand, bpy.types.Operator):
    bl_idname = 'dotanim.sync_scene_range'
    bl_label = 'DotAnim: Sync Scene Range'

    def run(self, context, rig):
        bounds = action_frame_range(_named_action('', rig), object_slot=active_action_slot(rig))
        if bounds is None:
            raise ValueError('The Action has no frame range')
        set_scene_frame_range(context.scene, floor(bounds[0]), ceil(bounds[1]))


class DOTANIM_OT_toggle_clip_fake_user(_ClipCommand, bpy.types.Operator):
    bl_idname = 'dotanim.toggle_clip_fake_user'
    bl_label = 'DotAnim: Toggle Fake User'
    bl_description = 'Keep the Action in the blend file even if no object uses it'
    action_name: bpy.props.StringProperty(options={'SKIP_SAVE'})

    def run(self, context, rig):
        action = _named_action(self.action_name, rig)
        action.use_fake_user = not action.use_fake_user


class DOTANIM_OT_toggle_shapekey_mute(_ClipCommand, bpy.types.Operator):
    bl_idname = 'dotanim.toggle_shapekey_mute'
    bl_label = 'DotAnim: Mute ShapeKey Animation'
    mesh_name: bpy.props.StringProperty(options={'SKIP_SAVE'})
    key_name: bpy.props.StringProperty(default='', options={'SKIP_SAVE'})
    mute: bpy.props.BoolProperty(name='Mute', translation_context=CONTEXT, options={'SKIP_SAVE'})

    def run(self, context, rig):
        _, keys = _mesh_keys(context, self.mesh_name)
        action = _named_action('', rig)
        if set_shapekey_curves_mute(action, keys, key_name=self.key_name or None, mute=self.mute):
            mark_action_dirty(action, active_action_slot(rig))
            bump_cache_revision()
            context.view_layer.update()
            inspect_rig_clip(rig, action, scene_fps=scene_fps(context.scene))


class DOTANIM_OT_focus_shapekey(_ClipCommand, bpy.types.Operator):
    bl_idname = 'dotanim.focus_shapekey'
    bl_label = 'DotAnim: Focus ShapeKey'
    mesh_name: bpy.props.StringProperty(options={'SKIP_SAVE'})
    key_name: bpy.props.StringProperty(options={'SKIP_SAVE'})

    def run(self, context, rig):
        mesh, keys = _mesh_keys(context, self.mesh_name)
        index = keys.key_blocks.find(self.key_name)
        if index < 0:
            raise ValueError('The ShapeKey no longer exists')
        activate_object(context, mesh)
        mesh.active_shape_key_index = index


class DOTANIM_OT_focus_animated_bone(_ClipCommand, bpy.types.Operator):
    bl_idname = 'dotanim.focus_animated_bone'
    bl_label = 'DotAnim: Focus Animated Bone'
    bone_name: bpy.props.StringProperty(options={'SKIP_SAVE'})

    def run(self, context, rig):
        focus_rig_bone(context, rig, self.bone_name)


class DOTANIM_OT_jump_to_event_frame(_ClipCommand, bpy.types.Operator):
    bl_idname = 'dotanim.jump_to_event_frame'
    bl_label = 'DotAnim: Jump to Event Frame'
    frame: bpy.props.FloatProperty(name='Frame', translation_context=CONTEXT, options={'SKIP_SAVE'})

    def run(self, context, rig):
        if not isfinite(self.frame):
            raise ValueError('Choose a finite event frame')
        whole = floor(self.frame)
        subframe = self.frame - whole
        if subframe >= 1.0:
            whole += 1
            subframe = 0.0
        context.scene.frame_set(whole, subframe=subframe)


class DOTANIM_OT_reset_neutral_pose(_ClipCommand, bpy.types.Operator):
    bl_idname = 'dotanim.reset_neutral_pose'
    bl_label = 'DotAnim: Reset Neutral Pose'

    def run(self, context, rig):
        clip_switcher.reset_rig_neutral(rig)


class DOTANIM_OT_reveal_clip_folder(_ClipCommand, bpy.types.Operator):
    bl_idname = 'dotanim.reveal_clip_folder'
    bl_label = 'DotAnim: Open Clip Folder'
    bl_options = set()
    directory: bpy.props.StringProperty(subtype='DIR_PATH', options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return True

    def run(self, context, rig):
        if self.directory:
            folder = Path(bpy.path.abspath(self.directory))
        else:
            target = get_source_path(_named_action('', rig), active_action_slot(rig))
            folder = target.parent if target is not None else None
        if folder is None or not folder.is_dir():
            raise ValueError('The clip folder is unavailable')
        if bpy.ops.wm.path_open(filepath=str(folder)) != {'FINISHED'}:
            raise ValueError('Could not open the clip folder')


CLASSES = (
    DOTANIM_OT_refresh_clip_summary,
    DOTANIM_OT_clear_source_snapshot,
    DOTANIM_OT_switch_clip,
    DOTANIM_OT_delete_clip,
    DOTANIM_OT_sync_scene_range,
    DOTANIM_OT_toggle_clip_fake_user,
    DOTANIM_OT_toggle_shapekey_mute,
    DOTANIM_OT_focus_shapekey,
    DOTANIM_OT_focus_animated_bone,
    DOTANIM_OT_jump_to_event_frame,
    DOTANIM_OT_reset_neutral_pose,
    DOTANIM_OT_reveal_clip_folder,
)
