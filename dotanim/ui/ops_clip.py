# SPDX-License-Identifier: GPL-3.0-or-later
"""Operators for switching clips and interacting with inspected content."""

from math import ceil, floor, isfinite

import bpy

from ..pipeline import clip_switcher
from ..pipeline.clip_inspector import (
    clear_inspector_cache,
    inspect_rig_clip,
    refresh_clip_list_cache,
)
from ..pipeline.clip_metadata import get_source_path
from ..pipeline.source_fidelity import SOURCE_FIDELITY_KEY, clear_source_fidelity
from ..platform.action_io import (
    action_frame_range,
    active_action_slot,
    rig_key_action_slots,
    set_shapekey_curves_mute,
)
from ..platform.backup_store import has_backup
from ..platform.i18n_catalog import CONTEXT
from ..platform.rig_inspector import inspect_anim_target, inspect_armature
from ..platform.session_state import bump_cache_revision, mark_action_dirty
from ..state.session_notice import clear_notice, get_notice
from .common import (
    activate_object,
    active_anim_target,
    active_armature,
    active_clip_binding,
    focus_rig_bone,
    live_facial_action,
    rig_action,
    scene_fps,
    set_scene_frame_range,
)
from .file_browser import picker_binding
from .preferences import prepare_rig


class _ClipCommand:
    bl_translation_context = CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if active_anim_target(context) is None:
            cls.poll_message_set("Select an animation target")
            return False
        return True

    def execute(self, context):
        try:
            self.run(context, prepare_rig(active_anim_target(context)))
        except (AttributeError, OSError, ValueError, OverflowError, RuntimeError) as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class _ClipRowCommand(_ClipCommand):
    action_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    action_uid: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    rig_uid: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def row_action(self, rig):
        uid = getattr(self, "action_uid", "")
        rig_uid = getattr(self, "rig_uid", "")
        if rig_uid and rig_uid != str(rig.session_uid):
            raise ValueError("The target changed. Select the clip again.")
        if uid:
            action = next((item for item in bpy.data.actions if str(item.session_uid) == uid), None)
            if action is None:
                raise ValueError("Choose an existing Action")
            return action
        return _named_action(self.action_name, rig)


def _named_action(name, rig):
    if name:
        matches = [item for item in bpy.data.actions if item.name == name]
        action = matches[0] if len(matches) == 1 else None
    else:
        action = rig_action(rig)
    if action is None:
        raise ValueError("Choose an existing Action")
    return action


def _mesh_keys(context, name):
    mesh = context.view_layer.objects.get(name)
    if mesh is None or mesh.type != "MESH" or mesh.data.shape_keys is None:
        raise ValueError("The mesh has no ShapeKeys in this view layer")
    return mesh, mesh.data.shape_keys


class DOTANIM_OT_switch_clip(_ClipRowCommand, bpy.types.Operator):
    bl_idname = "dotanim.switch_clip"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}
    bl_label = "DotAnim: Switch Clip"
    bl_description = "Assign the selected Action to the active object"
    sync_scene_range: bpy.props.BoolProperty(
        name="Sync Scene Range", translation_context=CONTEXT, default=False, options={"SKIP_SAVE"}
    )

    def run(self, context, rig):
        action = self.row_action(rig)
        clip_switcher.switch_rig_action(rig, action, scene=context.scene, sync_scene_range=self.sync_scene_range)
        inspect_rig_clip(rig, action, scene_fps=scene_fps(context.scene))


class DOTANIM_OT_refresh_clip_summary(_ClipCommand, bpy.types.Operator):
    bl_idname = "dotanim.refresh_clip_summary"
    bl_label = "Refresh Clip Summary"
    bl_description = "Rescan the active clip after editing curves in Blender"
    bl_options = set()

    def execute(self, context):
        rig = active_anim_target(context)
        bump_cache_revision()
        clear_inspector_cache()
        refresh_clip_list_cache(rig, scene=context.scene)
        action, slot = active_clip_binding(context, rig)
        if action is not None:
            inspect_rig_clip(rig, action, scene_fps=scene_fps(context.scene), force=True)
            if (source_path := get_source_path(action, slot)) is not None:
                has_backup(source_path)
        return {"FINISHED"}


def _snapshot_binding(context, rig):
    action, slot = active_clip_binding(context, rig)
    # Combined facial exports use action-wide metadata even with a single KEY slot.
    if slot is None and action is not None and len(getattr(action, "slots", ())) == 1:
        if action.slots[0].target_id_type == "KEY":
            slot = action.slots[0]
    return action, slot


class DOTANIM_OT_clear_source_snapshot(_ClipCommand, bpy.types.Operator):
    bl_idname = "dotanim.clear_source_snapshot"
    bl_label = "DotAnim: Clear Original .anim Passthrough (1:1)"
    bl_description = "Discard the original keyframes and export directly from Blender curves"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if not super().poll(context):
            return False
        rig = active_anim_target(context)
        action, slot = _snapshot_binding(context, rig)
        if action is None:
            cls.poll_message_set("Assign an Action to the target")
            return False
        if not action.is_editable:
            cls.poll_message_set("The Action is not editable")
            return False
        if slot is None and hasattr(action, "slots"):
            cls.poll_message_set("Select an Action slot")
            return False
        if SOURCE_FIDELITY_KEY not in action:
            cls.poll_message_set("The Action has no original .anim data")
            return False
        return True

    def run(self, context, rig):
        action, slot = _snapshot_binding(context, rig)
        if action is None:
            raise ValueError("Assign an Action to the target")
        if not action.is_editable:
            raise ValueError("The Action is not editable")
        if not clear_source_fidelity(action, slot):
            raise ValueError("Select an Action slot")
        mark_action_dirty(action, slot)
        bump_cache_revision()
        clear_inspector_cache()
        refresh_clip_list_cache(rig, scene=context.scene)
        inspect_rig_clip(rig, action, scene_fps=scene_fps(context.scene))
        notice = get_notice()
        if notice and "CLEAR_SNAPSHOT" in notice.actions and notice.binding == picker_binding(context):
            clear_notice()
        self.report({"INFO"}, "Passthrough cleared. Export will use Blender curves")


class DOTANIM_OT_delete_clip(_ClipRowCommand, bpy.types.Operator):
    bl_idname = "dotanim.delete_clip"
    bl_label = "DotAnim: Delete Clip"
    bl_description = "Remove the selected Action from the active rig or delete it for all users"
    delete_for_all_users: bpy.props.BoolProperty(
        name="Delete from all objects", translation_context=CONTEXT, default=False, options={"SKIP_SAVE"}
    )
    _other_users: tuple[str, ...] = ()

    def invoke(self, context, event):
        try:
            rig = prepare_rig(active_anim_target(context))
            action = self.row_action(rig)
            scene = getattr(context, "scene", None)
            meshes = inspect_anim_target(rig, scene=scene).meshes.values()
            self._other_users = clip_switcher.other_clip_users(action, rig, meshes, scene=scene)
            self.action_name = action.name
            self.action_uid, self.rig_uid = str(action.session_uid), str(rig.session_uid)
        except ValueError as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(
            self, title="Delete Clip", cancel_default=True, text_ctxt=CONTEXT
        )

    def draw(self, context):
        users = self._other_users
        if users:
            self.layout.label(
                text=bpy.app.translations.pgettext_iface("Remove the Action {name} from this rig?", CONTEXT).format(
                    name=self.action_name
                ),
                translate=False,
            )
            names = ", ".join(users[:3])
            if len(users) > 3:
                names += f" +{len(users) - 3}"
            row = self.layout.row()
            row.alert = True
            row.label(
                text=bpy.app.translations.pgettext_iface("Action also used by {names}", CONTEXT).format(names=names),
                icon="ERROR",
                translate=False,
            )
            self.layout.prop(self, "delete_for_all_users")
        else:
            self.layout.label(
                text=bpy.app.translations.pgettext_iface("Delete the Action {name}?", CONTEXT).format(
                    name=self.action_name
                ),
                translate=False,
            )

    def run(self, context, rig):
        clip_switcher.delete_rig_action(
            rig,
            self.row_action(rig),
            force_remove_shared=self.delete_for_all_users,
            scene=context.scene,
        )


class DOTANIM_OT_sync_scene_range(_ClipCommand, bpy.types.Operator):
    bl_idname = "dotanim.sync_scene_range"
    bl_label = "DotAnim: Sync Scene Range"
    bl_description = "Set the scene start and end frames to the active Action range"

    def run(self, context, rig):
        action, _ = active_clip_binding(context, rig)
        inspect = inspect_armature if rig.type == "ARMATURE" else inspect_anim_target
        meshes = inspect(rig, scene=context.scene).meshes.values()
        if action is None:
            action = live_facial_action(context, rig, meshes)
        if action is None:
            raise ValueError("Choose an existing Action")
        slot = active_action_slot(rig) if rig_action(rig) == action else None
        bounds = action_frame_range(action) if rig.type != "ARMATURE" else action_frame_range(
            action, object_slot=slot, key_slots=rig_key_action_slots(action, meshes)
        )
        if bounds is None:
            raise ValueError("The Action has no frame range")
        set_scene_frame_range(context.scene, floor(bounds[0]), ceil(bounds[1]))


class DOTANIM_OT_toggle_clip_fake_user(_ClipRowCommand, bpy.types.Operator):
    bl_idname = "dotanim.toggle_clip_fake_user"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}
    bl_label = "DotAnim: Toggle Fake User"
    bl_description = "Keep the Action in the blend file even if no object uses it"

    def run(self, context, rig):
        action = self.row_action(rig)
        action.use_fake_user = not action.use_fake_user


class DOTANIM_OT_toggle_shapekey_mute(_ClipCommand, bpy.types.Operator):
    bl_idname = "dotanim.toggle_shapekey_mute"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}
    bl_label = "DotAnim: Mute ShapeKey Animation"
    bl_description = "Mute or unmute the clip’s ShapeKey curves for the selected mesh"
    mesh_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    key_name: bpy.props.StringProperty(default="", options={"HIDDEN", "SKIP_SAVE"})
    mute: bpy.props.BoolProperty(name="Mute", translation_context=CONTEXT, options={"SKIP_SAVE"})

    def run(self, context, rig):
        mesh, keys = _mesh_keys(context, self.mesh_name)
        action, slot = active_clip_binding(context, rig)
        if action is None:
            action = live_facial_action(context, rig, (mesh,))
            if action is None:
                raise ValueError("Choose an existing Action")
        if set_shapekey_curves_mute(action, keys, key_name=self.key_name or None, mute=self.mute):
            mark_action_dirty(action, slot)
            bump_cache_revision()
            context.view_layer.update()
            inspect_rig_clip(rig, action, scene_fps=scene_fps(context.scene))


class DOTANIM_OT_focus_shapekey(_ClipCommand, bpy.types.Operator):
    bl_idname = "dotanim.focus_shapekey"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}
    bl_label = "DotAnim: Focus ShapeKey"
    bl_description = "Select the mesh and make its specified ShapeKey active"
    mesh_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    key_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def run(self, context, rig):
        mesh, keys = _mesh_keys(context, self.mesh_name)
        index = keys.key_blocks.find(self.key_name)
        if index < 0:
            raise ValueError("The ShapeKey no longer exists")
        activate_object(context, mesh)
        mesh.active_shape_key_index = index


class DOTANIM_OT_focus_animated_bone(_ClipCommand, bpy.types.Operator):
    bl_idname = "dotanim.focus_animated_bone"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}
    bl_label = "DotAnim: Focus Animated Bone"
    bl_description = "Reveal and select the animated bone on the active rig"
    bone_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return active_armature(context) is not None

    def run(self, context, rig):
        focus_rig_bone(context, rig, self.bone_name)


class DOTANIM_OT_jump_to_event_frame(_ClipCommand, bpy.types.Operator):
    bl_idname = "dotanim.jump_to_event_frame"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}
    bl_label = "DotAnim: Jump to Event Frame"
    bl_description = "Move the scene playhead to the selected Unity animation event"
    frame: bpy.props.FloatProperty(name="Frame", translation_context=CONTEXT, options={"SKIP_SAVE"})

    def run(self, context, rig):
        if not isfinite(self.frame):
            raise ValueError("Choose a finite event frame")
        whole = floor(self.frame)
        subframe = self.frame - whole
        if subframe >= 1.0:
            whole += 1
            subframe = 0.0
        context.scene.frame_set(whole, subframe=subframe)


class DOTANIM_OT_reset_neutral_pose(_ClipCommand, bpy.types.Operator):
    bl_idname = "dotanim.reset_neutral_pose"
    bl_label = "DotAnim: Reset Neutral Pose"
    bl_description = "Reset the active rig to its neutral pose"

    @classmethod
    def poll(cls, context):
        return active_armature(context) is not None

    def run(self, context, rig):
        clip_switcher.reset_rig_neutral(rig, scene=context.scene)


class DOTANIM_OT_reveal_clip_folder(bpy.types.Operator):
    bl_idname = "dotanim.reveal_clip_folder"
    bl_label = "DotAnim: Open Clip Folder"
    bl_description = "Open the linked Unity clip’s folder in the system file browser"
    bl_translation_context = CONTEXT

    @staticmethod
    def _folder(context, *, cached_only: bool = False):
        rig = active_anim_target(context)
        action, slot = active_clip_binding(context, rig)
        target = get_source_path(action, slot, cached_only=cached_only) if action is not None else None
        return target.parent if target is not None else None

    @classmethod
    def poll(cls, context):
        if cls._folder(context, cached_only=True) is None:
            cls.poll_message_set("The clip folder is unavailable")
            return False
        return True

    def execute(self, context):
        folder = self._folder(context)
        if folder is None or not folder.is_dir():
            self.report({"WARNING"}, "The clip folder is unavailable")
            return {"CANCELLED"}
        try:
            if bpy.ops.wm.path_open(filepath=str(folder)) == {"FINISHED"}:
                return {"FINISHED"}
        except (OSError, RuntimeError) as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        self.report({"WARNING"}, "Could not open the clip folder")
        return {"CANCELLED"}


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
