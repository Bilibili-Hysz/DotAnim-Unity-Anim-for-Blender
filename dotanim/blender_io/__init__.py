# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender adapter registration, cache invalidation and script reload support."""

from importlib import reload

import bpy

from ..core._edition import IS_PRO
from .namespace import OPERATOR_PREFIX, RIG_PROPERTY, edition_classes
from .presets import migrate_lite_presets
from .support import record_error

_was_registered = globals().get('_registered', False)
if _was_registered:
    unregister()

if 'operators' in globals():
    reload(i18n)
    reload(rig_inspector)
    reload(action_io)
    reload(ui_state)
    if IS_PRO:
        reload(bone_collections)
    reload(generic_io)
    reload(rig_settings)
    if IS_PRO:
        reload(conflict_scanner)
        reload(source_rig_builder)
        reload(silhouette_overlay)
    reload(humanoid_io)
    if IS_PRO:
        reload(workbench)
        reload(viewport_overlay_3d)
        reload(retarget_io)
        reload(locomotion_io)
    reload(operators)
    reload(ui_panels)
else:
    from . import action_io, generic_io, humanoid_io, i18n, operators, rig_inspector, rig_settings, ui_panels, ui_state

    if IS_PRO:
        from . import (bone_collections, conflict_scanner, locomotion_io, retarget_io, silhouette_overlay,
                       source_rig_builder, viewport_overlay_3d, workbench)

CLASSES = edition_classes((i18n.DOTANIM_PRO_AP_preferences, *rig_settings.CLASSES,
                           *(silhouette_overlay.CLASSES if IS_PRO else ()), *operators.CLASSES, *ui_panels.CLASSES))
_registered = False
_pin_bindings = []
_msgbus_owner = object()


def _notify_ui(mapping=True, action=True):
    rig = ui_state.active_armature(bpy.context)
    if rig is not None:
        rig_settings.hydrate_rig_profile(rig)
    if IS_PRO and mapping:
        workbench.invalidate_mode_cache(rig)
    ui_state.refresh(rig, mapping=mapping, action=action)
    if IS_PRO:
        silhouette_overlay.update_status_hint(bpy.context)
        silhouette_overlay.redraw()


def _subscribe_ui():
    bpy.msgbus.clear_by_owner(_msgbus_owner)
    for key, mapping, action in (
        ((bpy.types.LayerObjects, 'active'), False, False), ((bpy.types.Window, 'workspace'), False, False),
        ((bpy.types.AnimData, 'action'), False, True), ((bpy.types.Action, 'name'), False, True),
        ((bpy.types.Bone, 'name'), True, False),
        *((key, False, True) for key in action_io.slotted_msgbus_keys()),
    ):
        bpy.msgbus.subscribe_rna(key=key, owner=_msgbus_owner, args=(mapping, action), notify=_notify_ui)


@bpy.app.handlers.persistent
def _load_pre(_filepath):
    if IS_PRO:
        silhouette_overlay.disable_overlay()
        viewport_overlay_3d.disable_overlay()
        workbench.clear_workbench_cache()
    ui_state.clear()


@bpy.app.handlers.persistent
def _load_post(_filepath):
    if IS_PRO:
        silhouette_overlay.disable_overlay()
        viewport_overlay_3d.disable_overlay()
    ui_state.clear()
    if IS_PRO:
        workbench.clear_workbench_cache()
    rig_settings.restore_rig_profiles(bpy.data.objects)
    _subscribe_ui()
    i18n.register_translations()
    _notify_ui()


def _restore_startup_profiles() -> None:
    rig_settings.restore_rig_profiles(bpy.data.objects)
    _notify_ui()


@bpy.app.handlers.persistent
def _frame_change(scene, depsgraph=None):
    if IS_PRO:
        viewport_overlay_3d.bump_pose_epoch()
        workbench.on_frame_change(scene, depsgraph)


@bpy.app.handlers.persistent
def _depsgraph_update(scene, depsgraph):
    rig = ui_state.active_armature(bpy.context)
    updates = tuple(depsgraph.updates)
    rest_changed = False
    if rig is not None:
        object_transform = object_geometry = data_transform = data_geometry = False
        for update in updates:
            original = update.id.original
            if original == rig:
                object_transform |= update.is_updated_transform
                object_geometry |= update.is_updated_geometry
            elif original == rig.data:
                data_transform |= update.is_updated_transform
                data_geometry |= update.is_updated_geometry
        if data_geometry:
            if IS_PRO:
                current_rest = workbench._rest_geometry(rig)
                workbench_changed = workbench.rest_geometry_changed(rig, current=current_rest)
                overlay_changed = viewport_overlay_3d.rest_geometry_changed(rig, current=current_rest)
                rest_changed = ui_state.rest_geometry_changed(rig, current_rest) or workbench_changed or overlay_changed
                if workbench_changed or overlay_changed:
                    workbench.invalidate_calibration_cache(rig)
                    viewport_overlay_3d.invalidate_reference()
            else:
                rest_changed = ui_state.rest_geometry_changed(rig, rig_inspector._rest_geometry(rig))
        # Pose edits can arrive as object geometry plus an Armature data transform.
        if IS_PRO and (object_transform or (object_geometry and data_transform)):
            viewport_overlay_3d.bump_pose_epoch()
    ui_state.refresh_context(bpy.context, updates, rest_changed=rest_changed)
    if IS_PRO:
        workbench.on_depsgraph_update(scene, depsgraph)


@bpy.app.handlers.persistent
def _undo_redo(_scene):
    if IS_PRO:
        viewport_overlay_3d.invalidate_reference()
    ui_state.clear()
    if IS_PRO:
        workbench.clear_workbench_cache()
    _notify_ui()


_HANDLERS = ((bpy.app.handlers.load_pre, _load_pre), (bpy.app.handlers.load_post, _load_post),
             *(((bpy.app.handlers.frame_change_post, _frame_change),) if IS_PRO else ()),
             (bpy.app.handlers.depsgraph_update_post, _depsgraph_update),
             (bpy.app.handlers.undo_post, _undo_redo), (bpy.app.handlers.redo_post, _undo_redo))


def _install_lifecycle():
    if IS_PRO:
        # Keep Python lookups for the panels that moved into the new domains.
        bpy.types.DOTANIM_PRO_PT_humanoid_mapping = ui_panels.DOTANIM_PRO_PT_rig_setup
        bpy.types.DOTANIM_PRO_PT_locomotion_tools = ui_panels.DOTANIM_PRO_PT_locomotion
    _subscribe_ui()
    for handlers, callback in _HANDLERS:
        handlers.append(callback)
    if IS_PRO:
        config = bpy.context.window_manager.keyconfigs.addon
        if config:
            keymap = config.keymaps.new(name='Pose', space_type='EMPTY')
            item = keymap.keymap_items.new(f'{OPERATOR_PREFIX}.pin_foot_range', 'P', 'PRESS', alt=True, shift=True)
            _pin_bindings.append((keymap, item))
            keymap = config.keymaps.new(name='3D View', space_type='VIEW_3D')
            for button in ('LEFTMOUSE', 'RIGHTMOUSE'):
                item = keymap.keymap_items.new(f'{OPERATOR_PREFIX}.silhouette_picker', button, 'PRESS', any=True, head=True)
                _pin_bindings.append((keymap, item))
    _notify_ui()


def _clear_lifecycle():
    if bpy.app.timers.is_registered(_restore_startup_profiles):
        bpy.app.timers.unregister(_restore_startup_profiles)
    if IS_PRO:
        workbench.clear_workbench_cache()
    bpy.msgbus.clear_by_owner(_msgbus_owner)
    for handlers, callback in reversed(_HANDLERS):
        try:
            handlers.remove(callback)
        except ValueError:
            pass
    if IS_PRO:
        for keymap, item in _pin_bindings:
            try:
                keymap.keymap_items.remove(item)
            except (ReferenceError, RuntimeError, ValueError):
                pass
        _pin_bindings.clear()
        try:
            del bpy.types.DOTANIM_PRO_PT_humanoid_mapping
        except AttributeError:
            pass
        try:
            del bpy.types.DOTANIM_PRO_PT_locomotion_tools
        except AttributeError:
            pass
        for obj in bpy.data.objects:
            animation = obj.animation_data
            if obj.type == 'ARMATURE' and animation and animation.action and locomotion_io.PREVIEW_SOURCE in animation.action:
                locomotion_io.toggle_root_motion_preview(obj, bpy.context.scene, False)
    ui_state.clear()


def register() -> None:
    """Register rig settings, operators and panels in dependency order."""
    global _registered
    registered_count = 0
    has_prop = False
    has_import_menu = False
    has_export_menu = False
    has_viewport_header = False
    try:
        for cls in CLASSES:
            bpy.utils.register_class(cls)
            registered_count += 1
        setattr(bpy.types.Object, RIG_PROPERTY, bpy.props.PointerProperty(type=rig_settings.DOTANIM_PRO_PG_rig_settings))
        has_prop = True
        bpy.types.TOPBAR_MT_file_import.append(operators.draw_import_menu)
        has_import_menu = True
        bpy.types.TOPBAR_MT_file_export.append(operators.draw_export_menu)
        has_export_menu = True
        if IS_PRO:
            bpy.types.VIEW3D_HT_header.append(ui_panels.draw_viewport_overlay_header)
            has_viewport_header = True
        i18n.register_translations()
        _install_lifecycle()
        bpy.app.timers.register(_restore_startup_profiles)
        if IS_PRO:
            try:
                migrate_lite_presets()
            except OSError as error:
                record_error('Preset Migration', error)
        _registered = True
    except BaseException:
        if IS_PRO:
            silhouette_overlay.disable_overlay()
            viewport_overlay_3d.disable_overlay()
        _clear_lifecycle()
        i18n.unregister_translations()
        if has_viewport_header:
            bpy.types.VIEW3D_HT_header.remove(ui_panels.draw_viewport_overlay_header)
        if has_export_menu:
            bpy.types.TOPBAR_MT_file_export.remove(operators.draw_export_menu)
        if has_import_menu:
            bpy.types.TOPBAR_MT_file_import.remove(operators.draw_import_menu)
        if has_prop:
            delattr(bpy.types.Object, RIG_PROPERTY)
        for cls in reversed(CLASSES[:registered_count]):
            bpy.utils.unregister_class(cls)
        _registered = False
        raise


def unregister() -> None:
    """Release HUD and listeners before removing RNA and registered classes."""
    global _registered
    if IS_PRO:
        silhouette_overlay.disable_overlay()
        viewport_overlay_3d.disable_overlay()
    _clear_lifecycle()
    i18n.unregister_translations()
    if IS_PRO:
        bpy.types.VIEW3D_HT_header.remove(ui_panels.draw_viewport_overlay_header)
    bpy.types.TOPBAR_MT_file_export.remove(operators.draw_export_menu)
    bpy.types.TOPBAR_MT_file_import.remove(operators.draw_import_menu)
    delattr(bpy.types.Object, RIG_PROPERTY)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    _registered = False


if _was_registered:
    register()
