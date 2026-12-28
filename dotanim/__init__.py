# SPDX-License-Identifier: GPL-3.0-or-later
# The reload branch uses module bindings from the previous import.
# ruff: noqa: F401, F821
"""DotAnim extension entry points."""

if "bpy" in locals():
    import importlib

    core = importlib.reload(core)
    platform = importlib.reload(platform)
    state = importlib.reload(state)
    pipeline = importlib.reload(pipeline)
    ui = importlib.reload(ui)
else:
    from . import (
        core,
        platform,
        state,
        pipeline,
        ui,
    )

import bpy
from contextlib import ExitStack


_registered = False
_registration_stack: ExitStack | None = None


def _classes() -> tuple[type, ...]:
    return (
        ui.preferences.DOTANIM_AP_preferences,
        *state.rig_settings.CLASSES,
        *ui.ops_mapping.CLASSES,
        *ui.ops_hud.CLASSES,
        *ui.ops_clip.CLASSES,
        *ui.ops_import.CLASSES,
        *ui.ops_export.CLASSES,
        *ui.ops_batch_io.CLASSES,
        *ui.panels.CLASSES,
    )


def _clear_session_caches() -> None:
    pipeline.bind_scale_io.clear_bind_scale_cache()
    platform.session_state.clear_dirty_actions()
    platform.session_state.clear_io_directory()
    platform.session_state.clear_export_path_approvals()
    platform.session_state.bump_cache_revision()
    platform.backup_store.clear_backup_cache()
    platform.diagnostics_env.clear_last_error()
    platform.gpu_hud.disable_overlay()
    state.session_notice.clear_notice()
    pipeline.passthrough_codec.clear_passthrough_cache()
    pipeline.source_fidelity.clear_snapshot_validation_cache()
    pipeline.service.clear_parsed_clip_cache()
    pipeline.track_codec.clear_rotation_cache()
    pipeline.clip_inspector.clear_inspector_cache()
    pipeline.clip_inspector.clear_clip_list_cache()
    ui.ops_import.clear_last_import_summary()
    ui.common.clear_mapping_cache()


@bpy.app.handlers.persistent
def _on_load_post(_filepath: str) -> None:
    """Clear session state when a .blend file loads."""
    _clear_session_caches()


@bpy.app.handlers.persistent
def _on_history_post(_scene) -> None:
    """Undo and redo can replace Blender IDs and reuse F-Curve pointers."""
    pipeline.bind_scale_io.clear_bind_scale_cache()
    pipeline.track_codec.clear_rotation_cache()
    pipeline.clip_inspector.clear_inspector_cache()
    pipeline.clip_inspector.clear_clip_list_cache()
    pipeline.passthrough_codec.clear_passthrough_cache()
    pipeline.source_fidelity.clear_snapshot_validation_cache()
    ui.common.clear_mapping_cache()
    platform.session_state.clear_undo_volatile_caches()


def _history_handlers():
    for event in ("undo_post", "redo_post"):
        yield getattr(bpy.app.handlers, event)


def _watch_history() -> None:
    for handlers in _history_handlers():
        if _on_history_post not in handlers:
            handlers.append(_on_history_post)


def _check_registration(classes: tuple[type, ...], rig_prop: str) -> None:
    if hasattr(bpy.types.Object, rig_prop):
        raise RuntimeError(f"Object.{rig_prop} is already registered")
    for cls in classes:
        if issubclass(cls, bpy.types.Operator):
            # Blender derives the RNA name from the operator ID, even when the Python name differs.
            prefix, op = cls.bl_idname.split(".", 1)
            identifier = f"{prefix.upper()}_OT_{op}"
        else:
            identifier = getattr(cls, "bl_idname", cls.__name__)
        if getattr(cls, "is_registered", False) or hasattr(bpy.types, identifier):
            raise RuntimeError(f"{identifier} is already registered")
        if identifier != cls.__name__ and hasattr(bpy.types, cls.__name__):
            raise RuntimeError(f"{cls.__name__} is already registered")


def _unregister_class(cls: type) -> None:
    if cls.is_registered:
        bpy.utils.unregister_class(cls)


def _remove_rig_property(rig_prop: str) -> None:
    if hasattr(bpy.types.Object, rig_prop):
        delattr(bpy.types.Object, rig_prop)


def _remove_callback(owner, callback) -> None:
    try:
        owner.remove(callback)
    except ValueError:
        pass  # Blender already removed the callback.


def _remove_history_handlers() -> None:
    for handlers in _history_handlers():
        _remove_callback(handlers, _on_history_post)


def register() -> None:
    global _registered, _registration_stack
    if _registered:
        return

    classes = _classes()
    rig_prop = platform.namespace.RIG_PROPERTY
    _check_registration(classes, rig_prop)
    with ExitStack() as stack:
        bpy.app.translations.register(__package__, platform.i18n_catalog.TRANSLATIONS_DICT)
        stack.callback(bpy.app.translations.unregister, __package__)
        for cls in classes:
            bpy.utils.register_class(cls)
            stack.callback(_unregister_class, cls)

        settings = bpy.props.PointerProperty(
            type=state.rig_settings.DOTANIM_PG_rig_settings,
            override={"LIBRARY_OVERRIDABLE"},
        )
        setattr(bpy.types.Object, rig_prop, settings)
        stack.callback(_remove_rig_property, rig_prop)

        for owner, callback in (
            (bpy.types.TOPBAR_MT_file_import, ui.ops_import.draw_import_menu),
            (bpy.types.TOPBAR_MT_file_export, ui.ops_export.draw_export_menu),
            (bpy.app.handlers.load_post, _on_load_post),
        ):
            owner.append(callback)
            stack.callback(_remove_callback, owner, callback)

        # Disconnect both hooks before removing the handlers they can reinstall.
        stack.callback(_remove_history_handlers)
        _watch_history()
        platform.session_state.set_history_hook(_watch_history)
        stack.callback(platform.session_state.set_history_hook, None)
        # An existing rotation cache can invoke the hook inside the setter.
        stack.callback(pipeline.track_codec.set_rotation_cache_hook, None)
        pipeline.track_codec.set_rotation_cache_hook(platform.session_state.watch_history)

        _registration_stack = stack.pop_all()
        _registered = True


def unregister() -> None:
    global _registered, _registration_stack
    if not _registered:
        return
    _registered = False
    stack, _registration_stack = _registration_stack, None
    try:
        _clear_session_caches()
    finally:
        if stack is not None:
            stack.close()
