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


def _classes() -> tuple[type, ...]:
    return (
        ui.preferences.DOTANIM_AP_preferences,
        *state.rig_settings.CLASSES,
        *ui.ops_mapping.CLASSES,
        *ui.ops_hud.CLASSES,
        *ui.ops_clip.CLASSES,
        *ui.ops_io.CLASSES,
        *ui.panels.CLASSES,
    )


def _clear_session_caches() -> None:
    platform.session_state.clear_dirty_actions()
    platform.session_state.clear_io_directory()
    platform.session_state.clear_export_path_approvals()
    platform.session_state.bump_cache_revision()
    platform.backup_store.clear_backup_cache()
    platform.diagnostics_env.clear_last_error()
    platform.gpu_hud.disable_overlay()
    state.session_notice.clear_notice()
    pipeline.source_fidelity.clear_snapshot_validation_cache()
    pipeline.service.clear_parsed_clip_cache()
    pipeline.clip_inspector.clear_inspector_cache()
    pipeline.clip_inspector.clear_clip_list_cache()
    ui.ops_io.clear_last_import_summary()
    ui.common.clear_mapping_cache()


@bpy.app.handlers.persistent
def _on_load_post(_filepath: str) -> None:
    """Clear session state when a .blend file loads."""
    _clear_session_caches()


@bpy.app.handlers.persistent
def _on_history_post(_scene) -> None:
    """Undo and redo can replace or reuse the F-Curve pointers in cache keys."""
    pipeline.track_codec.clear_rotation_cache()


def _rotation_history_handlers():
    for event in ("undo_post", "redo_post"):
        yield getattr(bpy.app.handlers, event)


def _watch_rotation_history() -> None:
    # Subscribe only for sessions that retain packed rotation data.
    for handlers in _rotation_history_handlers():
        if _on_history_post not in handlers:
            handlers.append(_on_history_post)


def register() -> None:
    bpy.app.translations.register(__package__, platform.i18n_catalog.TRANSLATIONS_DICT)
    for cls in _classes():
        bpy.utils.register_class(cls)
    bpy.types.Object.dotanim_settings = bpy.props.PointerProperty(
        type=state.rig_settings.DOTANIM_PG_rig_settings,
    )
    bpy.types.TOPBAR_MT_file_import.append(ui.ops_io.draw_import_menu)
    bpy.types.TOPBAR_MT_file_export.append(ui.ops_io.draw_export_menu)
    bpy.app.handlers.load_post.append(_on_load_post)
    pipeline.track_codec.set_rotation_cache_hook(_watch_rotation_history)


def unregister() -> None:
    _clear_session_caches()
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    pipeline.track_codec.set_rotation_cache_hook(None)
    for handlers in _rotation_history_handlers():
        if _on_history_post in handlers:
            handlers.remove(_on_history_post)
    bpy.types.TOPBAR_MT_file_export.remove(ui.ops_io.draw_export_menu)
    bpy.types.TOPBAR_MT_file_import.remove(ui.ops_io.draw_import_menu)
    if hasattr(bpy.types.Object, "dotanim_settings"):
        del bpy.types.Object.dotanim_settings
    for cls in reversed(_classes()):
        bpy.utils.unregister_class(cls)
    bpy.app.translations.unregister(__package__)
