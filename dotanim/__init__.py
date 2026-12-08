# SPDX-License-Identifier: GPL-3.0-or-later
"""DotAnim extension entry points."""

from contextlib import ExitStack

_needs_reload = "bpy" in locals()

import bpy  # noqa: E402

from . import (  # noqa: E402
    core,
    platform,
    state,
    pipeline,
    ui,
)

if _needs_reload:
    import importlib

    core = importlib.reload(core)
    platform = importlib.reload(platform)
    state = importlib.reload(state)
    pipeline = importlib.reload(pipeline)
    ui = importlib.reload(ui)

_active_stack: ExitStack | None = None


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
    pipeline.source_fidelity.clear_snapshot_validation_cache()
    pipeline.service.clear_parsed_clip_cache()
    ui.ops_io.clear_last_import_summary()
    pipeline.clip_inspector.clear_inspector_cache()
    ui.ops_hud.clear_hud_mapping_cache()
    ui.common.clear_mapping_cache()
    platform.diagnostics_env.clear_last_error()
    pipeline.clip_inspector.clear_clip_list_cache()
    state.session_notice.clear_notice()
    platform.gpu_hud.disable_overlay()


@bpy.app.handlers.persistent
def _on_load_post(_filepath: str) -> None:
    """Loading a new .blend invalidates rig and Action cache identities, the last I/O directory,
    session notices, and any active 2D viewport HUD overlay."""
    _clear_session_caches()


def register() -> None:
    global _active_stack
    if _active_stack is not None:
        return

    with ExitStack() as rollback:
        bpy.app.translations.register(__package__, platform.i18n_catalog.TRANSLATIONS_DICT)
        rollback.callback(bpy.app.translations.unregister, __package__)
        for cls in _classes():
            bpy.utils.register_class(cls)
            rollback.callback(bpy.utils.unregister_class, cls)
        bpy.types.Object.dotanim_settings = bpy.props.PointerProperty(
            type=state.rig_settings.DOTANIM_PG_rig_settings,
        )
        rollback.callback(delattr, bpy.types.Object, 'dotanim_settings')
        bpy.types.TOPBAR_MT_file_import.append(ui.ops_io.draw_import_menu)
        rollback.callback(bpy.types.TOPBAR_MT_file_import.remove, ui.ops_io.draw_import_menu)
        bpy.types.TOPBAR_MT_file_export.append(ui.ops_io.draw_export_menu)
        rollback.callback(bpy.types.TOPBAR_MT_file_export.remove, ui.ops_io.draw_export_menu)
        bpy.app.handlers.load_post.append(_on_load_post)
        rollback.callback(bpy.app.handlers.load_post.remove, _on_load_post)
        _active_stack = rollback.pop_all()


def unregister() -> None:
    global _active_stack
    if _active_stack is None:
        return

    try:
        _clear_session_caches()
    finally:
        stack, _active_stack = _active_stack, None
        stack.close()
