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

from contextlib import suppress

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
    pipeline.source_fidelity.clear_snapshot_validation_cache()
    pipeline.service.clear_parsed_clip_cache()
    ui.ops_io.clear_last_import_summary()
    pipeline.clip_inspector.clear_inspector_cache()
    ui.common.clear_mapping_cache()
    platform.diagnostics_env.clear_last_error()
    pipeline.clip_inspector.clear_clip_list_cache()
    state.session_notice.clear_notice()
    platform.gpu_hud.disable_overlay()


@bpy.app.handlers.persistent
def _on_load_post(_filepath: str) -> None:
    """DotAnim's sole application handler clears per-file caches, notices, and the active 2D HUD on .blend load."""
    _clear_session_caches()


def _iter_subclasses(base):
    for cls in base.__subclasses__():
        yield cls
        yield from _iter_subclasses(cls)


def _check_registration(classes: tuple[type, ...]) -> None:
    if hasattr(bpy.types.Object, "dotanim_settings"):
        raise RuntimeError("bpy.types.Object.dotanim_settings is already registered")
    for cls in classes:
        if cls.is_registered:
            continue
        existing = getattr(bpy.types, cls.__name__, None)
        if existing is not None and existing is not cls:
            raise RuntimeError(f"bpy.types.{cls.__name__} is already registered")
        bl_idname = getattr(cls, "bl_idname", "")
        if issubclass(cls, bpy.types.AddonPreferences) and bl_idname:
            if any(
                sub is not cls and sub.is_registered and getattr(sub, "bl_idname", None) == bl_idname
                for sub in _iter_subclasses(bpy.types.AddonPreferences)
            ):
                raise RuntimeError(f"AddonPreferences {bl_idname} is already registered")
        if issubclass(cls, bpy.types.Operator) and "." in bl_idname:
            prefix, name = bl_idname.split(".", 1)
            op_type = f"{prefix.upper()}_OT_{name}"
            existing_op = getattr(bpy.types, op_type, None)
            if existing_op is not None and existing_op is not cls:
                raise RuntimeError(f"Operator {bl_idname} is already registered")


def register() -> None:
    handlers = bpy.app.handlers.load_post
    if _on_load_post in handlers:
        return

    classes = _classes()
    _check_registration(classes)
    rollback = []
    try:
        bpy.app.translations.register(__package__, platform.i18n_catalog.TRANSLATIONS_DICT)
        rollback.append((bpy.app.translations.unregister, (__package__,)))
        for cls in classes:
            if not cls.is_registered:
                bpy.utils.register_class(cls)
                rollback.append((bpy.utils.unregister_class, (cls,)))
        bpy.types.Object.dotanim_settings = bpy.props.PointerProperty(
            type=state.rig_settings.DOTANIM_PG_rig_settings,
        )
        rollback.append((delattr, (bpy.types.Object, "dotanim_settings")))
        for menu, draw in _menu_callbacks():
            menu.append(draw)
            rollback.append((menu.remove, (draw,)))
        handlers.append(_on_load_post)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        for remove, args in reversed(rollback):
            remove(*args)
        raise


def _menu_callbacks():
    return (
        (bpy.types.TOPBAR_MT_file_import, ui.ops_io.draw_import_menu),
        (bpy.types.TOPBAR_MT_file_export, ui.ops_io.draw_export_menu),
    )


def unregister() -> None:
    handlers = bpy.app.handlers.load_post
    # Finish unregistering even if session cache cleanup raises.
    try:
        if _on_load_post in handlers:
            _clear_session_caches()
    finally:
        if _on_load_post in handlers:
            handlers.remove(_on_load_post)
        for menu, draw in reversed(_menu_callbacks()):
            with suppress(ValueError):
                menu.remove(draw)
        settings_type = state.rig_settings.DOTANIM_PG_rig_settings
        prop = bpy.types.Object.bl_rna.properties.get("dotanim_settings")
        if (
            settings_type.is_registered
            and prop is not None
            # Remove the property only if its RNA type identifies it as DotAnim's.
            and getattr(prop, "fixed_type", None) == settings_type.bl_rna
        ):
            del bpy.types.Object.dotanim_settings
        for cls in reversed(_classes()):
            if cls.is_registered:
                bpy.utils.unregister_class(cls)
        bpy.app.translations.unregister(__package__)
