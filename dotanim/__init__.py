# SPDX-License-Identifier: GPL-3.0-or-later
"""DotAnim extension entry points."""

from contextlib import ExitStack

_reloading = 'bpy' in locals()

import bpy  # noqa: E402

from . import core, pipeline, platform, state, ui  # noqa: E402
from .state import rig_settings  # noqa: E402
from .ui import ops_clip, ops_hud, ops_io, ops_mapping, panels, preferences  # noqa: E402

# Modules loaded by the entry points above, ordered by their dependencies.
_SUBMODULES = (
    core.diagnostics,
    core.ir,
    core.codec.yaml_lexer,
    core.math_utils,
    core,
    core.evaluator,
    core.humanoid.body_frame,
    core.humanoid.human_trait,
    core.humanoid.sampling,
    core.codec.yaml_bindings,
    core.humanoid.avatar_meta,
    core.humanoid.human_template,
    core.humanoid.silhouette_layout,
    core.codec.yaml_parser,
    core.codec.yaml_writer,
    core.humanoid.bone_mapper,
    core.humanoid.calibration,
    core.codec,
    core.humanoid.ik_goals,
    core.humanoid.muscle_solver,
    core.humanoid.visual_pose,
    core.humanoid.parallel_twist,
    core.humanoid,
    platform.i18n_catalog,
    platform.namespace,
    platform.diagnostics_env,
    platform,
    platform.backup_store,
    platform.presets,
    platform.action_io,
    platform.rig_inspector,
    platform.lifecycle,
    platform.gpu_hud,
    state.session_notice,
    state,
    state.rig_profile,
    state.rig_settings,
    pipeline,
    pipeline.curve_infinity,
    pipeline.visual_binding,
    pipeline.options,
    pipeline.clip_metadata,
    pipeline.curve_import,
    pipeline.humanoid_calibration,
    pipeline.curve_export,
    pipeline.track_codec,
    pipeline.humanoid_samples,
    pipeline.source_fidelity,
    pipeline.clip_inspector,
    pipeline.clip_switcher,
    pipeline.generic_pipeline,
    pipeline.humanoid_pipeline,
    pipeline.service,
    ui,
    ui.common,
    ui.support,
    ui.file_browser,
    ui.preferences,
    ui.panels,
    ui.ops_clip,
    ui.ops_mapping,
    ui.ops_hud,
    ui.ops_io,
)

if _reloading:
    import importlib

    for _module in _SUBMODULES:
        importlib.reload(_module)

_CLASSES = (
    preferences.DOTANIM_AP_preferences,
    *rig_settings.CLASSES,
    *ops_mapping.CLASSES,
    *ops_hud.CLASSES,
    *ops_clip.CLASSES,
    *ops_io.CLASSES,
    *panels.CLASSES,
)


def _clear_session_caches() -> None:
    platform.lifecycle.clear_dirty_actions()
    platform.lifecycle.clear_io_directory()
    platform.lifecycle.bump_cache_revision()
    platform.backup_store.clear_backup_cache()
    pipeline.source_fidelity.clear_snapshot_size_cache()
    pipeline.service.clear_parsed_clip_cache()
    ops_io.clear_last_import_summary()
    pipeline.clip_inspector.clear_inspector_cache()
    ops_hud.clear_hud_mapping_cache()
    ui.common.clear_mapping_cache()
    platform.diagnostics_env.clear_last_error()
    pipeline.clip_inspector.clear_clip_list_cache()
    state.session_notice.clear_notice()
    platform.gpu_hud.disable_overlay()


@bpy.app.handlers.persistent
def _on_load_post(_filepath: str) -> None:
    _clear_session_caches()


def register() -> None:
    with ExitStack() as rollback:
        bpy.app.translations.register(__package__, platform.i18n_catalog.TRANSLATIONS_DICT)
        rollback.callback(bpy.app.translations.unregister, __package__)
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
            rollback.callback(bpy.utils.unregister_class, cls)
        bpy.types.Object.dotanim_settings = bpy.props.PointerProperty(type=rig_settings.DOTANIM_PG_rig_settings)
        rollback.callback(delattr, bpy.types.Object, 'dotanim_settings')
        bpy.types.TOPBAR_MT_file_import.append(ops_io.draw_import_menu)
        rollback.callback(bpy.types.TOPBAR_MT_file_import.remove, ops_io.draw_import_menu)
        bpy.types.TOPBAR_MT_file_export.append(ops_io.draw_export_menu)
        rollback.callback(bpy.types.TOPBAR_MT_file_export.remove, ops_io.draw_export_menu)
        bpy.app.handlers.load_post.append(_on_load_post)
        rollback.callback(bpy.app.handlers.load_post.remove, _on_load_post)
        rollback.pop_all()


def unregister() -> None:
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    _clear_session_caches()
    for menu, draw in ((bpy.types.TOPBAR_MT_file_export, ops_io.draw_export_menu),
                       (bpy.types.TOPBAR_MT_file_import, ops_io.draw_import_menu)):
        try:
            menu.remove(draw)
        except ValueError:
            pass
    if hasattr(bpy.types.Object, 'dotanim_settings'):
        del bpy.types.Object.dotanim_settings
    for cls in reversed(_CLASSES):
        if cls.is_registered:
            bpy.utils.unregister_class(cls)
    try:
        bpy.app.translations.unregister(__package__)
    except (KeyError, ValueError):
        pass
