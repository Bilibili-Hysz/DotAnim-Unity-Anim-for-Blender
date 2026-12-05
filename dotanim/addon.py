# SPDX-License-Identifier: GPL-3.0-or-later
"""Compose DotAnim's Blender registration and lifecycle callbacks."""

from contextlib import ExitStack
from importlib import reload
from sys import modules

import bpy

from .pipeline import clip_inspector, service, source_fidelity
from .platform import backup_store, gpu_hud, i18n, lifecycle, namespace, registry
from .state import rig_profile, rig_settings, session_notice
from .ui import common, ops_clip, ops_hud, ops_io, ops_mapping, panels, preferences


# Reload dependencies before the modules and packages that import their symbols.
_RELOAD_ORDER = (
    'core.ir', 'core.diagnostics', 'core.math_utils', 'core.evaluator',
    'core.codec.yaml_lexer', 'core.humanoid.body_frame', 'core.humanoid.human_trait',
    'core.humanoid.sampling', 'core.codec.yaml_bindings', 'core.codec.yaml_parser',
    'core.codec.yaml_writer', 'core.codec', 'core.humanoid.avatar_meta',
    'core.humanoid.human_template', 'core.humanoid.bone_mapper', 'core.humanoid.calibration',
    'core.humanoid.ik_goals', 'core.humanoid.muscle_solver', 'core.humanoid.visual_pose',
    'core.humanoid.parallel_twist', 'core.humanoid.silhouette_layout', 'core.humanoid', 'core',
    'platform.action_io', 'platform.lifecycle', 'platform.diagnostics_env', 'platform.i18n_catalog',
    'platform.namespace', 'platform.registry', 'platform.rig_inspector',
    'platform.i18n', 'platform.gpu_hud', 'platform.presets', 'platform.backup_store', 'platform',
    'state.rig_profile', 'state.rig_settings', 'state.session_notice', 'state',
    'pipeline.clip_metadata',
    'pipeline.curve_infinity', 'pipeline.humanoid_calibration',
    'pipeline.options', 'pipeline.visual_binding', 'pipeline.curve_import', 'pipeline.curve_export',
    'pipeline.track_codec', 'pipeline.source_fidelity', 'pipeline.clip_inspector', 'pipeline.clip_switcher',
    'pipeline.generic_pipeline', 'pipeline.humanoid_samples',
    'pipeline.humanoid_pipeline', 'pipeline.service', 'pipeline',
    'ui.common', 'ui.file_browser', 'ui.preferences', 'ui.support',
    'ui.ops_mapping', 'ui.ops_clip', 'ui.ops_io', 'ui.ops_hud', 'ui.panels', 'ui',
)


def _reload_blender_types(registration: registry.Registration) -> None:
    registration.unregister()
    for name in _RELOAD_ORDER:
        if (module := modules.get(f'{__package__}.{name}')) is not None:
            reload(module)


_previous_registration = globals().get('_registrar')
_pending_restore = globals().get('_pending_restore', False)
if _previous_registration is not None:
    _pending_restore |= _previous_registration.registered
    _reload_blender_types(_previous_registration)
del _previous_registration


def _translation_hook(teardown: ExitStack) -> None:
    teardown.callback(i18n.unregister_translations)
    i18n.register_translations()


def _on_active_changed() -> None:
    rig = common.active_armature(bpy.context)
    if rig is not None:
        rig_profile.hydrate_rig_profile(rig)
        preferences.apply_new_rig_defaults(rig)
    gpu_hud.update_status_hint(bpy.context)


def _on_startup() -> None:
    if not hasattr(bpy.data, 'actions'):
        return
    lifecycle.index_action_bindings(bpy.data.actions)
    source_fidelity.index_loaded_snapshot_sizes(bpy.data.actions)
    rig_profile.restore_rig_profiles(
        bpy.data.objects, legacy_settings_type=rig_settings.DOTANIM_PG_rig_settings,
    )
    _on_active_changed()


def _clear_session_caches() -> None:
    backup_store.clear_backup_cache()
    source_fidelity.clear_snapshot_size_cache()
    service.clear_parsed_clip_cache()
    ops_io.clear_last_import_summary()
    clip_inspector.clear_inspector_cache()
    ops_hud.clear_hud_mapping_cache()


def _on_load_post() -> None:
    _clear_session_caches()
    gpu_hud.disable_overlay()
    session_notice.clear_notice()
    _on_startup()
    i18n.register_translations()


def _on_history_post() -> None:
    _clear_session_caches()
    lifecycle.index_action_bindings(bpy.data.actions)
    source_fidelity.index_loaded_snapshot_sizes(bpy.data.actions)


def _lifecycle_hook(teardown: ExitStack) -> None:
    teardown.callback(_clear_session_caches)
    teardown.callback(session_notice.clear_notice)
    lifecycle.install_lifecycle(
        teardown, on_active_changed=_on_active_changed, on_startup=_on_startup, on_load_post=_on_load_post,
        on_history_post=_on_history_post,
    )


CLASSES = (
    preferences.DOTANIM_AP_preferences,
    *rig_settings.CLASSES,
    *ops_mapping.CLASSES,
    *ops_hud.CLASSES,
    *ops_clip.CLASSES,
    *ops_io.CLASSES,
    *panels.CLASSES,
)

_registrar = registry.Registration(
    classes=CLASSES,
    property_bindings=(registry.PropertyBinding(
        bpy.types.Object, namespace.RIG_PROPERTY,
        lambda: bpy.props.PointerProperty(type=rig_settings.DOTANIM_PG_rig_settings),
    ),),
    menus=(
        (bpy.types.TOPBAR_MT_file_import, ops_io.draw_import_menu),
        (bpy.types.TOPBAR_MT_file_export, ops_io.draw_export_menu),
    ),
    hooks=(_translation_hook, _lifecycle_hook, ops_hud.install_hud_lifecycle),
)


def register() -> None:
    """Install DotAnim's Blender resources."""
    global _pending_restore
    _registrar.register()
    _pending_restore = False


def unregister() -> None:
    """Release DotAnim's Blender resources."""
    if _registrar.registered:
        _registrar.unregister()
    else:
        # Headless callers may have used the pipeline before registering the UI.
        _clear_session_caches()
    session_notice.clear_notice()


if _pending_restore:
    register()
