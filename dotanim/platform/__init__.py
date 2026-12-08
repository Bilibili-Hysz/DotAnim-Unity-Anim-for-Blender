# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender platform services for DotAnim."""

_needs_reload = "namespace" in locals()
from . import (  # noqa: E402
    namespace,
    i18n_catalog,
    diagnostics_env,
    action_io,
    clip_properties,
    managed_storage,
    backup_store,
    presets,
    rig_inspector,
    session_state,
    gpu_hud,
)

if _needs_reload:
    import importlib

    namespace = importlib.reload(namespace)
    i18n_catalog = importlib.reload(i18n_catalog)
    diagnostics_env = importlib.reload(diagnostics_env)
    action_io = importlib.reload(action_io)
    clip_properties = importlib.reload(clip_properties)
    managed_storage = importlib.reload(managed_storage)
    backup_store = importlib.reload(backup_store)
    presets = importlib.reload(presets)
    rig_inspector = importlib.reload(rig_inspector)
    session_state = importlib.reload(session_state)
    gpu_hud = importlib.reload(gpu_hud)
