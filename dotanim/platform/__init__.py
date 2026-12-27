# SPDX-License-Identifier: GPL-3.0-or-later
# The reload branch uses module bindings from the previous import.
# ruff: noqa: F401, F821
"""Blender platform services for DotAnim."""

if "namespace" in locals():
    import importlib

    namespace = importlib.reload(namespace)
    blend_schema = importlib.reload(blend_schema)
    i18n_catalog = importlib.reload(i18n_catalog)
    diagnostics_env = importlib.reload(diagnostics_env)
    action_io = importlib.reload(action_io)
    edition_hooks = importlib.reload(edition_hooks)
    clip_properties = importlib.reload(clip_properties)
    managed_storage = importlib.reload(managed_storage)
    backup_store = importlib.reload(backup_store)
    presets = importlib.reload(presets)
    rig_inspector = importlib.reload(rig_inspector)
    session_state = importlib.reload(session_state)
    gpu_hud = importlib.reload(gpu_hud)
else:
    from . import (
        namespace,
        blend_schema,
        i18n_catalog,
        diagnostics_env,
        action_io,
        edition_hooks,
        clip_properties,
        managed_storage,
        backup_store,
        presets,
        rig_inspector,
        session_state,
        gpu_hud,
    )
