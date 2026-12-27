# SPDX-License-Identifier: GPL-3.0-or-later
# The reload branch uses module bindings from the previous import.
# ruff: noqa: F401, F821
"""DotAnim user interface resources."""

if "common" in locals():
    import importlib

    common = importlib.reload(common)
    support = importlib.reload(support)
    preferences = importlib.reload(preferences)
    file_browser = importlib.reload(file_browser)
    ops_mapping = importlib.reload(ops_mapping)
    ops_clip = importlib.reload(ops_clip)
    ops_hud = importlib.reload(ops_hud)
    ops_import = importlib.reload(ops_import)
    ops_export = importlib.reload(ops_export)
    ops_batch_io = importlib.reload(ops_batch_io)
    panels = importlib.reload(panels)
else:
    from . import (
        common,
        support,
        preferences,
        file_browser,
        ops_mapping,
        ops_clip,
        ops_hud,
        ops_import,
        ops_export,
        ops_batch_io,
        panels,
    )
