# SPDX-License-Identifier: GPL-3.0-or-later
# The reload branch uses module bindings from the previous import.
# ruff: noqa: F401, F821
"""Persistent Blender rig state for DotAnim."""

if "session_notice" in locals():
    import importlib

    session_notice = importlib.reload(session_notice)
    rig_profile_codec = importlib.reload(rig_profile_codec)
    rig_profile = importlib.reload(rig_profile)
    rig_settings = importlib.reload(rig_settings)
else:
    from . import (
        session_notice,
        rig_profile_codec,
        rig_profile,
        rig_settings,
    )
