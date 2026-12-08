# SPDX-License-Identifier: GPL-3.0-or-later
"""Persistent Blender rig state for DotAnim."""

_needs_reload = "session_notice" in locals()
from . import (  # noqa: E402
    session_notice,
    rig_profile,
    rig_settings,
)

if _needs_reload:
    import importlib

    session_notice = importlib.reload(session_notice)
    rig_profile = importlib.reload(rig_profile)
    rig_settings = importlib.reload(rig_settings)
