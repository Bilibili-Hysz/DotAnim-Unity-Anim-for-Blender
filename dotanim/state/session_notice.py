# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep the last actionable notice in memory for the current Blender session."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SessionNotice:
    level: str
    text: str
    details: str = ""


_notice: SessionNotice | None = None


def set_notice(level: str, text: str, *, details: str = "") -> None:
    global _notice
    _notice = SessionNotice(level, text, details)


def get_notice() -> SessionNotice | None:
    return _notice


def clear_notice() -> None:
    global _notice
    _notice = None
