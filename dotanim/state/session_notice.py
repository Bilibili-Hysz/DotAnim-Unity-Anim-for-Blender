# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep the last actionable notice in memory for the current Blender session."""

from dataclasses import dataclass

from ..core.diagnostics import Message


@dataclass(frozen=True, slots=True)
class SessionNotice:
    level: str
    template: str
    params: dict[str, object] | None
    fix_operator: str = ''
    fix_label: str = ''


_notice: SessionNotice | None = None


def set_notice(level: str, message: str, *, fix_operator: str = '', fix_label: str = '') -> None:
    global _notice
    if isinstance(message, Message):
        template, params = message.template, message.values.copy()
    else:
        template, params = message, None
    _notice = SessionNotice(level, template, params, fix_operator, fix_label)


def get_notice() -> SessionNotice | None:
    return _notice


def clear_notice() -> None:
    global _notice
    _notice = None
