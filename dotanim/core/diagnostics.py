# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Blender-independent diagnostic messages."""

from __future__ import annotations

from typing import Any


class Message(str):
    """An English diagnostic carrying the template and arguments for UI translation."""

    def __new__(cls, template: str, **values: Any) -> Message:
        message = super().__new__(cls, template.format(**values))
        message.template = template
        message.values = values
        return message

    def __getnewargs_ex__(self) -> tuple[tuple[str], dict[str, Any]]:
        return (self.template,), self.values
