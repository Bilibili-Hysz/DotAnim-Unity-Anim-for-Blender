# SPDX-License-Identifier: GPL-3.0-or-later
"""Register the extension's translations and format localized UI messages."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

import bpy

from ..core.diagnostics import Message
from .i18n_catalog import (
    SUPPORTED_LOCALES,
    TRANSLATIONS,
    build_translations_dict,
    lookup_translation,
)
from .namespace import DISPLAY_NAME, EXTENSION_MODULE

DOMAIN = f'{EXTENSION_MODULE}.blender_io'
CONTEXT = DISPLAY_NAME
_owner = object()


@dataclass(slots=True)
class _TranslationState:
    enabled: bool = False
    registered: bool = False
    binding: tuple[str, str] | None = None


_translations = _TranslationState()


def _selection() -> tuple[str, str]:
    addon = bpy.context.preferences.addons.get(EXTENSION_MODULE)
    override = getattr(addon.preferences, 'language_override', 'AUTO') if addon else 'AUTO'
    return bpy.app.translations.locale, override


def _sync_translations(binding: tuple[str, str]) -> None:
    active, override = binding
    if _translations.binding == binding:
        return
    if _translations.registered:
        bpy.app.translations.unregister(DOMAIN)
        _translations.registered = False
    if override != 'en_US':
        catalog = build_translations_dict(CONTEXT, catalog=TRANSLATIONS)
        if override in SUPPORTED_LOCALES:
            # Include every selectable Blender locale so native RNA text follows the
            # override even before Blender dispatches a language-change notification.
            messages = catalog[override]
            catalog = dict.fromkeys(bpy.app.translations.locales, messages)
            catalog[active] = messages
        bpy.app.translations.register(DOMAIN, catalog)
        _translations.registered = True
    _translations.binding = binding


def _language_changed() -> None:
    _sync_translations(_selection())
    manager = bpy.context.window_manager
    if manager:
        for window in manager.windows:
            for area in window.screen.areas if window.screen else ():
                area.tag_redraw()


def on_language_updated(_preferences, _context) -> None:
    """Refresh translations when DotAnim's language preference changes."""
    if _translations.enabled:
        _language_changed()


def localized_enum(
    items: Sequence[tuple[str, str, str]],
) -> Callable[..., list[tuple[str, str, str, int]]]:
    """Translate RNA choices locally while retaining their saved numeric IDs."""
    @cache
    def for_locale(locale: str) -> list[tuple[str, str, str, int]]:
        # Blender keeps references to the strings returned by an enum callback.
        return [
            (identifier, lookup_translation(locale, label, catalog=TRANSLATIONS),
             lookup_translation(locale, description, catalog=TRANSLATIONS), index)
            for index, (identifier, label, description) in enumerate(items)
        ]

    def choices(_owner, _context):
        return for_locale(current_locale())

    return choices


def register_translations() -> None:
    """Refresh the domain and subscribe to Blender's language preference."""
    _sync_translations(_selection())
    bpy.msgbus.clear_by_owner(_owner)
    bpy.msgbus.subscribe_rna(key=(bpy.types.PreferencesView, 'language'), owner=_owner,
                             args=(), notify=_language_changed)
    _translations.enabled = True


def unregister_translations() -> None:
    """Release the subscription and any registered translation domain."""
    _translations.enabled = False
    bpy.msgbus.clear_by_owner(_owner)
    if _translations.registered:
        bpy.app.translations.unregister(DOMAIN)
    _translations.registered = False
    _translations.binding = None


def current_locale() -> str:
    """Return DotAnim's locale and synchronize its own translation domain.

    The local domain lets native RNA labels follow the extension's language
    override while preserving Blender's global use_translate_* preferences.
    """
    active, override = _selection()
    if _translations.enabled and _translations.binding != (active, override):
        _sync_translations((active, override))
    return active if override == 'AUTO' else override


def t(msgid: str, context: str = '*') -> str:
    """Translate a message ID with English fallback."""
    return lookup_translation(current_locale(), msgid, context, catalog=TRANSLATIONS)


def tf(template: str, *args, context: str = '*', **kwargs) -> str:
    """Translate a template before applying its format arguments."""
    return t(template, context).format(*args, **kwargs)


def tr(msgid: str | Exception, *args, **kwargs) -> str:
    """Translate a report, preserving any arguments supplied by the core."""
    if isinstance(msgid, Exception):
        value = msgid.args[0] if len(msgid.args) == 1 else None
        msgid = value if isinstance(value, Message) else str(msgid)
    if isinstance(msgid, Message):
        return tf(msgid.template, **msgid.values)
    return tf(msgid, *args, **kwargs) if args or kwargs else t(msgid)
