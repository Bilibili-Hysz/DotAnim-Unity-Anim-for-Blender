# SPDX-License-Identifier: GPL-3.0-or-later
"""Register the extension's translations and format localized UI messages."""

from collections.abc import Callable, Sequence
from functools import cache

import bpy

from ..core.i18n_catalog import (
    TRANSLATIONS,
    Message,
    build_translations_dict,
    lookup_translation,
)
from .namespace import ADDON_ID, DISPLAY_NAME, OPERATOR_PREFIX

DOMAIN = __package__
CONTEXT = DISPLAY_NAME
_owner = object()
_enabled = False
_registered = False
_binding = None


def _selection() -> tuple[str, str]:
    addon = bpy.context.preferences.addons.get(ADDON_ID)
    override = getattr(addon.preferences, 'language_override', 'AUTO') if addon else 'AUTO'
    return bpy.app.translations.locale, override


def _sync_translations(binding: tuple[str, str]) -> None:
    global _binding, _registered
    active, override = binding
    if _binding == binding:
        return
    if _registered:
        bpy.app.translations.unregister(DOMAIN)
        _registered = False
    if override != 'en_US':
        catalog = build_translations_dict(CONTEXT, catalog=TRANSLATIONS)
        if override != 'AUTO':
            # Include every selectable Blender locale so native RNA text follows the
            # override even before Blender dispatches a language-change notification.
            messages = catalog[override]
            catalog = dict.fromkeys(bpy.app.translations.locales, messages)
            catalog[active] = messages
        bpy.app.translations.register(DOMAIN, catalog)
        _registered = True
    _binding = binding


def _language_changed() -> None:
    _sync_translations(_selection())
    manager = bpy.context.window_manager
    if manager:
        for window in manager.windows:
            for area in window.screen.areas if window.screen else ():
                area.tag_redraw()


def _update_language(_preferences, _context) -> None:
    if _enabled:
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


class DOTANIM_AP_preferences(bpy.types.AddonPreferences):
    """Choose a language for the extension independently of Blender's interface."""

    bl_idname = ADDON_ID

    language_override: bpy.props.EnumProperty(
        name='Language', translation_context=CONTEXT, default='AUTO', update=_update_language,
        items=(
            ('AUTO', 'Follow Blender Language', 'Use the language selected in Blender Preferences'),
            ('en_US', 'English', 'Use English for this extension'),
            ('zh_HANS', 'Simplified Chinese', 'Use Simplified Chinese for this extension'),
            ('zh_HANT', 'Traditional Chinese', 'Use Traditional Chinese for this extension'),
            ('ja_JP', 'Japanese', 'Use Japanese for this extension'),
        ),
    )

    def draw(self, context) -> None:
        self.layout.prop(self, 'language_override', text=t('Language'), translate=False)
        self.layout.operator(
            f'{OPERATOR_PREFIX}.copy_diagnostic_info', text=t('Copy Diagnostic Info'), translate=False,
        )
        from .ops_mapping import draw_support_links

        draw_support_links(self.layout)


Preferences = DOTANIM_AP_preferences


def register_translations() -> None:
    """Refresh the domain and subscribe to Blender's language preference."""
    global _enabled
    _sync_translations(_selection())
    bpy.msgbus.clear_by_owner(_owner)
    bpy.msgbus.subscribe_rna(key=(bpy.types.PreferencesView, 'language'), owner=_owner,
                             args=(), notify=_language_changed)
    _enabled = True


def unregister_translations() -> None:
    """Release the subscription and any registered translation domain."""
    global _enabled, _binding, _registered
    _enabled = False
    bpy.msgbus.clear_by_owner(_owner)
    if _registered:
        bpy.app.translations.unregister(DOMAIN)
    _registered = False
    _binding = None


def current_locale() -> str:
    """Return the language used by this extension."""
    active, override = _selection()
    if _enabled and _binding != (active, override):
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
