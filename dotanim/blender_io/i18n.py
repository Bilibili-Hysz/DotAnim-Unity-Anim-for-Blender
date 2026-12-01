# SPDX-License-Identifier: GPL-3.0-or-later
"""Register the extension's translations and format localized UI messages."""

# Keep bpy.props annotations evaluated for Blender RNA registration.
import bpy

from ..core._edition import IS_PRO
from ..core.i18n_catalog import Message, TRANSLATIONS, lookup_translation
from .namespace import OPERATOR_PREFIX, lite_enabled, pro_active

DOMAIN = __package__
ADDON_ID = __package__.rsplit('.', 1)[0]
CONTEXT = 'DotAnim Pro' if IS_PRO else 'DotAnim'
_owner = object()
_enabled = False
_registered = False
_binding = None
_english_flags: set[str] = set()


def _selection() -> tuple[str, str]:
    addon = bpy.context.preferences.addons.get(ADDON_ID)
    override = getattr(addon.preferences, 'language_override', 'AUTO') if addon else 'AUTO'
    return bpy.app.translations.locale, override


def _sync_translations(binding: tuple[str, str]) -> None:
    global _binding, _registered
    active, override = binding
    _native_english_translation(active == 'en_US' and override not in {'AUTO', 'en_US'})
    if _binding == binding:
        return
    if _registered:
        bpy.app.translations.unregister(DOMAIN)
        _registered = False
    if override != 'en_US':
        catalog = {
            locale: {(CONTEXT, msgid): text for (_, msgid), text in messages.items()}
            for locale, messages in TRANSLATIONS.items() if locale != 'en_US'
        }
        for locale, messages in catalog.items():
            key = 'Unity AnimationClip or Avatar Mapping'
            messages['*', key] = lookup_translation(locale, key)
        if override != 'AUTO':
            # Include every selectable Blender locale so native RNA text follows the
            # override even before Blender dispatches a language-change notification.
            messages = catalog[override]
            catalog = dict.fromkeys(bpy.app.translations.locales, messages)
            catalog[active] = messages
        bpy.app.translations.register(DOMAIN, catalog)
        _registered = True
    _binding = binding


def _native_english_translation(enable: bool) -> None:
    # Blender 4.2 can disable UI and tooltip translation automatically in English.
    # Enable native text lookup for the override and restore the temporary flags.
    view = bpy.context.preferences.view
    if enable:
        for name in ('use_translate_interface', 'use_translate_tooltips'):
            if not getattr(view, name):
                setattr(view, name, True)
                _english_flags.add(name)
    elif _english_flags:
        if bpy.app.translations.locale == 'en_US':
            for name in _english_flags:
                setattr(view, name, False)
        _english_flags.clear()


def _language_changed() -> None:
    _sync_translations(_selection())
    if IS_PRO:
        from . import silhouette_overlay

        silhouette_overlay.update_status_hint(bpy.context)
    manager = bpy.context.window_manager
    if manager:
        for window in manager.windows:
            for area in window.screen.areas if window.screen else ():
                area.tag_redraw()


def _update_language(_preferences, _context) -> None:
    if _enabled:
        _language_changed()


class DOTANIM_PRO_AP_preferences(bpy.types.AddonPreferences):
    """Choose a language for the extension independently of Blender's interface."""

    bl_idname = __package__.rsplit('.', 1)[0]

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
        self.layout.prop(self, 'language_override')
        note = coexistence_note(context)
        if note:
            self.layout.label(text=t(note), translate=False, icon='INFO')
        self.layout.operator(f'{OPERATOR_PREFIX}.copy_diagnostic_info')
        if IS_PRO:
            self.layout.operator('dotanim_pro.import_lite_presets_folder')
        row = self.layout.row(align=True)
        row.operator('wm.url_open', text=t('Online Manual'), translate=False).url = 'https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender#readme'
        row.operator('wm.url_open', text=t('Report a Bug'), translate=False).url = 'https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/issues/new'


def coexistence_note(context: 'bpy.types.Context') -> str:
    """Return the preference notice for this edition when both are active."""
    if IS_PRO and lite_enabled(context):
        return 'DotAnim is also enabled. You can safely disable or uninstall it.'
    if not IS_PRO and pro_active():
        return 'DotAnim Pro is active and manages the workspace.'
    return ''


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
    _native_english_translation(False)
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
    return lookup_translation(current_locale(), msgid, context)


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
