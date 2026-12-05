# SPDX-License-Identifier: GPL-3.0-or-later
"""DotAnim add-on preferences and support controls."""

import bpy

from ..platform.i18n import CONTEXT, localized_enum, on_language_updated, t
from ..platform.namespace import EXTENSION_MODULE, RIG_PROPERTY, rig_options
from ..state.rig_profile import PROFILE_KEY
from ..state.rig_settings import CLIP_FPS_TOOLTIP, EXPORT_YAML_VERSIONS, FRAME_RANGE_TOOLTIP, PREFIX_TOOLTIP
from .common import draw_properties, draw_support_links


_FRAME_DEFAULTS = (
    ('use_clip_fps', 'use_clip_fps', 'default_use_clip_fps'),
    ('set_frame_range', 'set_frame_range_on_import', 'default_set_frame_range'),
)


def import_frame_defaults(armature):
    """Read effective import preferences without seeding properties during file selection."""
    settings = rig_options(armature) if armature.is_property_set(RIG_PROPERTY) else None
    addon = bpy.context.preferences.addons.get(EXTENSION_MODULE)
    use_preferences = addon is not None and PROFILE_KEY not in armature and armature.is_editable
    return {name: getattr(addon.preferences, preference)
            if use_preferences and (settings is None or not settings.is_property_set(prop))
            else getattr(settings, prop, False)
            for name, prop, preference in _FRAME_DEFAULTS}


def apply_new_rig_defaults(armature: bpy.types.Object, *, include_frames=True) -> None:
    """Seed unset settings once on an editable rig without a saved profile."""
    addon = bpy.context.preferences.addons.get(EXTENSION_MODULE)
    if addon is None or PROFILE_KEY in armature or not armature.is_editable:
        return
    settings = rig_options(armature)
    for name, preference in (
        ('export_yaml_version', 'default_yaml_version'),
        *((prop, pref) for _, prop, pref in _FRAME_DEFAULTS if include_frames),
        ('export_include_armature_prefix', 'default_include_armature_prefix'),
    ):
        if not settings.is_property_set(name):
            setattr(settings, name, getattr(addon.preferences, preference))


class DOTANIM_AP_preferences(bpy.types.AddonPreferences):
    """Choose a language for the extension independently of Blender's interface."""

    bl_idname = EXTENSION_MODULE

    language_override: bpy.props.EnumProperty(
        name='Language', translation_context=CONTEXT, default='AUTO', update=on_language_updated,
        items=(
            ('AUTO', 'Follow Blender Language', 'Use the language selected in Blender Preferences'),
            ('en_US', 'English', 'Use English for this extension'),
            ('zh_HANS', 'Simplified Chinese', 'Use Simplified Chinese for this extension'),
            ('zh_HANT', 'Traditional Chinese', 'Use Traditional Chinese for this extension'),
            ('ja_JP', 'Japanese', 'Use Japanese for this extension'),
        ),
    )
    default_yaml_version: bpy.props.EnumProperty(
        name='Unity YAML Version', translation_context=CONTEXT, default=0, items=localized_enum(EXPORT_YAML_VERSIONS),
    )
    default_use_clip_fps: bpy.props.BoolProperty(
        name='Use Clip FPS', translation_context=CONTEXT, default=False, description=CLIP_FPS_TOOLTIP,
    )
    default_set_frame_range: bpy.props.BoolProperty(
        name='Set Scene Frame Range', translation_context=CONTEXT, default=False, description=FRAME_RANGE_TOOLTIP,
    )
    default_include_armature_prefix: bpy.props.BoolProperty(
        name='Include Armature Prefix', translation_context=CONTEXT, default=True, description=PREFIX_TOOLTIP,
    )

    def draw(self, context) -> None:
        self.layout.prop(self, 'language_override', text=t('Language'), translate=False)
        defaults = self.layout.box()
        defaults.label(text=t('New Rig Defaults'), translate=False)
        draw_properties(defaults, self, (
            'default_yaml_version', 'default_use_clip_fps', 'default_set_frame_range', 'default_include_armature_prefix',
        ))
        self.layout.operator(
            "dotanim.copy_diagnostic_info", text=t('Copy Diagnostic Info'), translate=False,
        )
        draw_support_links(self.layout)
