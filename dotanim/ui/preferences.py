# SPDX-License-Identifier: GPL-3.0-or-later
"""DotAnim add-on preferences and support controls."""

import bpy

from ..platform.i18n import CONTEXT, on_language_updated, t
from ..platform.namespace import EXTENSION_MODULE
from ..blender_io._ui_common import draw_support_links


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

    def draw(self, context) -> None:
        self.layout.prop(self, 'language_override', text=t('Language'), translate=False)
        self.layout.operator(
            "dotanim.copy_diagnostic_info", text=t('Copy Diagnostic Info'), translate=False,
        )
        draw_support_links(self.layout)
