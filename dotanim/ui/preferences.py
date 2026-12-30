# SPDX-License-Identifier: GPL-3.0-or-later
"""DotAnim add-on preferences and support controls."""

import bpy

from ..platform.i18n_catalog import CONTEXT
from ..platform.namespace import EXTENSION_MODULE, rig_options, stored_rig_options
from ..state import rig_profile
from ..state.rig_settings import (
    CLIP_FPS_TOOLTIP,
    DOTANIM_PG_rig_settings,
    EXPORT_YAML_VERSIONS,
    FRAME_RANGE_TOOLTIP,
    PREFIX_TOOLTIP,
)
from .common import draw_support_links

_FRAME_DEFAULTS = (
    ("use_clip_fps", "use_clip_fps", "default_use_clip_fps"),
    ("set_frame_range", "set_frame_range_on_import", "default_set_frame_range"),
)
_EXPORT_DEFAULTS = {
    "export_yaml_version": "default_yaml_version",
    "export_include_armature_prefix": "default_include_armature_prefix",
}


def _new_rig_preferences(armature):
    addon = bpy.context.preferences.addons.get(EXTENSION_MODULE)
    if addon is not None and armature is not None and rig_profile.PROFILE_KEY not in armature and armature.is_editable:
        return addon.preferences
    return None


def import_frame_defaults(armature):
    """Read effective import preferences without seeding properties during file selection."""
    settings = stored_rig_options(armature)
    preferences = _new_rig_preferences(armature)
    properties = DOTANIM_PG_rig_settings.bl_rna.properties
    defaults = {}
    for name, prop, preference in _FRAME_DEFAULTS:
        if preferences is not None and (settings is None or not settings.is_property_set(prop)):
            defaults[name] = getattr(preferences, preference)
        else:
            defaults[name] = properties[prop].default if settings is None else getattr(settings, prop)
    return defaults


def export_defaults(armature, property_names):
    """Read effective export preferences and pending calibration without allocating rig settings."""
    settings = stored_rig_options(armature)
    preferences = _new_rig_preferences(armature)
    properties = DOTANIM_PG_rig_settings.bl_rna.properties
    defaults = {}
    for name in property_names:
        if (
            preferences is not None
            and name in _EXPORT_DEFAULTS
            and (settings is None or not settings.is_property_set(name))
        ):
            defaults[name] = getattr(preferences, _EXPORT_DEFAULTS[name])
        else:
            defaults[name] = properties[name].default if settings is None else getattr(settings, name)
    if armature is not None and armature.type == "ARMATURE" and "has_translation_dof" in defaults:
        pending = rig_profile.pending_calibration_profile(armature, settings)
        if pending:
            defaults["has_translation_dof"] = bool(pending.get("has_translation_dof", False))
    return defaults


def new_rig_defaults(armature: bpy.types.Object | None, *, include_frames=True) -> dict:
    """Read values to seed after a new rig is successfully configured."""
    preferences = _new_rig_preferences(armature)
    if preferences is None:
        return {}
    names = dict(_EXPORT_DEFAULTS)
    if include_frames:
        names.update((prop, pref) for _, prop, pref in _FRAME_DEFAULTS)
    return {name: getattr(preferences, preference) for name, preference in names.items()}


def prepare_rig(armature: bpy.types.Object | None, *, defaults=None) -> bpy.types.Object | None:
    """Load saved settings and seed defaults when an operator uses a rig."""
    if armature is not None and armature.is_editable:
        rig_profile.hydrate_rig_profile(armature)
        defaults = new_rig_defaults(armature) if defaults is None else defaults
        if defaults:
            settings = rig_options(armature)
            for name, value in defaults.items():
                if not settings.is_property_set(name):
                    setattr(settings, name, value)
    return armature


class DOTANIM_AP_preferences(bpy.types.AddonPreferences):
    """Set preferences for newly configured rigs."""

    bl_idname = EXTENSION_MODULE
    bl_translation_context = CONTEXT

    max_anim_file_mb: bpy.props.IntProperty(
        name="Max .anim File Size (MiB)",
        translation_context=CONTEXT,
        description="Safety limit for importing, overwriting, backing up and restoring .anim files",
        default=1024,
        min=64,
        max=4096,
    )
    default_yaml_version: bpy.props.EnumProperty(
        name="Unity Format",
        translation_context=CONTEXT,
        default="V7",
        items=EXPORT_YAML_VERSIONS,
    )
    default_use_clip_fps: bpy.props.BoolProperty(
        name="Use Clip FPS",
        translation_context=CONTEXT,
        default=False,
        description=CLIP_FPS_TOOLTIP,
    )
    default_set_frame_range: bpy.props.BoolProperty(
        name="Set Scene Frame Range",
        translation_context=CONTEXT,
        default=True,
        description=FRAME_RANGE_TOOLTIP,
    )
    default_include_armature_prefix: bpy.props.BoolProperty(
        name='Include Root Path ("Armature/...")',
        translation_context=CONTEXT,
        default=True,
        description=PREFIX_TOOLTIP,
    )

    def draw(self, context) -> None:
        self.layout.prop(self, "max_anim_file_mb")
        defaults = self.layout.box()
        defaults.label(text="New Rig Defaults", text_ctxt=CONTEXT)
        for name in (
            "default_yaml_version",
            "default_use_clip_fps",
            "default_set_frame_range",
            "default_include_armature_prefix",
        ):
            defaults.prop(self, name)
        self.layout.operator(
            "dotanim.copy_diagnostic_info",
            text="Copy Diagnostic Info",
            text_ctxt=CONTEXT,
        )
        draw_support_links(self.layout)
