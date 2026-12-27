# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare support diagnostics from allowlisted values without user data."""

import bpy

from ..core.humanoid import auto_map_humanoid_bones
from ..platform.diagnostics_env import (
    detect_gpu_backend,
    detect_os_name,
    get_last_error,
    record_error,
)
from ..platform.i18n_catalog import CONTEXT
from ..platform.namespace import DISPLAY_NAME, EXTENSION_ID, VERSION
from ..state.rig_profile import peek_stored_bone_map
from .common import active_armature

__all__ = ["diagnostic_markdown", "error_detail", "record_error"]


def error_detail(error: Exception) -> str:
    """Keep reports to a short line and omit filenames from OS errors."""
    reason = error.strerror if isinstance(error, OSError) and error.strerror else str(error)
    detail = " ".join(reason.replace("\x00", " ").split())
    return detail[:180] or type(error).__name__


def _diagnostic_fields(context: bpy.types.Context) -> dict[str, str | int]:
    os_name = detect_os_name()
    backend = detect_gpu_backend(context) or bpy.app.translations.pgettext_iface("Unknown", CONTEXT)
    rig = active_armature(context)
    bones = rig.data.bones if rig is not None else ()
    rig_type = bpy.app.translations.pgettext_iface("No Armature", CONTEXT)
    if rig is not None:
        parents = {bone.name: bone.parent.name if bone.parent else None for bone in bones}
        mapping = peek_stored_bone_map(rig) or auto_map_humanoid_bones(parents, parent_map=parents)
        rig_type = bpy.app.translations.pgettext_iface(
            "Humanoid" if mapping.get("Hips") in parents else "Generic", CONTEXT
        )
    error = get_last_error()
    last_error = (
        bpy.app.translations.pgettext_iface("{operation}: {category}", CONTEXT).format(
            operation=bpy.app.translations.pgettext_iface(error[0], CONTEXT),
            category=bpy.app.translations.pgettext_iface(error[1], CONTEXT),
        )
        if error
        else bpy.app.translations.pgettext_iface("None", CONTEXT)
    )
    return {
        "OS": os_name,
        "Blender Version": ".".join(map(str, bpy.app.version)),
        "GPU Backend": backend,
        "Extension ID": EXTENSION_ID,
        "Extension Name": DISPLAY_NAME,
        "Extension Version": VERSION,
        "Armature Bone Count": len(bones),
        "Inferred Rig Type": rig_type,
        "Last Error": last_error,
    }


def _format_diagnostics(name: str, fields: dict[str, str | int]) -> str:
    title = bpy.app.translations.pgettext_iface("{name} Diagnostics", CONTEXT).format(name=name)
    return f"## {title}\n\n" + "".join(
        f"- **{bpy.app.translations.pgettext_iface(label, CONTEXT)}**: {value}\n" for label, value in fields.items()
    )


def diagnostic_markdown(context: bpy.types.Context) -> str:
    """Describe the runtime and active armature with no paths or asset names."""
    fields = _diagnostic_fields(context)

    return _format_diagnostics(DISPLAY_NAME, fields)
