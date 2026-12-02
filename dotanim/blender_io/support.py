# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare support diagnostics from allowlisted values without user data."""

import bpy

from ..core.humanoid import auto_map_humanoid_bones
from ..platform.diagnostics_env import detect_gpu_backend, detect_os_name, get_last_error, record_error
from ..platform.i18n import t, tf
from ..platform.namespace import DISPLAY_NAME, EXTENSION_ID, VERSION
from ..state.rig_profile import get_stored_bone_map
from ._ui_common import active_armature

__all__ = ['diagnostic_markdown', 'record_error']


def _diagnostic_fields(context: bpy.types.Context) -> dict[str, str | int]:
    os_name = detect_os_name() or t('Unknown')
    backend = detect_gpu_backend(context) or t('Unknown')
    rig = active_armature(context)
    bones = rig.data.bones if rig is not None else ()
    rig_type = t('No Armature')
    if rig is not None:
        parents = {bone.name: bone.parent.name if bone.parent else None for bone in bones}
        mapping = get_stored_bone_map(rig) or auto_map_humanoid_bones(parents, parent_map=parents)
        rig_type = t('Humanoid' if mapping.get('Hips') in parents else 'Generic')
    error = get_last_error()
    last_error = (tf('{operation}: {category}', operation=t(error[0]), category=t(error[1]))
                  if error else t('None'))
    return {
        'OS': os_name, 'Blender Version': '.'.join(map(str, bpy.app.version)), 'GPU Backend': backend,
        'Extension ID': EXTENSION_ID, 'Extension Name': DISPLAY_NAME, 'Extension Version': VERSION,
        'Armature Bone Count': len(bones), 'Inferred Rig Type': rig_type, 'Last Error': last_error,
    }


def _format_diagnostics(name: str, fields: dict[str, str | int]) -> str:
    title = tf('{name} Diagnostics', name=name)
    return f'## {title}\n\n' + ''.join(f'- **{t(label)}**: {value}\n' for label, value in fields.items())


def diagnostic_markdown(context: bpy.types.Context) -> str:
    """Describe the runtime and active armature with no paths or asset names."""
    fields = _diagnostic_fields(context)

    return _format_diagnostics(DISPLAY_NAME, fields)
