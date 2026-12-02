# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare support diagnostics from allowlisted values without user data."""

from platform import system

import bpy

from ..core.humanoid import auto_map_humanoid_bones
from .namespace import DISPLAY_NAME, EXTENSION_ID, VERSION

_last_error: tuple[str, str] | None = None
_ERRORS = {'Import', 'Export', 'Mapping'}


def record_error(operation: str, error: Exception) -> None:
    """Remember an operation and a fixed error category, omitting exception text."""
    if operation not in _ERRORS:
        raise ValueError(operation)
    global _last_error
    if isinstance(error, OSError):
        category = 'File access error'
    elif isinstance(error, (ValueError, KeyError)):
        category = 'Invalid input'
    else:
        category = 'Operation failed'
    _last_error = operation, category


def _diagnostic_fields(context: bpy.types.Context) -> dict[str, str | int]:
    from .i18n import t, tf
    from .rig_settings import get_stored_bone_map
    from ._ui_common import active_armature

    os_name = {'Windows': 'Windows', 'Darwin': 'macOS', 'Linux': 'Linux'}.get(system(), t('Unknown'))
    backend = getattr(context.preferences.system, 'gpu_backend', '')
    if not bpy.app.background:
        import gpu

        try:
            backend = gpu.platform.backend_type_get()
        except (RuntimeError, SystemError):
            pass
    backend = {'VULKAN': 'Vulkan', 'OPENGL': 'OpenGL', 'METAL': 'Metal'}.get(backend, t('Unknown'))
    rig = active_armature(context)
    bones = rig.data.bones if rig is not None else ()
    rig_type = t('No Armature')
    if rig is not None:
        parents = {bone.name: bone.parent.name if bone.parent else None for bone in bones}
        mapping = get_stored_bone_map(rig) or auto_map_humanoid_bones(parents, parent_map=parents)
        rig_type = t('Humanoid' if mapping.get('Hips') in parents else 'Generic')
    last_error = (tf('{operation}: {category}', operation=t(_last_error[0]), category=t(_last_error[1]))
                  if _last_error else t('None'))
    return {
        'OS': os_name, 'Blender Version': '.'.join(map(str, bpy.app.version)), 'GPU Backend': backend,
        'Extension ID': EXTENSION_ID, 'Extension Name': DISPLAY_NAME, 'Extension Version': VERSION,
        'Armature Bone Count': len(bones), 'Inferred Rig Type': rig_type, 'Last Error': last_error,
    }


def _format_diagnostics(name: str, fields: dict[str, str | int]) -> str:
    from .i18n import t, tf

    title = tf('{standard} Diagnostics', standard=name)
    return f'## {title}\n\n' + ''.join(f'- **{t(label)}**: {value}\n' for label, value in fields.items())


def diagnostic_markdown(context: bpy.types.Context) -> str:
    """Describe the runtime and active armature with no paths or asset names."""
    from .i18n import t

    fields = _diagnostic_fields(context)

    return _format_diagnostics(DISPLAY_NAME, fields)
