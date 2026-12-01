# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare support diagnostics from allowlisted values without user data."""

from platform import system

import bpy

from ..core._edition import IS_PRO
from ..core.humanoid import auto_map_humanoid_bones
from ..core.ir import ADDON_VERSION
from .namespace import lite_enabled, pro_active

_last_error: tuple[str, str] | None = None
_ERRORS = {'Import', 'Export', 'Mapping', 'Preset Migration', 'Retarget', 'Animation'}


def record_error(operation: str, error: Exception) -> None:
    """Remember an operation and a fixed error category, omitting exception text."""
    if operation not in _ERRORS:
        raise ValueError(operation)
    global _last_error
    category = ('File access error' if isinstance(error, OSError) else
                'Invalid input' if isinstance(error, (ValueError, KeyError)) else 'Operation failed')
    _last_error = operation, category


def diagnostic_markdown(context: bpy.types.Context) -> str:
    """Describe the runtime and active armature with no paths or asset names."""
    from .i18n import ADDON_ID, t, tf
    from .rig_settings import get_stored_bone_map
    from .ui_state import active_armature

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
    fields = (
        ('OS', os_name), ('Blender Version', '.'.join(map(str, bpy.app.version))), ('GPU Backend', backend),
        ('Extension ID', ADDON_ID.rsplit('.', 1)[-1]), ('Edition', 'DotAnim Pro' if IS_PRO else 'DotAnim'),
        ('Extension Version', ADDON_VERSION), ('DotAnim and Pro Active', t('Yes' if pro_active() and lite_enabled(context) else 'No')),
        ('Armature Bone Count', len(bones)), ('Inferred Rig Type', rig_type), ('Last Error', last_error),
    )
    return f"## {t('DotAnim Diagnostics')}\n\n" + ''.join(f'- **{t(label)}**: {value}\n' for label, value in fields)
