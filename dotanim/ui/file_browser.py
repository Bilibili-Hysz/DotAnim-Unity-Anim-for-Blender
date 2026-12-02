# SPDX-License-Identifier: GPL-3.0-or-later
"""File pickers with custom properties for live AnimationClip header previews.

Blender calls the picker check callback as selection changes, using the picker
properties to refresh the preview before the import operator runs.
"""

from collections.abc import Sequence
from pathlib import Path

import bpy

from ..core.codec import inspect_anim_header
from .common import label_multiline
from ..platform.i18n import current_locale, t, tf


class FilePicker:
    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if self.properties.is_property_set("filepath") and self.filepath:
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}


class SaveFilePicker(FilePicker):
    """Keep the file browser and exporter pointed at the same save target."""

    check_existing: bpy.props.BoolProperty(default=True, options={'HIDDEN'})
    filename_ext: str

    def _save_filepath(self, filepath: str) -> str:
        return bpy.path.ensure_ext(filepath, self.filename_ext)

    def check(self, context: bpy.types.Context) -> bool:
        """Normalize the destination before Blender checks for an overwrite."""
        if not self.filepath or self.filepath.endswith(('/', '\\')):
            return False
        normalized = self._save_filepath(self.filepath)
        if normalized == self.filepath:
            return False
        self.filepath = normalized
        return True


class ImportFilePicker(FilePicker):
    """Preview the selected file and share its path resolution."""

    def check(self, context: bpy.types.Context) -> bool:
        """Refresh metadata when Blender changes the file selection."""
        if self.files and len(self.files) > 1:
            preview = tf('{count} clips selected', count=len(self.files))
        else:
            filename = self.files[0].name if self.files else ''
            path = (
                Path(bpy.path.abspath(self.directory)) / filename
                if filename
                else Path(bpy.path.abspath(self.filepath))
            )
            if path.suffix.casefold() != '.anim':
                preview = ''
            else:
                try:
                    info = path.stat()
                    stamp = str(path), info.st_mtime_ns, info.st_size, current_locale()
                    if getattr(self, '_preview_stamp', None) == stamp:
                        return False
                    name, kind, rate = inspect_anim_header(path)
                    preview = tf('{name} · {kind}', name=name, kind=t(kind))
                    if rate is not None:
                        preview += tf(' · {rate:g} FPS', rate=rate)
                    self._preview_stamp = stamp
                except (OSError, ValueError):
                    self._preview_stamp = None
                    preview = t('AnimationClip preview unavailable')
        if preview == self.metadata_preview:
            return False
        if not preview or len(self.files) > 1:
            self._preview_stamp = None
        self.metadata_preview = preview
        return True

    def draw_preview(self, context: bpy.types.Context) -> None:
        if self.metadata_preview:
            label_multiline(
                self.layout.box(),
                self.metadata_preview,
                context.region.width,
                icon='ACTION',
                ui_scale=context.preferences.system.ui_scale,
            )


def selected_paths(
    filepath: str,
    directory: str,
    files: Sequence[bpy.types.OperatorFileListElement],
) -> list[Path]:
    """Resolve a single path or an ordered set of file browser selections."""
    path = Path(bpy.path.abspath(filepath))
    if not files:
        return [path] if filepath else []
    folder = Path(bpy.path.abspath(directory)) if directory else path.parent
    return list(dict.fromkeys(folder / file.name for file in files if file.name))
