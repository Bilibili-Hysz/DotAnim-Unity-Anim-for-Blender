# SPDX-License-Identifier: GPL-3.0-or-later
"""File pickers with custom properties for live AnimationClip header previews.

Blender calls the picker check callback as selection changes, using the picker
properties to refresh the preview before the import operator runs.
"""

from collections.abc import Sequence
from math import ceil, floor, isfinite
from pathlib import Path

import bpy

from ..core.codec import inspect_anim_preview
from ..platform.i18n import t, tf
from ..platform.namespace import rig_options
from .common import active_armature, label_multiline, mapping_status, scene_fps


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
        previous = getattr(self, '_preview_data', None)
        stamp = getattr(self, '_preview_stamp', None)
        data, new_stamp, summary = None, None, ''
        if len(self.files) > 1:
            summary = tf('{count} clips selected', count=len(self.files))
        else:
            paths = selected_paths(self.filepath, self.directory, self.files)
            if paths and (path := paths[0]).suffix.casefold() == '.anim':
                try:
                    info = path.stat()
                    new_stamp = str(path), info.st_mtime_ns, info.st_size
                    data = previous if new_stamp == stamp else inspect_anim_preview(path)
                    summary = tf('{name} · {kind}', name=data.name, kind=t(data.clip_type))
                    if data.sample_rate is not None:
                        summary += tf(' · {rate:g} FPS', rate=data.sample_rate)
                except (OSError, ValueError):
                    new_stamp = None
                    summary = t('AnimationClip preview unavailable')
        self._preview_data, self._preview_stamp = data, new_stamp
        changed = stamp != new_stamp or self.metadata_preview != summary
        if self.metadata_preview != summary:
            self.metadata_preview = summary
        return changed

    def draw_preview(self, context: bpy.types.Context) -> None:
        if len(self.files) > 1:
            self.layout.box().label(
                text=tf('{count} clips selected', count=len(self.files)), icon='ACTION', translate=False,
            )
            return
        preview = getattr(self, '_preview_data', None)
        if preview is None:
            if self.metadata_preview:
                self.layout.box().label(
                    text=t('AnimationClip preview unavailable') if self.filepath else self.metadata_preview,
                    icon='ACTION', translate=False,
                )
            return
        card = self.layout.box()
        card.row().label(text=preview.name, icon='ACTION', translate=False)
        kind = t(preview.clip_type)
        if preview.loop_time:
            kind += f" · {t('Loop')}"
        fps_label = tf('{rate:g} FPS', rate=preview.sample_rate) if preview.sample_rate is not None else '—'
        rows = [('Type', kind), ('FPS', fps_label)]
        if (preview.start_time is not None and preview.stop_time is not None
                and isfinite(preview.start_time) and isfinite(preview.stop_time)
                and preview.stop_time >= preview.start_time):
            duration = preview.stop_time - preview.start_time
            clip_rate = preview.sample_rate if preview.sample_rate is not None else 60.0
            rate = clip_rate if self.use_clip_fps else scene_fps(context.scene)
            start = self.frame_start + preview.start_time * rate
            end = self.frame_start + preview.stop_time * rate
            if isfinite(duration) and isfinite(start) and isfinite(end):
                rows.append(('Duration', tf('{duration:g} s', duration=duration)))
                rows.append(('Frames', f'{floor(start)}–{ceil(end)}'))
        tags = []
        if preview.has_bones:
            tags.append(t('Bones'))
        if preview.has_blendshapes:
            tags.append(t('BlendShapes'))
        if preview.event_count:
            tags.append(tf('Events ({count})', count=preview.event_count))
        if preview.unsupported_sections:
            tags.append(t('Skipped'))
        rows.append(('Content', ' · '.join(tags) or '—'))
        for name, value in rows:
            split = card.split(factor=0.38)
            split.label(text=t(name), translate=False)
            split.label(text=value, translate=False)
        rig = active_armature(context)
        if preview.clip_type == 'Humanoid' and rig is not None:
            states, _ = mapping_status(rig, rig_options(rig).bone_mappings)
            if states.get('Hips') != 'MAPPED':
                warning = self.layout.row()
                warning.alert = True
                label_multiline(warning, 'Armature has no Humanoid mapping', context.region.width, icon='ERROR',
                                ui_scale=context.preferences.system.ui_scale)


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
