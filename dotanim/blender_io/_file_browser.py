# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared file picker and bounded Unity clip preview."""

from collections.abc import Sequence
from pathlib import Path

import bpy

from ..core._yaml_anim import parse_bool, parse_float, parse_string
from ..core._yaml_bindings import is_humanoid_float_track
from ..core.ir import FloatTrack
from ._ui_common import label_multiline
from .i18n import current_locale, t, tf


def inspect_anim_header(path: Path) -> tuple[str, str, float | None]:
    """Read a bounded AnimationClip metadata preview without parsing curve keys."""
    with path.open('rb') as source:
        data = source.read(512 * 1024 + 1)
    complete = len(data) <= 512 * 1024
    lines = data[: 512 * 1024].decode('utf-8-sig', errors='replace').splitlines()
    if not complete:
        lines.pop()
    name, rate, legacy, humanoid = path.stem, None, False, False
    in_clip, in_floats = False, False
    field_indent = None
    float_entry: dict[str, str | int] | None = None

    def flush_float_entry() -> None:
        nonlocal humanoid, float_entry
        if float_entry is not None:
            track = FloatTrack(
                path=str(float_entry.get('path', '')),
                attribute=str(float_entry.get('attribute', '')),
                class_id=int(float_entry.get('class_id', 0)),
                script=str(float_entry.get('script', '{fileID: 0}')),
            )
            humanoid |= is_humanoid_float_track(track)
            float_entry = None

    for line in lines:
        content = line.lstrip()
        if not content or content.startswith('#'):
            continue
        indent = len(line) - len(content)
        if indent == 0:
            if in_clip:
                complete = True
                break
            in_clip = content.startswith('AnimationClip:')
            continue
        if not in_clip:
            continue
        field_indent = indent if field_indent is None else field_indent
        if indent == field_indent and not content.startswith('-'):
            flush_float_entry()
            key, _, value = content.partition(':')
            value = value.strip()
            in_floats = key == 'm_FloatCurves'
            if key == 'm_Name':
                name = parse_string(value)
            elif key == 'm_SampleRate':
                rate = parse_float(value)
            elif key == 'm_Legacy':
                legacy = parse_bool(value)
        elif in_floats:
            if content.startswith('- '):
                flush_float_entry()
                float_entry = {}
                content = content[2:].lstrip()
            elif content == '-':
                flush_float_entry()
                float_entry = {}
                continue
            if float_entry is None:
                continue
            key, _, value = content.partition(':')
            value = value.strip()
            if key == 'attribute':
                float_entry['attribute'] = parse_string(value)
            elif key == 'path':
                float_entry['path'] = parse_string(value)
            elif key == 'classID':
                try:
                    float_entry['class_id'] = int(value)
                except ValueError:
                    pass
            elif key == 'script' and value:
                float_entry['script'] = value
    flush_float_entry()
    if not in_clip:
        raise ValueError('No AnimationClip mapping found in Unity YAML')
    if legacy:
        kind = 'Legacy'
    elif humanoid:
        kind = 'Humanoid'
    else:
        kind = 'Generic' if complete else 'Type pending import'
    return name, kind, rate


class _FilePicker:
    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if self.properties.is_property_set("filepath") and self.filepath:
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}


class _SaveFilePicker(_FilePicker):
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


class _ImportFilePicker(_FilePicker):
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
                    stamp = str(path), path.stat().st_mtime_ns, current_locale()
                    if getattr(self, '_preview_stamp', None) == stamp:
                        return False
                    name, kind, rate = inspect_anim_header(path)
                    preview = tf('{name} · {kind}', name=name, kind=t(kind))
                    if rate is not None:
                        preview += tf(' · {rate:g} FPS', rate=rate)
                    self._preview_stamp = stamp
                except (OSError, ValueError):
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
