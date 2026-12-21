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
from ..core.humanoid import auto_map_humanoid_bones
from ..pipeline.humanoid_calibration import stored_avatar_description
from ..platform.action_io import slot_binding_key
from ..platform.i18n_catalog import CONTEXT
from ..platform.session_state import cache_revision
from ..state import rig_profile
from .common import (
    active_anim_target,
    active_armature,
    active_clip_binding,
    label_joined,
    label_multiline,
    scene_fps,
)


def _probe_auto_map_count(rig, signature) -> int:
    parents = {name: parent for name, parent, _ in signature}
    deform_bones = {name for name, _, deform in signature if deform} or None
    try:
        description = stored_avatar_description(rig, include_pending=True)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return 0
    mapping = auto_map_humanoid_bones(
        parents, parent_map=parents, deform_bones=deform_bones, human_description=description
    )
    return len(mapping) if "Hips" in mapping else 0


def picker_binding(context, *, bind_action=True):
    rig = active_anim_target(context)
    action, slot = active_clip_binding(context, rig) if bind_action else (None, None)
    scene = getattr(context, "scene", None)
    return (
        scene.session_uid if scene is not None else 0,
        rig.session_uid if rig is not None else 0,
        action.session_uid if action is not None else 0,
        slot_binding_key(action, slot) if action is not None else "",
    )


def revalidate_picker(operator, context, *, bind_action=True):
    binding = getattr(operator, "_picker_binding", None)
    if binding is not None and binding != picker_binding(context, bind_action=bind_action):
        operator.report({"WARNING"}, "The target or Action changed. Reopen the file picker.")
        return False
    return True


def _bone_signature(bones):
    nearest = {}
    signature = []
    for bone in bones:
        if bone.length <= 0.0:
            continue
        parent = bone.parent
        skipped = []
        while parent is not None and parent.length <= 0.0:
            if parent.name in nearest:
                parent = nearest[parent.name]
                break
            skipped.append(parent.name)
            parent = parent.parent
        nearest.update(dict.fromkeys(skipped, parent))
        signature.append((bone.name, parent.name if parent else None, bone.use_deform))
    return signature


class FilePicker:
    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if self.properties.is_property_set("filepath") and self.filepath:
            return self.execute(context)
        self._picker_binding = picker_binding(context)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}


class SaveFilePicker(FilePicker):
    """Keep the file browser and exporter pointed at the same save target."""

    check_existing: bpy.props.BoolProperty(default=True, options={"HIDDEN", "SKIP_SAVE"})
    filename_ext: str

    def _save_filepath(self, filepath: str) -> str:
        return bpy.path.ensure_ext(filepath, self.filename_ext)

    def check(self, context: bpy.types.Context) -> bool:
        """Normalize the destination before Blender checks for an overwrite."""
        if not self.filepath or self.filepath.endswith(("/", "\\")):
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
        previous = getattr(self, "_preview_data", None)
        stamp = getattr(self, "_preview_stamp", None)
        data, new_stamp, summary = None, None, ""
        if len(self.files) > 1:
            summary = bpy.app.translations.pgettext_iface("{count} clips selected", CONTEXT).format(
                count=len(self.files)
            )
        else:
            paths = selected_paths(self.filepath, self.directory, self.files)
            if paths and (path := paths[0]).suffix.casefold() == ".anim":
                try:
                    info = path.stat()
                    new_stamp = str(path), info.st_mtime_ns, info.st_size
                    if new_stamp == stamp:
                        data = previous
                        summary = self.metadata_preview
                    else:
                        data = inspect_anim_preview(path)
                        summary = bpy.app.translations.pgettext_iface("{name} · {kind}", CONTEXT).format(
                            name=data.name,
                            kind=bpy.app.translations.pgettext_iface(data.clip_type, CONTEXT),
                        )
                        if data.sample_rate is not None:
                            summary += bpy.app.translations.pgettext_iface(" · {rate:g} FPS", CONTEXT).format(
                                rate=data.sample_rate
                            )
                except (OSError, ValueError):
                    data = None
                    summary = bpy.app.translations.pgettext_iface("AnimationClip preview unavailable", CONTEXT)
        self._preview_data, self._preview_stamp = data, new_stamp
        changed = stamp != new_stamp or self.metadata_preview != summary
        if self.metadata_preview != summary:
            self.metadata_preview = summary
        probe = getattr(self, "_auto_map_probe", None)
        rig = active_armature(context) if data is not None and data.clip_type == "Humanoid" else None
        if rig is None or rig_profile.peek_stored_bone_map(rig):
            self._auto_map_probe = None
            return changed or probe is not None
        bones = rig.data.edit_bones if rig.mode == "EDIT" else rig.data.bones
        probe_key = (rig.session_uid, rig.mode, len(bones), cache_revision())
        if probe is None or probe[0] != probe_key:
            self._auto_map_probe = probe_key, _probe_auto_map_count(rig, _bone_signature(bones))
            changed = True
        return changed

    def draw_preview(self, context: bpy.types.Context) -> None:
        if len(self.files) > 1:
            self.layout.box().label(
                text=bpy.app.translations.pgettext_iface("{count} clips selected", CONTEXT).format(
                    count=len(self.files)
                ),
                icon="ACTION",
                translate=False,
            )
            return
        preview = getattr(self, "_preview_data", None)
        if preview is None:
            if self.metadata_preview:
                if self.filepath or self.files:
                    self.layout.box().label(text="AnimationClip preview unavailable", icon="ACTION", text_ctxt=CONTEXT)
                else:
                    self.layout.box().label(text=self.metadata_preview, icon="ACTION", translate=False)
            return
        card = self.layout.box()
        card.row().label(text=preview.name, icon="ACTION", translate=False)
        kind = [preview.clip_type, "Loop"] if preview.loop_time else [preview.clip_type]
        fps_label = (
            bpy.app.translations.pgettext_iface("{rate:g} FPS", CONTEXT).format(rate=preview.sample_rate)
            if preview.sample_rate is not None
            else "—"
        )
        rows = [("Type", kind, True), ("FPS", [fps_label], False)]
        if (
            preview.start_time is not None
            and preview.stop_time is not None
            and isfinite(preview.start_time)
            and isfinite(preview.stop_time)
            and preview.stop_time >= preview.start_time
        ):
            duration = preview.stop_time - preview.start_time
            clip_rate = preview.sample_rate if preview.sample_rate is not None else 60.0
            rate = clip_rate if self.use_clip_fps else scene_fps(context.scene)
            start = self.frame_start + preview.start_time * rate
            end = self.frame_start + preview.stop_time * rate
            if isfinite(duration) and isfinite(start) and isfinite(end):
                rows.append(
                    (
                        "Duration",
                        [bpy.app.translations.pgettext_iface("{duration:g} s", CONTEXT).format(duration=duration)],
                        False,
                    )
                )
                frames = bpy.app.translations.pgettext_iface("{start:g}–{end:g}f", CONTEXT).format(
                    start=floor(start), end=ceil(end)
                )
                rows.append(("Frames", [frames], False))
        tags = []
        if preview.has_bones:
            tags.append(bpy.app.translations.pgettext_iface("Bones", CONTEXT))
        if preview.has_blendshapes:
            tags.append(bpy.app.translations.pgettext_iface("BlendShapes", CONTEXT))
        if preview.event_count:
            tags.append(
                bpy.app.translations.pgettext_iface("Events ({count})", CONTEXT).format(count=preview.event_count)
            )
        if preview.unsupported_sections:
            tags.append(bpy.app.translations.pgettext_iface("Skipped", CONTEXT))
        rows.append(("Content", tags or ["—"], False))
        for name, values, translate in rows:
            split = card.split(factor=0.38)
            split.label(text=name, text_ctxt=CONTEXT)
            label_joined(split, values, translate=translate)
        rig = active_armature(context)
        if preview.clip_type == "Humanoid" and rig is None:
            self.layout.label(text="Humanoid clips require an Armature object", text_ctxt=CONTEXT, icon="ERROR")
        if preview.clip_type == "Humanoid" and rig is not None:
            bindings = rig_profile.peek_stored_bone_map(rig)
            bones = rig.data.edit_bones if rig.mode == "EDIT" else rig.data.bones
            hips = bindings.get("Hips")
            if not hips or bones.get(hips) is None or tuple(bindings.values()).count(hips) > 1:
                probe = getattr(self, "_auto_map_probe", None)
                auto_map_count = (
                    probe[1] if probe and probe[0][:2] == (rig.session_uid, rig.mode) and not bindings else 0
                )
                notice = self.layout.row()
                if getattr(self, "auto_map_unmapped", True) and auto_map_count:
                    text = bpy.app.translations.pgettext_iface(
                        "Auto-map will bind {count} Humanoid bones on import", CONTEXT
                    ).format(count=auto_map_count)
                    icon = "INFO"
                else:
                    notice.alert = True
                    text = (
                        "Armature has no Humanoid mapping"
                        if self.auto_map_unmapped
                        else "Auto-map is off; map Hips before importing"
                    )
                    icon = "ERROR"
                label_multiline(
                    notice,
                    text,
                    context.region.width,
                    icon=icon,
                    ui_scale=context.preferences.system.ui_scale,
                    translate=icon != "INFO",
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
