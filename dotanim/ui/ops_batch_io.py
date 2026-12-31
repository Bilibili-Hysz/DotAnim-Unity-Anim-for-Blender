# SPDX-License-Identifier: GPL-3.0-or-later
"""Export the visible clip list to a folder."""

from functools import partial
from os.path import join
from pathlib import Path

import bpy

from ..pipeline import service
from ..pipeline.clip_inspector import cached_rig_action_mask, inspect_rig_clip, visible_rig_action_mask
from ..pipeline.clip_metadata import get_source_path
from ..platform.action_io import active_action_slot
from ..platform.i18n_catalog import CONTEXT
from ..platform.namespace import rig_options
from ..platform.session_state import preferred_io_directory, remember_io_directory
from .common import (
    ActiveTargetOperator,
    active_anim_target,
    batch_progress,
    label_multiline,
    rig_action,
    scene_fps,
)
from .file_browser import picker_binding, revalidate_picker
from .ops_export import make_export_options, report_export_messages
from .preferences import prepare_rig


class DOTANIM_OT_batch_export_clips(ActiveTargetOperator, bpy.types.Operator):
    bl_idname = "dotanim.batch_export_clips"
    bl_label = "DotAnim: Export All to Folder"
    bl_description = "Export every Action shown in the clip list as a Unity .anim in the chosen folder"
    bl_translation_context = CONTEXT
    directory: bpy.props.StringProperty(
        name="Export Folder",
        translation_context=CONTEXT,
        subtype="DIR_PATH",
        options={"SKIP_SAVE"},
    )
    allow_partial_copy: bpy.props.BoolProperty(
        name="Save Partial Copy (Keep Original Safe)",
        description="Save affected clips without the listed data. Leave unchecked to skip these clips",
        translation_context=CONTEXT,
        default=False,
        options={"SKIP_SAVE"},
    )

    def invoke(self, context, event):
        if self.properties.is_property_set("directory", ghost=False) and self.directory:
            return self.execute(context)
        rig = prepare_rig(active_anim_target(context))
        action = rig_action(rig)
        source_path = get_source_path(action, active_action_slot(rig)) if action is not None else None
        if (folder := preferred_io_directory(source_path)) is not None:
            self.directory = join(folder, "")
        # Capture this area's visible Action UIDs before the picker so execute can recheck live compatibility.
        self._picker_binding = picker_binding(context, bind_action=False)
        candidates = bpy.data.actions[:]
        visible = cached_rig_action_mask(rig, candidates, scene=context.scene, area=context.area)
        actions = [action for action, show in zip(candidates, visible, strict=True) if show]
        self._captured_action_uids = tuple(action.session_uid for action in actions)
        self._approved_limitations = service.batch_export_action_limitations(
            actions, rig, make_export_options(rig), scene=context.scene,
        )
        self._limited_count, self._limited_sections = service.batch_limitation_summary(self._approved_limitations)
        if self._limited_sections:
            translate = bpy.app.translations.pgettext_iface
            self._limited_warning = translate(
                "Clips affected: {count}. Partial copies cannot preserve {sections}.", CONTEXT,
            ).format(count=self._limited_count, sections=", ".join(translate(s, CONTEXT) for s in self._limited_sections))
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def draw(self, context):
        if getattr(self, "_limited_sections", ()):
            box = self.layout.box()
            label_multiline(box, self._limited_warning, context.region.width, icon="ERROR", translate=False)
            box.prop(self, "allow_partial_copy")

    def execute(self, context):
        captured_uids = getattr(self, "_captured_action_uids", None)
        self._captured_action_uids = None
        approved_limitations = getattr(self, "_approved_limitations", None)
        self._approved_limitations = None
        if not revalidate_picker(self, context, bind_action=False):
            return {"CANCELLED"}
        rig = prepare_rig(active_anim_target(context))
        target = Path(bpy.path.abspath(self.directory))
        if not self.directory or not target.is_dir():
            self.report({"WARNING"}, "Choose an existing export folder")
            return {"CANCELLED"}
        options = make_export_options(rig)
        candidates = bpy.data.actions[:]
        if captured_uids is None:
            visible = cached_rig_action_mask(rig, candidates, scene=context.scene, area=context.area)
        else:
            captured = set(captured_uids)
            candidates = [action for action in candidates if action.session_uid in captured]
            visible = visible_rig_action_mask(
                rig, candidates, filter_mode=rig_options(rig).clip_list_filter, scene=context.scene
            )
        actions = [action for action, show in zip(candidates, visible, strict=True) if show]
        with batch_progress(context, len(actions)) as progress:
            result = service.batch_export_actions(
                actions, rig, target, options=options, scene=context.scene,
                allow_partial_copy=self.allow_partial_copy,
                approved_limitations=approved_limitations if self.allow_partial_copy else None,
                report_warnings=partial(report_export_messages, self), progress=progress,
            )
        for name, error in result.failed:
            self.report(
                {"WARNING"},
                bpy.app.translations.pgettext_rpt("{name}: {error}", CONTEXT).format(
                    name=name, error=bpy.app.translations.pgettext_rpt(str(error), CONTEXT),
                ),
            )
        self.report(
            {"INFO"},
            bpy.app.translations.pgettext_rpt("Exported {exported}, failed {failed}", CONTEXT).format(
                exported=len(result.exported),
                failed=len(result.failed),
            ),
        )
        if not result.exported:
            return {"CANCELLED"}
        remember_io_directory(target)
        if (action := rig_action(rig)) is not None:
            inspect_rig_clip(rig, action, scene_fps=scene_fps(context.scene))
        return {"FINISHED"}


CLASSES = (DOTANIM_OT_batch_export_clips,)
