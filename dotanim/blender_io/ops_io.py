# SPDX-License-Identifier: GPL-3.0-or-later
"""Import and export Unity AnimationClips through Blender's file browser."""

import json
from collections.abc import Callable
from math import ceil, floor, isfinite
from pathlib import Path

import bpy

from ..core._yaml_bindings import is_humanoid_float_track
from ..core.i18n_catalog import Message
from ..core.ir import AnimClipIR, ClipType, iter_keyframe_channels
from ..core.parsers import parse_clip
from ..core.writers import write_anim_file
from ._clip_metadata import _IK_GOAL_ATTRS, _PASSTHROUGH_FLOATS
from ._file_browser import _ImportFilePicker, _SaveFilePicker, selected_paths
from . import rig_profile
from ._ui_common import (
    accepts_rig_drop, active_armature, draw_properties, export_clip_type, transform_export_label,
)
from .generic_io import export_generic_clip, import_generic_clip
from .humanoid_io import export_humanoid_clip, import_humanoid_clip
from .i18n import CONTEXT, localized_enum, t, tr
from .namespace import CLASS_PREFIX, OPERATOR_PREFIX, rig_options
from .ops_mapping import _MappingOperator, _load_avatar_mapping
from .rig_settings import EXPORT_EVALUATION_MODES, EXPORT_YAML_VERSIONS
from .support import record_error


def _check_unsupported_import(operator: bpy.types.Operator, clip: AnimClipIR, path: Path) -> None:
    if not clip.unsupported_sections:
        return
    sections = ', '.join(clip.unsupported_sections)
    if not (any(iter_keyframe_channels(clip)) or clip.events):
        raise ValueError(Message('No usable animation after skipping unsupported sections: {sections}',
                                 sections=sections))
    operator.report({'WARNING'}, tr('{name}: Unsupported sections skipped: {sections}',
                                    name=path.name, sections=sections))


def _report_passthrough_goals(
    operator: bpy.types.Operator, clip: AnimClipIR, action: bpy.types.Action,
) -> None:
    tracks = [track for track in clip.float_tracks if track.keyframes]
    if clip.transform_tracks or not tracks or not all(
        is_humanoid_float_track(track) and track.attribute in _IK_GOAL_ATTRS for track in tracks
    ):
        return
    preserved = [entry for entry in json.loads(action.get(_PASSTHROUGH_FLOATS, '[]')) if entry['keyframes']]
    if len(preserved) == len(tracks):
        operator.report({'INFO'}, tr('Preserved {count} IK goal tracks; no skeletal pose curves were authored',
                                      count=len(preserved)))


def _import_paths(
    operator: bpy.types.Operator,
    context: bpy.types.Context,
    armature: bpy.types.Object | None,
    paths: list[Path],
    *,
    use_clip_fps: bool,
    frame_start: float = 1.0,
    set_frame_range: bool = False,
    keep_actions: bool = False,
) -> set[str]:
    if not paths or not isfinite(frame_start):
        operator.report({'WARNING'}, tr('Select Unity .anim files and a finite start frame'))
        return {'CANCELLED'}
    if armature is None:
        operator.report({'WARNING'}, tr('Select an armature'))
        return {'CANCELLED'}

    settings = rig_options(armature)
    render = context.scene.render
    scene_fps = render.fps / render.fps_base
    multiple = keep_actions or len(paths) > 1
    imported = 0
    ranges = []
    for path in paths:
        try:
            clip = parse_clip(path)
            _check_unsupported_import(operator, clip, path)
            rate = clip.sample_rate if use_clip_fps else scene_fps
            if set_frame_range:
                clip_start = floor(frame_start + clip.settings.start_time * rate)
                clip_end = ceil(frame_start + clip.settings.stop_time * rate)
            if clip.clip_type is ClipType.HUMANOID:
                action = import_humanoid_clip(
                    clip,
                    armature,
                    fps=rate,
                    frame_start=frame_start,
                    auto_tpose=settings.auto_tpose,
                    has_translation_dof=settings.has_translation_dof,
                )
                _report_passthrough_goals(operator, clip, action)
            else:
                action = import_generic_clip(clip, armature, fps=rate, frame_start=frame_start)
            if multiple:
                action.use_fake_user = True
            if set_frame_range:
                start, end = action.frame_range
                ranges.append(
                    (
                        min(floor(start), clip_start),
                        max(ceil(end), clip_end),
                    )
                )
            imported += 1
        except (OSError, ValueError, OverflowError, RuntimeError) as error:
            record_error('Import', error)
            level = {'WARNING'} if multiple else {'ERROR'}
            operator.report(level, tr('{name}: {error}', name=path.name, error=tr(error)))
    if ranges:
        _set_scene_frame_range(context.scene, min(start for start, _ in ranges), max(end for _, end in ranges))
    if multiple:
        operator.report(
            {'INFO'},
            tr(
                'Imported {imported}, failed {failed}',
                imported=imported,
                failed=len(paths) - imported,
            ),
        )
    return {'FINISHED'} if imported else {'CANCELLED'}


def _set_scene_frame_range(scene: bpy.types.Scene, start: int, end: int) -> None:
    for name, frame in (('frame_start', start), ('frame_end', end)):
        prop = scene.bl_rna.properties[name]
        setattr(scene, name, max(prop.hard_min, min(frame, prop.hard_max)))


class DOTANIM_OT_import_anim(_ImportFilePicker, bpy.types.Operator):
    """Import a Unity .anim as an Action on the active armature."""

    bl_idname = f'{OPERATOR_PREFIX}.import_clip'
    bl_label = 'Import Unity .anim'
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    directory: bpy.props.StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})
    files: bpy.props.CollectionProperty(
        type=bpy.types.OperatorFileListElement,
        options={'HIDDEN', 'SKIP_SAVE'},
    )
    filter_glob: bpy.props.StringProperty(default='*.anim', options={'HIDDEN'})
    use_clip_fps: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name='Use Clip FPS',
        default=False,
        description="Use the clip's sample rate to map seconds to frames instead of the scene FPS",
    )
    frame_start: bpy.props.FloatProperty(
        translation_context=CONTEXT, name='Start Frame', default=1.0
    )
    set_frame_range: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name='Set Scene Frame Range',
        default=False,
    )
    metadata_preview: bpy.props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        """Use the active rig's FPS preference when opening the file browser."""
        if self.files:
            return self.execute(context)
        armature = active_armature(context)
        if armature is not None and not self.properties.is_property_set('use_clip_fps'):
            self.use_clip_fps = rig_options(armature).use_clip_fps
        return super().invoke(context, event)

    def draw(self, context: bpy.types.Context) -> None:
        """Show the clip preview and frame settings."""
        self.draw_preview(context)
        draw_properties(self.layout, self, ('use_clip_fps', 'frame_start', 'set_frame_range'))

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Import the selected Unity clips as Actions."""
        if not self.filepath and not self.files:
            self.report({'WARNING'}, tr('Select a Unity .anim file to import'))
            return {'CANCELLED'}
        armature = active_armature(context)
        use_clip_fps = self.use_clip_fps
        if armature is not None and not self.properties.is_property_set('use_clip_fps'):
            use_clip_fps = rig_options(armature).use_clip_fps
        return _import_paths(
            self,
            context,
            armature,
            selected_paths(self.filepath, self.directory, self.files),
            use_clip_fps=use_clip_fps,
            frame_start=self.frame_start,
            set_frame_range=self.set_frame_range,
        )


_EXPORT_OPTIONS = {
    'yaml_version': 'export_yaml_version',
    'evaluation_mode': 'export_evaluation_mode',
    'include_extra_transforms': 'export_include_extra_transforms',
    'include_blendshapes': 'export_include_blendshapes',
    'include_armature_prefix': 'export_include_armature_prefix',
    'include_ik_goals': 'include_ik_goals',
}
_ExportOptions = dict[str, str | bool]


def _export_options(
    settings: bpy.types.PropertyGroup,
    operator: bpy.types.Operator | None = None,
) -> _ExportOptions:
    return {
        name: getattr(operator, name)
        if operator is not None and operator.properties.is_property_set(name)
        else getattr(settings, property_name)
        for name, property_name in _EXPORT_OPTIONS.items()
    }


def _export_action(
    action: bpy.types.Action,
    armature: bpy.types.Object,
    *,
    include_extra_transforms: bool,
    include_blendshapes: bool,
    include_armature_prefix: bool,
    include_ik_goals: bool,
    evaluation_mode: str,
    warn: Callable[[str], None],
) -> AnimClipIR:
    rig_profile.hydrate_rig_profile(armature)
    settings = rig_options(armature)
    clip_type = export_clip_type(action, settings)
    options = dict(
        include_extra_transforms=include_extra_transforms,
        include_blendshapes=include_blendshapes,
        include_armature_prefix=include_armature_prefix,
        evaluation_mode=evaluation_mode,
        warn=warn,
    )
    if clip_type is ClipType.HUMANOID:
        return export_humanoid_clip(
            action,
            armature,
            auto_tpose=settings.auto_tpose,
            include_ik_goals=include_ik_goals,
            has_translation_dof=settings.has_translation_dof,
            **options,
        )
    return export_generic_clip(action, armature, clip_type=clip_type, **options)


def _write_export(
    operator: bpy.types.Operator,
    armature: bpy.types.Object,
    action: bpy.types.Action,
    target: Path,
    options: _ExportOptions,
) -> None:
    options = dict(options)
    yaml_version = int(str(options.pop('yaml_version'))[1:])
    clip = _export_action(
        action,
        armature,
        warn=lambda message: operator.report({'WARNING'}, tr(message)),
        **options,
    )
    _check_export_content(operator, clip, target)
    write_anim_file(clip, target, yaml_version=yaml_version)


def _check_export_content(operator: bpy.types.Operator, clip: AnimClipIR, target: Path) -> None:
    if clip.events or any(iter_keyframe_channels(clip)):
        return
    try:
        has_content = target.stat().st_size > 0
    except FileNotFoundError:
        has_content = False
    if has_content:
        raise ValueError(Message('The clip has no animation tracks or events. The existing .anim was kept.'))
    operator.report({'WARNING'}, t('Exported clip contains no animation tracks or events.'))


def _poll_export(operator: type[bpy.types.Operator], context: bpy.types.Context) -> bool:
    armature = active_armature(context)
    if armature is None:
        operator.poll_message_set(tr('Select an armature to export'))
        return False
    if not armature.animation_data or not armature.animation_data.action:
        operator.poll_message_set(tr('Assign an Action to the armature'))
        return False
    return True


class DOTANIM_OT_export_anim(_SaveFilePicker, bpy.types.Operator):
    """Export the active armature's Action as a Unity .anim."""

    bl_idname = f'{OPERATOR_PREFIX}.export_clip'
    bl_label = 'Export Unity .anim'
    bl_description = __doc__
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO', 'PRESET'}
    filename_ext = '.anim'

    filepath: bpy.props.StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: bpy.props.StringProperty(default='*.anim', options={'HIDDEN'})
    include_extra_transforms: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name='Include Transform Animation',
        default=True,
    )
    include_blendshapes: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name='Include BlendShapes',
        default=True,
    )
    include_armature_prefix: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name='Include Armature Prefix',
        default=True,
    )
    include_ik_goals: bpy.props.BoolProperty(
        translation_context=CONTEXT,
        name='Include Humanoid IK Goals',
        default=True,
    )
    evaluation_mode: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name='Evaluation',
        items=localized_enum(EXPORT_EVALUATION_MODES),
        default=0,
    )
    yaml_version: bpy.props.EnumProperty(
        translation_context=CONTEXT,
        name='Unity YAML Version',
        items=localized_enum(EXPORT_YAML_VERSIONS),
        default=0,
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        """Require an active armature with an assigned Action."""
        return _poll_export(cls, context)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        """Initialize the file browser from the active rig's export preferences."""
        armature = active_armature(context)
        if armature is not None:
            for name, value in _export_options(rig_options(armature), self).items():
                if not self.properties.is_property_set(name):
                    setattr(self, name, value)
        return super().invoke(context, event)

    def draw(self, context: bpy.types.Context) -> None:
        """Display per-file export options."""
        armature = active_armature(context)
        clip_type = ClipType.GENERIC
        if armature is not None:
            action = armature.animation_data.action if armature.animation_data else None
            clip_type = export_clip_type(action, rig_options(armature))
        for name in _EXPORT_OPTIONS:
            if name == 'include_extra_transforms':
                self.layout.prop(self, name, text=transform_export_label(clip_type), translate=False)
            else:
                draw_properties(self.layout, self, (name,))

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Write the active Action to a Unity YAML file."""
        armature = active_armature(context)
        if not self.filepath or armature is None:
            self.report({'WARNING'}, tr('Select an armature and a Unity .anim export path'))
            return {'CANCELLED'}
        options = _export_options(rig_options(armature), self)
        target = Path(self._save_filepath(bpy.path.abspath(self.filepath))).absolute()
        try:
            _write_export(self, armature, armature.animation_data.action, target, options)
        except (OSError, ValueError, RuntimeError) as error:
            record_error('Export', error)
            self.report({'ERROR'}, tr(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class DOTANIM_OT_import_drop_dispatch(_MappingOperator, bpy.types.Operator):
    """Apply dropped avatar bindings before importing dropped clips."""

    bl_idname = f'{OPERATOR_PREFIX}.import_drop_dispatch'
    bl_label = 'Import Dropped Unity Files'
    bl_description = 'Import avatar bindings before importing any clips dropped with them.'
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    directory: bpy.props.StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})
    files: bpy.props.CollectionProperty(
        type=bpy.types.OperatorFileListElement,
        options={'HIDDEN', 'SKIP_SAVE'},
    )

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        """Apply dropped files without opening the browser again."""
        return self.execute(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Load dropped mappings first, then import the clips on the same rig."""
        rig = active_armature(context)
        directory = Path(bpy.path.abspath(self.directory))
        paths = list(dict.fromkeys(directory / item.name for item in self.files if item.name))
        if not paths and self.filepath:
            paths = [Path(bpy.path.abspath(self.filepath))]
        clips = [path for path in paths if path.suffix.casefold() == '.anim']
        mappings = [path for path in paths if path.suffix.casefold() in {'.ht', '.meta'}]
        mapped = False
        for path in mappings:
            try:
                _load_avatar_mapping(self, rig, path)
            except (OSError, ValueError, KeyError) as error:
                record_error('Mapping', error)
                self.report({'WARNING'}, tr('{name}: {error}', name=path.name, error=tr(error)))
            else:
                mapped = True
        if clips:
            imported = _import_paths(
                self,
                context,
                rig,
                clips,
                use_clip_fps=rig_options(rig).use_clip_fps,
                keep_actions=mapped,
            )
            if imported == {'FINISHED'}:
                return imported
        if not clips and not mappings:
            self.report({'WARNING'}, tr('Drop Unity .anim, .ht or .meta files'))
        return {'FINISHED'} if mapped else {'CANCELLED'}


class DOTANIM_FH_anim_import(bpy.types.FileHandler):
    """Accept Unity clips and avatar bindings in the 3D View."""

    bl_idname = f'{CLASS_PREFIX}_FH_anim_import'
    bl_label = 'Unity AnimationClip or Avatar Mapping'
    bl_import_operator = f'{OPERATOR_PREFIX}.import_drop_dispatch'
    bl_file_extensions = '.anim;.ht;.meta'

    @classmethod
    def poll_drop(cls, context: bpy.types.Context) -> bool:
        """Accept drops over the 3D View with a target rig."""
        return accepts_rig_drop(context)


def draw_import_menu(menu: bpy.types.Menu, context: bpy.types.Context) -> None:
    """Expose Unity import in Blender's File menu."""
    menu.layout.operator(
        f'{OPERATOR_PREFIX}.import_clip',
        text=t('Unity AnimationClip (.anim)'),
        translate=False,
    )


def draw_export_menu(menu: bpy.types.Menu, context: bpy.types.Context) -> None:
    """Expose Unity export in Blender's File menu."""
    menu.layout.operator(
        f'{OPERATOR_PREFIX}.export_clip',
        text=t('Unity AnimationClip (.anim)'),
        translate=False,
    )


CLASSES = (
    DOTANIM_OT_import_anim,
    DOTANIM_OT_export_anim,
    DOTANIM_OT_import_drop_dispatch,
    DOTANIM_FH_anim_import,
)
