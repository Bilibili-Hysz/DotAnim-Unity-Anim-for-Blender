# SPDX-License-Identifier: GPL-3.0-or-later
"""Unity clip sync, NLA, and Humanoid rig mapping commands."""

from collections.abc import Callable
from dataclasses import asdict
from json import dumps
from math import ceil, floor, isfinite, radians
from pathlib import Path
import re
from tarfile import TarError

import bpy
from mathutils import Matrix

from ..core._edition import IS_PRO
from .namespace import CLASS_PREFIX, OPERATOR_PREFIX, pro_active, rig_options
from ..core._yaml_anim import parse_bool, parse_float, parse_string
from ..core._yaml_bindings import is_humanoid_float_track
from ..core.humanoid import (
    HUMAN_BONES, auto_map_humanoid_bones, find_suspicious_bindings, load_bone_map_preset, parse_human_description_file,
    parse_human_description_from_unitypackage, parse_human_template_file, save_bone_map_preset, write_human_template_file,
    resolve_template_bones, validate_bone_map, validate_rig_preflight,
)
from ..core.i18n_catalog import Message
from ..core.ir import AnimClipIR, ClipType, FloatTrack
from ..core.math_utils import blender_bezier_to_unity_keyframes
from ..core.parsers import parse_clip
from ..core.writers import write_anim_file, write_anim_files
from .action_io import (
    active_action_slot, assign_action_slot, channelbag_fcurves, create_slotted_action, ensure_slot_channelbag,
    iter_action_slots, iter_slot_channelbags, iter_slot_fcurves, push_action_to_nla, push_locked_nla_base,
    read_fcurve_bezier, slot_channelbag, upsert_neutral_key,
)
from . import ui_state
from .generic_io import (
    _BONE_CHANNELS, _START, _TYPE, _action_rate, _basis_rotation, _compact_key_times, _editable_source_grid,
    _fit_editable_curves, _target_rotation_channel, _use_visual_export, export_generic_clip, import_generic_clip,
)
from .humanoid_io import _AVATAR_DESCRIPTION, _FOOT_LENGTHS, export_humanoid_clip, import_humanoid_clip
from .presets import copy_lite_presets, preset_directory
from .rig_inspector import inspect_armature, save_pose_matrices
from .rig_settings import (
    EXPORT_EVALUATION_MODES, EXPORT_FRAME_RANGE_MODES, EXPORT_YAML_VERSIONS, IMPORT_CURVE_MODES, IMPORT_ROTATION_MODES,
    get_stored_bone_map, hydrate_rig_profile, set_bone_binding, set_stored_bone_map,
)
from .ui_state import active_armature as _active_armature
from .i18n import CONTEXT, current_locale, t, tf, tr
from .support import diagnostic_markdown, record_error

if IS_PRO:
    from ..core import decimate_clip, resample_clip_rate, split_vrchat_av3_clips
    from .bone_collections import build_humanoid_bone_collections
    from .conflict_scanner import scan_import_conflicts
    from .retarget_io import batch_retarget_actions, retarget_action
    from .source_rig_builder import build_source_rig
    from . import locomotion_io, silhouette_overlay, viewport_overlay_3d, workbench
else:
    from ..core.humanoid import write_fbx_meta_file
    from .humanoid_io import _stored_avatar_description


def inspect_anim_header(path: Path) -> tuple[str, str, float | None]:
    """Read a bounded AnimationClip metadata preview without parsing curve keys."""
    with path.open('rb') as source:
        data = source.read(512 * 1024 + 1)
    complete = len(data) <= 512 * 1024
    lines = data[:512 * 1024].decode('utf-8-sig', errors='replace').splitlines()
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
    kind = 'Legacy' if legacy else 'Humanoid' if humanoid else 'Generic' if complete else 'Type pending import'
    return name, kind, rate


class _FilePicker:
    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if self.properties.is_property_set("filepath") and self.filepath:
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}


_IMPORT_OPTIONS = {
    'curve_mode': 'import_curve_mode', 'rotation_mode': 'import_rotation_mode',
    'fit_tolerance_deg': 'import_fit_tolerance_deg',
}


def _import_paths(
    operator: bpy.types.Operator, context: bpy.types.Context, armature: bpy.types.Object | None, paths: list[Path], *,
    use_clip_fps: bool, push_to_nla: bool, frame_start: float = 1.0, set_frame_range: bool = False,
    batch: bool = False, reset_transforms: bool = False, apply_ik_goals: bool | None = None,
    ik_goal_weight: float | None = None, import_target_mode: str | None = None,
    conflict_resolution: str = 'WARN_AND_IMPORT', source_rig_profile: str = 'UNITY',
    source_rig_scale_mode: str = 'STANDARD_170', curve_mode: str | None = None,
    rotation_mode: str | None = None, fit_tolerance_deg: float | None = None,
) -> set[str]:
    if batch and not paths:
        operator.report({'INFO'}, tr("Imported 0, failed 0 (no .anim files found)"))
        return {'CANCELLED'}
    if not paths or not isfinite(frame_start):
        operator.report({'WARNING'}, tr("Select Unity .anim files and a finite start frame"))
        return {'CANCELLED'}
    if IS_PRO and import_target_mode == 'AUTO' and armature is not None and (not push_to_nla or conflict_resolution != 'WARN_AND_IMPORT'):
        conflict = scan_import_conflicts(armature)
        if conflict.has_conflicts:
            details = tr(conflict.reasons[0])
            if len(conflict.reasons) > 1:
                details += tr(' (+{count} more)', count=len(conflict.reasons) - 1)
            operator.report({'WARNING'}, tr('Import conflict on {name}: {details}', name=armature.name, details=details))
            if conflict_resolution == 'ABORT':
                return {'CANCELLED'}
            import_target_mode = {
                'PUSH_NLA': 'NEW_NLA_STRIP', 'CREATE_SOURCE_RIG': 'NEW_SOURCE_RIG',
            }.get(conflict_resolution, 'ACTIVE_RIG_ACTION')
    if IS_PRO and import_target_mode not in {None, 'AUTO'}:
        push_to_nla = import_target_mode == 'NEW_NLA_STRIP'
    create_source = IS_PRO and import_target_mode == 'NEW_SOURCE_RIG'
    if armature is None and not create_source:
        operator.report({'WARNING'}, tr('Select an armature or choose New Source Rig' if IS_PRO else 'Select an armature'))
        return {'CANCELLED'}
    reference = armature
    if create_source:
        armature = None
    render = context.scene.render
    scene_fps = render.fps / render.fps_base
    animation = armature.animation_data if armature is not None else None
    next_strip = max((strip.frame_end for track in animation.nla_tracks for strip in track.strips), default=None) if animation else None
    imported = 0
    ranges = []
    bases = {bone.name: bone.matrix_basis.copy() for bone in armature.pose.bones} if reset_transforms and armature else {}
    identity = Matrix.Identity(4) if bases else None
    for path in paths:
        action = None
        try:
            clip = parse_clip(path)
            if clip.unsupported_sections:
                operator.report({'WARNING'}, tr('{name}: Unsupported sections skipped: {sections}',
                                                name=path.name, sections=', '.join(clip.unsupported_sections)))
            if IS_PRO and armature is None:
                armature = build_source_rig(context, name=f'{clip.name} Source Rig', profile=source_rig_profile,
                                             proportion_mode=source_rig_scale_mode, reference_armature=reference)
            for name in bases:
                armature.pose.bones[name].matrix_basis = identity
            rate = clip.sample_rate if use_clip_fps else scene_fps
            settings = rig_options(armature)
            options = dict(fps=rate, frame_start=frame_start, assign=not push_to_nla)
            if IS_PRO:
                options.update(curve_mode=curve_mode if curve_mode is not None else settings.import_curve_mode,
                               rotation_mode=rotation_mode if rotation_mode is not None else settings.import_rotation_mode,
                               fit_tolerance_deg=fit_tolerance_deg if fit_tolerance_deg is not None else settings.import_fit_tolerance_deg)
                if push_to_nla:
                    # Both Actions share the rig's rotation properties during NLA evaluation.
                    options['rotation_mode'] = 'KEEP'
            if clip.clip_type is ClipType.HUMANOID:
                if IS_PRO:
                    options.update(preserve_rotation_modes=push_to_nla,
                                   apply_ik_goals=settings.import_apply_ik_goals if apply_ik_goals is None else apply_ik_goals,
                                   ik_goal_weight=settings.import_ik_goal_weight if ik_goal_weight is None else ik_goal_weight)
                action = import_humanoid_clip(clip, armature, auto_tpose=settings.auto_tpose,
                                              has_translation_dof=settings.has_translation_dof, **options)
            else:
                action = import_generic_clip(clip, armature, **options)
            start, end = action.frame_range
            offset = 0.0
            if push_to_nla:
                strip_start = max(start, next_strip) if next_strip is not None else start
                strip, *_ = push_action_to_nla(action, armature, strip_start=strip_start)
                offset = strip.frame_start - strip.action_frame_start
                next_strip = strip.frame_end
                end = max(end, strip.action_frame_end)
            elif batch or len(paths) > 1:
                action.use_fake_user = True
            if set_frame_range:
                ranges.append((min(start, frame_start + clip.settings.start_time * rate) + offset,
                               max(end, frame_start + clip.settings.stop_time * rate) + offset))
            imported += 1
        except (OSError, ValueError, RuntimeError) as error:
            record_error('Import', error)
            if push_to_nla and action is not None and not action.users:
                bpy.data.actions.remove(action)
            operator.report({'WARNING'} if batch or len(paths) > 1 else {'ERROR'}, tr('{name}: {error}', name=path.name, error=tr(error)))
    if ranges:
        context.scene.frame_start = floor(min(start for start, _ in ranges))
        context.scene.frame_end = ceil(max(end for _, end in ranges))
    if batch or len(paths) > 1:
        operator.report({'INFO'}, tr('Imported {imported}, failed {failed}', imported=imported, failed=len(paths) - imported))
    if not imported:
        for name, basis in bases.items():
            armature.pose.bones[name].matrix_basis = basis
    if create_source and armature is not None:
        if imported:
            view_layer = context.view_layer
            if view_layer.objects.active and view_layer.objects.active.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            for obj in view_layer.objects:
                if obj.select_get(view_layer=view_layer):
                    obj.select_set(False, view_layer=view_layer)
            armature.select_set(True, view_layer=view_layer)
            view_layer.objects.active = armature
        else:
            data = armature.data
            action = armature.animation_data.action if armature.animation_data else None
            bpy.data.objects.remove(armature, do_unlink=True)
            bpy.data.armatures.remove(data)
            if action is not None and not action.users:
                bpy.data.actions.remove(action)
    return {'FINISHED'} if imported else {'CANCELLED'}


class DOTANIM_PRO_OT_import_clip(_FilePicker, bpy.types.Operator):
    """Import a Unity .anim as an Action, NLA strip, or onto a new source rig."""

    bl_idname = f"{OPERATOR_PREFIX}.import_clip"
    bl_label = "Import Unity .anim"
    bl_description = ('Import a Unity .anim as an Action, NLA strip, or onto a new source rig.' if IS_PRO else
                      'Import a Unity .anim as an Action on the active armature.')
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(translation_context=CONTEXT, name='filepath', subtype='FILE_PATH', options={'SKIP_SAVE'})
    directory: bpy.props.StringProperty(translation_context=CONTEXT, name='directory', subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})
    files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement, options={'HIDDEN', 'SKIP_SAVE'})
    filter_glob: bpy.props.StringProperty(default="*.anim", options={'HIDDEN'})
    use_clip_fps: bpy.props.BoolProperty(translation_context=CONTEXT, name="Use Clip FPS", default=False,
                                        description="Use the clip's sample rate to map seconds to frames instead of the scene FPS")
    if IS_PRO:
        curve_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='Import Curve Mode', items=IMPORT_CURVE_MODES, default='EXACT')
        rotation_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='Import Rotation Mode',
            items=IMPORT_ROTATION_MODES, default='QUATERNION')
        fit_tolerance_deg: bpy.props.FloatProperty(translation_context=CONTEXT, name='Fit Tolerance (Degrees)',
            default=0.25, min=0.01, max=10.0, precision=2)
        push_to_nla: bpy.props.BoolProperty(translation_context=CONTEXT, name="Push to NLA", default=False)
        import_target_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='Import Target', default='AUTO', items=(
            ('AUTO', 'Auto', 'Use the active rig and follow the conflict setting'),
            ('ACTIVE_RIG_ACTION', 'Active Rig Action', 'Assign the clip as the active Action'),
            ('NEW_NLA_STRIP', 'New NLA Strip', 'Add an NLA strip and keep the active Action'),
            ('NEW_SOURCE_RIG', 'New Source Rig', 'Build a clean Humanoid armature for the clip'),
        ))
        conflict_resolution: bpy.props.EnumProperty(translation_context=CONTEXT, name='On Conflict', default='WARN_AND_IMPORT', items=(
            ('WARN_AND_IMPORT', 'Warn and Import', 'Report the conflict and assign the Action'),
            ('PUSH_NLA', 'Push to NLA', 'Add an NLA strip for the clip'),
            ('CREATE_SOURCE_RIG', 'Create Source Rig', 'Import onto a new Humanoid armature'),
            ('ABORT', 'Abort', 'Cancel import when conflicts are detected'),
        ))
        source_rig_profile: bpy.props.EnumProperty(translation_context=CONTEXT, name='Bone Names', default='UNITY', items=(
            ('UNITY', 'Unity', 'Use Unity Humanoid bone names'), ('MIXAMO', 'Mixamo', 'Use Mixamo bone names'),
        ))
        source_rig_scale_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='Proportions', default='STANDARD_170', items=(
            ('STANDARD_170', 'Standard 1.70 m', 'Use standard 1.70 metre T-pose proportions'),
            ('CLONE_PROPORTIONS', 'Clone Proportions', 'Measure rest bones from the active armature if available'),
        ))
        apply_ik_goals: bpy.props.BoolProperty(translation_context=CONTEXT, name="Apply Humanoid IK Goals", default=False)
        ik_goal_weight: bpy.props.FloatProperty(translation_context=CONTEXT, name="IK Goal Weight", default=1., min=0., max=1., subtype='FACTOR')
    frame_start: bpy.props.FloatProperty(translation_context=CONTEXT, name="Start Frame", default=1.0)
    set_frame_range: bpy.props.BoolProperty(translation_context=CONTEXT, name="Set Scene Frame Range", default=False)
    metadata_preview: bpy.props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def check(self, context: bpy.types.Context) -> bool:
        """Refresh metadata when Blender changes the file selection."""
        if self.files and len(self.files) > 1:
            preview = tf('{count} clips selected', count=len(self.files))
        else:
            filename = self.files[0].name if self.files else ''
            path = Path(bpy.path.abspath(self.directory)) / filename if filename else Path(bpy.path.abspath(self.filepath))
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

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        """Honor paths supplied by drag-and-drop without opening a second browser."""
        if self.files:
            return self.execute(context)
        if (armature := _active_armature(context)) is not None:
            defaults = {'use_clip_fps': 'use_clip_fps'}
            if IS_PRO:
                defaults = {**_IMPORT_OPTIONS, **defaults, 'push_to_nla': 'push_to_nla',
                            'apply_ik_goals': 'import_apply_ik_goals', 'ik_goal_weight': 'import_ik_goal_weight'}
            for name, setting in defaults.items():
                if not self.properties.is_property_set(name):
                    setattr(self, name, getattr(rig_options(armature), setting))
        return super().invoke(context, event)

    def draw(self, context: bpy.types.Context) -> None:
        """Show import options in the file browser."""
        if self.metadata_preview:
            ui_state.label_multiline(self.layout.box(), self.metadata_preview, context.region.width, icon='ACTION',
                                     ui_scale=context.preferences.system.ui_scale)
        if not IS_PRO:
            for name in ('use_clip_fps', 'frame_start', 'set_frame_range'):
                self.layout.prop(self, name)
            return
        self.layout.prop(self, 'import_target_mode')
        if self.import_target_mode == 'AUTO':
            self.layout.prop(self, 'conflict_resolution')
        if self.import_target_mode == 'NEW_SOURCE_RIG' or (
                self.import_target_mode == 'AUTO' and self.conflict_resolution == 'CREATE_SOURCE_RIG'):
            self.layout.prop(self, 'source_rig_profile')
            self.layout.prop(self, 'source_rig_scale_mode')
        for name in ("use_clip_fps", "frame_start", "set_frame_range", "apply_ik_goals"):
            self.layout.prop(self, name)
        self.layout.prop(self, 'curve_mode')
        self.layout.prop(self, 'rotation_mode')
        if self.curve_mode == 'EDITABLE':
            self.layout.prop(self, 'fit_tolerance_deg')
        if self.apply_ik_goals:
            self.layout.prop(self, "ik_goal_weight")

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Parse the selected .anim and assign its Action slots."""
        if not self.filepath and not self.files:
            self.report({'WARNING'}, tr("Select a Unity .anim file to import"))
            return {'CANCELLED'}
        filepath = Path(bpy.path.abspath(self.filepath))
        directory = Path(bpy.path.abspath(self.directory)) if self.directory else filepath.parent
        paths = list(dict.fromkeys(directory / file.name for file in self.files if file.name)) if self.files else [filepath]
        armature = _active_armature(context)
        settings = rig_options(armature) if armature is not None else None
        use_clip_fps = (self.use_clip_fps if self.properties.is_property_set('use_clip_fps')
                        else bool(settings and settings.use_clip_fps))
        options = dict(use_clip_fps=use_clip_fps, push_to_nla=False, frame_start=self.frame_start,
                       set_frame_range=self.set_frame_range)
        if IS_PRO:
            options.update(
                push_to_nla=self.push_to_nla if self.properties.is_property_set('push_to_nla') else bool(settings and settings.push_to_nla),
                apply_ik_goals=self.apply_ik_goals if self.properties.is_property_set('apply_ik_goals') else None,
                ik_goal_weight=self.ik_goal_weight if self.properties.is_property_set('ik_goal_weight') else None,
                import_target_mode=self.import_target_mode, conflict_resolution=self.conflict_resolution,
                source_rig_profile=self.source_rig_profile, source_rig_scale_mode=self.source_rig_scale_mode,
            )
            options.update({name: getattr(self, name) if self.properties.is_property_set(name) else getattr(settings, setting, None)
                            for name, setting in _IMPORT_OPTIONS.items()})
        return _import_paths(self, context, armature, paths, **options)


def _export_action(
    action: bpy.types.Action, armature: bpy.types.Object, *, sample_rate: float = 0.0,
    decimate_tolerance: float = -1.0, include_extra_transforms: bool = True, include_blendshapes: bool = True,
    include_ik_goals: bool | None = None, warn: Callable[[str], None] | None = None,
    profile: str = 'AUTO', include_armature_prefix: bool = True, evaluation_mode: str = 'AUTO', fold_limb_twist: bool = True,
    frame_range_mode: str = 'ACTION',
) -> AnimClipIR:
    hydrate_rig_profile(armature)
    settings = rig_options(armature)
    _, clip_type = ui_state.resolve_export(action, settings, profile)
    if IS_PRO and sample_rate and evaluation_mode == 'AUTO':
        visual = _use_visual_export(evaluation_mode, armature, inspect_armature(armature), action)
        evaluation_mode = 'DEPSGRAPH' if visual else 'FCURVE'
    options = dict(frame_start=float(action.get(_START, 1.0)), include_extra_transforms=include_extra_transforms,
                   include_blendshapes=include_blendshapes, include_armature_prefix=include_armature_prefix,
                   evaluation_mode=evaluation_mode, frame_range_mode=frame_range_mode, warn=warn)
    if IS_PRO and sample_rate and evaluation_mode == 'DEPSGRAPH':
        options['sample_rate'] = sample_rate
    if clip_type is ClipType.HUMANOID:
        goals = settings.include_ik_goals if include_ik_goals is None else include_ik_goals
        clip = export_humanoid_clip(action, armature, auto_tpose=settings.auto_tpose, include_ik_goals=goals,
                                    has_translation_dof=settings.has_translation_dof, fold_limb_twist=fold_limb_twist, **options)
    else:
        clip = export_generic_clip(action, armature, clip_type=clip_type, **options)
    if not IS_PRO:
        return clip
    if sample_rate and evaluation_mode != 'DEPSGRAPH':
        clip = resample_clip_rate(clip, sample_rate)
    tolerance = settings.decimate_tolerance if decimate_tolerance < 0 else decimate_tolerance
    return decimate_clip(clip, position_tol=tolerance, rotation_tol=tolerance, scale_tol=tolerance,
                         float_tol=tolerance) if tolerance else clip


_EXPORT_OPTIONS = {
    'frame_range_mode': 'export_frame_range_mode',
    'yaml_version': 'export_yaml_version',
    'evaluation_mode': 'export_evaluation_mode', 'fold_limb_twist': 'export_fold_limb_twist',
    'sample_rate': 'export_sample_rate', 'decimate_tolerance': 'decimate_tolerance',
    'include_extra_transforms': 'export_include_extra_transforms', 'include_blendshapes': 'export_include_blendshapes',
    'include_armature_prefix': 'export_include_armature_prefix', 'include_ik_goals': 'include_ik_goals',
    'export_target_profile': 'export_target_profile', 'vrchat_mesh_path': 'vrchat_mesh_path',
    'vrchat_strip_fingers': 'vrchat_strip_fingers',
}
if not IS_PRO:
    _EXPORT_OPTIONS = {name: _EXPORT_OPTIONS[name] for name in
                       ('yaml_version', 'evaluation_mode', 'include_extra_transforms', 'include_blendshapes',
                        'include_armature_prefix', 'include_ik_goals')}

_LAST_EXPORT = 'unity_anim_last_export'


def _export_options(settings, operator=None):
    options = {name: getattr(operator, name) if operator and operator.properties.is_property_set(name) else
               getattr(settings, prop) for name, prop in _EXPORT_OPTIONS.items()}
    if IS_PRO and operator and operator.properties.is_property_set('vrchat_av3_split'):
        if operator.vrchat_av3_split:
            options['export_target_profile'] = 'VRCHAT_AV3'
        elif options['export_target_profile'] == 'VRCHAT_AV3':
            options['export_target_profile'] = 'AUTO'
    return options


def _write_export(operator, armature, action, target, options):
    options = dict(options)
    profile = options.pop('export_target_profile', 'AUTO')
    if IS_PRO:
        mesh_path = options.pop('vrchat_mesh_path')
        strip_fingers = options.pop('vrchat_strip_fingers')
    yaml_version = int(options.pop('yaml_version', rig_options(armature).export_yaml_version)[1:])
    clip = _export_action(action, armature, profile=profile,
                          warn=lambda message: operator.report({'WARNING'}, tr(message)), **options)
    if IS_PRO and profile == 'VRCHAT_AV3':
        result = split_vrchat_av3_clips(clip, mesh_path=mesh_path, strip_fingers_from_action=strip_fingers)
        action_path = target.with_name(f'{target.stem}_Action.anim')
        fx_path = target.with_name(f'{target.stem}_FX.anim')
        write_anim_files([(result.action_clip, action_path), (result.fx_clip, fx_path)], yaml_version=yaml_version)
        for warning in result.warnings:
            operator.report({'WARNING'}, tr(warning))
    else:
        write_anim_file(clip, target, yaml_version=yaml_version)


def _poll_export(cls, context):
    rig = _active_armature(context)
    if rig is None:
        cls.poll_message_set(tr('Select an armature to export'))
        return False
    if not rig.animation_data or not rig.animation_data.action:
        cls.poll_message_set(tr('Assign an Action to the armature'))
        return False
    return True


class DOTANIM_PRO_OT_export_clip(_FilePicker, bpy.types.Operator):
    """Export the active armature's Action as a Unity .anim."""

    bl_idname = f"{OPERATOR_PREFIX}.export_clip"
    bl_label = "Export Unity .anim"
    bl_description = "Export the active armature's Action as a Unity .anim."
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO', 'PRESET'}

    filepath: bpy.props.StringProperty(translation_context=CONTEXT, name='filepath', subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: bpy.props.StringProperty(default="*.anim", options={'HIDDEN'})
    if IS_PRO:
        sample_rate: bpy.props.FloatProperty(translation_context=CONTEXT, name="Sample Rate", default=0.0, min=0.0)
        decimate_tolerance: bpy.props.FloatProperty(translation_context=CONTEXT, name="Decimate Tolerance", default=-1.0, min=-1.0, max=0.5, precision=5)

    include_extra_transforms: bpy.props.BoolProperty(translation_context=CONTEXT, name="Include Extra Transforms", default=True)
    include_blendshapes: bpy.props.BoolProperty(translation_context=CONTEXT, name="Include BlendShapes", default=True)
    include_armature_prefix: bpy.props.BoolProperty(translation_context=CONTEXT, name='Include Armature Prefix', default=True)
    include_ik_goals: bpy.props.BoolProperty(translation_context=CONTEXT, name="Include Humanoid IK Goals", default=True)
    evaluation_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='Evaluation', items=EXPORT_EVALUATION_MODES, default='AUTO')
    if IS_PRO:
        frame_range_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='Export Frame Range',
            items=EXPORT_FRAME_RANGE_MODES, default='ACTION')

    yaml_version: bpy.props.EnumProperty(translation_context=CONTEXT, name='Unity YAML Version',
        items=EXPORT_YAML_VERSIONS, default='V7')
    if IS_PRO:
        fold_limb_twist: bpy.props.BoolProperty(translation_context=CONTEXT, name='Fold Limb Twist', default=True)
        export_target_profile: bpy.props.EnumProperty(translation_context=CONTEXT, name='Target Profile', items=ui_state.EXPORT_PROFILES)
        vrchat_av3_split: bpy.props.BoolProperty(translation_context=CONTEXT, name="VRChat AV3 Split (Action + FX)", default=False, options={'HIDDEN', 'SKIP_SAVE'})
        vrchat_mesh_path: bpy.props.StringProperty(translation_context=CONTEXT, name="FX Mesh Path", default="Body")
        vrchat_strip_fingers: bpy.props.BoolProperty(translation_context=CONTEXT, name="Strip Fingers from Action", default=False)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        """Explain why export is unavailable in Blender tooltips."""
        return _poll_export(cls, context)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        """Initialize the file browser from the active rig's export preferences."""
        armature = _active_armature(context)
        if armature:
            for name, property_name in _EXPORT_OPTIONS.items():
                if not self.properties.is_property_set(name):
                    setattr(self, name, getattr(rig_options(armature), property_name))
        return super().invoke(context, event)

    def draw(self, context: bpy.types.Context) -> None:
        """Display per-file overrides in the native operator panel."""
        if not IS_PRO:
            for name in _EXPORT_OPTIONS:
                self.layout.prop(self, name)
            return
        for name in ('export_target_profile', 'sample_rate', 'decimate_tolerance', 'include_extra_transforms',
                     'include_blendshapes', 'include_armature_prefix', 'include_ik_goals'):
            self.layout.prop(self, name)
        if self.export_target_profile == 'VRCHAT_AV3':
            self.layout.prop(self, 'vrchat_mesh_path')
            self.layout.prop(self, 'vrchat_strip_fingers')

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Export the selected rig's active Action to Unity YAML."""
        if not self.filepath or (armature := _active_armature(context)) is None:
            self.report({'WARNING'}, tr("Select an armature and a Unity .anim export path"))
            return {'CANCELLED'}
        options = _export_options(rig_options(armature), self)
        target = Path(bpy.path.ensure_ext(bpy.path.abspath(self.filepath), '.anim')).absolute()
        try:
            _write_export(self, armature, armature.animation_data.action, target, options)
        except (OSError, ValueError, RuntimeError) as error:
            record_error('Export', error)
            self.report({'ERROR'}, tr(error))
            return {'CANCELLED'}
        if IS_PRO:
            rig_options(armature)[_LAST_EXPORT] = {'path': str(target), 'options': options}
        return {'FINISHED'}


class DOTANIM_PRO_OT_quick_reexport(bpy.types.Operator):
    """Export the current Action to this rig's last successful destination."""

    bl_idname = f'{OPERATOR_PREFIX}.quick_reexport'
    bl_label = 'Quick Re-Export'
    bl_description = "Export the current Action to this rig's last successful destination."
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        if not _poll_export(cls, context):
            return False
        if not rig_options(_active_armature(context)).get(_LAST_EXPORT):
            cls.poll_message_set(tr('Export this rig once to set a destination'))
            return False
        return True

    def execute(self, context):
        rig = _active_armature(context)
        saved = rig_options(rig)[_LAST_EXPORT]
        try:
            _write_export(self, rig, rig.animation_data.action, Path(saved['path']), saved['options'])
        except (OSError, RuntimeError, ValueError) as error:
            record_error('Export', error)
            self.report({'ERROR'}, tr(error))
            return {'CANCELLED'}
        self.report({'INFO'}, tr('Re-exported {name}', name=Path(saved['path']).name))
        return {'FINISHED'}


def _parent_map(armature: bpy.types.Object) -> dict[str, str | None]:
    return {bone.name: bone.parent.name if bone.parent else None for bone in armature.data.bones}


class _MappingOperator:
    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_armature(context) is not None


class _DirectoryPicker(_MappingOperator):
    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if self.properties.is_property_set("directory") and self.directory:
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}


class DOTANIM_PRO_OT_batch_import_clips(_DirectoryPicker, bpy.types.Operator):
    """Import all Unity .anim files in a directory."""

    bl_idname = f"{OPERATOR_PREFIX}.batch_import_clips"
    bl_label = "Batch Import Unity Clips"
    bl_description = 'Import all Unity .anim files in a directory.'
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    directory: bpy.props.StringProperty(translation_context=CONTEXT, name='directory', subtype='DIR_PATH', options={'SKIP_SAVE'})
    recursive: bpy.props.BoolProperty(translation_context=CONTEXT, name="Include Subdirectories", default=False)
    push_to_nla: bpy.props.BoolProperty(translation_context=CONTEXT, name="Push to NLA", default=True)
    use_clip_fps: bpy.props.BoolProperty(translation_context=CONTEXT, name="Use Clip FPS", default=False)

    def draw(self, context: bpy.types.Context) -> None:
        """Show options for all imports from the selected directory."""
        for name in ("recursive", "push_to_nla", "use_clip_fps"):
            self.layout.prop(self, name)

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Discover .anim files and import each as a separate Action."""
        directory = Path(bpy.path.abspath(self.directory))
        if not self.directory or not directory.is_dir():
            self.report({'WARNING'}, tr("Select an existing Unity clip directory"))
            return {'CANCELLED'}
        try:
            paths = _discover_anim_files(directory, self.recursive)
        except OSError as error:
            record_error('Import', error)
            self.report({'ERROR'}, tr(error))
            return {'CANCELLED'}
        return _import_paths(self, context, _active_armature(context), paths,
                             use_clip_fps=self.use_clip_fps, push_to_nla=self.push_to_nla, batch=True)


def _discover_anim_files(directory, recursive=False):
    entries = directory.rglob('*') if recursive else directory.iterdir()
    return sorted((path for path in entries if path.suffix.casefold() == '.anim' and path.is_file()),
                  key=lambda path: (str(path).casefold(), str(path)))


def _export_actions(armature: bpy.types.Object, all_actions: bool) -> list[bpy.types.Action]:
    if all_actions:
        return [action for action in bpy.data.actions if any(slot.target_id_type == 'OBJECT' for slot in iter_action_slots(action))]
    animation = armature.animation_data
    if animation is None:
        return []
    return list(dict.fromkeys(action for action in (
        animation.action, *(strip.action for track in animation.nla_tracks for strip in track.strips)
    ) if action is not None))


def _export_filename(name: str, used: set[str]) -> str:
    stem = bpy.path.clean_name(name).strip(' .') or "Action"
    reserved = {'CON', 'PRN', 'AUX', 'NUL', *(f'{prefix}{index}' for prefix in ('COM', 'LPT') for index in range(1, 10))}
    if stem.upper() in reserved:
        stem = f"_{stem}"
    name, index = f"{stem}.anim", 1
    while name.casefold() in used:
        name = f"{stem}_{index}.anim"
        index += 1
    used.add(name.casefold())
    return name


class DOTANIM_PRO_OT_batch_export_clips(_DirectoryPicker, bpy.types.Operator):
    """Export a rig's active and NLA Actions as Unity .anim files."""

    bl_idname = f"{OPERATOR_PREFIX}.batch_export_clips"
    bl_label = "Batch Export Unity Clips"
    bl_description = "Export a rig's active and NLA Actions as Unity .anim files."
    bl_translation_context = CONTEXT

    directory: bpy.props.StringProperty(translation_context=CONTEXT, name='directory', subtype='DIR_PATH', options={'SKIP_SAVE'})
    all_actions: bpy.props.BoolProperty(translation_context=CONTEXT, name="All Object Actions", default=False)
    decimate_tolerance: bpy.props.FloatProperty(translation_context=CONTEXT, name="Decimate Tolerance", default=-1.0, min=-1.0, max=0.5, precision=5)

    def draw(self, context: bpy.types.Context) -> None:
        """Show options for all exports to the selected directory."""
        self.layout.prop(self, "all_actions")
        self.layout.prop(self, "decimate_tolerance")

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Export unique Actions without changing their active or NLA bindings."""
        armature = _active_armature(context)
        actions = _export_actions(armature, self.all_actions)
        if not self.directory or not actions:
            self.report({'WARNING'}, tr("Select an export directory and a rig with Actions"))
            return {'CANCELLED'}
        directory = Path(bpy.path.abspath(self.directory))
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            record_error('Export', error)
            self.report({'ERROR'}, tr(error))
            return {'CANCELLED'}
        used = set()
        exported = 0
        options = _export_options(rig_options(armature))
        if self.properties.is_property_set('decimate_tolerance') or self.decimate_tolerance >= 0:
            options['decimate_tolerance'] = self.decimate_tolerance
        for action in actions:
            try:
                _write_export(self, armature, action, directory / _export_filename(action.name, used), options)
                exported += 1
            except (OSError, ValueError, RuntimeError) as error:
                record_error('Export', error)
                self.report({'WARNING'}, tr('{name}: {error}', name=action.name, error=tr(error)))
        self.report({'INFO'}, tr('Exported {exported}, failed {failed}', exported=exported, failed=len(actions) - exported))
        return {'FINISHED'} if exported else {'CANCELLED'}


class DOTANIM_PRO_OT_push_to_nla(_MappingOperator, bpy.types.Operator):
    """Push the active Unity Action and its linked ShapeKeys to NLA."""

    bl_idname = f"{OPERATOR_PREFIX}.push_to_nla"
    bl_label = "Push Active Action to NLA"
    bl_description = 'Push the active Unity Action and its linked ShapeKeys to NLA.'
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Push and unassign the current Action across its bound datablocks."""
        armature = _active_armature(context)
        animation = armature.animation_data
        if animation is None or animation.action is None:
            self.report({'WARNING'}, tr("The armature has no active Action to push"))
            return {'CANCELLED'}
        try:
            strips = push_action_to_nla(animation.action, armature)
        except (RuntimeError, ValueError) as error:
            record_error('Animation', error)
            self.report({'ERROR'}, tr(error))
            return {'CANCELLED'}
        self.report({'INFO'}, tr('Pushed {count} NLA strips', count=len(strips)))
        return {'FINISHED'}


class DOTANIM_PRO_FH_anim_import(bpy.types.FileHandler):
    """Accept Unity clips and avatar bindings in the 3D View."""

    bl_idname = f"{CLASS_PREFIX}_FH_anim_import"
    bl_label = "Unity AnimationClip or Avatar Mapping"
    bl_import_operator = f"{OPERATOR_PREFIX}.import_drop_dispatch"
    bl_file_extensions = ".anim;.ht;.meta"

    @classmethod
    def poll_drop(cls, context: bpy.types.Context) -> bool:
        """Only accept drops in a 3D View associated with a target rig."""
        return ((IS_PRO or not pro_active()) and
                (getattr(getattr(context, 'area', None), 'type', None) == 'VIEW_3D' or
                 getattr(getattr(context, 'space_data', None), 'type', None) == 'VIEW_3D')
                and _active_armature(context) is not None)


def draw_import_menu(menu: bpy.types.Menu, context: bpy.types.Context) -> None:
    """Expose Unity import in Blender's File menu."""
    if IS_PRO or not pro_active():
        menu.layout.operator(f"{OPERATOR_PREFIX}.import_clip", text=t('Unity AnimationClip (.anim)'), translate=False)


def draw_export_menu(menu: bpy.types.Menu, context: bpy.types.Context) -> None:
    """Expose Unity export in Blender's File menu."""
    if IS_PRO or not pro_active():
        menu.layout.operator(f"{OPERATOR_PREFIX}.export_clip", text=t('Unity AnimationClip (.anim)'), translate=False)


class DOTANIM_PRO_OT_auto_map_bones(_MappingOperator, bpy.types.Operator):
    """Map Humanoid bones by name and hierarchy."""

    bl_idname = f"{OPERATOR_PREFIX}.auto_map_bones"
    bl_label = "Auto-Map Bones"
    bl_description = 'Map Humanoid bones by name and hierarchy.'
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Replace the rig's mapping with inferred bindings."""
        armature = _active_armature(context)
        parents = _parent_map(armature)
        deform_bones = {bone.name for bone in armature.data.bones if bone.use_deform} or None
        mapping = auto_map_humanoid_bones(parents, parent_map=parents, deform_bones=deform_bones)
        set_stored_bone_map(armature, mapping)
        self.report({'INFO'}, tr('Mapped {count} Humanoid bones', count=len(mapping)))
        return {'FINISHED'}


class _MappingFileOperator(_FilePicker, _MappingOperator):
    def execute(self, context: bpy.types.Context) -> set[str]:
        if not self.filepath:
            self.report({'WARNING'}, tr("Select a mapping file"))
            return {'CANCELLED'}
        try:
            self._process(_active_armature(context), Path(bpy.path.abspath(self.filepath)))
        except (OSError, ValueError, KeyError, TarError) as error:
            record_error('Mapping', error)
            self.report({'ERROR'}, tr(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class DOTANIM_PRO_OT_load_meta_mapping(_MappingFileOperator, bpy.types.Operator):
    """Load a Humanoid mapping from a Unity template, FBX metadata or package."""

    bl_idname = f"{OPERATOR_PREFIX}.load_meta_mapping"
    bl_label = "Load Unity Bone Mapping"
    bl_description = ('Load a Humanoid mapping from a Unity template, FBX metadata or package.' if IS_PRO else
                      'Load a Humanoid mapping from a Unity template or FBX metadata.')
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(translation_context=CONTEXT, name='filepath', subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: bpy.props.StringProperty(default="*.ht;*.meta;*.unitypackage" if IS_PRO else "*.ht;*.meta", options={'HIDDEN'})
    if IS_PRO:
        fbx_name: bpy.props.StringProperty(translation_context=CONTEXT, name="FBX Asset", description="Optional FBX asset path when a package contains multiple rigs")
    fill_missing: bpy.props.BoolProperty(
        translation_context=CONTEXT, name="Fill Missing Bones",
        default=False,
        description="Also infer bones left unmapped in Unity metadata",
    )

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        _load_avatar_mapping(self, armature, path, (self.fbx_name or None) if IS_PRO else None, fill_missing=self.fill_missing)


def _load_avatar_mapping(
    operator: bpy.types.Operator, armature: bpy.types.Object, path: Path, fbx_name: str | None = None,
    *, fill_missing: bool = True,
) -> None:
    if path.suffix.casefold() == '.ht':
        parents = _parent_map(armature)
        mapping, unresolved = resolve_template_bones(parse_human_template_file(path), parents)
        missing, hierarchy = validate_bone_map(mapping, parents, parent_map=parents)
        set_stored_bone_map(armature, mapping)
        summary = [tr('Mapped {count} bones', count=len(mapping))]
        if unresolved:
            summary.append(tr('{count} unmatched: {bindings}', count=len(unresolved),
                              bindings=', '.join(f'{t(human)} → {name}' for human, name in unresolved)))
        if missing:
            summary.append(tr('{count} missing required: {bindings}', count=len(missing), bindings=', '.join(map(t, missing))))
        if hierarchy:
            summary.append(tr('{count} hierarchy issues: {issues}', count=len(hierarchy), issues=', '.join(map(tr, hierarchy))))
        if _AVATAR_DESCRIPTION in armature:
            del armature[_AVATAR_DESCRIPTION]
        rig_options(armature).calibration_source = 'EXTERNAL_AVATAR'
        operator.report({'WARNING'} if unresolved or missing or hierarchy else {'INFO'}, '; '.join(summary))
        return
    if path.suffix.casefold() == '.unitypackage':
        description = parse_human_description_from_unitypackage(path, fbx_name)
    else:
        description = parse_human_description_file(path)
    parents = _parent_map(armature)
    if not parents.keys() & description.bone_map.values():
        raise ValueError("No Humanoid bindings in the metadata match the active armature")
    deform_bones = {bone.name for bone in armature.data.bones if bone.use_deform} or None
    mapping = auto_map_humanoid_bones(parents, parent_map=parents, human_description=description,
                                      fill_missing=fill_missing, deform_bones=deform_bones)
    set_stored_bone_map(armature, mapping)
    rig_options(armature).has_translation_dof = description.has_translation_dof
    armature['unity_anim_leg_stretch'] = description.leg_stretch
    armature['unity_anim_arm_stretch'] = description.arm_stretch
    armature[_FOOT_LENGTHS] = {human: limit.length for human in ('LeftFoot', 'RightFoot')
                              if (limit := description.limits.get(human)) and limit.length > 0.}
    payload = asdict(description)
    for pose in payload['skeleton'].values():
        if pose['parent_name'] is None:
            del pose['parent_name']
    armature[_AVATAR_DESCRIPTION] = payload
    rig_options(armature).calibration_source = 'EXTERNAL_AVATAR'
    if IS_PRO:
        workbench.invalidate_calibration_cache(armature)
    if suspicious := find_suspicious_bindings(mapping):
        bindings = ', '.join(f'{t(human)} -> {bone}' for human, bone in suspicious)
        operator.report({'WARNING'}, tr('Suspicious Humanoid bindings ({bindings})', bindings=bindings))


class DOTANIM_PRO_OT_import_drop_dispatch(_MappingOperator, bpy.types.Operator):
    """Import avatar bindings before importing any clips dropped with them."""

    bl_idname = f'{OPERATOR_PREFIX}.import_drop_dispatch'
    bl_label = 'Import Dropped Unity Files'
    bl_description = 'Import avatar bindings before importing any clips dropped with them.'
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(translation_context=CONTEXT, name='filepath', subtype='FILE_PATH', options={'SKIP_SAVE'})
    directory: bpy.props.StringProperty(translation_context=CONTEXT, name='directory', subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})
    files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement, options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        return self.execute(context)

    def execute(self, context):
        rig = _active_armature(context)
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
            except (OSError, ValueError, KeyError, TarError) as error:
                record_error('Mapping', error)
                self.report({'WARNING'}, tr('{name}: {error}', name=path.name, error=tr(error)))
            else:
                mapped = True
        if clips:
            settings = rig_options(rig)
            imported = _import_paths(self, context, rig, clips, use_clip_fps=settings.use_clip_fps,
                                     push_to_nla=IS_PRO and settings.push_to_nla, batch=len(clips) > 1 or mapped)
            if imported == {'FINISHED'}:
                return imported
        if not clips and not mappings:
            self.report({'WARNING'}, tr('Drop Unity .anim, .ht or .meta files'))
        return {'FINISHED'} if mapped else {'CANCELLED'}


class DOTANIM_PRO_OT_save_human_template(_MappingFileOperator, bpy.types.Operator):
    """Write the active rig's mapping as a Unity HumanTemplate."""

    bl_idname = f'{OPERATOR_PREFIX}.save_human_template'
    bl_label = 'Save Unity Template (.ht)'
    bl_description = "Write the active rig's mapping as a Unity HumanTemplate."
    bl_translation_context = CONTEXT

    filepath: bpy.props.StringProperty(translation_context=CONTEXT, name='filepath', subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: bpy.props.StringProperty(default='*.ht', options={'HIDDEN'})

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        write_human_template_file(get_stored_bone_map(armature), bpy.path.ensure_ext(str(path), '.ht'), path.stem)


if not IS_PRO:
    class DOTANIM_PRO_OT_save_fbx_meta(_MappingFileOperator, bpy.types.Operator):
        """Write the active rig's mapping as Unity FBX metadata."""

        bl_idname = f'{OPERATOR_PREFIX}.save_fbx_meta'
        bl_label = 'Save FBX Metadata (.fbx.meta)'
        bl_description = 'Write the active rig’s Humanoid mapping as Unity FBX metadata.'
        bl_translation_context = CONTEXT

        filepath: bpy.props.StringProperty(translation_context=CONTEXT, name='filepath', subtype='FILE_PATH', options={'SKIP_SAVE'})
        filter_glob: bpy.props.StringProperty(default='*.fbx.meta', options={'HIDDEN'})

        def _process(self, armature: bpy.types.Object, path: Path) -> None:
            name = path.name.removesuffix(path.suffix) if path.suffix.casefold() == '.meta' else path.name
            target = path.with_name(bpy.path.ensure_ext(name, '.fbx') + '.meta')
            write_fbx_meta_file(get_stored_bone_map(armature), target, description=_stored_avatar_description(armature),
                                has_translation_dof=rig_options(armature).has_translation_dof)


class _PresetFileOperator(_MappingFileOperator):
    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if not self.filepath:
            try:
                directory = preset_directory()
            except OSError as error:
                record_error('Mapping', error)
                self.report({'ERROR'}, t('Could not access the DotAnim user presets folder.'))
                return {'CANCELLED'}
            self.filepath = str(directory) + '/'
            context.window_manager.fileselect_add(self)
            return {'RUNNING_MODAL'}
        return super().invoke(context, event)


class DOTANIM_PRO_OT_save_mapping_preset(_PresetFileOperator, bpy.types.Operator):
    """Save the active rig's Humanoid mapping as JSON."""

    bl_idname = f"{OPERATOR_PREFIX}.save_mapping_preset"
    bl_label = "Save Mapping Preset"
    bl_description = "Save the active rig's Humanoid mapping as JSON."
    bl_translation_context = CONTEXT

    filepath: bpy.props.StringProperty(translation_context=CONTEXT, name='filepath', subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: bpy.props.StringProperty(default="*.json", options={'HIDDEN'})

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        save_bone_map_preset(get_stored_bone_map(armature), bpy.path.ensure_ext(str(path), ".json"), rig_name=armature.name)


class DOTANIM_PRO_OT_load_mapping_preset(_PresetFileOperator, bpy.types.Operator):
    """Load a JSON Humanoid mapping preset into the active rig."""

    bl_idname = f"{OPERATOR_PREFIX}.load_mapping_preset"
    bl_label = "Load Mapping Preset"
    bl_description = 'Load a JSON Humanoid mapping preset into the active rig.'
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(translation_context=CONTEXT, name='filepath', subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: bpy.props.StringProperty(default="*.json", options={'HIDDEN'})

    def _process(self, armature: bpy.types.Object, path: Path) -> None:
        set_stored_bone_map(armature, load_bone_map_preset(path))


class DOTANIM_PRO_OT_clear_mapping(_MappingOperator, bpy.types.Operator):
    """Clear the active armature's bindings, leaving editable rows."""

    bl_idname = f"{OPERATOR_PREFIX}.clear_mapping"
    bl_label = "Clear Mapping"
    bl_description = "Clear the active armature's bindings, leaving editable rows."
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Reset the mapping on the active armature."""
        set_stored_bone_map(_active_armature(context), {})
        return {'FINISHED'}


class _PoseCommand(_MappingOperator):
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            self.run(_active_armature(context), context)
        except (ValueError, RuntimeError) as error:
            record_error('Animation', error)
            self.report({'WARNING'}, tr(error))
            return {'CANCELLED'}
        ui_state.refresh(_active_armature(context))
        return {'FINISHED'}


class _EditableWorkbenchCommand(_PoseCommand):
    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        armature = _active_armature(context)
        if armature is None:
            return False
        if workbench.is_inspector_readonly(armature):
            if hasattr(cls, 'poll_message_set'):
                cls.poll_message_set(tr('Read-only Inspector: mapped Humanoid bones are constrained or driven'))
            return False
        return True


class DOTANIM_PRO_OT_estimate_tpose(_PoseCommand, bpy.types.Operator):
    """Preview an estimated T-pose for manual refinement before freezing."""
    bl_idname = f'{OPERATOR_PREFIX}.estimate_tpose'
    bl_label = 'Estimate T-Pose'
    bl_description = 'Preview an estimated T-pose for manual refinement before freezing.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        workbench.preview_pose(rig_options(armature), context, estimate=True)


class DOTANIM_PRO_OT_freeze_tpose_snapshot(_PoseCommand, bpy.types.Operator):
    """Use the currently evaluated pose as the virtual T-pose."""
    bl_idname = f'{OPERATOR_PREFIX}.freeze_tpose_snapshot'
    bl_label = 'Freeze Snapshot'
    bl_description = 'Use the currently evaluated pose as the virtual T-pose.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        if IS_PRO:
            count = workbench.freeze_snapshot(armature, context)
        else:
            context.view_layer.update()
            evaluated = armature.evaluated_get(context.evaluated_depsgraph_get())
            settings = rig_options(armature)
            save_pose_matrices(settings.tpose_snapshot, evaluated.pose.bones, 'matrix')
            settings.use_tpose_snapshot = True
            count = len(settings.tpose_snapshot)
        self.report({'INFO'}, tr('Captured {count} bones', count=count))


class DOTANIM_PRO_OT_clear_tpose_snapshot(_PoseCommand, bpy.types.Operator):
    """Discard the saved T-pose and resume normal calibration."""
    bl_idname = f'{OPERATOR_PREFIX}.clear_tpose_snapshot'
    bl_label = 'Clear Snapshot'
    bl_description = 'Discard the saved T-pose and resume normal calibration.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        if IS_PRO:
            workbench.clear_snapshot(armature)
        else:
            settings = rig_options(armature)
            settings.tpose_snapshot.clear()
            settings.use_tpose_snapshot = False


class DOTANIM_PRO_OT_sync_muscles_from_pose(_PoseCommand, bpy.types.Operator):
    """Read normalized muscles from the current evaluated rig."""
    bl_idname = f'{OPERATOR_PREFIX}.sync_muscles_from_pose'
    bl_label = 'Sync from Pose'
    bl_description = 'Read normalized muscles from the current evaluated rig.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        workbench.sync_muscles(armature, context)


class DOTANIM_PRO_OT_reset_muscles(_EditableWorkbenchCommand, bpy.types.Operator):
    """Clear muscles in the filtered region and reset macro baselines."""
    bl_idname = f'{OPERATOR_PREFIX}.reset_muscles'
    bl_label = 'Reset Muscles'
    bl_description = 'Clear muscles in the filtered region and reset macro baselines.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        workbench.reset_muscles(rig_options(armature))


class DOTANIM_PRO_OT_mirror_muscles(_EditableWorkbenchCommand, bpy.types.Operator):
    """Reflect the current workbench muscles across the sagittal plane."""
    bl_idname = f'{OPERATOR_PREFIX}.mirror_muscles'
    bl_label = 'Mirror L↔R'
    bl_description = 'Reflect the current workbench muscles across the sagittal plane.'
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    def run(self, armature, context):
        workbench.mirror_muscles(armature, context)


class DOTANIM_PRO_OT_key_muscle_pose(_EditableWorkbenchCommand, bpy.types.Operator):
    """Key mapped rotations at the current frame."""
    bl_idname = f'{OPERATOR_PREFIX}.key_muscle_pose'
    bl_label = 'Key Pose'
    bl_description = 'Key mapped rotations at the current frame.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        workbench.key_pose(armature, context.scene.frame_current + context.scene.frame_subframe, rig_options(armature).key_scope)


class DOTANIM_PRO_OT_push_muscle_nla(_EditableWorkbenchCommand, bpy.types.Operator):
    """Layer the workbench pose as a multiplicative rotation correction."""
    bl_idname = f'{OPERATOR_PREFIX}.push_muscle_nla'
    bl_label = 'Additive NLA Layer'
    bl_description = 'Layer the workbench pose as a multiplicative rotation correction.'
    bl_translation_context = CONTEXT

    action_name: bpy.props.StringProperty(translation_context=CONTEXT, name='Correction Action')

    def run(self, armature, context):
        workbench.push_muscle_nla(armature, context.scene, self.action_name)


def _skinned_meshes(armature):
    deform = {bone.name for bone in armature.data.bones if bone.use_deform}
    for mesh in bpy.data.objects:
        if mesh.type == 'MESH' and any(mod.type == 'ARMATURE' and mod.object == armature and mod.use_vertex_groups
                                       for mod in mesh.modifiers):
            yield mesh, {group.index: group for group in mesh.vertex_groups if group.name in deform}


class _PreflightCommand(_PoseCommand):
    def run(self, armature, context):
        parents = _parent_map(armature)
        weights = []
        for mesh, groups in _skinned_meshes(armature):
            count = maximum = 0
            for vertex in mesh.data.vertices:
                influences = sum(group.weight > 1e-4 for group in vertex.groups if group.group in groups)
                maximum = max(maximum, influences)
                count += influences > 4
            weights.append((mesh.name, maximum, count))
        settings = rig_options(armature)
        scales = {bone.name: tuple(bone.scale) for bone in armature.pose.bones}
        scales[tf('Object: {name}', name=armature.name)] = tuple(armature.scale)
        issues = validate_rig_preflight(get_stored_bone_map(armature), rig_bones=parents, parent_map=parents,
            zero_length_bones=(bone.name for bone in armature.data.bones if bone.length <= 0), vertex_weight_counts=weights,
            bone_scales=scales, has_tpose_snapshot=bool(settings.use_tpose_snapshot and settings.tpose_snapshot))
        settings.preflight_issues.clear()
        for issue in issues:
            row = settings.preflight_issues.add()
            row.name = row.code = issue.code
            row.severity, row.message, row.bone_name = issue.severity, issue.message, issue.bone_name
            if isinstance(issue.message, Message):
                row.message_template = issue.message.template
                row.message_values = dumps(issue.message.values)
        ui_state.refresh(armature, mapping=True, action=True)


class DOTANIM_PRO_OT_run_preflight_check(_PreflightCommand, bpy.types.Operator):
    """Scan the rig and its skinned meshes once; retain diagnostics for the panel."""

    bl_idname = f'{OPERATOR_PREFIX}.run_preflight_check'
    bl_label = 'Run Preflight Check'
    bl_description = 'Scan the rig and its skinned meshes once; retain diagnostics for the panel.'
    bl_translation_context = CONTEXT


class DOTANIM_PRO_OT_refresh_diagnostics(_PreflightCommand, bpy.types.Operator):
    """Refresh mapping, Action slot and skinned-mesh diagnostics."""

    bl_idname = f'{OPERATOR_PREFIX}.refresh_diagnostics'
    bl_label = 'Refresh Diagnostics'
    bl_description = 'Refresh mapping, Action slot and skinned-mesh diagnostics.'
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}


class DOTANIM_PRO_OT_bind_suitable_slot(_PoseCommand, bpy.types.Operator):
    """Bind a populated, unambiguous OBJECT slot to the current rig."""

    bl_idname = f'{OPERATOR_PREFIX}.bind_suitable_slot'
    bl_label = 'Bind Suitable Slot'
    bl_description = 'Bind a populated, unambiguous OBJECT slot to the current rig.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        animation = armature.animation_data
        action = animation.action if animation else None
        slot = ui_state.suitable_slot(action, armature)
        if slot is None:
            raise ValueError('The active Action has no unambiguous populated OBJECT slot')
        assign_action_slot(armature, action, slot)
        ui_state.refresh(armature, action=True)


_SIDE_TOKEN = re.compile(r'(?i)(?:[._-]([lr])(?=$|[._-])|^(left|right)|(?<!^)(left|right)(?=$|[._-]))')
_OTHER_SIDE = {'l': 'r', 'r': 'l', 'left': 'right', 'right': 'left'}


def _mirrored_bone(bones, name):
    match = _SIDE_TOKEN.search(name)
    if not match:
        return None
    start, end = match.span(match.lastindex)
    side = name[start:end]
    other = _OTHER_SIDE[side.casefold()]
    if side.isupper():
        other = other.upper()
    elif side.istitle():
        other = other.title()
    return bones.get(name[:start] + other + name[end:])


class DOTANIM_PRO_OT_fix_single_eye_mapping(_PoseCommand, bpy.types.Operator):
    """Complete a mirrored eye pair or remove the lone optional eye binding."""

    bl_idname = f'{OPERATOR_PREFIX}.fix_single_eye_mapping'
    bl_label = 'Fix Single Eye Mapping'
    bl_description = 'Complete a mirrored eye pair or remove the lone optional eye binding.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        mapping = get_stored_bone_map(armature)
        left, right = 'LeftEye', 'RightEye'
        bones = armature.data.bones
        existing = [human for human in (left, right) if mapping.get(human, '') in bones]
        if not existing or len(existing) == 2 and mapping[left] != mapping[right]:
            raise ValueError('No single-eye mapping to repair')
        human = existing[0]
        other = right if human == left else left
        name = mapping[human]
        if len(existing) == 2:
            if re.search(r'(?i)(?:[._-]r(?:$|[._-])|right)', name):
                human, other = right, left
        mirror = _mirrored_bone(bones, name)
        used = {bone for slot, bone in mapping.items() if slot not in (left, right)}
        if mirror and mirror.name not in used:
            mapping[other] = mirror.name
            self.report({'INFO'}, tr('Mapped {human} to {bone}', human=t(other), bone=mirror.name))
        else:
            mapping.pop(human, None)
            mapping.pop(other, None)
            self.report({'INFO'}, tr('Cleared optional eye bindings because no unused mirrored eye was found'))
        set_stored_bone_map(armature, mapping)


class DOTANIM_PRO_OT_remove_proxy_prefix(_PoseCommand, bpy.types.Operator):
    """Repair prefixed bindings when the unprefixed bone exists on the rig."""

    bl_idname = f'{OPERATOR_PREFIX}.remove_proxy_prefix'
    bl_label = 'Remove Proxy Prefix'
    bl_description = 'Repair prefixed bindings when the unprefixed bone exists on the rig.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        bones = armature.data.bones
        mapping = get_stored_bone_map(armature)
        changed = {human: clean for human, name in mapping.items() if name not in bones
                   and (clean := ui_state.proxyless_binding(name)) in bones}
        if changed:
            set_stored_bone_map(armature, mapping | changed)
        elif ui_state.proxyless_binding(armature.name) != armature.name:
            rig_options(armature).export_include_armature_prefix = False
        else:
            raise ValueError('No proxy prefix found on the rig or its invalid bindings')


class DOTANIM_PRO_OT_limit_skin_weights_4(_PoseCommand, bpy.types.Operator):
    """Keep the four strongest deform influences per skinned vertex."""

    bl_idname = 'dotanim_pro.limit_skin_weights_4'
    bl_label = 'Limit Skin Weights to 4'
    bl_description = 'Keep the four strongest deform influences per skinned vertex.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        repaired = skipped = 0
        for mesh, groups in _skinned_meshes(armature):
            for vertex in mesh.data.vertices:
                weights = [(groups[item.group], item.weight) for item in vertex.groups
                           if item.group in groups and item.weight > 0]
                if sum(weight > 1e-4 for _, weight in weights) <= 4:
                    continue
                locked = [(group, weight) for group, weight in weights if group.lock_weight]
                if (mesh.mode == 'EDIT' or not getattr(mesh, 'is_editable', mesh.library is None)
                        or not getattr(mesh.data, 'is_editable', mesh.data.library is None) or len(locked) > 4):
                    skipped += 1
                    continue
                unlocked = sorted(((group, weight) for group, weight in weights if not group.lock_weight),
                                  key=lambda item: (-item[1], item[0].index))
                limit = 4 - len(locked)
                total = sum(weight for _, weight in unlocked[:limit])
                remaining = max(0., 1. - sum(weight for _, weight in locked))
                for group, weight in unlocked[:limit]:
                    group.add([vertex.index], remaining * weight / total, 'REPLACE')
                for group, _ in unlocked[limit:]:
                    group.remove([vertex.index])
                repaired += 1
        # Reuse the scan so the repair affordance reflects remaining issues.
        _PreflightCommand.run(self, armature, context)
        self.report({'WARNING'} if skipped else {'INFO'}, tr('Limited {repaired} vertices; skipped {skipped}', repaired=repaired, skipped=skipped))


class DOTANIM_PRO_OT_pick_active_bone_for_slot(_PoseCommand, bpy.types.Operator):
    """Bind the active bone, or its opposite-side counterpart with Shift."""

    bl_idname = f'{OPERATOR_PREFIX}.pick_active_bone_for_slot'
    bl_label = 'Pick Active Bone'
    bl_description = 'Bind the active bone, or its opposite-side counterpart with Shift.'
    bl_translation_context = CONTEXT
    human_bone: bpy.props.StringProperty(translation_context=CONTEXT, name='human_bone')
    mirror: bpy.props.BoolProperty(translation_context=CONTEXT, name='Use Mirrored Bone')

    def invoke(self, context, event):
        if event.shift:
            self.mirror = True
        return self.execute(context)

    def run(self, armature, context):
        if self.human_bone not in HUMAN_BONES:
            raise ValueError('Choose a Unity Humanoid slot')
        bone = ui_state.active_bone(armature)
        if bone is None:
            raise ValueError('Select an active rig bone first')
        if self.mirror:
            bones = armature.data.edit_bones if armature.mode == 'EDIT' else armature.pose.bones
            bone = _mirrored_bone(bones, bone.name)
            if bone is None:
                raise ValueError('The active bone has no mirrored counterpart')
        set_bone_binding(armature, self.human_bone, bone.name)


class DOTANIM_PRO_OT_focus_mapped_bone(_PoseCommand, bpy.types.Operator):
    """Reveal and select the mapped bone in Pose or Edit Mode."""

    bl_idname = f'{OPERATOR_PREFIX}.focus_mapped_bone'
    bl_label = 'Select Mapped Bone'
    bl_description = 'Reveal and select the mapped bone in Pose or Edit Mode.'
    bl_translation_context = CONTEXT
    human_bone: bpy.props.StringProperty(translation_context=CONTEXT, name='human_bone')

    def run(self, armature, context):
        if armature.mode not in {'POSE', 'EDIT'}:
            raise ValueError('Enter Pose or Edit Mode to select a mapped bone')
        name = get_stored_bone_map(armature).get(self.human_bone, '')
        edit = armature.mode == 'EDIT'
        bones = armature.data.edit_bones if edit else armature.pose.bones
        bone = bones.get(name)
        if bone is None:
            raise ValueError('This slot has no existing rig bone')
        data_bone = bone if edit else bone.bone
        for collection in data_bone.collections:
            parent = collection
            while parent:
                parent.is_visible = True
                parent = parent.parent
            if not collection.is_visible_effectively:
                collection.is_solo = True
        data_bone.hide = False
        silhouette_overlay.selection_bone(bone).select = True
        if edit:
            bone.select_head = bone.select_tail = True
            bones.active = bone
        else:
            armature.data.bones.active = data_bone
        viewport_overlay_3d.set_focus_bone(armature, self.human_bone)


class DOTANIM_PRO_OT_toggle_overlay_3d(_MappingOperator, bpy.types.Operator):
    """Show or hide the active rig's 3D diagnostic overlay."""

    bl_idname = 'dotanim_pro.toggle_overlay_3d'
    bl_label = 'Toggle 3D Humanoid Overlay'
    bl_description = "Show or hide the active rig's 3D diagnostic overlay."
    bl_translation_context = CONTEXT

    def execute(self, context):
        viewport_overlay_3d.toggle_overlay(_active_armature(context))
        return {'FINISHED'}


class DOTANIM_PRO_OT_build_bone_collections(_PoseCommand, bpy.types.Operator):
    """Refresh membership, colors and solo flags in the Unity Humanoid collection tree."""

    bl_idname = f'{OPERATOR_PREFIX}.build_bone_collections'
    bl_label = 'Update Bone Collections'
    bl_description = 'Refresh membership, colors and solo flags in the Unity Humanoid collection tree.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        settings = rig_options(armature)
        build_humanoid_bone_collections(armature, color_mode=settings.collection_color,
                                        solo_group='' if settings.collection_solo == 'NONE' else settings.collection_solo)


class DOTANIM_PRO_OT_refresh_batch_queue(_PoseCommand, bpy.types.Operator):
    """List object actions by name and retain checkbox choices on refresh."""

    bl_idname = f'{OPERATOR_PREFIX}.refresh_batch_queue'
    bl_label = 'Refresh Queue'
    bl_description = 'List object actions by name and retain checkbox choices on refresh.'
    bl_translation_context = CONTEXT
    use_pipeline_mode: bpy.props.BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def run(self, armature, context):
        settings = rig_options(armature)
        if self.use_pipeline_mode and settings.pipeline_mode == 'BATCH_IMPORT':
            if not settings.batch_import_directory:
                raise ValueError('Choose a Unity clip folder first')
            try:
                paths = _discover_anim_files(Path(bpy.path.abspath(settings.batch_import_directory)))
            except OSError as error:
                record_error('Import', error)
                raise ValueError(*error.args) from error
            selected = {row.filepath: row.selected for row in settings.batch_queue if row.filepath}
            settings.batch_queue.clear()
            for path in paths:
                row = settings.batch_queue.add()
                row.name, row.filepath = path.name, str(path)
                row.selected = selected.get(row.filepath, True)
        else:
            selected = {row.action: row.selected for row in settings.batch_queue if row.action}
            settings.batch_queue.clear()
            for action in sorted(_export_actions(armature, True), key=lambda item: (item.name.casefold(), item.name)):
                row = settings.batch_queue.add()
                row.name, row.action = action.name, action
                row.selected = selected.get(action, True)
                row.clip_type_label = action.get(_TYPE, ClipType.GENERIC.value).title()
        settings.batch_index = min(settings.batch_index, max(0, len(settings.batch_queue)-1))


class DOTANIM_PRO_OT_toggle_batch_queue_selection(_PoseCommand, bpy.types.Operator):
    """Select all queue entries, or clear all when already selected."""

    bl_idname = f'{OPERATOR_PREFIX}.toggle_batch_queue_selection'
    bl_label = 'Toggle All'
    bl_description = 'Select all queue entries, or clear all when already selected.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        queue = rig_options(armature).batch_queue
        select = not all(row.selected for row in queue)
        for row in queue:
            row.selected = select


def _retarget_options(settings):
    return dict(root_mode=settings.root_mode, assign=settings.retarget_assign,
                transfer_blendshapes=settings.transfer_blendshapes, clamp_to_limits=settings.clamp_to_limits,
                push_to_nla=settings.retarget_push_to_nla, bake_constraints=settings.bake_constraints)


def _transfer(source, action, target, settings):
    return retarget_action(source, action, target, **_retarget_options(settings))


class DOTANIM_PRO_OT_execute_batch_queue(_MappingOperator, bpy.types.Operator):
    """Retarget or export the checked object actions without changing queue membership."""

    bl_idname = f'{OPERATOR_PREFIX}.execute_batch_queue'
    bl_label = 'Run Checked Actions'
    bl_description = 'Retarget or export the checked object actions without changing queue membership.'
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}
    use_pipeline_mode: bpy.props.BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        rig = _active_armature(context)
        settings = rig_options(rig)
        if self.use_pipeline_mode and settings.pipeline_mode == 'BATCH_IMPORT':
            paths = [Path(row.filepath) for row in settings.batch_queue if row.selected and row.filepath]
            return _import_paths(self, context, rig, paths, use_clip_fps=settings.use_clip_fps,
                                 push_to_nla=settings.push_to_nla, batch=True, reset_transforms=settings.batch_reset_transforms)
        actions = [row.action for row in settings.batch_queue if row.selected and row.action]
        export = (settings.pipeline_mode == 'BATCH_EXPORT' if self.use_pipeline_mode else settings.batch_operation == 'EXPORT')
        if not actions or (not settings.batch_directory if export else not settings.retarget_source_armature):
            self.report({'WARNING'}, tr('Check actions and choose an export folder or source rig'))
            return {'CANCELLED'}
        used = set()
        completed = 0
        for action in actions:
            try:
                if export:
                    directory = Path(bpy.path.abspath(settings.batch_directory))
                    directory.mkdir(parents=True, exist_ok=True)
                    target = directory / _export_filename(action.name, used)
                    _write_export(self, rig, action, target, _export_options(settings))
                else:
                    _transfer(settings.retarget_source_armature, action, rig, settings)
                completed += 1
            except (OSError, ValueError, RuntimeError) as error:
                record_error('Export', error)
                self.report({'WARNING'}, tr('{name}: {error}', name=action.name, error=tr(error)))
        self.report({'INFO'}, tr('Completed {completed} of {total} checked actions', completed=completed, total=len(actions)))
        return {'FINISHED'} if completed else {'CANCELLED'}


def _retarget(operator, context, batch):
    active = _active_armature(context)
    settings = rig_options(active)
    source = settings.retarget_source_armature
    if not source or source == active:
        operator.report({'WARNING'}, tr('Choose a different source armature'))
        return {'CANCELLED'}
    mode = settings.retarget_actions if batch else 'ACTIVE'
    if mode == 'ALL_HUMANOID_ACTIONS':
        actions = [action for action in bpy.data.actions if action.get(_TYPE) == ClipType.HUMANOID.value]
    elif mode == 'SOURCE_RIG_ALL':
        actions = _export_actions(source, False)
    else:
        actions = [source.animation_data.action] if source.animation_data and source.animation_data.action else []
    targets = ([obj for obj in context.selected_objects if obj.type == 'ARMATURE' and obj != source]
               if batch and settings.retarget_targets == 'SELECTED_ARMATURES' else [active])
    def report_failure(action, target, error):
        operator.report({'WARNING'}, tr('{name} → {target}: {error}', name=action.name, target=target.name, error=tr(error)))

    if batch:
        created = len(batch_retarget_actions(source, actions, targets, on_error=report_failure,
                                             **_retarget_options(settings)))
    else:
        created = 0
        if actions:
            try:
                _transfer(source, actions[0], active, settings)
                created = 1
            except (ValueError, RuntimeError) as error:
                record_error('Retarget', error)
                report_failure(actions[0], active, error)
    operator.report({'INFO'}, tr('Created {created} of {actions} × {targets} retargeted Actions',
                                    created=created, actions=len(actions), targets=len(targets)))
    return {'FINISHED'} if created else {'CANCELLED'}


class DOTANIM_PRO_OT_retarget_action(_MappingOperator, bpy.types.Operator):
    """Transfer the source rig's active Action to this armature."""
    bl_idname = f'{OPERATOR_PREFIX}.retarget_action'
    bl_label = 'Retarget Active Action'
    bl_description = "Transfer the source rig's active Action to this armature."
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        return _retarget(self, context, False)


class DOTANIM_PRO_OT_batch_retarget_actions(_MappingOperator, bpy.types.Operator):
    """Transfer the chosen source Actions to each target armature."""
    bl_idname = f'{OPERATOR_PREFIX}.batch_retarget_actions'
    bl_label = 'Batch Retarget Selected'
    bl_description = 'Transfer the chosen source Actions to each target armature.'
    bl_translation_context = CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        return _retarget(self, context, True)


class _LocomotionCommand(_PoseCommand):
    @classmethod
    def poll(cls, context):
        armature = _active_armature(context)
        return bool(armature and armature.animation_data and armature.animation_data.action)


def _fit_baked_transform(
    bag: 'bpy.types.ActionChannelbag', target: bpy.types.Object | bpy.types.PoseBone, prop: str, path: str,
    curves: dict[int, bpy.types.FCurve], rate: float, angle_tol: float,
) -> int:
    indices = tuple(sorted(curves))
    before = [read_fcurve_bezier(curves[index]) for index in indices]
    source = [blender_bezier_to_unity_keyframes(points, rate, 0.) for points in before]
    _, holds, jumps = _editable_source_grid(source, None)
    rotation = prop.startswith('rotation_')
    pos_tol = min(1.5e-3, radians(angle_tol) / 4) if rotation else 1.5e-3
    anchor_times = {time for keys in source for time in _compact_key_times(
        [(key.time, key.value) for key in keys], max(0.001, pos_tol) * 2)}
    anchor_times.update(time for hold in holds for time in hold)
    anchor_times.update(jumps)
    orders = {path: target.rotation_mode} if (prop == 'rotation_euler' and len(indices) == 3
                                            and target.rotation_mode not in ('AXIS_ANGLE', 'QUATERNION')) else {}

    def sample(time: float, axes: tuple[int, ...]) -> dict[str, tuple[float, ...]]:
        values = tuple(curves[index].evaluate(time * rate) for index in axes)
        return {path: _basis_rotation(target, prop, values) if orders else values}

    # An axis-angle vector stores an angle and an axis, so fit those separately.
    groups = ((0,), (1, 2, 3)) if prop == 'rotation_axis_angle' and len(indices) == 4 else (indices,)
    return sum(_fit_editable_curves(bag, sorted(anchor_times), rate, 0., lambda time: sample(time, axes),
                                   angle_tol_deg=angle_tol, holds=holds, jumps=jumps, euler_orders=orders,
                                   indices=axes, pos_tol=pos_tol) for axes in groups)


class DOTANIM_PRO_OT_fit_editable_bezier(_LocomotionCommand, bpy.types.Operator):
    """Reconstruct the active rig's baked transforms and retain a raw backup."""

    bl_idname = f'{OPERATOR_PREFIX}.fit_editable_bezier'
    bl_label = 'Fit Editable Bezier'
    bl_description = 'Fit editable Bezier curves to the active Action and save a raw backup.'
    bl_translation_context = CONTEXT

    def run(self, armature: bpy.types.Object, context: bpy.types.Context) -> None:
        action = armature.animation_data.action
        slot = active_action_slot(armature)
        if slot is None or slot.target_id_type != 'OBJECT':
            raise ValueError('The Action has no matching OBJECT slot for the armature')
        targets = {target.path_from_id(prop): (target, prop) for target in (armature, *armature.pose.bones)
                   for prop in _BONE_CHANNELS}
        work = []
        for bag in iter_slot_channelbags(action, slot):
            paths = {}
            for curve in channelbag_fcurves(bag):
                if curve.data_path in targets:
                    paths.setdefault(curve.data_path, {})[curve.array_index] = curve
            work.extend((bag, path, curves) for path, curves in paths.items()
                        if all(curve.keyframe_points and not curve.modifiers for curve in curves.values()))
        if not work:
            raise ValueError('The active Action has no transform keyframes to fit')
        rate = _action_rate(action, None)
        angle_tol = rig_options(armature).import_fit_tolerance_deg
        backup = action.copy()
        backup.name = f'{action.name}_RawExact'
        backup.use_fake_user = True
        original = sum(len(curve.keyframe_points) for _, _, curves in work for curve in curves.values())
        fitted = sum(_fit_baked_transform(bag, *targets[path], path, curves, rate, angle_tol)
                     for bag, path, curves in work)
        action.update_tag()
        context.view_layer.update()
        self.report({'INFO'}, tr('Fitted {before} keys to {after} ({ratio:.1%} reduction)',
                                 before=original, after=fitted, ratio=1 - fitted / original))


def _key_neutral_pose(bag: 'bpy.types.ActionChannelbag', bones: list[bpy.types.PoseBone], frame: float) -> None:
    rotations = {'rotation_quaternion': (1., 0., 0., 0.), 'rotation_axis_angle': (0., 0., 1., 0.),
                 'rotation_euler': (0., 0., 0.)}
    for bone in bones:
        rotation, _ = _target_rotation_channel(bone.rotation_mode)
        for prop, values in (('location', (0., 0., 0.)), (rotation, rotations[rotation]), ('scale', (1., 1., 1.))):
            path = bone.path_from_id(prop)
            for index, value in enumerate(values):
                upsert_neutral_key(bag, path, index, frame, value)


class DOTANIM_PRO_OT_create_nla_tweak_layer(_LocomotionCommand, bpy.types.Operator):
    """Keep the base animation in NLA and seed an editable pose delta layer."""

    bl_idname = f'{OPERATOR_PREFIX}.create_nla_tweak_layer'
    bl_label = 'Create NLA Tweak Layer'
    bl_description = 'Lock the base Action in NLA and create a neutral pose tweak Action.'
    bl_translation_context = CONTEXT

    def run(self, armature: bpy.types.Object, context: bpy.types.Context) -> None:
        animation = armature.animation_data
        if animation.use_tweak_mode:
            raise ValueError('Exit NLA Tweak Mode before pushing an Action')
        base = animation.action
        paths = {curve.data_path for curve in iter_slot_fcurves(base, active_action_slot(armature))}
        bones = [bone for bone in armature.pose.bones if any(bone.path_from_id(prop) in paths for prop in _BONE_CHANNELS)]
        if not bones:
            raise ValueError('The active Action has no keyed pose bones')
        tweak = create_slotted_action(f'{base.name}_Tweak')
        try:
            slot, bag = ensure_slot_channelbag(tweak, 'OBJECT', armature.name)
            _key_neutral_pose(bag, bones, float(base.frame_range[0]))
            push_locked_nla_base(context, armature)
        except (RuntimeError, ValueError):
            bpy.data.actions.remove(tweak)
            raise
        assign_action_slot(armature, tweak, slot)
        animation.action_blend_type = 'COMBINE'
        animation.action_extrapolation = 'HOLD'
        animation.action_influence = 1.
        context.scene.frame_set(context.scene.frame_current, subframe=context.scene.frame_subframe)


class DOTANIM_PRO_OT_reset_tweak_key(_LocomotionCommand, bpy.types.Operator):
    """Reset pose deltas at the playhead in the active Combine Action."""

    bl_idname = f'{OPERATOR_PREFIX}.reset_tweak_key'
    bl_label = 'Reset Tweak Key'
    bl_description = 'Reset selected pose bones to neutral deltas at the current frame.'
    bl_translation_context = CONTEXT

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if not super().poll(context):
            return False
        animation = _active_armature(context).animation_data
        return animation.action_blend_type == 'COMBINE' and not animation.use_tweak_mode

    def run(self, armature: bpy.types.Object, context: bpy.types.Context) -> None:
        bones = [bone for bone in context.selected_pose_bones or () if bone.id_data == armature]
        if not bones:
            raise ValueError('Select pose bones to reset')
        action = armature.animation_data.action
        slot = active_action_slot(armature)
        if slot is None or slot.target_id_type != 'OBJECT':
            raise ValueError('The Action has no matching OBJECT slot for the armature')
        bag = slot_channelbag(action, slot, ensure=True)
        frame = context.scene.frame_current
        _key_neutral_pose(bag, bones, float(frame))
        action.update_tag()
        context.scene.frame_set(frame, subframe=context.scene.frame_subframe)


def _lock(operator, armature, context, mode):
    settings = rig_options(armature)
    def option(name, fallback):
        return getattr(operator, name) if hasattr(operator, name) and operator.properties.is_property_set(name) else fallback

    start, end = settings.preview_pin_start, settings.preview_pin_end
    if context.scene.use_preview_range:
        start, end = context.scene.frame_preview_start, context.scene.frame_preview_end
    options = {name: option(name, getattr(settings, name)) for name in
               ('lock_left', 'lock_right', 'lock_rotation', 'soft_zone', 'max_stretch', 'stretch_mode', 'blend_frames')}
    count, intervals = locomotion_io.apply_foot_lock_to_action(armature, armature.animation_data.action, mode=mode,
        frame_start=option('pin_start', start), frame_end=option('pin_end', end), pin_arms=mode == 'PIN_RANGE' and settings.pin_arms,
        timeline_additive_warning=(lambda text: operator.report({'WARNING'}, tr(text))) if option('timeline_additive_warn', True) else None,
        **options)
    operator.report({'INFO'}, tr('Locked {intervals} intervals ({count} contact samples)', intervals=len(intervals), count=count))


class DOTANIM_PRO_OT_foot_lock(_LocomotionCommand, bpy.types.Operator):
    """Lock detected stance intervals or a specified frame range in world space."""
    bl_idname = f'{OPERATOR_PREFIX}.foot_lock'
    bl_label = 'Auto Foot Lock'
    bl_description = 'Lock detected stance intervals or a specified frame range in world space.'
    bl_translation_context = CONTEXT
    mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='mode', items=[('AUTO_STANCE', 'Auto Stance', ''), ('PIN_RANGE', 'Pin Range', '')])
    lock_left: bpy.props.BoolProperty(translation_context=CONTEXT, name='lock_left', default=True)
    lock_right: bpy.props.BoolProperty(translation_context=CONTEXT, name='lock_right', default=True)
    lock_rotation: bpy.props.BoolProperty(translation_context=CONTEXT, name='lock_rotation', default=True)
    pin_start: bpy.props.IntProperty(translation_context=CONTEXT, name='pin_start', default=1)
    pin_end: bpy.props.IntProperty(translation_context=CONTEXT, name='pin_end', default=24)
    soft_zone: bpy.props.FloatProperty(translation_context=CONTEXT, name='soft_zone', min=0., max=.10, default=.05)
    max_stretch: bpy.props.FloatProperty(translation_context=CONTEXT, name='max_stretch', min=0., max=.10, default=.05)
    stretch_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='stretch_mode', items=[('ROTATION_ONLY', 'Rotation Only', ''), ('MID_TRANSLATE', 'Mid Translate', '')])
    blend_frames: bpy.props.IntProperty(translation_context=CONTEXT, name='blend_frames', min=0, default=3)
    timeline_additive_warn: bpy.props.BoolProperty(translation_context=CONTEXT, name='timeline_additive_warn', default=True)

    def run(self, armature, context):
        _lock(self, armature, context, self.mode)


class DOTANIM_PRO_OT_pin_foot_range(_LocomotionCommand, bpy.types.Operator):
    """Pin the scene preview range, or the range specified in Locomotion Tools."""
    bl_idname = f'{OPERATOR_PREFIX}.pin_foot_range'
    bl_label = 'Pin Range (Alt+Shift+P)'
    bl_description = 'Pin the scene preview range, or the range specified in Locomotion Tools.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        _lock(self, armature, context, 'PIN_RANGE')


class DOTANIM_PRO_OT_toggle_root_preview(_LocomotionCommand, bpy.types.Operator):
    """Toggle a disposable projected action, leaving the authored clip intact."""
    bl_idname = f'{OPERATOR_PREFIX}.toggle_root_preview'
    bl_label = 'Toggle Root Motion Preview'
    bl_description = 'Toggle a disposable projected action, leaving the authored clip intact.'
    bl_translation_context = CONTEXT
    enabled: bpy.props.BoolProperty(translation_context=CONTEXT, name='enabled')

    def run(self, armature, context):
        enabled = self.enabled if self.properties.is_property_set('enabled') else locomotion_io.PREVIEW_SOURCE not in armature.animation_data.action
        locomotion_io.toggle_root_motion_preview(armature, context.scene, enabled)


class DOTANIM_PRO_OT_evaluate_loop_match(_LocomotionCommand, bpy.types.Operator):
    """Measure and cache loop scores for the active action."""
    bl_idname = f'{OPERATOR_PREFIX}.evaluate_loop_match'
    bl_label = 'Evaluate Loop Match'
    bl_description = 'Measure and cache loop scores for the active action.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        locomotion_io.evaluate_action_loop_match(armature, armature.animation_data.action)


class DOTANIM_PRO_OT_apply_loop_pose(_LocomotionCommand, bpy.types.Operator):
    """Distribute the endpoint difference across the clip in muscle space."""
    bl_idname = f'{OPERATOR_PREFIX}.apply_loop_pose'
    bl_label = 'Apply Loop Pose'
    bl_description = 'Distribute the endpoint difference across the clip in muscle space.'
    bl_translation_context = CONTEXT

    def run(self, armature, context):
        locomotion_io.apply_loop_pose_to_action(armature, armature.animation_data.action)


class DOTANIM_PRO_OT_copy_diagnostic_info(bpy.types.Operator):
    """Copy a privacy-safe snapshot of the current DotAnim environment."""

    bl_idname = f'{OPERATOR_PREFIX}.copy_diagnostic_info'
    bl_label = 'Copy Diagnostic Info'
    bl_description = 'Copy sanitized support information to the clipboard'
    bl_translation_context = CONTEXT

    def execute(self, context: bpy.types.Context) -> set[str]:
        context.window_manager.clipboard = diagnostic_markdown(context)
        self.report({'INFO'}, t('Diagnostic info copied to the clipboard.'))
        return {'FINISHED'}


class DOTANIM_PRO_OT_import_lite_presets_folder(bpy.types.Operator):
    """Copy missing JSON mapping presets from a user-selected Lite presets folder."""

    bl_idname = 'dotanim_pro.import_lite_presets_folder'
    bl_label = 'Import DotAnim Presets Folder'
    bl_description = 'Copy missing JSON presets from the selected DotAnim presets folder'
    bl_translation_context = CONTEXT

    directory: bpy.props.StringProperty(subtype='DIR_PATH', options={'SKIP_SAVE'})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            if not self.directory:
                raise ValueError
            count = copy_lite_presets(Path(bpy.path.abspath(self.directory)), preset_directory())
        except (OSError, ValueError) as error:
            record_error('Preset Migration', error)
            self.report({'ERROR'}, t('Could not copy presets from the selected folder.'))
            return {'CANCELLED'}
        self.report({'INFO'}, tf('Copied {count} DotAnim presets.', count=count))
        return {'FINISHED'}


CLASSES = (
    DOTANIM_PRO_OT_copy_diagnostic_info, DOTANIM_PRO_OT_import_lite_presets_folder,
    DOTANIM_PRO_OT_build_bone_collections, DOTANIM_PRO_OT_run_preflight_check, DOTANIM_PRO_OT_refresh_batch_queue,
    DOTANIM_PRO_OT_toggle_batch_queue_selection, DOTANIM_PRO_OT_execute_batch_queue,
    DOTANIM_PRO_OT_import_clip, DOTANIM_PRO_OT_export_clip, DOTANIM_PRO_OT_batch_import_clips,
    DOTANIM_PRO_OT_batch_export_clips, DOTANIM_PRO_OT_push_to_nla, DOTANIM_PRO_OT_import_drop_dispatch,
    DOTANIM_PRO_FH_anim_import, DOTANIM_PRO_OT_auto_map_bones,
    DOTANIM_PRO_OT_load_meta_mapping, DOTANIM_PRO_OT_save_mapping_preset, DOTANIM_PRO_OT_load_mapping_preset,
    DOTANIM_PRO_OT_clear_mapping, DOTANIM_PRO_OT_save_human_template,
    DOTANIM_PRO_OT_estimate_tpose, DOTANIM_PRO_OT_freeze_tpose_snapshot, DOTANIM_PRO_OT_clear_tpose_snapshot,
    DOTANIM_PRO_OT_sync_muscles_from_pose, DOTANIM_PRO_OT_reset_muscles, DOTANIM_PRO_OT_mirror_muscles, DOTANIM_PRO_OT_key_muscle_pose,
    DOTANIM_PRO_OT_push_muscle_nla, DOTANIM_PRO_OT_retarget_action, DOTANIM_PRO_OT_batch_retarget_actions,
    DOTANIM_PRO_OT_fit_editable_bezier, DOTANIM_PRO_OT_create_nla_tweak_layer, DOTANIM_PRO_OT_reset_tweak_key,
    DOTANIM_PRO_OT_foot_lock, DOTANIM_PRO_OT_pin_foot_range, DOTANIM_PRO_OT_toggle_root_preview,
    DOTANIM_PRO_OT_evaluate_loop_match, DOTANIM_PRO_OT_apply_loop_pose, DOTANIM_PRO_OT_refresh_diagnostics,
    DOTANIM_PRO_OT_bind_suitable_slot, DOTANIM_PRO_OT_fix_single_eye_mapping, DOTANIM_PRO_OT_limit_skin_weights_4,
    DOTANIM_PRO_OT_remove_proxy_prefix, DOTANIM_PRO_OT_quick_reexport, DOTANIM_PRO_OT_pick_active_bone_for_slot,
    DOTANIM_PRO_OT_focus_mapped_bone, DOTANIM_PRO_OT_toggle_overlay_3d,
)

if not IS_PRO:
    CLASSES = (
        DOTANIM_PRO_OT_copy_diagnostic_info,
        DOTANIM_PRO_OT_import_clip, DOTANIM_PRO_OT_export_clip, DOTANIM_PRO_OT_import_drop_dispatch,
        DOTANIM_PRO_FH_anim_import, DOTANIM_PRO_OT_auto_map_bones, DOTANIM_PRO_OT_load_meta_mapping,
        DOTANIM_PRO_OT_save_human_template, DOTANIM_PRO_OT_save_fbx_meta, DOTANIM_PRO_OT_save_mapping_preset,
        DOTANIM_PRO_OT_load_mapping_preset, DOTANIM_PRO_OT_clear_mapping, DOTANIM_PRO_OT_pick_active_bone_for_slot,
        DOTANIM_PRO_OT_focus_mapped_bone, DOTANIM_PRO_OT_freeze_tpose_snapshot, DOTANIM_PRO_OT_clear_tpose_snapshot,
    )
