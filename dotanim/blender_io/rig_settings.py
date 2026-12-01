# SPDX-License-Identifier: GPL-3.0-or-later
"""Armature-local Humanoid mapping and sync preferences."""

from collections.abc import Iterable
from json import dumps, loads
from math import isfinite

import bpy

from ..core._edition import IS_PRO
from .namespace import RIG_PROPERTY, edition_classes, rig_options
from ..core.humanoid import HUMAN_BONES
from ..core.ir import ClipSettings
from .generic_io import _SETTINGS
from .ui_state import refresh
from .i18n import CONTEXT

if IS_PRO:
    from ..core.humanoid import MACRO_MUSCLE_GROUPS
    from .bone_collections import GROUPS
    from .ui_state import EXPORT_PROFILES

_replacing_mapping = False
_restoring_profile = False
PROFILE_KEY = 'dotanim_rig_profile_v1'
_LEGACY_PROPERTY = 'unity_anim_rig'
_LOADED_PROFILE = '_dotanim_loaded_profile'

EXPORT_EVALUATION_MODES = (
    ('AUTO', 'Auto', 'Use F-Curves on clean rigs and evaluate visual motion for constraints, drivers or NLA' if IS_PRO else
     'Use F-Curves on clean rigs and evaluate visual motion for constraints and drivers'),
    ('FCURVE', 'F-Curve Fast Path', 'Evaluate Action F-Curves directly'),
    ('DEPSGRAPH', 'Visual Depsgraph (Read-Only)', 'Sample the evaluated pose, including constraints, IK, drivers and NLA' if IS_PRO else
     'Sample the evaluated Action, including constraints, IK and drivers'),
)
EXPORT_FRAME_RANGE_MODES = (
    ('ACTION', 'Action Range', 'Export the full Action range'),
    ('SCENE', 'Scene Range', 'Crop to the scene frame range and start at zero seconds'),
    ('PREVIEW', 'Preview Range', 'Crop to the preview range and start at zero seconds'),
)
EXPORT_YAML_VERSIONS = (
    ('V7', 'Unity 2022.3+ (v7)', 'Write Unity serializedVersion 7 assets without reserialization diff'),
    ('V8', 'Unity 6 (v8)', 'Write Unity 6 serializedVersion 8 assets with metaData fields'),
    ('V6', 'Legacy 2019-2021 (v6)', 'Write legacy serializedVersion 6 assets for older Unity editors'),
)
IMPORT_CURVE_MODES = (
    ('EXACT', 'Exact Baked', 'Bake transformed curves for exact playback'),
    ('EDITABLE', 'Editable Bezier', 'Transfer sparse keys or fit editable Bezier curves'),
)
IMPORT_ROTATION_MODES = (
    ('QUATERNION', 'Quaternion', 'Import rotations as quaternions'),
    ('EULER_YXZ', 'Euler YXZ', 'Import rotations as continuous YXZ Euler angles'),
    ('EULER_XYZ', 'Euler XYZ', 'Import rotations as continuous XYZ Euler angles'),
    ('KEEP', 'Keep Existing', 'Use each bone or object’s current rotation mode'),
)


if IS_PRO:
    def _update_muscle(item, context):
        from . import workbench
        workbench.update_muscle(item)


    def _macro_update(group):
        def update(settings, context):
            from . import workbench
            workbench.update_macro(settings, group)
        return update


    def _preview(settings, context):
        from . import workbench
        workbench.preview_pose(settings, context)


    def _slider(label, update):
        return bpy.props.FloatProperty(translation_context=CONTEXT, name=label, min=-2., max=2., soft_min=-1., soft_max=1., update=update)


    def _macro_slider(label, update):
        return bpy.props.FloatProperty(translation_context=CONTEXT, name=label, min=-1., max=1., soft_min=-1., soft_max=1., update=update)


def _choices(*options):
    return [(option, option.replace('_', ' ').title(), '') for option in options]


CALIBRATION_SOURCES = (
    ('AUTO_REST', 'Rest Pose', 'Use the rig rest pose as Unity T-pose'),
    ('AUTO_VIRTUAL', 'Virtual T-Pose', 'Estimate Unity T-pose from the rig rest pose'),
    ('MANUAL_SNAPSHOT', 'Manual Snapshot', 'Use a captured armature-space T-pose'),
    ('EXTERNAL_AVATAR', 'External Avatar', 'Use the imported Unity avatar mapping and calibration data'),
)


def _mapping_changed(item, context):
    if not _replacing_mapping:
        _refresh_mapping(item.id_data)


def _refresh_mapping(armature: bpy.types.Object) -> None:
    if IS_PRO:
        from .workbench import invalidate_mode_cache

        invalidate_mode_cache(armature)
    persist_rig_profile(armature)
    refresh(armature, mapping=True)


def _human_bone_changed(item, context):
    item.name = item.human_bone
    _mapping_changed(item, context)


def _export_changed(settings, context):
    refresh(settings.id_data, action=True)


def _prefix_changed(settings, context):
    refresh(settings.id_data, mapping=True)


if IS_PRO:
    def _redraw_hud(settings, context):
        from .silhouette_overlay import redraw
        redraw()


    def _redraw_overlay_3d(_settings, _context):
        from .viewport_overlay_3d import redraw
        redraw()


    def _overlay_calibration_changed(_settings, _context):
        from .viewport_overlay_3d import invalidate_reference
        invalidate_reference()


def _calibration_changed(settings, context):
    if not _restoring_profile:
        if IS_PRO:
            _overlay_calibration_changed(settings, context)
        persist_rig_profile(settings.id_data)


def _calibration_source(settings):
    stored = settings.get('calibration_source')
    if stored is not None:
        return stored
    if settings.get('use_tpose_snapshot', False):
        return 2
    return int(bool(settings.get('auto_tpose', True)))


def _auto_tpose(settings):
    if settings.calibration_source == 'MANUAL_SNAPSHOT':
        return bool(settings.get('snapshot_auto_tpose', settings.get('auto_tpose', True)))
    return settings.calibration_source != 'AUTO_REST'


def _set_calibration_source(settings, index):
    if index == 2 and settings.calibration_source != 'MANUAL_SNAPSHOT':
        settings['snapshot_auto_tpose'] = _auto_tpose(settings)
    settings['calibration_source'] = index


def _set_auto_tpose(settings, enabled):
    if settings.calibration_source == 'MANUAL_SNAPSHOT':
        settings['snapshot_auto_tpose'] = enabled
    elif settings.calibration_source != 'EXTERNAL_AVATAR' or not enabled:
        settings.calibration_source = 'AUTO_VIRTUAL' if enabled else 'AUTO_REST'


def _set_use_snapshot(settings, enabled):
    if enabled:
        settings.calibration_source = 'MANUAL_SNAPSHOT'
    elif settings.calibration_source == 'MANUAL_SNAPSHOT':
        settings.calibration_source = 'AUTO_VIRTUAL' if _auto_tpose(settings) else 'AUTO_REST'


if IS_PRO:
    def _export_profile(settings):
        return settings.get('export_target_profile', 2 if settings.get('vrchat_av3_split', False) else 0)


    def _set_export_profile(settings, index):
        settings['export_target_profile'] = index


    def _set_av3_split(settings, enabled):
        if enabled or settings.export_target_profile == 'VRCHAT_AV3':
            settings.export_target_profile = 'VRCHAT_AV3' if enabled else 'AUTO'


    def _clip_field(name, label):
        default = getattr(ClipSettings(), name)

        def action_for(settings):
            animation = settings.id_data.animation_data
            if animation and animation.action:
                from .locomotion_io import PREVIEW_SOURCE
                return animation.action.get(PREVIEW_SOURCE) or animation.action
            return None

        def get(settings):
            action = action_for(settings)
            return type(default)(action.get(_SETTINGS, {}).get(name, default)) if action else default

        def set_value(settings, value):
            if action := action_for(settings):
                action[_SETTINGS] = dict(action.get(_SETTINGS, {})) | {name: value}

        factory = bpy.props.BoolProperty if isinstance(default, bool) else bpy.props.FloatProperty
        return factory(translation_context=CONTEXT, name=label, get=get, set=set_value)


def _snapshot_matrix_changed(item, _context) -> None:
    if IS_PRO:
        from . import workbench

        if not workbench._IS_UPDATING:
            workbench.bump_snapshot_epoch(item.id_data)


class DOTANIM_PRO_PG_pose_matrix(bpy.types.PropertyGroup):
    """One row-major armature-space snapshot or saved preview basis."""

    name: bpy.props.StringProperty(default="", update=_snapshot_matrix_changed)
    matrix: bpy.props.FloatVectorProperty(size=16, update=_snapshot_matrix_changed)


if IS_PRO:
    class DOTANIM_PRO_PG_muscle_item(bpy.types.PropertyGroup):
        """Persistent normalized value and optional signed excursion bounds."""

        name: bpy.props.StringProperty(default="")
        value: _slider('Muscle', _update_muscle)
        override_limits: bpy.props.BoolProperty(translation_context=CONTEXT, name='Custom Limits', update=_update_muscle)
        min_deg: bpy.props.FloatProperty(translation_context=CONTEXT, name='Minimum °', max=0., update=_update_muscle)
        max_deg: bpy.props.FloatProperty(translation_context=CONTEXT, name='Maximum °', min=0., update=_update_muscle)


class DOTANIM_PRO_PG_bone_mapping_item(bpy.types.PropertyGroup):
    """One editable human-to-rig bone binding."""

    name: bpy.props.StringProperty(default="")
    human_bone: bpy.props.StringProperty(translation_context=CONTEXT, name="Human Bone", update=_human_bone_changed)
    rig_bone: bpy.props.StringProperty(translation_context=CONTEXT, name="Rig Bone", update=_mapping_changed)


if IS_PRO:
    class DOTANIM_PRO_PG_batch_queue_item(bpy.types.PropertyGroup):
        """One independently selectable slotted Action or .anim file."""

        name: bpy.props.StringProperty(default="")
        selected: bpy.props.BoolProperty(default=True)
        action: bpy.props.PointerProperty(type=bpy.types.Action)
        clip_type_label: bpy.props.StringProperty()
        filepath: bpy.props.StringProperty(subtype='FILE_PATH')


    class DOTANIM_PRO_PG_preflight_issue(bpy.types.PropertyGroup):
        """Cached diagnostic from the last explicit preflight scan."""

        name: bpy.props.StringProperty(default="")
        severity: bpy.props.StringProperty()
        code: bpy.props.StringProperty()
        message: bpy.props.StringProperty()
        message_template: bpy.props.StringProperty(options={'HIDDEN'})
        message_values: bpy.props.StringProperty(options={'HIDDEN'})
        bone_name: bpy.props.StringProperty()


class DOTANIM_PRO_PG_rig_settings(bpy.types.PropertyGroup):
    """Stored mapping and calibration options for an armature."""

    bone_mappings: bpy.props.CollectionProperty(type=DOTANIM_PRO_PG_bone_mapping_item)
    bone_mapping_index: bpy.props.IntProperty(min=0)
    bone_mapping_filter: bpy.props.EnumProperty(translation_context=CONTEXT, name='Mapping State', items=_choices('ALL', 'MAPPED', 'MISSING', 'INVALID'))
    if IS_PRO:
        preflight_issues: bpy.props.CollectionProperty(type=DOTANIM_PRO_PG_preflight_issue, options={'SKIP_SAVE'})
        collection_color: bpy.props.EnumProperty(translation_context=CONTEXT, name='Bone Colors', items=_choices('THEME', 'CUSTOM'))
        collection_solo: bpy.props.EnumProperty(translation_context=CONTEXT, name='Solo Group', items=[('NONE', 'None', '')] +
            [(group, group, '') for group in GROUPS])
        batch_queue: bpy.props.CollectionProperty(type=DOTANIM_PRO_PG_batch_queue_item)
        batch_index: bpy.props.IntProperty()
        batch_operation: bpy.props.EnumProperty(translation_context=CONTEXT, name='Queue Operation', items=_choices('RETARGET', 'EXPORT'))
        pipeline_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='Pipeline', items=_choices('RETARGET', 'BATCH_IMPORT', 'BATCH_EXPORT'))
        batch_directory: bpy.props.StringProperty(translation_context=CONTEXT, name='Export Folder', subtype='DIR_PATH')
        batch_import_directory: bpy.props.StringProperty(translation_context=CONTEXT, name='Import Folder', subtype='DIR_PATH')
        batch_reset_transforms: bpy.props.BoolProperty(translation_context=CONTEXT, name='Reset Transforms', description='Reset rig pose bases before batch import')
        bake_constraints: bpy.props.BoolProperty(translation_context=CONTEXT, name='Bake Source Constraints')
        muscles: bpy.props.CollectionProperty(type=DOTANIM_PRO_PG_muscle_item)

    tpose_snapshot: bpy.props.CollectionProperty(type=DOTANIM_PRO_PG_pose_matrix)

    if IS_PRO:
        preview_backup: bpy.props.CollectionProperty(type=DOTANIM_PRO_PG_pose_matrix, options={'SKIP_SAVE'})

    calibration_source: bpy.props.EnumProperty(translation_context=CONTEXT, name='Calibration', items=CALIBRATION_SOURCES,
        get=_calibration_source, set=_set_calibration_source, update=_calibration_changed)
    use_tpose_snapshot: bpy.props.BoolProperty(translation_context=CONTEXT, name='Use Snapshot', set=_set_use_snapshot,
        get=lambda settings: settings.calibration_source == 'MANUAL_SNAPSHOT', update=_calibration_changed)

    if IS_PRO:
        pose_preview_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='Preview', items=_choices('ANIM', 'BIND', 'TPOSE'), update=_preview)
        workbench_region_filter: bpy.props.EnumProperty(translation_context=CONTEXT, name='Region', items=_choices(
            'ALL', 'BODY', 'LEFT_ARM', 'RIGHT_ARM', 'LEFT_LEG', 'RIGHT_LEG', 'FINGERS'))
        workbench_search: bpy.props.StringProperty(translation_context=CONTEXT, name='Find Muscle')
        workbench_follow_selected: bpy.props.BoolProperty(translation_context=CONTEXT, name='Follow Selected Bones')
        workbench_auto_sync: bpy.props.BoolProperty(translation_context=CONTEXT, name='Auto Sync Pose', default=True,
            description='Sync workbench muscles automatically after frame changes or viewport edits')
        workbench_live_monitor: bpy.props.BoolProperty(translation_context=CONTEXT, name='Live Monitor (12 Hz)', default=False,
            description='Refresh over-limit muscle warnings at 12 Hz during animation playback')
        key_scope: bpy.props.EnumProperty(translation_context=CONTEXT, name='Key Bones', items=_choices('ALL', 'SELECTED', 'NONZERO'))
        auto_key_workbench: bpy.props.BoolProperty(translation_context=CONTEXT, name='Auto-Key Edits', default=True,
            description='Key workbench muscle edits when Blender Auto Keying is active')
        retarget_source_armature: bpy.props.PointerProperty(translation_context=CONTEXT, name='Source Rig', type=bpy.types.Object,
            poll=lambda settings, obj: obj.type == 'ARMATURE' and obj != settings.id_data)
        root_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='Root Motion', items=_choices('SCALED', 'IN_PLACE', 'STATIC'))
        transfer_blendshapes: bpy.props.BoolProperty(translation_context=CONTEXT, name='Transfer BlendShapes', default=True)
        clamp_to_limits: bpy.props.BoolProperty(translation_context=CONTEXT, name='Clamp Muscle Limits')
        retarget_assign: bpy.props.BoolProperty(translation_context=CONTEXT, name='Assign Result')
        retarget_push_to_nla: bpy.props.BoolProperty(translation_context=CONTEXT, name='Push Result to NLA')
        retarget_actions: bpy.props.EnumProperty(translation_context=CONTEXT, name='Batch Actions', items=_choices('SOURCE_RIG_ALL', 'ACTIVE', 'ALL_HUMANOID_ACTIONS'))
        retarget_targets: bpy.props.EnumProperty(translation_context=CONTEXT, name='Batch Targets', items=_choices('SELECTED_ARMATURES', 'ACTIVE_ONLY'))

    use_clip_fps: bpy.props.BoolProperty(translation_context=CONTEXT, name="Use Clip FPS", default=False)

    if IS_PRO:
        export_frame_range_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='Export Frame Range',
            items=EXPORT_FRAME_RANGE_MODES, default='ACTION')
        import_curve_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='Import Curve Mode',
            items=IMPORT_CURVE_MODES, default='EXACT')
        import_rotation_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='Import Rotation Mode',
            items=IMPORT_ROTATION_MODES, default='QUATERNION')
        import_fit_tolerance_deg: bpy.props.FloatProperty(translation_context=CONTEXT, name='Fit Tolerance (Degrees)',
            default=0.25, min=0.01, max=10.0, precision=2)
        push_to_nla: bpy.props.BoolProperty(translation_context=CONTEXT, name="Push to NLA", default=False)
        import_apply_ik_goals: bpy.props.BoolProperty(translation_context=CONTEXT, name="Apply Humanoid IK Goals", default=False)
        import_ik_goal_weight: bpy.props.FloatProperty(translation_context=CONTEXT, name="IK Goal Weight", default=1., min=0., max=1., subtype='FACTOR')

    include_ik_goals: bpy.props.BoolProperty(translation_context=CONTEXT, name="Include Humanoid IK Goals", default=True)

    if IS_PRO:
        export_target_profile: bpy.props.EnumProperty(translation_context=CONTEXT, name='Target Profile', items=EXPORT_PROFILES,
                                                       get=_export_profile, set=_set_export_profile, update=_export_changed)
        vrchat_av3_split: bpy.props.BoolProperty(translation_context=CONTEXT, name="VRChat AV3 Split (Action + FX)", set=_set_av3_split,
                                                get=lambda settings: settings.export_target_profile == 'VRCHAT_AV3')
        vrchat_mesh_path: bpy.props.StringProperty(translation_context=CONTEXT, name="FX Mesh Path", default="Body")
        vrchat_strip_fingers: bpy.props.BoolProperty(translation_context=CONTEXT, name="Strip Fingers from Action", default=False)

    has_translation_dof: bpy.props.BoolProperty(translation_context=CONTEXT, name="Translate DoF", default=False,
        description="Export keyed translations on supported Humanoid bones", update=_calibration_changed)

    if IS_PRO:
        decimate_tolerance: bpy.props.FloatProperty(translation_context=CONTEXT, name="Decimate Tolerance", default=0.0, min=0.0, max=0.5, precision=5)
        export_sample_rate: bpy.props.FloatProperty(translation_context=CONTEXT, name='Sample Rate', min=0., description='Zero uses the Action sample rate')

    export_evaluation_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='Evaluation', items=EXPORT_EVALUATION_MODES, default='AUTO')

    export_yaml_version: bpy.props.EnumProperty(translation_context=CONTEXT, name='Unity YAML Version',
        items=EXPORT_YAML_VERSIONS, default='V7')

    if IS_PRO:
        export_fold_limb_twist: bpy.props.BoolProperty(translation_context=CONTEXT, name='Fold Limb Twist', default=True,
            description='Fold intermediate twist-bone rotations into parent limb muscles during visual export')

    export_include_extra_transforms: bpy.props.BoolProperty(translation_context=CONTEXT, name='Include Extra Transforms', default=True)
    export_include_blendshapes: bpy.props.BoolProperty(translation_context=CONTEXT, name='Include BlendShapes', default=True)
    export_include_armature_prefix: bpy.props.BoolProperty(translation_context=CONTEXT, name='Include Armature Prefix', default=True, update=_prefix_changed)
    auto_tpose: bpy.props.BoolProperty(
        translation_context=CONTEXT, name="Auto T-Pose", get=_auto_tpose, set=_set_auto_tpose, update=_calibration_changed,
        description="Calibrate the rig's rest pose to Unity's neutral T-pose",
    )

    if IS_PRO:
        hud_tab: bpy.props.EnumProperty(translation_context=CONTEXT, name='Tab', items=_choices('BODY', 'HANDS', 'FACE'), update=_redraw_hud)
        hud_dock_corner: bpy.props.EnumProperty(translation_context=CONTEXT, name='Dock Corner', items=_choices(
            'BOTTOM_LEFT', 'BOTTOM_RIGHT', 'TOP_LEFT', 'TOP_RIGHT'), update=_redraw_hud)
        hud_opacity: bpy.props.FloatProperty(translation_context=CONTEXT, name='Opacity', default=.86, min=.10, max=1., subtype='FACTOR', update=_redraw_hud)
        hud_scale: bpy.props.FloatProperty(translation_context=CONTEXT, name='Scale', default=1., min=.5, max=2., update=_redraw_hud)
        hud_line_width: bpy.props.FloatProperty(translation_context=CONTEXT, name='Line Width', default=1.5, min=.5, max=5., update=_redraw_hud)
        hud_labels: bpy.props.BoolProperty(translation_context=CONTEXT, name='Labels', default=True, update=_redraw_hud)
        overlay_3d_layer_tpose: bpy.props.BoolProperty(translation_context=CONTEXT, name='T-Pose Ghost & Deviation', default=True, update=_redraw_overlay_3d)
        overlay_3d_layer_com: bpy.props.BoolProperty(translation_context=CONTEXT, name='Body CoM & Ground Contact', default=True, update=_redraw_overlay_3d)
        overlay_3d_layer_wireframe: bpy.props.BoolProperty(translation_context=CONTEXT, name='Export Wireframe & Twist', default=True, update=_redraw_overlay_3d)
        overlay_3d_line_width: bpy.props.FloatProperty(translation_context=CONTEXT, name='Line Width', default=2., min=1., max=6., update=_redraw_overlay_3d)
        overlay_3d_ghost_opacity: bpy.props.FloatProperty(translation_context=CONTEXT, name='Ghost Opacity', default=.35, min=.05, max=1., subtype='FACTOR',
                                                         update=_redraw_overlay_3d)
        overlay_3d_ground_threshold: bpy.props.FloatProperty(translation_context=CONTEXT, name='Floating Alert (m)', default=.02, min=.001, max=.25, precision=3,
                                                             update=_redraw_overlay_3d)
        overlay_3d_fold_twist: bpy.props.BoolProperty(translation_context=CONTEXT, name='Fold Limb Twist', default=True, update=_redraw_overlay_3d)
        soft_zone: bpy.props.FloatProperty(translation_context=CONTEXT, name='Soft Zone', default=.05, min=0., max=.10, subtype='FACTOR')
        max_stretch: bpy.props.FloatProperty(translation_context=CONTEXT, name='Stretch Cap', default=.05, min=0., max=.10, subtype='FACTOR')
        stretch_mode: bpy.props.EnumProperty(translation_context=CONTEXT, name='Stretch Mode', items=_choices('ROTATION_ONLY', 'MID_TRANSLATE'))
        blend_frames: bpy.props.IntProperty(translation_context=CONTEXT, name='Blend Frames', default=3, min=0)
        lock_left: bpy.props.BoolProperty(translation_context=CONTEXT, name='Left', default=True)
        lock_right: bpy.props.BoolProperty(translation_context=CONTEXT, name='Right', default=True)
        lock_rotation: bpy.props.BoolProperty(translation_context=CONTEXT, name='Lock Rotation', default=True)
        pin_arms: bpy.props.BoolProperty(translation_context=CONTEXT, name='Pin Hands Instead of Feet')
        preview_pin_start: bpy.props.IntProperty(translation_context=CONTEXT, name='Pin Start', default=1)
        preview_pin_end: bpy.props.IntProperty(translation_context=CONTEXT, name='Pin End', default=24)
        timeline_additive_mode: bpy.props.BoolProperty(translation_context=CONTEXT, name='Timeline Additive Track')
        in_place_xz: bpy.props.BoolProperty(translation_context=CONTEXT, name='Preview In Place (XZ)')
        loop_blend_orientation: _clip_field('loop_blend_orientation', 'Bake Rotation')
        loop_blend_position_y: _clip_field('loop_blend_position_y', 'Bake Y')
        loop_blend_position_xz: _clip_field('loop_blend_position_xz', 'Bake XZ')
        keep_original_orientation: _clip_field('keep_original_orientation', 'Original Orientation')
        keep_original_position_y: _clip_field('keep_original_position_y', 'Original Y')
        keep_original_position_xz: _clip_field('keep_original_position_xz', 'Original XZ')
        height_from_feet: _clip_field('height_from_feet', 'Height From Feet')
        orientation_offset_y: _clip_field('orientation_offset_y', 'Yaw Offset (°)')
        level: _clip_field('level', 'Level Offset')

    export_clip_type: bpy.props.EnumProperty(
        translation_context=CONTEXT, name="Export Clip Type", default='AUTO', update=_export_changed, items=(
            ('AUTO', "Auto", "Reuse the imported clip type, or use Generic for a Blender-authored Action"),
            ('HUMANOID', "Humanoid", "Export mapped bone rotations as Unity muscle curves"),
            ('GENERIC', "Generic", "Export as Unity Generic transform curves"),
            ('LEGACY', "Legacy", "Export as Unity Legacy transform curves"),
        ),
    )


def _bone_map(settings) -> dict[str, str]:
    return {item.human_bone: item.rig_bone for item in settings.bone_mappings if item.rig_bone}


def persist_rig_profile(armature: bpy.types.Object) -> None:
    """Store portable bone bindings and calibration on the armature object."""
    if _restoring_profile or not getattr(armature, 'is_editable', armature.library is None):
        return
    settings = rig_options(armature)
    profile = dumps({
        'bone_map': _bone_map(settings),
        'calibration_source': settings.calibration_source,
        'auto_tpose': settings.auto_tpose,
        'has_translation_dof': settings.has_translation_dof,
        'tpose_snapshot': {row.name: list(row.matrix) for row in settings.tpose_snapshot},
    }, ensure_ascii=False, sort_keys=True)
    if armature.get(PROFILE_KEY) != profile:
        armature[PROFILE_KEY] = profile
    if settings.get(_LOADED_PROFILE) != profile:
        settings[_LOADED_PROFILE] = profile


def _legacy_profile(armature: bpy.types.Object) -> dict:
    legacy = armature.get(_LEGACY_PROPERTY)
    if not hasattr(legacy, 'get'):
        if not hasattr(bpy.types.Object, _LEGACY_PROPERTY) or not armature.is_property_set(_LEGACY_PROPERTY):
            return {}
        legacy = getattr(armature, _LEGACY_PROPERTY)
    mode = legacy.get('calibration_source')
    auto = bool(legacy.get('auto_tpose', True))
    if not isinstance(mode, int) or not 0 <= mode < len(CALIBRATION_SOURCES):
        mode = 2 if legacy.get('use_tpose_snapshot', False) else int(auto)
    return {
        'bone_map': {row.get('human_bone', row.get('name', '')): row.get('rig_bone', '')
                     for row in legacy.get('bone_mappings', ()) if hasattr(row, 'get')},
        'calibration_source': CALIBRATION_SOURCES[mode][0],
        'auto_tpose': bool(legacy.get('snapshot_auto_tpose', auto)),
        'has_translation_dof': bool(legacy.get('has_translation_dof', False)),
        'tpose_snapshot': {row.get('name', ''): list(row.get('matrix', ()))
                           for row in legacy.get('tpose_snapshot', ()) if hasattr(row, 'get')},
    }


def hydrate_rig_profile(armature: bpy.types.Object, *, read_legacy_rna: bool = False) -> None:
    """Initialize this edition's settings from the shared or legacy profile."""
    global _restoring_profile
    settings = rig_options(armature)
    if (_restoring_profile or settings is None or not getattr(armature, 'is_editable', armature.library is None)):
        return
    raw = armature.get(PROFILE_KEY)
    if raw is None and not read_legacy_rna and _LEGACY_PROPERTY not in armature:
        return
    if raw is not None and raw == settings.get(_LOADED_PROFILE):
        return
    if len(settings.bone_mappings) and any(row.rig_bone for row in settings.bone_mappings):
        return
    try:
        profile = loads(raw) if isinstance(raw, str) else None
    except ValueError:
        profile = None
    migrated = not isinstance(profile, dict)
    if migrated:
        profile = _legacy_profile(armature)
    if not profile:
        return

    _restoring_profile = True
    try:
        mapping = profile.get('bone_map')
        if isinstance(mapping, dict):
            _replace_mapping(armature, {human: bone for human, bone in mapping.items()
                                       if human in HUMAN_BONES and isinstance(bone, str)})
        mode = profile.get('calibration_source')
        if any(mode == identifier for identifier, _, _ in CALIBRATION_SOURCES):
            settings.calibration_source = mode
            if mode == 'MANUAL_SNAPSHOT':
                settings.auto_tpose = bool(profile.get('auto_tpose', True))
        settings.has_translation_dof = bool(profile.get('has_translation_dof', False))
        snapshots = profile.get('tpose_snapshot')
        if isinstance(snapshots, dict):
            settings.tpose_snapshot.clear()
            for name, matrix in snapshots.items():
                if (name and isinstance(matrix, list) and len(matrix) == 16 and
                        all(isinstance(value, (int, float)) and isfinite(value) for value in matrix)):
                    item = settings.tpose_snapshot.add()
                    item.name, item.matrix = name, matrix
    finally:
        _restoring_profile = False
    if migrated:
        _refresh_mapping(armature)
    else:
        settings[_LOADED_PROFILE] = raw
        if IS_PRO:
            from .workbench import invalidate_calibration_cache, invalidate_mode_cache

            invalidate_mode_cache(armature)
            invalidate_calibration_cache(armature)
        refresh(armature, mapping=True)


def restore_rig_profiles(objects: Iterable[bpy.types.Object]) -> None:
    """Restore saved armatures, including legacy RNA storage in Blender 5.x files."""
    # Blender 5.x separates RNA storage from custom IDProperties. Expose the old
    # RNA name only for the read, leaving any running legacy extension in control.
    temporary_rna = not hasattr(bpy.types.Object, _LEGACY_PROPERTY)
    if temporary_rna:
        setattr(bpy.types.Object, _LEGACY_PROPERTY, bpy.props.PointerProperty(type=DOTANIM_PRO_PG_rig_settings))
    try:
        for obj in objects:
            if obj.type == 'ARMATURE' and getattr(obj, 'is_editable', obj.library is None):
                hydrate_rig_profile(obj, read_legacy_rna=True)
                restore_mapping_names(obj)
    finally:
        if temporary_rna:
            delattr(bpy.types.Object, _LEGACY_PROPERTY)


def get_stored_bone_map(armature_obj: bpy.types.Object) -> dict[str, str]:
    """Return the populated mapping rows, hydrating on first use."""
    hydrate_rig_profile(armature_obj)
    settings = rig_options(armature_obj)
    return _bone_map(settings) if settings is not None else {}


def _replace_mapping(armature_obj: bpy.types.Object, bone_map: dict[str, str]) -> None:
    global _replacing_mapping
    rows = rig_options(armature_obj).bone_mappings
    _replacing_mapping = True
    try:
        rows.clear()
        for human in HUMAN_BONES:
            row = rows.add()
            row.human_bone = human
            row.rig_bone = bone_map.get(human, '')
    finally:
        _replacing_mapping = False
    rig_options(armature_obj).bone_mapping_index = 0


def set_stored_bone_map(armature_obj: bpy.types.Object, bone_map: dict[str, str]) -> None:
    """Replace the mapping and initialize all editable HumanBodyBones rows."""
    hydrate_rig_profile(armature_obj)
    _replace_mapping(armature_obj, bone_map)
    _refresh_mapping(armature_obj)


def set_bone_binding(armature_obj: bpy.types.Object, human: str, name: str) -> None:
    """Edit a Humanoid binding, filling any missing canonical rows first."""
    hydrate_rig_profile(armature_obj)
    rows = rig_options(armature_obj).bone_mappings
    row = next((row for row in rows if row.human_bone == human), None)
    if row is None or len(rows) != len(HUMAN_BONES):
        set_stored_bone_map(armature_obj, get_stored_bone_map(armature_obj) | {human: name})
        return
    row.name = human
    row.rig_bone = name


def restore_mapping_names(armature_obj: bpy.types.Object) -> None:
    """Populate collection keys for mappings saved before WO-017."""
    for item in rig_options(armature_obj).bone_mappings:
        if item.name != item.human_bone:
            item.name = item.human_bone


if IS_PRO:
    for _group in MACRO_MUSCLE_GROUPS:
        DOTANIM_PRO_PG_rig_settings.__annotations__['macro_' + _group.lower().replace(' ', '_')] = _macro_slider(
            _group, _macro_update(_group))


    CLASSES = (DOTANIM_PRO_PG_bone_mapping_item, DOTANIM_PRO_PG_pose_matrix, DOTANIM_PRO_PG_muscle_item,
               DOTANIM_PRO_PG_batch_queue_item, DOTANIM_PRO_PG_preflight_issue, DOTANIM_PRO_PG_rig_settings)
else:
    CLASSES = edition_classes((DOTANIM_PRO_PG_bone_mapping_item, DOTANIM_PRO_PG_pose_matrix, DOTANIM_PRO_PG_rig_settings))
