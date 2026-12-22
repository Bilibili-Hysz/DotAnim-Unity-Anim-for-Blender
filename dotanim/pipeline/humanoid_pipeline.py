# SPDX-License-Identifier: GPL-3.0-or-later
"""Bidirectional Humanoid and hybrid clip sync with Blender slotted Actions."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field, replace
from functools import cache, lru_cache
from itertools import pairwise
from math import ceil, isfinite, pi

import bpy
from mathutils import Matrix

from ..core.codec.yaml_bindings import is_blendshape_float_track, is_empty_script_ref, is_humanoid_float_track
from ..core.evaluator import CYCLE_INFINITY, PING_PONG_INFINITY, curve_value_range
from ..core.humanoid import (
    BONE_MUSCLES,
    IK_GOALS,
    MUSCLE_BY_NAME,
    TDOF_BONES,
    TDOF_CHANNELS,
    HumanDescription,
    HumanoidCalibration,
    is_humanoid_root,
    is_unity_dense_humanoid_track,
)
from ..core.humanoid.calibration import rotate_vector
from ..core.humanoid.muscle_solver import (
    body_frame_bones, folded_muscle_sources, limb_chains, limb_requires_projection, muscle_fold_target,
    prepare_humanoid_forward, twist_links,
)
from ..core.humanoid.parallel_twist import resolve_effective_limb_rotations
from ..core.humanoid.sampling import humanoid_duration, prepare_human_track
from ..core.humanoid.visual_pose import visual_rotation_quat
from ..core.ir import AnimClipIR, ClipType, FloatTrack, ObjectRef, TransformTrack
from ..core.math_utils import (
    Mat4,
    Quat,
    Vec3,
    blender_pos_to_unity,
    blender_quat_to_unity,
    compose_trs,
    mat4_inv_trs,
    quat_conjugate,
    quat_dot,
    quat_mul,
    quat_normalize,
    unity_pos_to_blender,
    unity_quat_to_blender,
)
from ..platform.action_io import (
    Channelbag,
    ensure_armature_pose,
    ensure_slot_channelbag,
    is_active_action,
    keyframe_samples,
    object_slot_for_export,
    pose_bone_from_path,
    slot_binding_key,
)
from ..platform.clip_properties import (
    BINDING_METADATA,
    CLIP_TYPE_KEY,
    CONFLICTING_BONE_PATHS,
    EXTRA_MAPPED,
    SETTINGS,
    TRANSLATED_BONES,
    as_mapping,
    clip_metadata_record,
    get_clip_property,
    set_clip_property,
)
from ..platform.namespace import RIG_PROPERTY
from ..platform.rig_inspector import RigInfo, inspect_armature, resolve_bone_name
from ..state import rig_profile
from .clip_metadata import (
    IK_GOAL_ATTRS,
    MOTION_CHANNELS,
    export_origin,
    get_source_path,
    read_clip_sample_rate,
    read_decoded_root_level,
    restore_clip_metadata,
    store_clip_metadata,
    validate_target,
)
from .clip_switcher import import_action_bindings
from .options import ExportBuildContext
from .curve_export import (
    ExportGrid,
    check_sample_count,
    curve_frames,
    cycle_boundaries,
    direct_frame_range,
    encode_scalar,
    encode_scalar_fcurve,
    humanoid_sample_frames,
    projected_jumps,
    sample_frames,
    warn_fcurve,
)
from .curve_import import (
    PoseChannels,
    editable_value,
    rotation_from_quat,
    target_rotation_channel,
    validate_import_timing,
    wrapped_knots,
    write_pose,
    write_scalar,
)
from .curve_infinity import CLAMPED, Infinity, curve_infinity, shared_curve_infinity
from .generic_pipeline import (
    action_rate,
    orthogonal_quaternion,
    sample_visual_export,
    uniform_rotation,
    use_visual_export,
    validate_rate,
)
from .humanoid_calibration import calibrate_rig, transform_position
from .humanoid_samples import (
    ROOT_Q,
    ROOT_T,
    HumanoidSamples,
    LocalPose,
    encode_humanoid_curves,
    human_motion,
    prepare_local_pose_sampler,
)
from .source_fidelity import (
    SOURCE_FIDELITY_KEY,
    capture_humanoid_source_fidelity,
    group_fingerprints,
    humanoid_dependencies,
    inspect_source_fidelity,
    load_humanoid_source_fidelity,
    location_digest,
    motion_curve_digest,
)
from .track_codec import (
    BONE_CHANNELS,
    OBJECT_DELTA_CHANNELS,
    align_rotation_keys,
    bone_channels,
    export_blendshapes,
    export_extra_transforms,
    import_blendshapes,
    import_extra_transforms,
    mat4_from_bpy,
)
from .visual_binding import FCurves, active_driver_channels, slot_fcurves

_IDENTITY = (1.0, 0.0, 0.0, 0.0)
_UNBOUND_HIPS_PARENT = "dotanim_unbound_hips_parent"
_WRAPPED_INFINITY = CYCLE_INFINITY | PING_PONG_INFINITY
_SUPPORTED_INFINITY = _WRAPPED_INFINITY.union(CLAMPED)
_PoseGrid = tuple[tuple[float, ...], Infinity, frozenset[float]]


def _align_humanoid_rotations(tracks: dict[str, FloatTrack]) -> None:
    prefixes = {name[:-2] for name in tracks if name[-3:] in {"Q.x", "Q.y", "Q.z", "Q.w"}}
    for prefix in prefixes:
        names = tuple(f"{prefix}.{axis}" for axis in "xyzw")
        axes = [tracks.get(name, FloatTrack("", name, 95)) for name in names]
        modes = [(axis.pre_infinity, axis.post_infinity) for axis in axes]
        aligned = align_rotation_keys(tuple(axis.keyframes for axis in axes), modes)
        if aligned:
            for axis, keys in zip(axes, aligned, strict=True):
                if keys:
                    tracks[axis.attribute] = replace(axis, keyframes=keys)


def _driven_bones(tracks: dict[str, FloatTrack], calibration: HumanoidCalibration) -> set[str]:
    driven = {MUSCLE_BY_NAME[name].bone for name in tracks.keys() & MUSCLE_BY_NAME.keys()}
    for source in tuple(driven):
        if target := muscle_fold_target(source, calibration.bones):
            driven.add(target)
    if driven.intersection(("Spine", "Chest", "UpperChest", "LeftShoulder", "RightShoulder")) or any(
        name in tracks for name in ROOT_Q
    ):
        driven.add("Hips")
    for side in ("Left", "Right"):
        for motion, source, child, share in (
            ("Arm", "UpperArm", "LowerArm", calibration.upper_arm_twist),
            ("Forearm", "LowerArm", "Hand", calibration.lower_arm_twist),
            ("Upper Leg", "UpperLeg", "LowerLeg", calibration.upper_leg_twist),
            ("Lower Leg", "LowerLeg", "Foot", calibration.lower_leg_twist),
        ):
            track = tracks.get(f"{side} {motion} Twist In-Out")
            bone = calibration.bones.get(side + source)
            if (
                share < 1.0
                and bone
                and side + source in driven
                and (bone.center_deg[0] or (track and max(map(abs, curve_value_range(track.keyframes))) > 1e-6))
            ):
                driven.add(side + child)
    return {calibration.bone_map[human] for human in driven if human in calibration.bone_map}


def _is_hips_descendant_bone(rig: RigInfo, hips_name: str, bone_name: str) -> bool:
    if bone_name == hips_name:
        return False
    seen = set()
    current = bone_name
    while current is not None:
        if current in seen or current not in rig.bones:
            return False
        seen.add(current)
        current = rig.bones[current].parent_name
    return hips_name in seen


def _is_blendshape_float_track(track: FloatTrack) -> bool:
    return track.class_id == 137 and is_blendshape_float_track(track) and not track.is_int_curve


def _import_root_level(
    clip: AnimClipIR,
    hips,
    *,
    rig: RigInfo | None = None,
    rig_to_human: Mapping[str, str] | None = None,
) -> float:
    """Unity's baked, original Y offset is in humanScale units.

    Require three unique Animator RootT curves. Allow BlendShapes and transforms
    resolving to unmapped bones strictly below Hips. Other hybrid tracks, binding
    overrides, motion channels and additional offsets exclude level decoding.
    Connected hips cannot reproduce an independent local translation in Blender.
    """
    settings = clip.settings
    level = settings.level
    if (
        type(level) not in (int, float) or not level or not isfinite(level)
        or clip.clip_type is not ClipType.HUMANOID
        or settings.keep_original_position_y is not True
        or settings.loop_blend_position_y is not True
        or settings.height_from_feet is not False
        or settings.mirror is not False
        or settings.has_additive_reference_pose is not False
        or not isinstance(settings.additive_reference_pose_clip, (ObjectRef, str))
        or not is_empty_script_ref(settings.additive_reference_pose_clip)
        or settings.additive_reference_pose_time
        or settings.cycle_offset or settings.orientation_offset_y
        or clip.compressed or clip.has_multiple_documents or clip.unsupported_sections
        or clip.has_generic_root_transform or clip.has_motion_float_curves
        or clip.bindings or hips.bone.use_connect
    ):
        return 0.0
    for track in clip.transform_tracks:
        if rig is None or not track.path:
            return 0.0
        bone_name = resolve_bone_name(rig, track.path)
        if (
            bone_name is None
            or (rig_to_human is not None and bone_name in rig_to_human)
            or not _is_hips_descendant_bone(rig, hips.name, bone_name)
        ):
            return 0.0
    seen = set()
    for track in clip.float_tracks:
        if _is_blendshape_float_track(track):
            continue
        if (
            track.class_id != 95 or not is_humanoid_float_track(track)
            or track.attribute.startswith(("MotionT.", "MotionQ."))
            or track.attribute in seen or track.is_int_curve or not track.keyframes
        ):
            return 0.0
        seen.add(track.attribute)
        if track.attribute in ROOT_T and (
            track.flags not in (0, 16)
            or track.pre_infinity not in _SUPPORTED_INFINITY or track.post_infinity not in _SUPPORTED_INFINITY
            or any(a.time >= b.time for a, b in pairwise(track.keyframes))
        ):
            return 0.0
    return float(level) if seen.issuperset(ROOT_T) else 0.0


@dataclass(slots=True)
class _HumanoidPoseImport:
    calibration: HumanoidCalibration
    local_rest: dict[str, Mat4]
    rotations: set[str]
    translations: set[str]
    tracks: dict[str, FloatTrack]
    root_level: float = 0.0

    @property
    def outputs(self) -> set[str]:
        return self.rotations | self.translations


def _humanoid_pose_solver(
    calibration: HumanoidCalibration,
    bones: set[str],
    tracks: Collection[str],
    root_level: float = 0.0,
) -> Callable[[dict[str, float]], LocalPose]:
    include_root = calibration.bone_map["Hips"] in bones
    solve = prepare_humanoid_forward(calibration, active_bones=bones, include_root=include_root)
    has_translation = include_root and any(name in tracks for name in ROOT_T)
    has_rotation = include_root and any(name in tracks for name in ROOT_Q)

    def sample(values: dict[str, float]) -> LocalPose:
        root_t = None
        if has_translation:
            root_t = values.get("RootT.x", 0.0), values.get("RootT.y", 0.0), values.get("RootT.z", 0.0)
        if root_t is not None and root_level:
            root_t = root_t[0], root_t[1] - root_level, root_t[2]
        root_q = None
        if has_rotation:
            root_q = (
                values.get("RootQ.w", 1.0), values.get("RootQ.x", 0.0),
                values.get("RootQ.y", 0.0), values.get("RootQ.z", 0.0),
            )
        return solve(values, root_t, root_q)

    return sample


def _prepare_humanoid_pose(
    clip: AnimClipIR,
    calibration: HumanoidCalibration,
    local_rest: dict[str, Mat4],
) -> _HumanoidPoseImport:
    tracks = {
        track.attribute: track
        for track in clip.float_tracks
        if track.keyframes
        and is_humanoid_float_track(track)
        and (track.attribute in MUSCLE_BY_NAME or track.attribute in TDOF_CHANNELS or is_humanoid_root(track.attribute))
    }
    _align_humanoid_rotations(tracks)
    driven = _driven_bones(tracks, calibration)
    translations = {
        calibration.bone_map[human]
        for name in tracks.keys() & TDOF_CHANNELS.keys()
        if (human := TDOF_CHANNELS[name]) in calibration.bone_map
    }
    hips = calibration.bone_map["Hips"]
    if any(name in tracks for name in ROOT_T) or translations:
        translations.add(hips)
    include_root = hips in driven or hips in translations
    humans = {calibration.rig_to_human[name] for name in driven}
    for target in tuple(humans):
        humans.update(folded_muscle_sources(target, calibration.bones))
    tracks = {
        name: track
        for name, track in tracks.items()
        if ((spec := MUSCLE_BY_NAME.get(name)) is not None and spec.bone in humans)
        or (name in TDOF_CHANNELS and calibration.bone_map.get(TDOF_CHANNELS[name]) in translations)
        or (include_root and is_humanoid_root(name))
    }
    return _HumanoidPoseImport(calibration, local_rest, driven, translations, tracks)


def _humanoid_dense_rates(clip: AnimClipIR, tracks: dict[str, FloatTrack]) -> dict[str, float]:
    duration = humanoid_duration(clip, tracks.values())
    return {
        name: clip.sample_rate
        for name, track in tracks.items()
        if is_unity_dense_humanoid_track(track, duration, clip.sample_rate)
    }


def _humanoid_source_groups(
    pose_import: _HumanoidPoseImport,
    rate: float,
) -> tuple[dict[_PoseGrid, tuple[set[str], list[str]]], set[str], dict[str, str]]:
    """Group outputs on the same authored knots, including local solver dependencies."""
    calibration = pose_import.calibration
    tracks = pose_import.tracks
    links = twist_links(calibration)
    parent_twist = {child: source for source, (child, share) in links.items() if share < 1.0}
    by_human: dict[str, set[str]] = {}
    for name in tracks:
        muscle = MUSCLE_BY_NAME.get(name)
        if muscle:
            human = muscle_fold_target(muscle.bone, calibration.bones) or muscle.bone
        else:
            human = TDOF_CHANNELS.get(name)
        if human is not None:
            by_human.setdefault(human, set()).add(name)
    for child, source in parent_twist.items():
        twist = BONE_MUSCLES[source][0]
        if twist and twist.name in tracks:
            by_human.setdefault(child, set()).add(twist.name)

    body_humans = body_frame_bones(calibration)
    hips_tracks = {name for name in tracks if is_humanoid_root(name)}
    hips_tracks.update(name for human in body_humans for name in by_human.get(human, ()))
    outputs = pose_import.outputs
    hips_solve_bones = {bone.rig_bone for bone in body_humans.values()} & outputs

    track_times = {name: {key.time for key in track.keyframes} for name, track in tracks.items()}
    first_time = min(min(times) for times in track_times.values())
    last_time = max(max(times) for times in track_times.values())
    groups: dict[_PoseGrid, tuple[set[str], list[str]]] = {}
    for bone in sorted(outputs):
        human = calibration.rig_to_human[bone]
        names = hips_tracks if human == "Hips" else by_human.get(human, ())
        times = {time for name in names for time in track_times[name]} or {first_time}
        periods = {
            (track.keyframes[0].time, track.keyframes[-1].time, (track.pre_infinity, track.post_infinity))
            for track in (tracks[name] for name in names)
        }
        infinity, jumps = CLAMPED, set()
        if len(periods) == 1:
            _, _, infinity = next(iter(periods))
        else:
            # Each Blender curve supports one repeat period. Expand mixed periods only within the source span.
            for name in names:
                track = tracks[name]
                first, last = track.keyframes[0].time, track.keyframes[-1].time
                pre, post = track.pre_infinity, track.post_infinity
                start = first_time if pre in _WRAPPED_INFINITY else first
                stop = last_time if post in _WRAPPED_INFINITY else last
                if start < first or stop > last:
                    repeated, discontinuities = wrapped_knots((track.keyframes,), (pre, post), start, stop, rate)
                    times.update(repeated)
                    jumps.update(discontinuities)
        grid = tuple(sorted(times)), infinity, frozenset(jumps)
        group_tracks, group_bones = groups.setdefault(grid, (set(), []))
        group_tracks.update(names)
        group_bones.append(bone)
    return groups, hips_solve_bones, parent_twist


def _humanoid_import_paths(pose_import, armature_obj, *, assign, rotation_mode):
    paths = {}
    euler_orders = {}
    for name in sorted(pose_import.outputs):
        bone = armature_obj.pose.bones[name]
        mode = bone.rotation_mode if not assign or rotation_mode == "KEEP" else rotation_mode or "QUATERNION"
        channel, order = target_rotation_channel(mode)
        rotation_path = None
        if name in pose_import.rotations:
            if assign:
                bone.rotation_mode = mode
            rotation_path = bone.path_from_id(channel)
            if channel == "rotation_euler":
                euler_orders[rotation_path] = order
        paths[name] = (rotation_path, bone.path_from_id("location"), channel, order)
    return paths, euler_orders


def _humanoid_pose_formatter(paths, bones, inverse_rest):
    def bind(names: Sequence[str]):
        bindings = []
        for name in names:
            rest = bones[name].rest_local_q
            bindings.append((name, *paths[name], (None, rest), quat_conjugate(rest), inverse_rest[name]))

        def format_pose(solved: LocalPose) -> PoseChannels:
            pose: PoseChannels = {}
            for name, rotation_path, location_path, channel, order, default, inverse_q, matrix in bindings:
                position, quat = solved.get(name, default)
                if rotation_path is not None:
                    delta = unity_quat_to_blender(quat_normalize(quat_mul(inverse_q, quat)))
                    pose[rotation_path] = delta if channel == "rotation_quaternion" else rotation_from_quat(delta, channel, order)
                if position is not None:
                    pose[location_path] = unity_pos_to_blender(transform_position(matrix, position))
            return pose

        return format_pose

    return bind


def _humanoid_group_sampler(
    solve, names, track_items, track_dense_rates, includes_hips, body_frames, body_frame_limit, format_pose
):
    format_group = format_pose(names)
    samplers = [(name, prepare_human_track(track, track_dense_rates.get(name))) for name, track in track_items]

    @lru_cache(maxsize=64)
    def sample_group(time: float) -> PoseChannels:
        cached = body_frames.get(time)
        if cached is not None and all(name in cached for name in names):
            return format_group(cached)
        values = {name: sample(time) for name, sample in samplers}
        solved = solve(values)
        if includes_hips and len(body_frames) < body_frame_limit:
            body_frames[time] = solved
        return format_group(solved)

    return sample_group


def _write_humanoid_source_groups(pose_import, bag, rate, start, track_dense_rates, format_pose, euler_orders):
    calibration = pose_import.calibration
    groups, hips_solve_bones, parent_twist = _humanoid_source_groups(pose_import, rate)
    hips_rig = calibration.bone_map["Hips"]
    outputs = pose_import.outputs
    # Hips compensation already solves the body on its own knots and probes.
    # Reuse those local transforms when a limb requests exactly the same time.
    body_frames: dict[float, LocalPose] = {}
    body_frame_limit = 65536 // max(1, len(hips_solve_bones))
    for (times, infinity, jumps), (group_tracks, names) in sorted(
        groups.items(),
        key=lambda item: hips_rig not in item[1][1],
    ):
        includes_hips = hips_rig in names
        track_items = tuple((name, pose_import.tracks[name]) for name in sorted(group_tracks))
        group_dense_rate = next((track_dense_rates[name] for name in group_tracks if name in track_dense_rates), None)
        solve_bones = set(names)
        if includes_hips:
            solve_bones.update(hips_solve_bones)
        # Carry comes from the parent's twist channel. Match the full import's
        # active selection so a resting parent doesn't introduce new carry.
        solve_bones.update(
            {
                calibration.bone_map[parent]
                for name in solve_bones
                if (parent := parent_twist.get(calibration.rig_to_human[name])) in calibration.bone_map
            }
            & outputs
        )

        sample_group = _humanoid_group_sampler(
            _humanoid_pose_solver(calibration, solve_bones, group_tracks, pose_import.root_level),
            names,
            track_items,
            track_dense_rates,
            includes_hips,
            body_frames,
            body_frame_limit,
            format_pose,
        )
        write_pose(
            bag,
            [track.keyframes for _, track in track_items],
            rate,
            start,
            sample_group,
            dense_rate=group_dense_rate,
            euler_orders=euler_orders,
            include_integer_ticks=False,
            extra_times=times,
            extra_jumps=jumps,
            infinity=infinity,
        )


def _write_humanoid_sampled_pose(
    pose_import, bag, rate, start, dense_rate, track_dense_rates, names, format_pose, euler_orders,
    *, exact_source, linear_samples,
):
    solve = _humanoid_pose_solver(
        pose_import.calibration, pose_import.outputs, pose_import.tracks, pose_import.root_level,
    )

    format_group = format_pose(names)
    samplers = [] if linear_samples else [
        (name, prepare_human_track(track, dense_rate if dense_rate is not None else track_dense_rates.get(name)))
        for name, track in pose_import.tracks.items()
    ]

    @lru_cache(maxsize=1024)
    def sample_pose(time: float) -> PoseChannels:
        if linear_samples:
            values = {
                name: editable_value(track.keyframes, time, track.pre_infinity, track.post_infinity, rate)
                for name, track in pose_import.tracks.items()
            }
        else:
            values = {name: sample(time) for name, sample in samplers}
        return format_group(solve(values))

    write_pose(
        bag,
        [track.keyframes for track in pose_import.tracks.values()],
        rate,
        start,
        sample_pose,
        dense_rate=dense_rate if dense_rate is not None else next(iter(track_dense_rates.values()), None),
        euler_orders=euler_orders,
        include_integer_ticks=not exact_source,
        linear_samples=linear_samples,
    )


def _import_humanoid_curves(
    pose_import: _HumanoidPoseImport,
    armature_obj: bpy.types.Object,
    bag: Channelbag,
    rate: float,
    start: float,
    dense_rate: float | None,
    track_dense_rates: dict[str, float],
    *,
    assign: bool,
    rotation_mode: str | None,
    exact_source: bool,
    linear_samples: bool,
) -> None:
    if not pose_import.outputs or not pose_import.tracks:
        return
    calibration = pose_import.calibration
    inverse_rest = {name: mat4_inv_trs(pose_import.local_rest[name]) for name in pose_import.outputs}
    bones = {name: calibration.bones[calibration.rig_to_human[name]] for name in pose_import.outputs}
    paths, euler_orders = _humanoid_import_paths(pose_import, armature_obj, assign=assign, rotation_mode=rotation_mode)
    format_pose = _humanoid_pose_formatter(paths, bones, inverse_rest)
    if exact_source and dense_rate is None:
        _write_humanoid_source_groups(pose_import, bag, rate, start, track_dense_rates, format_pose, euler_orders)
    else:
        _write_humanoid_sampled_pose(
            pose_import,
            bag,
            rate,
            start,
            dense_rate,
            track_dense_rates,
            tuple(paths),
            format_pose,
            euler_orders,
            exact_source=exact_source,
            linear_samples=linear_samples,
        )


def _top_hips_parent(hips, calibration):
    parent = hips.parent
    if not parent or parent.parent or parent.bone.use_connect or parent.name in calibration.rig_to_human:
        return None
    return parent


def import_humanoid_clip(
    clip: AnimClipIR,
    armature_obj: bpy.types.Object,
    *,
    bone_map: dict[str, str] | None = None,
    human_description: HumanDescription | None = None,
    auto_tpose: bool | None = True,
    fps: float | None = None,
    frame_start: float = 1.0,
    action_name: str | None = None,
    assign: bool = True,
    has_translation_dof: bool = False,
    rotation_mode: str | None = "KEEP",
    dense_rate: float | None = None,
    exact_source: bool = True,
    linear_samples: bool = False,
    auto_map_unmapped: bool = True,
    auto_map_out: dict[str, str] | None = None,
    transaction: ExitStack | None = None,
    scene: bpy.types.Scene | None = None,
) -> bpy.types.Action:
    """Import one Action, optionally returning inferred bindings for the caller to save."""
    if clip.clip_type is not ClipType.HUMANOID:
        raise ValueError("Expected a Humanoid clip")
    validate_target(armature_obj, clip.clip_type)
    rate = clip.sample_rate if fps is None else fps
    validate_rate(rate)
    validate_import_timing(clip, rate, frame_start)
    ensure_armature_pose(armature_obj)
    rig = inspect_armature(armature_obj, scene=scene)
    had_stored_mapping = bool(rig_profile.peek_stored_bone_map(armature_obj))
    calibration, local_rest = calibrate_rig(
        rig,
        armature_obj,
        bone_map,
        human_description,
        auto_tpose,
        auto_map_unmapped=auto_map_unmapped,
        hydrate_profile=False,
    )
    calibration.has_translation_dof |= has_translation_dof
    pose = _prepare_humanoid_pose(clip, calibration, local_rest)
    track_dense_rates: dict[str, float] = {}
    if dense_rate is None and not linear_samples and not clip.use_high_quality_curve:
        track_dense_rates = _humanoid_dense_rates(clip, pose.tracks)
    hips = armature_obj.pose.bones[calibration.bone_map["Hips"]]
    pose.root_level = _import_root_level(clip, hips, rig=rig, rig_to_human=calibration.rig_to_human)
    explicit = {
        track.attribute: track for track in clip.float_tracks if track.keyframes and is_humanoid_float_track(track)
    }
    with ExitStack() if transaction is None else nullcontext(transaction) as rollback:
        with import_action_bindings(action_name or clip.name, armature_obj, rollback) as (
            action,
            bindings,
            _,
        ):
            slot, bag = ensure_slot_channelbag(action, "OBJECT", armature_obj.name)
            translated = {TDOF_CHANNELS[name] for name in explicit.keys() & TDOF_CHANNELS.keys()}
            if calibration.has_translation_dof:
                translated.update(human for human in TDOF_BONES if calibration.bone_map.get(human) in pose.outputs)
            if translated:
                set_clip_property(action, slot, TRANSLATED_BONES, dict.fromkeys(translated, True))
            if assign:
                bindings[armature_obj] = slot
            consumed = _import_motion_curves(armature_obj, bag, explicit, rate, frame_start, rollback, dense_rate)
            _import_humanoid_curves(
                pose,
                armature_obj,
                bag,
                rate,
                frame_start,
                dense_rate,
                track_dense_rates,
                assign=assign,
                rotation_mode=rotation_mode,
                exact_source=exact_source,
                linear_samples=linear_samples,
            )
            consumed_floats = {id(explicit[name]) for name in consumed | pose.tracks.keys()}
            unmatched_transforms: list[TransformTrack | FloatTrack] = []
            extra = import_extra_transforms(
                clip,
                armature_obj,
                rig,
                bag,
                rate,
                frame_start,
                exclude=pose.outputs,
                assign=assign,
                consumed_floats=consumed_floats,
                unmatched_transforms=unmatched_transforms,
                action=action,
                slot=slot,
                rotation_mode=rotation_mode,
                dense_rate=dense_rate,
                include_integer_ticks=not exact_source,
                linear_samples=linear_samples,
            )
            if mapped_extras := extra.intersection(calibration.rig_to_human):
                set_clip_property(action, slot, EXTRA_MAPPED, dict.fromkeys(mapped_extras, True))
            parent = _top_hips_parent(hips, calibration) if hips.bone.use_connect else None
            if parent and parent.name not in extra:
                set_clip_property(action, slot, _UNBOUND_HIPS_PARENT, parent.name)
            import_blendshapes(
                clip,
                rig,
                action,
                rate,
                frame_start,
                bindings if assign else None,
                rollback,
                armature=armature_obj,
                scene=scene,
                outgoing_action=armature_obj.animation_data.action if armature_obj.animation_data else None,
                consumed_floats=consumed_floats,
                dense_rate=dense_rate,
            )
        # Binding resets unkeyed pose components. Fingerprint the live defaults after that reset.
        if exact_source and dense_rate is None and not linear_samples:
            capture_humanoid_source_fidelity(
                action,
                slot,
                armature_obj,
                clip,
                calibration,
                slot_fcurves(action, slot),
                rate=rate,
                frame_start=frame_start,
            )
        store_clip_metadata(
            action,
            clip,
            slot=slot,
            rate=rate,
            frame_start=frame_start,
            exclude_float_ids=consumed_floats,
            passthrough_transforms=unmatched_transforms,
            decoded_root_level=pose.root_level,
        )
        # Standalone Blender callers can import without registering the rig settings.
        if (
            assign
            and bone_map is None
            and auto_map_unmapped
            and not had_stored_mapping
            and calibration.bone_map
            and hasattr(bpy.types.Object, RIG_PROPERTY)
        ):
            if auto_map_out is None:
                rollback.enter_context(rig_profile.mapping_transaction(armature_obj))
                rig_profile.set_stored_bone_map(armature_obj, calibration.bone_map)
            else:
                auto_map_out.update(calibration.bone_map)
        if transaction is None:
            rollback.pop_all()
    return action


def _import_motion_curves(
    armature: bpy.types.Object,
    bag: Channelbag,
    explicit: dict[str, FloatTrack],
    rate: float,
    start: float,
    rollback: ExitStack,
    dense_rate: float | None,
) -> set[str]:
    consumed = set()
    for prefix, axes in MOTION_CHANNELS.items():
        names = tuple(f"{prefix}.{axis}" for axis in axes)
        channels = tuple(explicit[name].keyframes if name in explicit else [] for name in names)
        if not any(channels):
            continue
        if prefix == "MotionQ":
            modes = [(explicit[n].pre_infinity, explicit[n].post_infinity) if n in explicit else CLAMPED for n in names]
            channels = align_rotation_keys(channels, modes) or channels
        prop = "unity_anim_" + prefix
        if prop not in armature:
            armature[prop] = [float(axis == "w") for axis in axes]
            rollback.callback(armature.__delitem__, prop)
        for index, keys in enumerate(channels):
            if keys:
                consumed.add(names[index])
                track = explicit.get(names[index], FloatTrack("", names[index], 95))
                write_scalar(
                    bag,
                    f'["{prop}"]',
                    index,
                    keys,
                    rate,
                    start,
                    (track.pre_infinity, track.post_infinity),
                    dense_rate=dense_rate,
                )
    return consumed


def _has_armature_object_motion(arm: bpy.types.Object, curves: Collection[tuple[str, int]]) -> bool:
    paths = BONE_CHANNELS.keys() | OBJECT_DELTA_CHANNELS
    return any(not c.mute and c.is_valid for c in arm.constraints) or any(path in paths for path, _ in curves)


def _export_bones(armature: bpy.types.Object, calibration: HumanoidCalibration, curves: FCurves) -> set[str]:
    """Collect the mapped and authored bones and their complete pose ancestry."""
    targets = set(calibration.rig_to_human)
    targets.update(name for path, _ in curves if (name := pose_bone_from_path(path)) is not None)
    relevant = set()
    for name in targets:
        bone = armature.pose.bones.get(name)
        while bone is not None and bone.name not in relevant:
            relevant.add(bone.name)
            bone = bone.parent
    return relevant


def _visual_world_pose(
    arm: bpy.types.Object,
    object_delta: Matrix | None,
    calibration: HumanoidCalibration,
    helpers: dict[str, tuple[str, str]],
    fold_limb_twist: bool,
) -> tuple[dict[str, tuple[Vec3, Quat]], dict[str, Quat], Callable[[str], Quat]]:
    world: dict[str, tuple[Vec3, Quat]] = {}

    def world_pose(pb: bpy.types.PoseBone) -> tuple[Vec3, Quat]:
        if pb.name not in world:
            matrix = object_delta @ pb.matrix if object_delta is not None else pb.matrix
            uniform = uniform_rotation(matrix)
            q = orthogonal_quaternion(*uniform) if uniform is not None else visual_rotation_quat(matrix)
            world[pb.name] = blender_pos_to_unity(tuple(matrix.translation)), blender_quat_to_unity(q)
        return world[pb.name]

    bones = arm.pose.bones
    mapped = {human: world_pose(bones[bone.rig_bone]) for human, bone in calibration.bones.items()}

    def non_mapped_parent(human: str) -> Quat:
        parent = bones[calibration.bone_map[human]].parent
        return world_pose(parent)[1] if parent else _IDENTITY

    serial = {}
    if fold_limb_twist:
        serial = {parent: world_pose(bones[helper])[1] for parent, helper in helpers.values()}
    return mapped, serial, non_mapped_parent


def _visual_local_pose(
    arm: bpy.types.Object,
    object_delta: Matrix | None,
    calibration: HumanoidCalibration,
    translated: set[str],
    extra: set[str],
    fold_limb_twist: bool,
    helpers: dict[str, tuple[str, str]],
    *,
    include_ik_goals: bool = True,
    rebalance_parallel_twist: bool = True,
    scaled_pose: bool = False,
    unit_scale: float = 1.0,
) -> tuple[LocalPose, dict[str, tuple[Vec3, Quat]] | None]:
    mapped, serial, parent_rotation = _visual_world_pose(arm, object_delta, calibration, helpers, fold_limb_twist)
    rotations = {human: q for human, (_, q) in mapped.items()}
    effective = resolve_effective_limb_rotations(
        calibration,
        rotations,
        serial_helpers_unity=serial,
        non_mapped_parent_unity=parent_rotation,
        fold_limb_twist=fold_limb_twist,
        rebalance_parallel_twist=rebalance_parallel_twist,
    )
    return _visual_pose_to_local(
        arm,
        calibration,
        translated,
        extra,
        fold_limb_twist,
        helpers,
        mapped,
        effective,
        parent_rotation,
        include_ik_goals,
        scaled_pose,
        unit_scale,
    )


def _visual_twist_helpers(calibration: HumanoidCalibration, armature: bpy.types.Object) -> dict[str, tuple[str, str]]:
    return {
        child: (parent, helper.name)
        for parent, (child, _) in twist_links(calibration).items()
        if (helper := armature.pose.bones[calibration.bone_map[child]].parent) is not None
        and helper.name != calibration.bone_map[parent]
    }


def _visual_pose_to_local(
    arm: bpy.types.Object,
    calibration: HumanoidCalibration,
    translated: set[str],
    extra: set[str],
    fold_limb_twist: bool,
    helpers: dict[str, tuple[str, str]],
    mapped: dict[str, tuple[Vec3, Quat]],
    effective: dict[str, Quat],
    parent_rotation: Callable[[str], Quat],
    include_ik_goals: bool,
    scaled_pose: bool,
    unit_scale: float,
) -> tuple[LocalPose, dict[str, tuple[Vec3, Quat]] | None]:
    local = {}
    for human, bone in calibration.bones.items():
        if bone.rig_bone in extra:
            continue
        position = None
        pb = arm.pose.bones[bone.rig_bone]
        if human == "Hips":
            parent_q = calibration.hips_parent_q
            offset = tuple(v - o for v, o in zip(mapped[human][0], calibration.hips_parent_pos, strict=True))
            position = rotate_vector(quat_conjugate(parent_q), offset)
        elif bone.parent_human_bone is not None:
            parent_q = quat_mul(effective[bone.parent_human_bone], bone.parent_rest_offset_q)
            if human in helpers and not fold_limb_twist:
                parent_q = parent_rotation(human)
            if scaled_pose:
                # Recover translation in the inverse solver's unscaled parent frame.
                # Inverting the scaled Blender matrix would remove the inherited stretch.
                parent_pos = mapped[bone.parent_human_bone][0]
                rest_offset = rotate_vector(effective[bone.parent_human_bone], bone.ancestor_offset)
                shift = tuple(v - p - r for v, p, r in zip(mapped[human][0], parent_pos, rest_offset, strict=True))
                local_shift = rotate_vector(quat_conjugate(parent_q), shift)
                position = tuple(r + d for r, d in zip(bone.rest_local_pos, local_shift, strict=True))
            elif human in translated:
                relative = pb.parent.matrix.inverted_safe() @ pb.matrix.translation
                position = blender_pos_to_unity(tuple(relative * unit_scale))
        else:
            parent_q = parent_rotation(human)
        local[bone.rig_bone] = (
            position,
            quat_normalize(quat_mul(quat_conjugate(parent_q), effective[human])),
        )
    return local, {goal: mapped[goal] for goal in IK_GOALS if goal in mapped} if include_ik_goals else None


_VisualMotion = dict[tuple[str, int], list[float]]


def _encode_motion_tracks(
    visual_motion: _VisualMotion,
    fcurves: FCurves,
    grid: ExportGrid | None,
    rate: float,
    start: float,
    frame_range: tuple[float, float] | None = None,
    *,
    modifier_frame_range: tuple[float, float],
    source_groups: dict,
    sample_cycles: bool = False,
) -> tuple[list[FloatTrack], set[str]]:
    tracks = []
    encoded = set()
    for prefix, axes in MOTION_CHANNELS.items():
        if prefix == "MotionQ":
            # The importer aligns quaternion signs across all four curves.
            record = source_groups.get("motion_q")
            if record and record["fc_digest"] == motion_curve_digest("motion_q", fcurves):
                tracks.extend(record["tracks"])
                continue
        for index, axis in enumerate(axes):
            attribute = f"{prefix}.{axis}"
            record = source_groups.get(attribute) if prefix == "MotionT" else None
            if record and record["fc_digest"] == motion_curve_digest(attribute, fcurves):
                tracks.extend(record["tracks"])
                continue
            infinity = CLAMPED
            if (prefix, index) in visual_motion:
                keys = encode_scalar(grid, visual_motion[prefix, index], rate, start)
            elif curve := fcurves.get((f'["unity_anim_{prefix}"]', index)):
                keys = encode_scalar_fcurve(
                    curve,
                    rate,
                    start,
                    frame_range=frame_range,
                    bake_modifiers=True,
                    humanoid_motion=True,
                    modifier_frame_range=modifier_frame_range,
                )
                infinity = curve_infinity(curve, for_sampling=sample_cycles) or CLAMPED
            else:
                continue
            encoded.add(attribute)
            tracks.append(FloatTrack("", attribute, 95, keys, *infinity))
    return tracks, encoded


def _humanoid_export_translations(action, slot, calibration, has_translation_dof, translation_dof_override, warn):
    translated = set(as_mapping(get_clip_property(action, slot, TRANSLATED_BONES)))
    calibration.has_translation_dof |= has_translation_dof
    if translation_dof_override is not None:
        calibration.has_translation_dof = translation_dof_override
    use_tdof = calibration.has_translation_dof or (translation_dof_override is None and bool(translated))
    if calibration.has_translation_dof:
        translated.update(TDOF_BONES)
    if "UpperChest" in translated and "UpperChest" not in calibration.bones:
        translated.discard("UpperChest")
        (warn or logging.getLogger(__name__).warning)(
            f"{action.name}: UpperChest is unmapped; omitting UpperChestTDOF channels"
        )
    return translated, use_tdof


def _scaled_humanoid_bones(armature_obj, calibration, fcurves, *, is_active):
    animated_paths = {path for path, _ in fcurves.keys() | active_driver_channels(armature_obj.animation_data)}
    return {
        bone.name
        for bone in armature_obj.pose.bones
        if bone.name in calibration.rig_to_human
        and (
            bone.path_from_id("scale") in animated_paths or (is_active and any(abs(s - 1.0) > 1e-5 for s in bone.scale))
        )
    }


def _export_keyed_extras(
    clip,
    action,
    armature_obj,
    rig,
    pose,
    fcurves,
    rate,
    frame_start,
    bounds,
    *,
    sample_cycles,
    include_extra_transforms,
    include_armature_prefix,
    include_blendshapes,
    include_live_shapekeys,
):
    if include_extra_transforms:
        clip.transform_tracks = export_extra_transforms(
            rig,
            armature_obj,
            fcurves,
            rate,
            frame_start,
            include_armature_prefix,
            exclude=pose.human_transforms,
            is_active=pose.is_active,
            frame_range=bounds,
            sample_cycles=sample_cycles,
        )
    if include_blendshapes:
        clip.float_tracks.extend(
            export_blendshapes(
                rig,
                action,
                rate,
                frame_start,
                is_active=pose.is_active,
                include_live_shapekeys=include_live_shapekeys,
                modifier_frame_range=bounds,
                sample_cycles=sample_cycles,
            )
        )


def _upright_travel_frame(armature, rig):
    if rig.humanoid_basis is None:
        return armature.matrix_world.to_3x3().is_identity
    axes = rig.humanoid_basis.to_3x3().normalized()
    return any(
        all((axis - target).length <= 1e-5 for axis, target in zip(axes.col, frame.col, strict=True))
        for frame in (Matrix.Identity(3), Matrix.Rotation(pi / 2, 3, "X"))
    )


def _translation_only_basis(basis):
    return all(
        abs(basis[row][column] - (1.0 if row == column else 0.0)) <= 1e-7
        for row in range(3) for column in range(3)
    )


def _has_source_parent(parent, rig, action, slot):
    """Older imports can omit nonconflicting paths. Only a known unbound parent is new travel."""
    bindings = get_clip_property(action, slot, CONFLICTING_BONE_PATHS)
    if bindings is not None:
        try:
            paths = json.loads(bindings, object_pairs_hook=tuple)
        except (ValueError, TypeError, RecursionError):
            return True
        if not isinstance(paths, tuple) or len(dict(paths)) != len(paths):
            return True
        for key, path in paths:
            target = key if key in rig.bones else resolve_bone_name(rig, key)
            if not target or target == parent.name or not isinstance(path, str):
                return True
            if resolve_bone_name(rig, path) != target:
                return True
    unbound = get_clip_property(action, slot, _UNBOUND_HIPS_PARENT)
    if unbound is not None:
        return unbound != parent.name
    return (
        get_clip_property(action, slot, CLIP_TYPE_KEY) is not None
        or get_clip_property(action, slot, BINDING_METADATA) is not None
        or (SOURCE_FIDELITY_KEY in action and inspect_source_fidelity(action, slot).state != "NONE")
    )


def _travel_root(root, rig, fcurves, is_active):
    """Only consume an unbound, translation-only top bone dedicated to the Hips."""
    armature = root.id_data
    drivers = active_driver_channels(armature.animation_data)
    if (
        not root.bone.use_local_location
        or root.constraints
        or root.is_in_ik_chain
        or len(root.children) != 1
        or any(child.parent_type == "BONE" and child.parent_bone == root.name for child in armature.children)
        or (is_active and not _translation_only_basis(root.matrix_basis))
        or armature.parent
        or not _upright_travel_frame(armature, rig)
        or _has_armature_object_motion(armature, fcurves.keys() | drivers)
        or any(pose_bone_from_path(path) == root.name for path, _ in drivers)
    ):
        return None
    location = root.path_from_id("location")
    if any(path != location and pose_bone_from_path(path) == root.name for path, _ in fcurves):
        return None
    return root


def _prepare_humanoid_export_pose(
    action,
    slot,
    armature_obj,
    rig,
    calibration,
    local_rest,
    fcurves,
    extra,
    translated,
    *,
    evaluation_mode,
    is_active,
    include_blendshapes,
    include_live_shapekeys,
    include_ik_goals,
    use_tdof,
    warn,
):
    scaled = _scaled_humanoid_bones(armature_obj, calibration, fcurves, is_active=is_active)
    relevant_bones = _export_bones(armature_obj, calibration, fcurves)
    visual = use_visual_export(
        evaluation_mode,
        armature_obj,
        rig,
        action,
        relevant_bones=relevant_bones,
        include_blendshapes=include_blendshapes,
        include_live_shapekeys=include_live_shapekeys,
    ) or (evaluation_mode == "AUTO" and (bool(scaled) or _has_armature_object_motion(armature_obj, fcurves)))
    motion = human_motion(armature_obj, calibration, fcurves, extra, translated, keyed_export=not visual)
    hips = armature_obj.pose.bones[calibration.bone_map["Hips"]]
    root = None
    if evaluation_mode == "AUTO" and hips.bone.use_connect and hips.name not in extra:
        parent = _top_hips_parent(hips, calibration)
        bound = False
        if parent and any(bone_channels(parent, "location", 3, fcurves)):
            bound = _has_source_parent(parent, rig, action, slot)
            if not bound:
                root = _travel_root(parent, rig, fcurves, is_active)
        if root and not visual:
            motion[hips.name].location = bone_channels(root, "location", 3, fcurves)
            motion[hips.name].location_default = tuple(root.location)
            local_rest[hips.name] = compose_trs(
                calibration.bones["Hips"].rest_local_pos, _IDENTITY, (rig.humanoid_unit_scale,) * 3
            )
        elif not bound and hips.name in motion:
            motion[hips.name].location = (None,) * 3
            motion[hips.name].location_default = (0.0, 0.0, 0.0)
    locations = {name for name, moved in motion.items() if any(moved.location)}
    if visual and root:
        locations.add(hips.name)
    names = {name for name, moved in motion.items() if any(moved.rotation)} | locations
    if visual:
        names.update(scaled)
    elif scaled:
        (warn or logging.getLogger(__name__).warning)("Mapped bone scale requires visual Humanoid evaluation.")
    pose = _HumanoidExportPose(
        calibration, extra, translated, names, locations, include_ik_goals, use_tdof, bool(scaled), is_active,
        travel_root=root.name if root else None,
    )
    return pose, motion, visual, relevant_bones


def _restore_solved_root_level(tracks: list[FloatTrack], level: float) -> None:
    """Translate fresh inverse results before merging exact source or passthrough curves."""
    if level:
        for track in tracks:
            if track.attribute == "RootT.y" and is_humanoid_float_track(track):
                for key in track.keyframes:
                    key.value += level


def export_humanoid_clip(
    action: bpy.types.Action,
    armature_obj: bpy.types.Object,
    *,
    bone_map: dict[str, str] | None = None,
    human_description: HumanDescription | None = None,
    auto_tpose: bool | None = True,
    sample_rate: float | None = None,
    frame_start: float = 1.0,
    include_extra_transforms: bool = True,
    include_blendshapes: bool = True,
    include_live_shapekeys: bool = True,
    include_armature_prefix: bool = True,
    preserve_imported_paths: bool = False,
    include_ik_goals: bool = True,
    has_translation_dof: bool = False,
    warn: Callable[[str], None] | None = None,
    evaluation_mode: str = "AUTO",
    visual_frame_range: tuple[float, float] | None = None,
    fold_limb_twist: bool = True,
    rebalance_parallel_twist: bool = True,
    translation_dof_override: bool | None = None,
    scene: bpy.types.Scene | None = None,
    binding_slot=None,
    context: ExportBuildContext | None = None,
) -> AnimClipIR:
    """Export an Action as a Unity Humanoid clip."""
    validate_target(armature_obj, ClipType.HUMANOID)
    scene = scene or bpy.context.scene
    ensure_armature_pose(armature_obj)
    rig = inspect_armature(armature_obj, scene=scene)
    calibration, local_rest = calibrate_rig(
        rig, armature_obj, bone_map, human_description, auto_tpose, hydrate_profile=False
    )
    slot = object_slot_for_export(action, armature_obj, meshes=rig.meshes.values())
    metadata_slot = slot if binding_slot is None else binding_slot
    root_level = read_decoded_root_level(action, metadata_slot)
    if (
        binding_slot is not None and slot_binding_key(action, slot) != slot_binding_key(action, binding_slot)
        and (root_level or read_decoded_root_level(action, slot))
    ):
        raise ValueError("Decoded Humanoid root level requires the matching Action slot")
    if root_level and armature_obj.pose.bones[calibration.bone_map["Hips"]].bone.use_connect:
        raise ValueError("Decoded Humanoid root level requires disconnected Hips")
    rate = action_rate(action, sample_rate, slot=metadata_slot, scene=scene)
    validate_rate(rate)
    frame_start = export_origin(action, frame_start, metadata_slot)
    fcurves = slot_fcurves(action, slot)
    bounds = direct_frame_range(action, slot, scene, visual_frame_range)
    extra = set(as_mapping(get_clip_property(action, metadata_slot, EXTRA_MAPPED)))
    translated, use_tdof = _humanoid_export_translations(
        action,
        metadata_slot,
        calibration,
        has_translation_dof,
        translation_dof_override,
        warn,
    )
    clip = AnimClipIR(action.name, ClipType.HUMANOID, rate)
    pose, motion, visual, relevant_bones = _prepare_humanoid_export_pose(
        action,
        metadata_slot,
        armature_obj,
        rig,
        calibration,
        local_rest,
        fcurves,
        extra,
        translated,
        evaluation_mode=evaluation_mode,
        is_active=is_active_action(armature_obj, action, slot),
        include_blendshapes=include_blendshapes,
        include_live_shapekeys=include_live_shapekeys,
        include_ik_goals=include_ik_goals,
        use_tdof=use_tdof,
        warn=warn,
    )
    pose.review_limbs = (
        human_description is None and auto_tpose is not False and not pose.scaled
        and rig_profile.peek_calibration_source(armature_obj) in (None, "AUTO_VIRTUAL")
    )
    extra_options = dict(
        include_armature_prefix=include_armature_prefix,
        include_extra_transforms=include_extra_transforms,
        include_blendshapes=include_blendshapes,
        include_live_shapekeys=include_live_shapekeys,
    )
    source_groups = {}
    suppressed_goals = set()
    snapshot = load_humanoid_source_fidelity(action, metadata_slot)
    if snapshot:
        removed = _removed_mappings(snapshot["groups"], calibration)
        if removed:
            blocker = f"removed Humanoid bone mappings ({', '.join(removed)})"
            if context is None:
                clip.unsupported_sections += (blocker,)
            else:
                context.add_blocker(blocker)
    grid = None
    visual_motion: _VisualMotion = {}
    if visual:
        rate = action_rate(action, None, slot=metadata_slot, scene=scene)
        validate_rate(rate)
        grid, samples, visual_motion = _sample_visual_humanoid(
            clip,
            action,
            armature_obj,
            rig,
            pose,
            rate,
            frame_start,
            fold_limb_twist=fold_limb_twist,
            rebalance_parallel_twist=rebalance_parallel_twist,
            visual_frame_range=visual_frame_range,
            scene=scene,
            relevant_bones=relevant_bones,
            **extra_options,
        )
        human_tracks = encode_humanoid_curves(samples, pose.names, pose.locations, grid, rate, frame_start)
        _restore_solved_root_level(human_tracks, root_level)
    else:
        warn_fcurve(armature_obj, action, warn, relevant_bones=relevant_bones)
        if snapshot and abs(snapshot["rate"] - rate) <= 1e-9 and abs(snapshot["frame_start"] - frame_start) <= 1e-9:
            source_groups = snapshot["groups"]
        human_tracks, suppressed_goals = _sample_keyed_humanoid(
            armature_obj,
            pose,
            motion,
            local_rest,
            fcurves,
            source_groups,
            rate,
            frame_start,
            original_groups=snapshot["groups"] if snapshot else {},
            root_level=root_level,
            use_tdof=use_tdof,
            frame_range=bounds,
        )
        _export_keyed_extras(
            clip,
            action,
            armature_obj,
            rig,
            pose,
            fcurves,
            rate,
            frame_start,
            bounds,
            sample_cycles=visual_frame_range is not None,
            **extra_options,
        )
    clip.float_tracks[:0] = human_tracks
    emitted_goals = {t.attribute[:-3] for t in human_tracks if t.attribute in IK_GOAL_ATTRS}
    motion_tracks, encoded_motion = _encode_motion_tracks(
        visual_motion,
        fcurves,
        grid,
        rate,
        frame_start,
        frame_range=visual_frame_range if visual else None,
        modifier_frame_range=bounds,
        source_groups=source_groups,
        sample_cycles=visual_frame_range is not None,
    )
    clip.float_tracks.extend(motion_tracks)
    restore_clip_metadata(
        action,
        clip,
        include_transforms=include_extra_transforms,
        slot=metadata_slot,
        rig=rig,
        preserve_imported_paths=preserve_imported_paths,
        include_blendshapes=include_blendshapes,
        include_ik_goals=include_ik_goals,
        solved_ik_goals=emitted_goals | suppressed_goals,
        encoded_motion=encoded_motion,
        include_tdof=use_tdof,
        goal_source_rate=snapshot["rate"] if snapshot else read_clip_sample_rate(action, metadata_slot),
        context=context,
    )
    if (
        not snapshot
        and get_clip_property(action, metadata_slot, SETTINGS) is None
        and get_clip_property(action, metadata_slot, CLIP_TYPE_KEY) is None
        and not clip_metadata_record(action, metadata_slot)
        and not get_source_path(action, metadata_slot)
    ):
        clip.settings = replace(
            clip.settings,
            loop_blend_orientation=True,
            loop_blend_position_y=True,
            loop_blend_position_xz=False,
            keep_original_orientation=True,
            keep_original_position_y=True,
            keep_original_position_xz=True,
        )
    if not visual:
        clip.float_tracks.sort(key=_track_order)
    return clip


@dataclass(slots=True)
class _HumanoidExportPose:
    calibration: HumanoidCalibration
    extra: set[str]
    translated: set[str]
    names: set[str]
    locations: set[str]
    include_ik_goals: bool
    use_tdof: bool
    scaled: bool
    is_active: bool
    travel_root: str | None
    review_limbs: bool = False

    @property
    def mapped(self) -> set[str]:
        return set(self.calibration.rig_to_human) - self.extra

    @property
    def human_transforms(self) -> set[str]:
        return self.mapped | {self.travel_root} if self.travel_root else self.mapped

    def append_visual(
        self, samples: HumanoidSamples, pose: LocalPose, goals: dict[str, tuple[Vec3, Quat]] | None
    ) -> None:
        samples.append(pose, goals)
        for name, (pos, q) in pose.items():
            bone = self.calibration.bones[self.calibration.rig_to_human[name]]
            if pos is not None and any(abs(a - b) > 1e-5 for a, b in zip(pos, bone.rest_local_pos, strict=True)):
                self.locations.add(name)
            if 1.0 - abs(quat_dot(q, bone.rest_local_q)) > 1e-11 or name in self.locations:
                self.names.add(name)


def _coupled_limbs(calibration, links, mapped):
    for chain in limb_chains(calibration, links, mapped):
        parent = calibration.bones[chain[0]].parent_human_bone
        if parent and parent.endswith("Shoulder") and calibration.bone_map[parent] in mapped:
            chain = (parent, *chain)
        yield chain, frozenset(calibration.bone_map[human] for human in chain)


def _sample_visual_humanoid(
    clip: AnimClipIR,
    action: bpy.types.Action,
    armature: bpy.types.Object,
    rig: RigInfo,
    pose: _HumanoidExportPose,
    fps: float,
    start: float,
    *,
    include_armature_prefix: bool,
    include_extra_transforms: bool,
    include_blendshapes: bool,
    fold_limb_twist: bool,
    include_live_shapekeys: bool,
    rebalance_parallel_twist: bool = True,
    visual_frame_range: tuple[float, float] | None,
    scene: bpy.types.Scene,
    relevant_bones: set[str],
) -> tuple[ExportGrid, HumanoidSamples, _VisualMotion]:
    calibration = pose.calibration
    visual_locations = {name for name in pose.mapped if calibration.rig_to_human[name] in pose.translated}
    samples = HumanoidSamples(
        calibration,
        pose.mapped,
        pose.locations | visual_locations,
        pose.include_ik_goals,
        visual=True,
        project_limbs=fold_limb_twist and rebalance_parallel_twist,
        review_limbs=pose.review_limbs,
        use_tdof=pose.use_tdof,
    )
    links = twist_links(calibration)
    helpers = _visual_twist_helpers(calibration, armature)
    blended = active_driver_channels(armature.animation_data)
    visual_motion: _VisualMotion = {}
    for prefix, axes in MOTION_CHANNELS.items():
        prop = "unity_anim_" + prefix
        for index in range(len(axes)):
            if (f'["{prop}"]', index) in blended and prop in armature:
                visual_motion[prefix, index] = []

    reference: Mat4 | None = None
    reference_inverse: Matrix | None = None

    def set_reference(evaluated: bpy.types.Object) -> None:
        nonlocal reference, reference_inverse
        reference = mat4_from_bpy(evaluated.matrix_world)
        reference_inverse = evaluated.matrix_world.inverted_safe()

    def sample(evaluated: bpy.types.Object) -> None:
        world = mat4_from_bpy(evaluated.matrix_world)
        if reference_inverse is None:
            set_reference(evaluated)
        delta = None if world == reference else reference_inverse @ evaluated.matrix_world
        if rig.humanoid_basis is not None:
            delta = rig.humanoid_basis @ delta if delta is not None else rig.humanoid_basis
        local, goals = _visual_local_pose(
            evaluated,
            delta,
            calibration,
            pose.translated,
            pose.extra,
            fold_limb_twist,
            helpers,
            include_ik_goals=pose.include_ik_goals,
            rebalance_parallel_twist=rebalance_parallel_twist,
            scaled_pose=pose.scaled,
            unit_scale=rig.humanoid_unit_scale,
        )
        pose.append_visual(samples, local, goals)
        for (prefix, index), values in visual_motion.items():
            values.append(evaluated["unity_anim_" + prefix][index])

    grid = sample_visual_export(
        clip,
        action,
        armature,
        rig,
        include_armature_prefix,
        include_extra_transforms,
        include_blendshapes,
        frame_start=start,
        fps=fps,
        exclude=pose.human_transforms,
        sample_human=sample,
        set_human_reference=set_reference,
        include_live_shapekeys=include_live_shapekeys,
        visual_frame_range=visual_frame_range,
        scene=scene,
        relevant_bones=relevant_bones,
    )
    humanoid_sample_frames(grid.frames, fps, start)
    # Unity distributes twist downstream, so include the child's residual rotation.
    if fold_limb_twist and rebalance_parallel_twist:
        for chain, names in _coupled_limbs(calibration, links, pose.mapped):
            if names & pose.names:
                pose.names.update(calibration.bone_map[human] for human in chain[-3:])
    for parent, (child, share) in links.items():
        child_name = calibration.bone_map[child]
        if share < 1.0 and calibration.bone_map[parent] in pose.names and child_name not in pose.extra:
            pose.names.add(child_name)
    return grid, samples, visual_motion


def _track_order(track: FloatTrack):
    attr = track.attribute
    if is_humanoid_float_track(track):
        if attr in ROOT_T:
            return 0, ROOT_T.index(attr)
        if attr in ROOT_Q:
            return 1, ROOT_Q.index(attr)
        if attr[:-3] in IK_GOALS:
            return 2, (IK_GOALS.index(attr[:-3]), "TQ".index(attr[-3]), "xyzw".index(attr[-1]))
        if attr in MUSCLE_BY_NAME:
            return 3, MUSCLE_BY_NAME[attr].index
        if attr in TDOF_CHANNELS:
            return 4, attr
        if attr.startswith(("MotionT.", "MotionQ.")):
            return 6, (attr[:7] == "MotionQ", "xyzw".index(attr[-1]))
    return 5, (track.path, attr)


@dataclass(slots=True)
class _KeyedBatch:
    groups: set[str] = field(default_factory=set)
    curves: set[bpy.types.FCurve] = field(default_factory=set)
    rotation_bones: set[str] = field(default_factory=set)
    location_bones: set[str] = field(default_factory=set)
    cubic: bool = False


def _expand_keyed_cycles(curve, knots, steps, bounds, times, jumps):
    modes = curve_infinity(curve, for_sampling=True)
    if modes in (None, CLAMPED):
        return
    a, b = curve.range()
    if b <= a:
        return
    first, last = bounds
    cycle = (a, b, *modes, first, last)
    for time, mode in cycle_boundaries(*cycle):
        times.add(time)
        if mode in CYCLE_INFINITY and curve.evaluate(a) != curve.evaluate(b):
            # Blender holds the authored end at a positive repeat boundary.
            # Place the transition just after it so an exact frame still survives.
            if time >= b:
                if time == last:
                    continue
                time += min(0.001, (last - time) / 2, (b - a) / 4)
            jumps.add(time)
            times.add(time)
        check_sample_count(len(times))
    for knot in knots:
        for projected, reflected in projected_jumps(knot, *cycle):
            times.add(projected)
            if knot in steps:
                if reflected:
                    if projected == last:
                        continue
                    projected += min(0.001, (last - projected) / 2, (b - a) / 4)
                    times.add(projected)
                jumps.add(projected)
            check_sample_count(len(times))


def _keyed_schedule(start, frame_range):
    @cache
    def modifier_frames():
        return sample_frames(set(frame_range))

    @cache
    def curve_knots(curve):
        samples = list(keyframe_samples(curve)) if len(curve.keyframe_points) > 1 else []
        knots = {row[0] for row in samples} if samples else curve_frames(curve)
        jumps = set()
        cubic = False
        path = curve.data_path
        angular = path.endswith("].rotation_euler") or (
            path.endswith("].rotation_axis_angle") and curve.array_index == 0
        )
        quaternion = path.endswith("].rotation_quaternion")
        for (a, left, mode), (b, right, _) in pairwise(samples):
            if mode == "CONSTANT":
                if left != right:
                    jumps.add(b)
                continue
            cubic |= mode != "LINEAR"
            if not (angular or quaternion):
                continue
            span = b - a
            if span <= 0:
                continue
            delta = abs(right - left)
            if angular and mode != "LINEAR":
                values = (left, *(curve.evaluate(a + span * u) for u in (0.25, 0.5, 0.75)), right)
                delta = max(delta, sum(abs(y - x) for x, y in pairwise(values)))
            if angular and delta > pi / 3:
                # Intermediate poses preserve winding when the endpoints have the same orientation.
                segments = delta / (pi / 4)
                check_sample_count(len(knots) + segments)
                steps = ceil(segments)
                knots.update(a + span * step / steps for step in range(1, steps))
                cubic = True
            elif quaternion and delta > 0.5:
                check_sample_count(len(knots) + 1)
                knots.add(a + span / 2)
                cubic = True
        if curve_infinity(curve, for_sampling=True) is None:
            knots.update(modifier_frames())
        return knots, jumps, cubic

    @cache
    def schedule(curves):
        times, jumps = set(), set()
        cubic = False
        for curve in curves:
            knots, steps, curved = curve_knots(curve)
            cubic |= curved
            times.update(knots)
            check_sample_count(len(times))
            jumps.update(steps)
        if curves and any(curve_infinity(c, for_sampling=True) not in (None, CLAMPED) for c in curves):
            bounds = frame_range or (min(times), max(times))
            shared = shared_curve_infinity(tuple(curves), for_sampling=True)
            if shared == CLAMPED or bounds[0] < min(times) or bounds[1] > max(times):
                times.update(bounds)
                for curve in curves:
                    knots, steps, _ = curve_knots(curve)
                    _expand_keyed_cycles(curve, knots, steps, bounds, times, jumps)
        return (frozenset(times or {start}), frozenset(jumps)), cubic

    return schedule


def _collect_keyed_batches(
    pose, motion, dependencies, source_groups, fingerprints, schedule, *, use_tdof, projected=(),
):
    calibration = pose.calibration
    tracks = []
    batches = {}
    suppressed_goals = set()
    for group, deps in dependencies.items():
        kind, _, human = group.partition(":")
        if kind == "tdof" and not use_tdof:
            continue
        if kind == "ik_goal" and (not pose.include_ik_goals or human not in calibration.bones):
            continue
        record = None if pose.travel_root and group == "root_t" else source_groups.get(group)
        if group not in projected and record and fingerprints[group] == (record["cal_digest"], record["fc_digest"]):
            tracks.extend(record["tracks"])
            if kind == "ik_goal" and not record["present"]:
                suppressed_goals.add(human)
            continue
        if human and calibration.bone_map.get(human) in pose.extra:
            continue
        rotations = deps & motion.keys() if kind != "tdof" else set()
        locations = deps & motion.keys() if kind != "bone" else set()
        if pose.travel_root and group != "root_t":
            locations.discard(calibration.bone_map["Hips"])
        curves = frozenset(c for name in rotations for c in motion[name].rotation if c is not None)
        curves |= frozenset(c for name in locations for c in motion[name].location if c is not None)
        changed_pose = record and record["fc_digest"] != fingerprints[group][1]
        if not curves and not changed_pose and group not in projected:
            continue
        if kind == "bone" and not any(BONE_MUSCLES.get(human, ())):
            continue
        # Independent muscle groups may share key times but wrap differently.
        knots, cubic = schedule(curves)
        infinity = shared_curve_infinity(tuple(curves), for_sampling=True)
        batch = batches.setdefault((knots, infinity), _KeyedBatch())
        batch.groups.add(group)
        batch.curves.update(curves)
        batch.rotation_bones.update(rotations)
        batch.location_bones.update(locations)
        batch.cubic |= cubic

    return tracks, batches, suppressed_goals


def _encode_keyed_batch(armature, pose, motion, local_rest, batch, knots, infinity, rate, start, original_groups):
    calibration = pose.calibration
    frames, jumps = knots
    grid = ExportGrid.from_knots(
        sorted(frames), jumps, cubic=batch.cubic, rate=rate, start=start, humanoid_curves=batch.curves,
    )
    muscles = {calibration.bone_map[g[5:]] for g in batch.groups if g.startswith("bone:")}
    locations = {calibration.bone_map[g[5:]] for g in batch.groups if g.startswith("tdof:")}
    samples = HumanoidSamples(
        calibration, muscles, locations, pose.include_ik_goals, groups=batch.groups,
        review_limbs=pose.review_limbs and not original_groups and not jumps,
    )
    local_motion = {name: motion[name] for name in batch.rotation_bones | batch.location_bones}
    extract_pose = prepare_local_pose_sampler(
        armature, local_motion, calibration, local_rest, is_active=pose.is_active,
        rotation_bones=batch.rotation_bones, location_bones=batch.location_bones,
    )
    for frame in grid.probes:
        samples.append(extract_pose(frame))
    if infinity != CLAMPED and tuple(next(iter(batch.curves)).range()) != (grid.frames[0], grid.frames[-1]):
        infinity = CLAMPED
    for track in encode_humanoid_curves(
        samples, muscles, locations, grid, rate, start, emitted_bones=pose.names, infinity=infinity,
    ):
        spec = MUSCLE_BY_NAME.get(track.attribute)
        if spec and (original_groups or calibration.bone_map[spec.bone] not in pose.names):
            original = original_groups.get("bone:" + spec.bone, {}).get("tracks", ())
            if all(t.attribute != track.attribute for t in original) and all(
                abs(v) <= 1e-7 for v in samples.muscles[track.attribute]
            ):
                continue
        yield track


def _removed_mappings(groups, calibration):
    removed = set()
    for group, record in groups.items():
        kind, _, human = group.partition(":")
        if kind in {"bone", "tdof"} and record["present"] and human not in calibration.bones:
            if kind != "bone" or not muscle_fold_target(human, calibration.bones):
                removed.add(human)
    return sorted(removed)


def _restore_connected_travel(armature, pose, motion, fcurves, record, fingerprint):
    if not record or not record["present"] or pose.travel_root or record["cal_digest"] != fingerprint[0]:
        return
    name = pose.calibration.bone_map["Hips"]
    if name not in motion or any(motion[name].location):
        return
    hips = armature.pose.bones[name]
    if not hips.bone.use_connect:
        return
    # Older v1 snapshots have only the combined body digest. Their imported
    # three-axis location curves still carry the body translation in AUTO.
    curves = bone_channels(hips, "location", 3, fcurves)
    if not all(curves) or ("location_digest" in record and location_digest(hips, fcurves) != record["location_digest"]):
        return
    motion[name].location = curves
    pose.locations.add(name)
    pose.names.add(name)


def _needs_limb_solve(armature, pose, motion, chain, names, links, schedule, rate, start):
    limb = {name: motion[name] for name in names}
    curves = frozenset(c for moved in limb.values() for c in moved.rotation if c is not None)
    (frames, jumps), cubic = schedule(curves)
    grid = ExportGrid.from_knots(sorted(frames), jumps, cubic=cubic, rate=rate, start=start, humanoid_curves=curves)
    extract_pose = prepare_local_pose_sampler(
        armature, limb, pose.calibration, {}, is_active=pose.is_active, location_bones=set(),
    )
    for frame in grid.probes:
        local = extract_pose(frame)
        if limb_requires_projection(local, pose.calibration, links, chain):
            return True
    return False


def _sample_keyed_humanoid(
    armature,
    pose,
    motion,
    local_rest,
    fcurves,
    source_groups,
    rate,
    start,
    *,
    original_groups,
    use_tdof,
    frame_range,
    root_level=0.0,
) -> tuple[list[FloatTrack], set[str]]:
    calibration = pose.calibration
    dependencies = humanoid_dependencies(calibration)
    fingerprints = {}
    if source_groups:
        fingerprints = group_fingerprints(armature, calibration, fcurves, dependencies, is_active=pose.is_active)
        _restore_connected_travel(
            armature, pose, motion, fcurves, source_groups.get("root_t"), fingerprints["root_t"],
        )
    schedule = _keyed_schedule(start, frame_range)
    links = twist_links(calibration)
    projected = set()
    for chain, names in _coupled_limbs(calibration, links, set(motion)):
        matched = set()
        for human in chain:
            group = "bone:" + human
            record = source_groups.get(group)
            if record and fingerprints[group] == (record["cal_digest"], record["fc_digest"]):
                matched.add(group)
        if matched and len(matched) < len(chain) and _needs_limb_solve(
            armature, pose, motion, chain, names, links, schedule, rate, start,
        ):
            projected.update("bone:" + human for human in chain[-3:])
        for human in chain:
            if human.endswith("Shoulder") and (not pose.is_active or any(motion[calibration.bone_map[human]].rotation)):
                continue
            dependencies["bone:" + human] = names
    tracks, batches, suppressed_goals = _collect_keyed_batches(
        pose,
        motion,
        dependencies,
        source_groups,
        fingerprints,
        schedule,
        use_tdof=use_tdof,
        projected=projected,
    )
    for (knots, infinity), batch in batches.items():
        solved = list(
            _encode_keyed_batch(armature, pose, motion, local_rest, batch, knots, infinity, rate, start, original_groups)
        )
        _restore_solved_root_level(solved, root_level)
        tracks.extend(solved)
    return tracks, suppressed_goals
