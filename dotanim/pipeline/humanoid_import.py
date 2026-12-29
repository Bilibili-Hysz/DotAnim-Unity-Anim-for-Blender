# SPDX-License-Identifier: GPL-3.0-or-later
"""Import Humanoid and hybrid clips into Blender Actions."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise
import json
from math import isfinite

import bpy

from ..core.codec.yaml_bindings import is_blendshape_float_track, is_empty_script_ref, is_humanoid_float_track
from ..core.evaluator import CYCLE_INFINITY, PING_PONG_INFINITY, curve_value_range
from ..core.humanoid import (
    BONE_MUSCLES,
    MUSCLE_BY_NAME,
    TDOF_BONES,
    TDOF_CHANNELS,
    HumanDescription,
    HumanoidCalibration,
    is_humanoid_root,
    is_unity_dense_humanoid_track,
)
from ..core.humanoid.muscle_solver import (
    body_frame_bones, folded_muscle_sources, muscle_fold_target,
    prepare_humanoid_forward, twist_links,
)
from ..core.humanoid.sampling import humanoid_duration, prepare_human_track
from ..core.ir import AnimClipIR, ClipType, FloatTrack, ObjectRef, TransformTrack
from ..core.math_utils import (
    Mat4,
    mat4_inv_trs,
    quat_conjugate,
    quat_mul,
    quat_normalize,
    unity_pos_to_blender,
    unity_quat_to_blender,
)
from ..platform import blend_schema as schema
from ..platform.action_io import (
    Channelbag,
    ensure_armature_pose,
    ensure_slot_channelbag,
)
from ..platform.clip_properties import (
    EXTRA_MAPPED,
    IMPORTED_TRANSFORM_BONES,
    TRANSLATED_BONES,
    set_clip_property,
)
from ..platform.namespace import RIG_PROPERTY
from ..platform.rig_inspector import RigInfo, inspect_armature, resolve_bone_name
from ..state import rig_profile
from .clip_metadata import (
    MOTION_CHANNELS,
    store_clip_metadata,
    validate_target,
)
from .activation_tracks import import_activation_tracks
from .clip_switcher import import_action_bindings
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
from .curve_infinity import CLAMPED, Infinity
from .generic_pipeline import validate_rate
from .humanoid_calibration import calibrate_rig, transform_position
from .humanoid_samples import (
    ROOT_Q,
    ROOT_T,
    LocalPose,
)
from .source_fidelity import capture_humanoid_source_fidelity
from .track_codec import (
    align_rotation_keys,
    import_blendshapes,
    import_extra_transforms,
)
from .visual_binding import slot_fcurves

_UNBOUND_HIPS_PARENT = schema.UNBOUND_HIPS_PARENT
_WRAPPED_INFINITY = CYCLE_INFINITY | PING_PONG_INFINITY
_SUPPORTED_INFINITY = _WRAPPED_INFINITY.union(CLAMPED)
_PoseGrid = tuple[tuple[float, ...], Infinity, frozenset[float]]


def align_humanoid_rotations(tracks: dict[str, FloatTrack]) -> None:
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


def import_root_level(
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
    align_humanoid_rotations(tracks)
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


def humanoid_dense_rates(clip: AnimClipIR, tracks: dict[str, FloatTrack]) -> dict[str, float]:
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


def top_hips_parent(hips, calibration):
    parent = hips.parent
    if not parent or parent.parent or parent.bone.use_connect or parent.name in calibration.rig_to_human:
        return None
    return parent


@dataclass(frozen=True, slots=True)
class HumanoidImportRequest:
    bone_map: dict[str, str] | None = None
    human_description: HumanDescription | None = None
    auto_tpose: bool | None = True
    fps: float | None = None
    frame_start: float = 1.0
    action_name: str | None = None
    assign: bool = True
    has_translation_dof: bool = False
    rotation_mode: str | None = "KEEP"
    dense_rate: float | None = None
    exact_source: bool = True
    linear_samples: bool = False
    auto_map_unmapped: bool = True
    auto_map_out: dict[str, str] | None = None
    transaction: ExitStack | None = None
    scene: bpy.types.Scene | None = None
    include_activation_tracks: bool = False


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
    include_activation_tracks: bool = False,
    request: HumanoidImportRequest | None = None,
) -> bpy.types.Action:
    """A supplied request takes precedence over the individual keyword options."""
    if request is None:
        request = HumanoidImportRequest(
            bone_map=bone_map,
            human_description=human_description,
            auto_tpose=auto_tpose,
            fps=fps,
            frame_start=frame_start,
            action_name=action_name,
            assign=assign,
            has_translation_dof=has_translation_dof,
            rotation_mode=rotation_mode,
            dense_rate=dense_rate,
            exact_source=exact_source,
            linear_samples=linear_samples,
            auto_map_unmapped=auto_map_unmapped,
            auto_map_out=auto_map_out,
            transaction=transaction,
            scene=scene,
            include_activation_tracks=include_activation_tracks,
        )
    return _import_clip(clip, armature_obj, request)


def _import_clip(clip: AnimClipIR, armature_obj: bpy.types.Object, request: HumanoidImportRequest) -> bpy.types.Action:
    """Import one Action, optionally returning inferred bindings for the caller to save."""
    if clip.clip_type is not ClipType.HUMANOID:
        raise ValueError("Expected a Humanoid clip")
    validate_target(armature_obj, clip.clip_type)
    rate = clip.sample_rate if request.fps is None else request.fps
    validate_rate(rate)
    validate_import_timing(clip, rate, request.frame_start)
    ensure_armature_pose(armature_obj)
    rig = inspect_armature(armature_obj, scene=request.scene)
    had_stored_mapping = bool(rig_profile.peek_stored_bone_map(armature_obj))
    calibration, local_rest = calibrate_rig(
        rig,
        armature_obj,
        request.bone_map,
        request.human_description,
        request.auto_tpose,
        auto_map_unmapped=request.auto_map_unmapped,
        hydrate_profile=False,
    )
    calibration.has_translation_dof |= request.has_translation_dof
    pose = _prepare_humanoid_pose(clip, calibration, local_rest)
    track_dense_rates: dict[str, float] = {}
    if request.dense_rate is None and not request.linear_samples and not clip.use_high_quality_curve:
        track_dense_rates = humanoid_dense_rates(clip, pose.tracks)
    hips = armature_obj.pose.bones[calibration.bone_map["Hips"]]
    pose.root_level = import_root_level(clip, hips, rig=rig, rig_to_human=calibration.rig_to_human)
    explicit = {
        track.attribute: track for track in clip.float_tracks if track.keyframes and is_humanoid_float_track(track)
    }
    with ExitStack() if request.transaction is None else nullcontext(request.transaction) as rollback:
        with import_action_bindings(request.action_name or clip.name, armature_obj, rollback) as (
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
            if request.assign:
                bindings[armature_obj] = slot
            consumed = _import_motion_curves(
                armature_obj, bag, explicit, rate, request.frame_start, rollback, request.dense_rate,
            )
            _import_humanoid_curves(
                pose,
                armature_obj,
                bag,
                rate,
                request.frame_start,
                request.dense_rate,
                track_dense_rates,
                assign=request.assign,
                rotation_mode=request.rotation_mode,
                exact_source=request.exact_source,
                linear_samples=request.linear_samples,
            )
            # Sign alignment can synthesize missing quaternion components.
            consumed_floats = {id(explicit[name]) for name in consumed | pose.tracks.keys() if name in explicit}
            unmatched_transforms: list[TransformTrack | FloatTrack] = []
            extra = import_extra_transforms(
                clip,
                armature_obj,
                rig,
                bag,
                rate,
                request.frame_start,
                exclude=pose.outputs,
                assign=request.assign,
                consumed_floats=consumed_floats,
                unmatched_transforms=unmatched_transforms,
                action=action,
                slot=slot,
                rotation_mode=request.rotation_mode,
                dense_rate=request.dense_rate,
                include_integer_ticks=not request.exact_source,
                linear_samples=request.linear_samples,
            )
            # An empty list proves that no Transform was bound, even after the export link changes.
            set_clip_property(action, slot, IMPORTED_TRANSFORM_BONES, json.dumps(sorted(extra)))
            if mapped_extras := extra.intersection(calibration.rig_to_human):
                set_clip_property(action, slot, EXTRA_MAPPED, dict.fromkeys(mapped_extras, True))
            parent = top_hips_parent(hips, calibration) if hips.bone.use_connect else None
            if parent and parent.name not in extra:
                set_clip_property(action, slot, _UNBOUND_HIPS_PARENT, parent.name)
            import_blendshapes(
                clip,
                rig,
                action,
                rate,
                request.frame_start,
                bindings if request.assign else None,
                rollback,
                armature=armature_obj,
                scene=request.scene,
                outgoing_action=armature_obj.animation_data.action if armature_obj.animation_data else None,
                consumed_floats=consumed_floats,
                dense_rate=request.dense_rate,
            )
            import_activation_tracks(
                action, clip, armature_obj, rig, root_slot=slot, root_bag=bag, bindings=bindings,
                assign=request.assign, rate=rate, frame_start=request.frame_start,
                consumed_floats=consumed_floats, transaction=rollback,
                include_activation_tracks=request.include_activation_tracks, scene=request.scene,
            )
        # Binding resets unkeyed pose components. Fingerprint the live defaults after that reset.
        if request.exact_source and request.dense_rate is None and not request.linear_samples:
            capture_humanoid_source_fidelity(
                action,
                slot,
                armature_obj,
                clip,
                calibration,
                slot_fcurves(action, slot),
                rate=rate,
                frame_start=request.frame_start,
            )
        store_clip_metadata(
            action,
            clip,
            slot=slot,
            rate=rate,
            frame_start=request.frame_start,
            exclude_float_ids=consumed_floats,
            passthrough_transforms=unmatched_transforms,
            decoded_root_level=pose.root_level,
        )
        # Standalone Blender callers can import without registering the rig settings.
        if (
            request.assign
            and request.bone_map is None
            and request.auto_map_unmapped
            and not had_stored_mapping
            and calibration.bone_map
            and hasattr(bpy.types.Object, RIG_PROPERTY)
        ):
            if request.auto_map_out is None:
                rollback.enter_context(rig_profile.mapping_transaction(armature_obj))
                rig_profile.set_stored_bone_map(armature_obj, calibration.bone_map)
            else:
                request.auto_map_out.update(calibration.bone_map)
        if request.transaction is None:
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
        prop = schema.MOTION_PROPERTIES[prefix]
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
