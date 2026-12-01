# SPDX-License-Identifier: GPL-3.0-or-later
"""Bidirectional Legacy/Generic AnimationClip sync with Blender Actions."""

from __future__ import annotations

import json
import logging
import warnings
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from itertools import chain, pairwise
from math import ceil, floor, isfinite, nextafter, sqrt
from struct import pack, unpack
from typing import cast

import bpy
from mathutils import Euler, Matrix, Quaternion

from ..core._edition import IS_PRO
from ..core._yaml_bindings import is_blendshape_float_track, is_humanoid_float_track
from ..core.evaluator import evaluate_curve, stepped_interval
from ..core.humanoid.visual_pose import mat3_polar_rotation
from ..core.i18n_catalog import Message
from ..core.ir import AnimClipIR, AnimEvent, ClipSettings, ClipType, FloatTrack, Keyframe, TransformTrack
from ..core.math_utils import (
    _split_bezier, BezierPoint, Mat4, Quat, Vec3, blender_bezier_to_unity_keyframes, blender_pos_to_unity,
    blender_quat_to_unity, blender_scale_to_unity, compose_trs, cubic_bezier_controls, decompose_trs, ensure_quat_continuity,
    local_transform_to_pose_basis, mat3_to_quat, mat4_mul, pose_basis_to_local_transform, quat_dot, quat_mul,
    quat_to_unity_euler, quat_normalize,
    unity_euler_to_quat, unity_keyframes_to_blender_bezier, unity_pos_to_blender,
    unity_quat_to_blender, unity_scale_to_blender,
)
from .action_io import (
    action_has_multiple_layers, active_action_slot, assign_action_slot, create_slotted_action, ensure_slot_channelbag, find_action_slot,
    iter_slot_fcurves, nla_strip_slot, read_fcurve_bezier, set_action_slot, supports_slotted_actions,
    write_fcurve_bezier_bulk,
)
from .rig_inspector import BoneInfo, RigInfo, inspect_armature, resolve_bone_name, resolve_mesh_object
from .ui_state import _TYPE

if IS_PRO:
    from ..core import can_direct_affine_transfer_quat, crop_clip_range, fit_knot_anchored_curves, transfer_sparse_quat_curves
    from ..core.euler_unwrap import EulerOrder

_RATE = "unity_anim_clip_fps"
_START = "unity_anim_clip_frame_start"
_SETTINGS = "unity_anim_clip_settings"
_EVENTS = "unity_anim_clip_events"
_PASSTHROUGH_FLOATS = "unity_anim_clip_passthrough_floats"
_PASSTHROUGH_TRANSFORMS = "unity_anim_clip_passthrough_transforms"
_TRANSFORM_FLOAT_ATTRS: dict[str, tuple[str, int]] = {
    "m_LocalPosition.x": ("position", 0), "m_LocalPosition.y": ("position", 1), "m_LocalPosition.z": ("position", 2),
    "m_LocalRotation.x": ("rotation", 0), "m_LocalRotation.y": ("rotation", 1),
    "m_LocalRotation.z": ("rotation", 2), "m_LocalRotation.w": ("rotation", 3),
    "localEulerAnglesRaw.x": ("euler", 0), "localEulerAnglesRaw.y": ("euler", 1), "localEulerAnglesRaw.z": ("euler", 2),
    "localEulerAnglesBaked.x": ("euler", 0), "localEulerAnglesBaked.y": ("euler", 1), "localEulerAnglesBaked.z": ("euler", 2),
    "m_LocalScale.x": ("scale", 0), "m_LocalScale.y": ("scale", 1), "m_LocalScale.z": ("scale", 2),
}
_UNIT_SCALE: Vec3 = (1.0, 1.0, 1.0)
_IDENTITY: Mat4 = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
_ROTATION_CHANNELS = {"rotation_quaternion": 4, "rotation_euler": 3, "rotation_axis_angle": 4}
_BONE_CHANNELS = {"location": 3, **_ROTATION_CHANNELS, "scale": 3}
_FCurves = dict[tuple[str, int], bpy.types.FCurve]
_VectorChannels = tuple[list[Keyframe], list[Keyframe], list[Keyframe]]
_QuaternionChannels = tuple[list[Keyframe], list[Keyframe], list[Keyframe], list[Keyframe]]
_Channels = tuple[list[Keyframe], ...]


def _validate_settings(clip_type: ClipType, rate: float) -> None:
    if clip_type not in (ClipType.LEGACY, ClipType.GENERIC):
        raise ValueError("Only Legacy and Generic clips are supported")
    _validate_rate(rate)


def _validate_rate(rate: float) -> None:
    if not isfinite(rate) or rate <= 0:
        raise ValueError("The animation frame rate must be positive and finite")


def _action_rate(action: bpy.types.Action, sample_rate: float | None) -> float:
    render = bpy.context.scene.render
    return float(action.get(_RATE, render.fps / render.fps_base)) if sample_rate is None else sample_rate


def _resolve_export_frame_range(
    mode: str, scene: bpy.types.Scene, warn: Callable[[str], None] | None = None,
) -> tuple[float, float] | None:
    if not IS_PRO or mode == 'ACTION':
        return None
    if mode == 'PREVIEW':
        if scene.use_preview_range:
            return float(scene.frame_preview_start), float(scene.frame_preview_end)
        (warn or logging.getLogger(__name__).warning)(Message('Preview Range is disabled. Exporting the Scene Range.'))
    return float(scene.frame_start), float(scene.frame_end)


def _crop_export(
    clip: AnimClipIR, frame_range: tuple[float, float] | None, frame_start: float, fps: float, *, visual: bool,
) -> AnimClipIR:
    if not IS_PRO or frame_range is None:
        return clip
    first, last = frame_range
    cropped = crop_clip_range(clip, (first - frame_start) / fps, (last - frame_start) / fps, zero_origin=True)
    if visual and cropped.settings.loop_time:
        transforms = (group for track in cropped.transform_tracks for group in
                      (track.position, track.rotation, track.euler, track.scale) if group)
        for group in chain(transforms, ((track.keyframes,) for track in cropped.float_tracks)):
            # Visual curves have one-sided estimates at the two boundaries.
            # Match them when the whole channel closes and both sides are smooth.
            if not all(len(keys) > 1 and abs(keys[0].value - keys[-1].value) <= 1e-6
                       and not (keys[0].weighted_mode & 2 or keys[-1].weighted_mode & 1)
                       and not stepped_interval(keys[0], keys[1]) and not stepped_interval(keys[-2], keys[-1])
                       for keys in group):
                continue
            for keys in group:
                slope = (keys[0].out_slope + keys[-1].in_slope) / 2
                keys[0].in_slope = keys[0].out_slope = keys[-1].in_slope = keys[-1].out_slope = slope
    return cropped


def _store_clip_metadata(
    action: bpy.types.Action, clip: AnimClipIR, *, exclude_float_ids: set[int] | None = None,
    passthrough_transforms: list[TransformTrack] | None = None,
) -> None:
    action[_SETTINGS] = asdict(clip.settings)
    action[_EVENTS] = json.dumps([asdict(event) for event in clip.events])
    passthrough = [
        asdict(track) for track in clip.float_tracks
        if (exclude_float_ids is None or id(track) not in exclude_float_ids)
        and (not is_humanoid_float_track(track) or (clip.clip_type is not ClipType.HUMANOID
                                                   and track.attribute.startswith(('MotionT.', 'MotionQ.'))))
        and (exclude_float_ids is not None or not is_blendshape_float_track(track))
    ]
    if passthrough:
        action[_PASSTHROUGH_FLOATS] = json.dumps(passthrough)
    elif _PASSTHROUGH_FLOATS in action:
        del action[_PASSTHROUGH_FLOATS]
    if passthrough_transforms:
        action[_PASSTHROUGH_TRANSFORMS] = json.dumps([asdict(track) for track in passthrough_transforms])
    elif _PASSTHROUGH_TRANSFORMS in action:
        del action[_PASSTHROUGH_TRANSFORMS]


def _restore_clip_metadata(
    action: bpy.types.Action, clip: AnimClipIR, *, include_transforms: bool = True, include_blendshapes: bool = True,
) -> None:
    clip.events = [AnimEvent(**entry) for entry in json.loads(action.get(_EVENTS, '[]'))]
    if include_transforms and (raw_transforms := action.get(_PASSTHROUGH_TRANSFORMS, '')):
        paths = {track.path for track in clip.transform_tracks}
        for entry in json.loads(raw_transforms):
            if entry['path'] in paths:
                continue
            for field in ('position', 'rotation', 'euler', 'scale'):
                if (channels := entry[field]) is not None:
                    entry[field] = tuple([Keyframe(**key) for key in keys] for keys in channels)
            entry['section_meta'] = {field: tuple(meta) for field, meta in entry['section_meta'].items()}
            clip.transform_tracks.append(TransformTrack(**entry))
            paths.add(entry['path'])
    if raw_floats := action.get(_PASSTHROUGH_FLOATS, ''):
        existing = {(t.path, t.attribute, t.class_id, t.script) for t in clip.float_tracks}
        for entry in json.loads(raw_floats):
            key = (entry['path'], entry['attribute'], entry['class_id'], entry.get('script', '{fileID: 0}'))
            if key in existing or (not include_transforms and key[2] == 4 and key[1] in _TRANSFORM_FLOAT_ATTRS):
                continue
            entry['keyframes'] = [Keyframe(**keyframe) for keyframe in entry.get('keyframes', ())]
            track = FloatTrack(**entry)
            if not include_blendshapes and is_blendshape_float_track(track):
                continue
            clip.float_tracks.append(track)
            existing.add(key)
    defaults = asdict(ClipSettings())
    stored = action.get(_SETTINGS, {})
    values = {name: type(default)(stored.get(name, default)) for name, default in defaults.items()}
    transform_keys = (keys for track in clip.transform_tracks for field in ('position', 'rotation', 'euler', 'scale')
                      for keys in (getattr(track, field) or ()))
    float_keys = (track.keyframes for track in clip.float_tracks)
    if 'stop_time' not in stored:
        values['stop_time'] = max((keys[-1].time for keys in chain(transform_keys, float_keys) if keys), default=0.)
    clip.settings = ClipSettings(**values)


def _float_frame(frame: float) -> float:
    return unpack("f", pack("f", frame))[0]


def _sample_frames(key_frames: set[float]) -> list[float]:
    if not key_frames:
        return []
    grid = range(ceil(min(key_frames)), floor(max(key_frames)) + 1)
    return sorted(key_frames.union(grid))


def _parent_rest(rig: RigInfo, bone: BoneInfo) -> Mat4 | None:
    return rig.bones[bone.parent_name].rest_local if bone.parent_name is not None else None


def _xyzw(quat: Quat) -> Quat:
    return quat[1], quat[2], quat[3], quat[0]


def _wxyz(quat: Quat) -> Quat:
    return quat[3], quat[0], quat[1], quat[2]


def _align_rotation_keys(channels: _Channels | None) -> _Channels | None:
    if not channels or not any(channels):
        return None
    if not channels[0]:
        return channels
    times = [key.time for key in channels[0]]
    if any([key.time for key in channel] != times for channel in channels[1:]):
        return channels
    quats = [cast(Quat, tuple(key.value for key in keys)) for keys in zip(*channels, strict=True)]
    flips = [quat_dot(old, new) < 0 for old, new in zip(quats, ensure_quat_continuity(quats), strict=True)]
    if not any(flips):
        return channels
    return tuple([replace(key, value=-key.value, in_slope=-key.in_slope, out_slope=-key.out_slope) if flip else key
                  for key, flip in zip(channel, flips, strict=True)] for channel in channels)


def _sample_channels(
    channels: _Channels | None, time: float, defaults: tuple[float, ...], track: TransformTrack, field: str = "",
) -> tuple[float, ...]:
    if channels is None:
        return defaults
    pre, post, _ = track.curve_meta(field) if field else (track.pre_infinity, track.post_infinity, track.rotation_order)
    return tuple(evaluate_curve(keys, time, pre, post) if keys else default
                 for keys, default in zip(channels, defaults, strict=True))


def _write_samples(
    bag: bpy.types.ActionChannelbag, path: str, frames: list[float], samples: list[tuple[float, ...]]
) -> None:
    for index, values in enumerate(zip(*samples, strict=True)):
        points = [BezierPoint(frame, value, (frame, value), (frame, value), "LINEAR")
                  for frame, value in zip(frames, values, strict=True)]
        write_fcurve_bezier_bulk(bag, path, index, points)


_PoseChannels = dict[str, tuple[float, ...]]


def _append_import_segment(points: list[BezierPoint], b: float, handles: tuple[float, float], before: float,
                           value: float, held: bool) -> None:
    left = points[-1]
    a = left.frame
    width = (b - a) / 3.
    h1, h2 = handles
    right = BezierPoint(b, value, (b, value), (b, value))
    if held and max(abs(x - left.value) for x in (h1, h2, before)) < 1e-12:
        left.interpolation = 'CONSTANT'
    elif abs(before - value) > 1e-10:
        # One component contains smooth motion AND a jump. Keep the cubic up
        # to a guard key, then hold for the last fraction of a Blender frame.
        guard = _float_frame(b - min(.0005, (b - a) / 4.))
        if a < guard < b:
            controls = ((a, left.value), (a + width, h1), (b - width, h2), (b, before))
            segment, _ = _split_bezier(controls, (guard - a) / (b - a))
            left.handle_right = segment[1]
            points.append(BezierPoint(guard, segment[3][1], segment[2], segment[3], 'CONSTANT'))
        else:
            left.interpolation = 'CONSTANT'
    else:
        left.handle_right = (a + width, h1)
        right.handle_left = (b - width, h2)
    points.append(right)


def _align_pose(pose: _PoseChannels, reference: _PoseChannels, euler_order: str,
                euler_orders: dict[str, str] | None) -> _PoseChannels:
    for path, values in pose.items():
        if path.endswith('rotation_quaternion') and quat_dot(reference[path], values) < 0.:
            pose[path] = tuple(-v for v in values)
        elif path.endswith('rotation_euler'):
            ref = reference[path]
            if max(abs(a - b) for a, b in zip(values, ref, strict=True)) > 1.5:
                order = euler_orders.get(path, euler_order) if euler_orders else euler_order
                pose[path] = tuple(Euler(values, order).to_quaternion().to_euler(order, Euler(ref, order)))
    return pose


def _write_import_curves(
    bag: bpy.types.ActionChannelbag, channels: Iterable[list[Keyframe]], rate: float, start: float,
    sample: Callable[[float], _PoseChannels], *, dense_rate: float | None = None, euler_order: str = 'XYZ',
    euler_orders: dict[str, str] | None = None,
) -> None:
    """Fit transformed components together, sharing each FK evaluation across the Action."""
    source = set()
    holds = []
    jumps = set()
    for keys in channels:
        source.update(key.time for key in keys)
        for left, right in pairwise(keys):
            if stepped_interval(left, right):
                holds.append((left.time, right.time))
                if left.value != right.value:
                    jumps.add(right.time)
    if not source:
        return
    first, last = min(source), max(source)
    if dense_rate:
        source.update(tick / dense_rate for tick in range(ceil(first * dense_rate), floor(last * dense_rate) + 1))
    frames = {_float_frame(start + t * rate) for t in source}
    grid = [(start + t * rate, t) for t in source]
    grid.extend((frame, (frame - start) / rate) for frame in range(ceil(min(frames)), floor(max(frames)) + 1))
    # A serialized n/fps and an integer frame can coincide at Blender's
    # precision. Keep both sides of merged source knots for exact jump limits.
    knots = []
    for raw_frame, t in sorted(grid):
        frame = _float_frame(raw_frame)
        if knots and frame - knots[-1][0] <= max(1e-5, abs(frame) * 1e-7):
            prev, low, _, jump = knots.pop()
            knots.append((frame if frame.is_integer() else prev, low, t, jump or t in jumps))
        else:
            knots.append((frame, t, t, t in jumps))
    holds.sort()
    hold_index, hold_end = 0, float('-inf')
    first_frame, _, first_time, _ = knots[0]
    previous = sample(first_time)
    curves = {path: [[BezierPoint(first_frame, v, (first_frame, v), (first_frame, v))] for v in values]
              for path, values in previous.items()}

    def fit(a: float, b: float, ta: float, tb: float, initial: _PoseChannels, end: _PoseChannels,
            before: _PoseChannels, held: bool, depth: int = 0) -> None:
        dt = tb - ta
        one = _align_pose(sample(ta + dt / 3.), initial, euler_order, euler_orders)
        mid = _align_pose(sample(ta + dt / 2.), one, euler_order, euler_orders)
        two = _align_pose(sample(tb - dt / 3.), mid, euler_order, euler_orders)
        _align_pose(before, two, euler_order, euler_orders)
        _align_pose(end, before, euler_order, euler_orders)
        quarter = _align_pose(sample(ta + dt / 4.), one, euler_order, euler_orders)
        # Quaternion normalization, IK and weighted Unity handles can turn a
        # scalar cubic into a non-cubic pose channel. Refine such intervals.
        controls = {}
        for path, values in initial.items():
            controls[path] = [cubic_bezier_controls(*v) for v in zip(values, one[path], two[path], before[path], strict=True)]
            if depth < 8 and any(
                abs((v + 3. * (h1 + h2) + w) / 8. - m) > 1e-5 or
                abs((27. * v + 27. * h1 + 9. * h2 + w) / 64. - q) > 1e-5
                for v, (h1, h2), w, m, q in zip(values, controls[path], before[path], mid[path], quarter[path], strict=True)
            ):
                middle = (a + b) / 2.
                tm = ta + dt / 2.
                fit(a, middle, ta, tm, initial, mid, mid, held, depth + 1)
                fit(middle, b, tm, tb, mid, end, before, held, depth + 1)
                return
        for path, components in curves.items():
            for i, points in enumerate(components):
                _append_import_segment(points, b, controls[path][i], before[path][i], end[path][i], held)

    for (a, _, ta, _), (b, low, tb, jump) in pairwise(knots):
        while hold_index < len(holds) and holds[hold_index][0] <= ta:
            hold_end = max(hold_end, holds[hold_index][1])
            hold_index += 1
        end = sample(tb)
        before = sample(nextafter(low, ta)) if jump else end
        fit(a, b, ta, low, previous, end, before, ta < hold_end)
        previous = end
    for path, components in curves.items():
        for index, points in enumerate(components):
            write_fcurve_bezier_bulk(bag, path, index, points)


@dataclass(frozen=True, slots=True)
class _ImportCurves:
    mode: str
    rotation: str
    tolerance: float

    def target_mode(self, target: bpy.types.PoseBone | bpy.types.Object, assign: bool) -> str:
        if self.rotation == 'KEEP' or (self.rotation == 'QUATERNION' and not assign):
            return target.rotation_mode
        return self.rotation.removeprefix('EULER_')


def _target_rotation_channel(mode: str) -> tuple[str, str]:
    if mode == 'QUATERNION':
        return 'rotation_quaternion', 'XYZ'
    if mode == 'AXIS_ANGLE':
        return 'rotation_axis_angle', 'XYZ'
    return 'rotation_euler', mode


def _rotation_from_quat(orientation: Quat, channel: str, euler_mode: str) -> tuple[float, ...]:
    if channel == 'rotation_quaternion':
        return orientation
    q = Quaternion(orientation)
    if channel == 'rotation_axis_angle':
        axis, angle = q.to_axis_angle()
        return angle, axis.x, axis.y, axis.z
    return tuple(q.to_euler(euler_mode))


def _compact_key_times(samples: list[tuple[float, float]], tolerance: float) -> set[float]:
    """Keep endpoints and corners with a visible change of secant direction."""
    if not samples:
        return set()
    times = {samples[0][0], samples[-1][0]}
    for (a, x), (b, y), (c, z) in zip(samples, samples[1:], samples[2:]):
        if a < b < c and abs(y - (x + (z - x) * (b - a) / (c - a))) > tolerance:
            times.add(b)
    return times


def _editable_source_grid(
    channels: Iterable[list[Keyframe]], dense_source_rate: float | None,
) -> tuple[list[float], list[tuple[float, float]], set[float]]:
    anchors, source, jumps = set(), set(), set()
    moving: dict[float, int] = {}
    held: dict[float, int] = {}
    for keys in channels:
        times = [key.time for key in keys]
        source.update(times)
        # Regular baked input supplies the fit's reference samples. Lock the
        # significant corners and endpoints so the fit can remove redundant keys.
        if dense_source_rate and len(keys) >= 24 and all(
                abs((b - a) * dense_source_rate - 1.) < 1e-3 for a, b in pairwise(times)):
            anchors.update(_compact_key_times([(key.time, key.value) for key in keys], 0.005))
        else:
            anchors.update(times)
        for left, right in pairwise(keys):
            if stepped_interval(left, right):
                anchors.update((left.time, right.time))
                if left.value != right.value:
                    jumps.add(right.time)
                changes = held
            elif left.value != right.value or left.out_slope or right.in_slope:
                changes = moving
            else:
                continue
            changes[left.time] = changes.get(left.time, 0) + 1
            changes[right.time] = changes.get(right.time, 0) - 1
    # A global hold is valid only while no contributing curve is moving.
    holds = []
    active_motion = active_holds = 0
    for a, b in pairwise(sorted(source)):
        active_motion += moving.get(a, 0)
        active_holds += held.get(a, 0)
        if active_holds and not active_motion:
            if holds and holds[-1][1] == a:
                a, _ = holds.pop()
            holds.append((a, b))
    return sorted(anchors), holds, jumps


def _fit_editable_curves(
    bag: bpy.types.ActionChannelbag, anchor_times: list[float], rate: float, start: float,
    sample: Callable[[float], _PoseChannels], *, angle_tol_deg: float, holds: list[tuple[float, float]],
    jumps: set[float], euler_orders: dict[str, str] | None = None,
    indices: tuple[int, ...] | None = None, pos_tol: float = 1.5e-3,
) -> int:
    orders: dict[str, EulerOrder] = {}
    permutations = {}
    for path, mode in (euler_orders or {}).items():
        if mode in ('XYZ', 'YXZ'):
            orders[path] = cast(EulerOrder, mode)
        else:
            # Conjugate into XYZ order by relabelling the axes of the quaternion.
            axes = tuple('XYZ'.index(axis) for axis in mode)
            sign = 1 if mode in ('YZX', 'ZXY') else -1
            permutations[path] = axes, sign
            orders[path] = 'XYZ'

    def remap(time: float) -> _PoseChannels:
        pose = sample(time).copy()
        for path, (axes, sign) in permutations.items():
            values = pose[path]
            pose[path] = (values[0], *(sign * values[axis + 1] for axis in axes))
        return pose

    fitted = fit_knot_anchored_curves(anchor_times, remap if permutations else sample, rate=rate, frame_start=start,
                                    angle_tol_deg=angle_tol_deg, pos_tol=pos_tol, holds=holds, jumps=jumps,
                                    euler_orders=orders, max_depth=24, min_span_frames=0.125)
    count = 0
    for path, channels in fitted.items():
        axes, sign = permutations.get(path, (indices or range(len(channels)), 1))
        for axis, channel in zip(axes, channels, strict=True):
            if sign < 0:
                for point in channel.points:
                    point.value = -point.value
                    point.handle_left = point.handle_left[0], -point.handle_left[1]
                    point.handle_right = point.handle_right[0], -point.handle_right[1]
            write_fcurve_bezier_bulk(bag, path, axis, channel.points, keyframe_types=channel.keyframe_types)
            count += len(channel.points)
    return count


def _write_pose_curves(
    bag: bpy.types.ActionChannelbag, channels: Iterable[list[Keyframe]], rate: float, start: float,
    sample: Callable[[float], _PoseChannels], options: _ImportCurves, *, euler_orders: dict[str, str],
    dense_rate: float | None = None, dense_source_rate: float | None = None,
) -> None:
    if IS_PRO and options.mode == 'EDITABLE':
        anchors, holds, jumps = _editable_source_grid(channels, dense_source_rate)
        if not anchors:
            return
        axis_angles = {path for path in sample(anchors[0]) if path.endswith('rotation_axis_angle')}

        def editable(time: float) -> _PoseChannels:
            # The fitter uses WXYZ for angular error and Euler unwrapping.
            return {path: values for path, values in sample(time).items() if path not in axis_angles}

        _fit_editable_curves(bag, anchors, rate, start, editable if axis_angles else sample, angle_tol_deg=options.tolerance,
                             holds=holds, jumps=jumps, euler_orders=euler_orders)
        # Axis-angle is a distinct four-dimensional RNA representation. Keep
        # the exact writer for those channels instead of interpreting it as WXYZ.
        if axis_angles:
            _write_import_curves(bag, channels, rate, start, lambda time: {
                path: values for path, values in sample(time).items() if path in axis_angles}, dense_rate=dense_rate)
    else:
        _write_import_curves(bag, channels, rate, start, lambda time: sample(time).copy(),
                             dense_rate=dense_rate, euler_orders=euler_orders)


def _write_sparse_rotation(
    bag: bpy.types.ActionChannelbag, path: str, rotation: _Channels | None, inverse: Mat4,
    rate: float, start: float,
) -> bool:
    if rotation is None or not path.endswith('rotation_quaternion'):
        return False
    uniform = _uniform_rotation(Matrix(inverse))
    if not can_direct_affine_transfer_quat(rotation, rest_is_uniform_orthogonal=bool(
            uniform is not None and abs(uniform[1] - 1.) <= 1e-5)):
        return False
    _, basis, _ = decompose_trs(inverse)
    x, y, z, w = rotation
    channels = transfer_sparse_quat_curves((w, x, y, z), lambda q: quat_mul(basis, unity_quat_to_blender(q)), rate, start)
    for i, points in enumerate(channels):
        write_fcurve_bezier_bulk(bag, path, i, points)
    return True


def _is_non_identity(mat: Mat4) -> bool:
    return any(abs(mat[r][c] - float(r == c)) > 1e-7 for r in range(4) for c in range(4))


def _mat4_from_bpy(mat: Matrix) -> Mat4:
    return cast(Mat4, tuple(tuple(float(v) for v in row) for row in mat))


def _import_transform(
    track: TransformTrack, pose_bone: bpy.types.PoseBone, bone: BoneInfo, parent_rest: Mat4 | None,
    bag: bpy.types.ActionChannelbag, rate: float, frame_start: float, *, assign: bool, options: _ImportCurves,
) -> None:
    """Bake on the frame grid and at every source key, preserving signed local scale."""
    rotation = _align_rotation_keys(track.rotation)
    euler = track.euler if track.euler and any(track.euler) and rotation is None else None
    euler_order = _resolve_euler_order(track) if euler is not None else 4
    mode = options.target_mode(pose_bone, assign)
    rot_channel, blender_euler = _target_rotation_channel(mode)
    relative_rest = pose_basis_to_local_transform(_IDENTITY, bone.rest_local, parent_rest)
    inverse_rest = local_transform_to_pose_basis(_IDENTITY, bone.rest_local, parent_rest)
    rest_pos, rest_rot, rest_scale = decompose_trs(relative_rest)
    default_pos, default_rot = blender_pos_to_unity(rest_pos), blender_quat_to_unity(rest_rot)
    default_euler = quat_to_unity_euler(default_rot, euler_order) if euler is not None else (0.0, 0.0, 0.0)
    default_scale = blender_scale_to_unity(rest_scale)
    location_path, rotation_path, scale_path = (pose_bone.path_from_id(prop) for prop in ('location', rot_channel, 'scale'))
    editable = IS_PRO and options.mode == 'EDITABLE'
    direct = editable and _write_sparse_rotation(bag, rotation_path, rotation, inverse_rest, rate, frame_start)

    def sample(time: float) -> _PoseChannels:
        pos = cast(Vec3, _sample_channels(track.position, time, default_pos, track, "position"))
        scale = cast(Vec3, _sample_channels(track.scale, time, default_scale, track, "scale"))
        if rotation is not None:
            quat = _wxyz(cast(Quat, _sample_channels(rotation, time, _xyzw(default_rot), track, "rotation")))
        elif euler is not None:
            quat = unity_euler_to_quat(*_sample_channels(euler, time, default_euler, track, "euler"),
                                       rotation_order=euler_order)
        else:
            quat = default_rot
        local = compose_trs(unity_pos_to_blender(pos), unity_quat_to_blender(quat), _UNIT_SCALE)
        location, orientation, _ = decompose_trs(mat4_mul(inverse_rest, local))
        channels = {location_path: location}
        if not direct:
            channels[rotation_path] = (orientation if editable and rot_channel == 'rotation_euler' else
                                       _rotation_from_quat(orientation, rot_channel, blender_euler))
        channels[scale_path] = unity_scale_to_blender(scale)
        return channels

    if assign:
        pose_bone.rotation_mode = mode
    channels = [keys for group in (track.position, rotation, euler, track.scale) if group for keys in group]
    orders = {rotation_path: blender_euler} if rot_channel == 'rotation_euler' else {}
    _write_pose_curves(bag, channels, rate, frame_start, sample, options, euler_orders=orders)


def _resolve_euler_order(track: TransformTrack) -> int:
    if 0 <= track.rotation_order < 6:
        return track.rotation_order
    warnings.warn(
        f"Transform track {track.path!r} uses unvalidated m_RotationOrder={track.rotation_order}; falling back to ZXY (4).",
        RuntimeWarning, stacklevel=2,
    )
    return 4


def _object_quat_blender(obj: bpy.types.Object) -> Quat:
    if obj.rotation_mode == 'QUATERNION':
        quat = tuple(obj.rotation_quaternion)
    elif obj.rotation_mode == 'AXIS_ANGLE':
        angle, *axis = obj.rotation_axis_angle
        quat = tuple(Quaternion(axis, angle))
    else:
        quat = tuple(obj.rotation_euler.to_quaternion())
    return quat_normalize(cast(Quat, quat))


def _import_object_transform(
    track: TransformTrack, obj: bpy.types.Object, bag: bpy.types.ActionChannelbag, rate: float, frame_start: float,
    *, assign: bool, options: _ImportCurves,
) -> None:
    rotation = _align_rotation_keys(track.rotation)
    has_pos = bool(track.position and any(track.position))
    has_rot = rotation is not None or bool(track.euler and any(track.euler))
    has_scale = bool(track.scale and any(track.scale))
    if not (has_pos or has_rot or has_scale):
        return
    euler = track.euler if has_rot and rotation is None else None
    euler_order = _resolve_euler_order(track) if euler is not None else 4
    mode = options.target_mode(obj, assign)
    rot_channel, blender_euler = _target_rotation_channel(mode)
    has_parent_inv = obj.parent is not None and _is_non_identity(_mat4_from_bpy(obj.matrix_parent_inverse))
    parent_inv = _mat4_from_bpy(obj.matrix_parent_inverse) if has_parent_inv else _IDENTITY
    inv_parent_inv = _mat4_from_bpy(obj.matrix_parent_inverse.inverted()) if has_parent_inv else _IDENTITY

    basis_default = compose_trs(cast(Vec3, tuple(obj.location)), _object_quat_blender(obj), cast(Vec3, tuple(obj.scale)))
    local_default = mat4_mul(parent_inv, basis_default) if has_parent_inv else basis_default
    loc_def_b, rot_def_b, scl_def_b = decompose_trs(local_default)
    default_pos = blender_pos_to_unity(loc_def_b)
    default_rot = blender_quat_to_unity(rot_def_b)
    default_euler = quat_to_unity_euler(default_rot, euler_order) if euler is not None else (0.0, 0.0, 0.0)
    default_scale = blender_scale_to_unity(scl_def_b)
    write_all = has_parent_inv
    editable = IS_PRO and options.mode == 'EDITABLE'
    direct = editable and _write_sparse_rotation(bag, rot_channel, rotation, inv_parent_inv, rate, frame_start)

    def sample(time: float) -> _PoseChannels:
        pos = cast(Vec3, _sample_channels(track.position, time, default_pos, track, "position"))
        scale = cast(Vec3, _sample_channels(track.scale, time, default_scale, track, "scale"))
        if rotation is not None:
            quat = _wxyz(cast(Quat, _sample_channels(rotation, time, _xyzw(default_rot), track, "rotation")))
        elif euler is not None:
            quat = unity_euler_to_quat(*_sample_channels(euler, time, default_euler, track, "euler"),
                                       rotation_order=euler_order)
        else:
            quat = default_rot
        b_pos = unity_pos_to_blender(pos)
        b_rot = unity_quat_to_blender(quat)
        b_scl = unity_scale_to_blender(scale)
        if write_all:
            b_pos, b_rot, b_scl = decompose_trs(mat4_mul(inv_parent_inv, compose_trs(b_pos, b_rot, b_scl)))
        channels: _PoseChannels = {}
        if write_all or has_pos:
            channels["location"] = b_pos
        if (write_all or has_rot) and not direct:
            channels[rot_channel] = (b_rot if editable and rot_channel == 'rotation_euler' else
                                     _rotation_from_quat(b_rot, rot_channel, blender_euler))
        if write_all or has_scale:
            channels["scale"] = b_scl
        return channels

    if assign and (write_all or has_rot):
        obj.rotation_mode = mode
    channels = [keys for group in (track.position, rotation, euler, track.scale) if group for keys in group]
    orders = {rot_channel: blender_euler} if rot_channel == 'rotation_euler' and (write_all or has_rot) else {}
    _write_pose_curves(bag, channels, rate, frame_start, sample, options, euler_orders=orders)


def import_generic_clip(
    clip: AnimClipIR, armature_obj: bpy.types.Object, *, fps: float | None = None, frame_start: float = 1.0,
    action_name: str | None = None, assign: bool = True, curve_mode: str = 'EXACT',
    rotation_mode: str = 'QUATERNION', fit_tolerance_deg: float = 0.25,
) -> bpy.types.Action:
    """Import one Legacy or Generic clip as an Action with object and ShapeKey slots."""
    if not IS_PRO:
        curve_mode, rotation_mode = 'EXACT', 'QUATERNION'
    rate = clip.sample_rate if fps is None else fps
    _validate_settings(clip.clip_type, rate)
    rig = inspect_armature(armature_obj)
    action = create_slotted_action(action_name or clip.name)
    action[_RATE] = rate
    action[_START] = frame_start
    action[_TYPE] = clip.clip_type.value
    slot, bag = ensure_slot_channelbag(action, 'OBJECT', armature_obj.name)
    if assign:
        assign_action_slot(armature_obj, action, slot)
    consumed_floats: set[int] = set()
    unmatched_transforms: list[TransformTrack] = []
    _import_extra_transforms(clip, armature_obj, rig, bag, rate, frame_start, import_root_object=True,
                             assign=assign, options=_ImportCurves(curve_mode, rotation_mode, fit_tolerance_deg),
                             consumed_floats=consumed_floats, unmatched_transforms=unmatched_transforms)
    _import_blendshapes(clip, rig, action, rate, frame_start, assign, consumed_floats=consumed_floats)
    _store_clip_metadata(action, clip, exclude_float_ids=consumed_floats, passthrough_transforms=unmatched_transforms)
    return action


def _scalar_float_transform_tracks(
    clip: AnimClipIR, rig: RigInfo, import_root_object: bool, consumed_floats: set[int] | None,
) -> list[TransformTrack]:
    by_path: dict[str, dict[str, dict[int, FloatTrack]]] = {}
    for track in clip.float_tracks:
        if track.class_id != 4 or not track.keyframes or track.attribute not in _TRANSFORM_FLOAT_ATTRS:
            continue
        if (track.path or not import_root_object) and resolve_bone_name(rig, track.path) is None:
            continue
        field, index = _TRANSFORM_FLOAT_ATTRS[track.attribute]
        by_path.setdefault(track.path, {}).setdefault(field, {})[index] = track
        if consumed_floats is not None:
            consumed_floats.add(id(track))
    tracks = []
    for path, fields in by_path.items():
        merged = TransformTrack(path)
        for field, count in (("position", 3), ("rotation", 4), ("euler", 3), ("scale", 3)):
            if comps := fields.get(field):
                setattr(merged, field, tuple(comps[i].keyframes if i in comps else [] for i in range(count)))
                first = next(iter(comps.values()))
                merged.section_meta[field] = (first.pre_infinity, first.post_infinity, first.rotation_order)
                if field == "euler":
                    merged.rotation_order = first.rotation_order
        tracks.append(merged)
    return tracks


def _import_extra_transforms(
    clip: AnimClipIR, armature_obj: bpy.types.Object, rig: RigInfo, bag: bpy.types.ActionChannelbag,
    rate: float, frame_start: float, *, exclude: set[str] | None = None, import_root_object: bool = False,
    assign: bool = True, options: _ImportCurves, consumed_floats: set[int] | None = None,
    unmatched_transforms: list[TransformTrack] | None = None,
) -> set[str]:
    imported = set()
    scalar_transforms = _scalar_float_transform_tracks(clip, rig, import_root_object, consumed_floats)
    for track in chain(clip.transform_tracks, scalar_transforms):
        if not track.path and import_root_object:
            _import_object_transform(track, armature_obj, bag, rate, frame_start, assign=assign, options=options)
        elif (name := resolve_bone_name(rig, track.path)) is None:
            if unmatched_transforms is not None:
                unmatched_transforms.append(track)
        elif exclude is None or name not in exclude:
            bone = rig.bones[name]
            _import_transform(track, armature_obj.pose.bones[name], bone, _parent_rest(rig, bone), bag,
                              rate, frame_start, assign=assign, options=options)
            imported.add(name)
    return imported


def _import_blendshapes(
    clip: AnimClipIR, rig: RigInfo, action: bpy.types.Action, rate: float, frame_start: float, assign: bool,
    *, consumed_floats: set[int] | None = None,
) -> None:
    for track in clip.float_tracks:
        if not track.keyframes or not is_blendshape_float_track(track):
            continue
        name = track.attribute.removeprefix("blendShape.")
        mesh = resolve_mesh_object(rig, track.path, shape_key=name)
        keys = mesh.data.shape_keys if mesh is not None else None
        block = keys.key_blocks.get(name) if keys is not None else None
        if block is not None:
            shape_slot, shape_bag = ensure_slot_channelbag(action, 'KEY', keys.name)
            points = unity_keyframes_to_blender_bezier(track.keyframes, rate, frame_start, 0.01)
            write_fcurve_bezier_bulk(shape_bag, block.path_from_id("value"), 0, points)
            if consumed_floats is not None:
                consumed_floats.add(id(track))
            if assign:
                assign_action_slot(keys, action, shape_slot)


def _slot_fcurves(action: bpy.types.Action, slot: bpy.types.ActionSlot | None) -> _FCurves:
    return {(curve.data_path, curve.array_index): curve for curve in iter_slot_fcurves(action, slot)
            if not curve.is_empty and not curve.mute}


def _curve_frames(curve: bpy.types.FCurve) -> set[float]:
    points = curve.keyframe_points if curve.keyframe_points else curve.sampled_points
    return {point.co[0] for point in points}


def _active_driver_paths(ad: bpy.types.AnimData | None, prefix: str) -> set[str]:
    if not ad:
        return set()
    return {fc.data_path for fc in ad.drivers if not fc.mute and fc.is_valid and fc.data_path.startswith(prefix)}


def _active_nla_strips(ad: bpy.types.AnimData | None) -> list[bpy.types.NlaStrip]:
    if not IS_PRO or not ad or not ad.use_nla:
        return []
    solo = any(track.is_solo for track in ad.nla_tracks)
    return [strip for track in ad.nla_tracks if not track.mute and (not solo or track.is_solo)
            for strip in track.strips if not strip.mute]


def _nla_channels(strips: Iterable[bpy.types.NlaStrip]) -> set[tuple[str, int]]:
    channels = set()
    for strip in strips:
        if strip.action:
            channels.update(_slot_fcurves(strip.action, nla_strip_slot(strip)))
        elif strip.type == 'META':
            channels.update(_nla_channels(child for child in strip.strips if not child.mute))
    return channels


def _needs_depsgraph_eval(armature: bpy.types.Object, rig: RigInfo, action: bpy.types.Action | None = None) -> bool:
    if any(not c.mute and c.influence > 0. and getattr(c, 'is_valid', True)
           for owner in chain((armature,), armature.pose.bones) for c in owner.constraints):
        return True
    ad = armature.animation_data
    if _active_driver_paths(ad, 'pose.bones['):
        return True
    for owner in chain((armature,), (mesh.data.shape_keys for mesh in rig.meshes.values() if mesh.data.shape_keys)):
        ad = owner.animation_data
        if owner != armature and any(path.endswith('].value') for path in _active_driver_paths(ad, 'key_blocks[')):
            return True
        strips = _active_nla_strips(ad)
        if not strips:
            continue
        if action is not None:
            slot = find_action_slot(action, owner, 'OBJECT' if owner == armature else 'KEY')
            authored = _slot_fcurves(action, slot)
            if not authored:
                return True
            if slot is not None and active_action_slot(owner) == slot and (ad.action_blend_type != 'REPLACE' or ad.action_influence < 1.0
                                        or _nla_channels(strips) - authored.keys()):
                return True
            continue
        strip = strips[0]
        if (len(strips) > 1 or ad.action or strip.type != 'CLIP' or strip.blend_type != 'REPLACE'
                or strip.use_animated_influence or strip.blend_in or strip.blend_out or strip.use_animated_time
                or strip.use_reverse or strip.scale != 1. or strip.repeat != 1.
                or strip.frame_start != strip.action_frame_start or strip.modifiers):
            return True
    return False


def _use_visual_export(mode: str, armature: bpy.types.Object, rig: RigInfo, action: bpy.types.Action | None = None) -> bool:
    if mode not in {'AUTO', 'FCURVE', 'DEPSGRAPH'}:
        raise ValueError(Message('Unknown export evaluation mode {mode!r}', mode=mode))
    return mode == 'DEPSGRAPH' or (mode == 'AUTO' and _needs_depsgraph_eval(armature, rig, action))


@contextmanager
def _visual_binding(owner: bpy.types.ID, action: bpy.types.Action, slot: bpy.types.ActionSlot | None) -> Iterator[None]:
    if slot is None:
        yield
        return
    created = owner.animation_data is None
    ad = owner.animation_data_create()
    previous, previous_slot, use_nla = ad.action, active_action_slot(owner), ad.use_nla
    if previous_slot == slot and (not supports_slotted_actions() or previous == action):
        if IS_PRO:
            yield
        else:
            blend, influence = ad.action_blend_type, ad.action_influence
            try:
                if use_nla and ad.nla_tracks:
                    ad.use_nla = False
                if blend != 'REPLACE':
                    ad.action_blend_type = 'REPLACE'
                if influence != 1.:
                    ad.action_influence = 1.
                yield
            finally:
                if influence != 1.:
                    ad.action_influence = influence
                if blend != 'REPLACE':
                    ad.action_blend_type = blend
                if use_nla and ad.nla_tracks:
                    ad.use_nla = True
        return
    last_identifier = getattr(ad, 'last_slot_identifier', None)
    action_blend_type = getattr(ad, 'action_blend_type', 'REPLACE')
    action_influence = getattr(ad, 'action_influence', 1.0)
    # Blender keeps the last evaluated value of channels absent from the restored Action.
    # Save the actual keyed properties, including controller custom properties.
    restore = ExitStack()
    try:
        for path, index in _slot_fcurves(action, slot):
            try:
                value = owner.path_resolve(path)
            except ValueError:
                continue  # An Action can contain stale bindings after a bone rename.
            if hasattr(value, '__len__') and not isinstance(value, str):
                if index < len(value):
                    restore.callback(value.__setitem__, index, value[index])
            elif path.endswith('"]'):
                base, _, key = path.rpartition('["')
                target = owner.path_resolve(base) if base else owner
                restore.callback(target.__setitem__, bpy.utils.unescape_identifier(key[:-2]), value)
            else:
                base, _, prop = path.rpartition('.')
                target = owner.path_resolve(base) if base else owner
                restore.callback(setattr, target, prop, value)
        ad.use_nla = False
        ad.action_blend_type = 'REPLACE'
        ad.action_influence = 1.0
        assign_action_slot(owner, action, slot)
        yield
    finally:
        with restore:
            if created:
                owner.animation_data_clear()
            else:
                ad.action = previous
                if previous is not None:
                    set_action_slot(owner, previous_slot)
                if last_identifier is not None:
                    ad.last_slot_identifier = last_identifier
                ad.use_nla = use_nla
                ad.action_blend_type = action_blend_type
                ad.action_influence = action_influence


@contextmanager
def _visual_evaluation(scene: bpy.types.Scene, action: bpy.types.Action,
                       bindings: dict[bpy.types.ID, bpy.types.ActionSlot | None], *,
                       frame_range: tuple[float, float] | None) -> Iterator[None]:
    current, subframe = scene.frame_current, scene.frame_subframe
    if not IS_PRO and any(owner.animation_data and owner.animation_data.use_tweak_mode for owner in bindings):
        raise ValueError(Message('Exit NLA Tweak Mode before visual export.'))
    try:
        with ExitStack() as stack:
            for owner, slot in bindings.items():
                # An unbound companion must not contribute NLA-only shapes to Lite.
                if not IS_PRO and slot is None and (ad := owner.animation_data) and ad.use_nla and ad.nla_tracks:
                    stack.callback(setattr, ad, 'use_nla', True)
                    ad.use_nla = False
                stack.enter_context(_visual_binding(owner, action, slot))
            yield
    finally:
        if frame_range is None or frame_range[0] <= current + subframe <= frame_range[1]:
            scene.frame_set(current, subframe=subframe)
        else:
            # Restore the playhead and tag time for the next normal evaluation.
            # frame_set would run handlers and evaluate the scene outside the crop.
            scene.frame_current = current
            scene.frame_subframe = subframe


def _bone_channels(pose_bone: bpy.types.PoseBone, name: str, count: int, fcurves: _FCurves) -> tuple[bpy.types.FCurve | None, ...]:
    path = pose_bone.path_from_id(name)
    return tuple(fcurves.get((path, index)) for index in range(count))


def _evaluate_channels(
    channels: tuple[bpy.types.FCurve | None, ...], defaults: tuple[float, ...], frame: float,
) -> tuple[float, ...]:
    return tuple(curve.evaluate(frame) if curve is not None else default
                 for curve, default in zip(channels, defaults, strict=True))


def _rotation_channel(pose_bone: bpy.types.PoseBone, groups: dict[str, tuple[bpy.types.FCurve | None, ...]]) -> str:
    mode = pose_bone.rotation_mode
    preferred = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(mode, "rotation_euler")
    return preferred if any(groups[preferred]) else next((name for name in _ROTATION_CHANNELS if any(groups[name])), preferred)


def _basis_rotation(pose_bone: bpy.types.PoseBone, channel: str, values: tuple[float, ...]) -> Quat:
    if channel == "rotation_euler":
        order = pose_bone.rotation_mode if pose_bone.rotation_mode not in ('QUATERNION', 'AXIS_ANGLE') else 'XYZ'
        return cast(Quat, tuple(Euler(values, order).to_quaternion()))
    if channel == "rotation_axis_angle":
        angle, *axis = values
        return cast(Quat, tuple(Quaternion(axis, angle)))
    return quat_normalize(cast(Quat, values))


def _linear_keys(frames: list[float], values: tuple[float, ...], rate: float, start: float) -> list[Keyframe]:
    slopes = [(end_value - value) * rate / (end_frame - frame) for ((frame, value), (end_frame, end_value))
              in pairwise(zip(frames, values, strict=True))]
    return [Keyframe((frame - start) / rate, value, slopes[index - 1] if index else 0.0,
                     slopes[index] if index < len(slopes) else 0.0)
            for index, (frame, value) in enumerate(zip(frames, values, strict=True))]


_MAX_BEZIER_SUBDIV_DEPTH = 7
_MIN_BEZIER_SUBDIV_SPAN = 0.02


def _align_quat(q: Quat, ref: Quat) -> Quat:
    return tuple(-v for v in q) if quat_dot(q, ref) < 0.0 else q


def _needs_quat_split(eval_quat: Callable[[float], Quat], a: float, right_end: float, dt: float) -> bool:
    qa = eval_quat(a)
    q25 = _align_quat(eval_quat(a + 0.25 * dt), qa)
    q33 = _align_quat(eval_quat(a + dt / 3.0), q25)
    q50 = _align_quat(eval_quat(a + 0.5 * dt), q33)
    q66 = _align_quat(eval_quat(a + 2.0 * dt / 3.0), q50)
    q75 = _align_quat(eval_quat(a + 0.75 * dt), q66)
    qb = _align_quat(eval_quat(right_end), q75)
    if any(quat_dot(u, v) < 0.95 for u, v in ((qa, q25), (q25, q50), (q50, q75), (q75, qb))):
        return True
    for ia, i33, i66, ib, i25, i75 in zip(qa, q33, q66, qb, q25, q75, strict=True):
        h1, h2 = cubic_bezier_controls(ia, i33, i66, ib)
        b25 = (27.0 * ia + 27.0 * h1 + 9.0 * h2 + ib) / 64.0
        b75 = (ia + 9.0 * h1 + 27.0 * h2 + 27.0 * ib) / 64.0
        if max(abs(i25 - b25), abs(i75 - b75)) > 5e-5:
            return True
    return False


def _before_jump_frame(a: float, b: float) -> float:
    """Step strictly past Blender's C binary-search snap threshold (~1e-4) before evaluating jumps."""
    return max(0.5 * (a + b), b - max(5e-4, abs(b) * 1e-5))


def _needs_cubic_split(
    curves: list[bpy.types.FCurve], a: float, b: float, jumps: set[float],
    eval_quat: Callable[[float], Quat] | None = None,
) -> bool:
    dt = b - a
    if dt <= _MIN_BEZIER_SUBDIV_SPAN:
        return False
    right_end = _before_jump_frame(a, b) if b in jumps else b
    eff_dt = right_end - a
    if eff_dt <= _MIN_BEZIER_SUBDIV_SPAN:
        return False
    third = eff_dt / 3.0
    quarter = eff_dt / 4.0
    for curve in curves:
        v, one, two, w = (
            curve.evaluate(a),
            curve.evaluate(a + third),
            curve.evaluate(right_end - third),
            curve.evaluate(right_end),
        )
        h1, h2 = cubic_bezier_controls(v, one, two, w)
        tol = 1e-5 * max(1.0, abs(v), abs(w), abs(one), abs(two))
        b25 = (27.0 * v + 27.0 * h1 + 9.0 * h2 + w) / 64.0
        b75 = (v + 9.0 * h1 + 27.0 * h2 + 27.0 * w) / 64.0
        if max(abs(curve.evaluate(a + quarter) - b25), abs(curve.evaluate(right_end - quarter) - b75)) > tol:
            return True
    return eval_quat is not None and _needs_quat_split(eval_quat, a, right_end, eff_dt)


def _refine_cubic_frames(
    curves: list[bpy.types.FCurve], frames: list[float], jumps: set[float],
    eval_quat: Callable[[float], Quat] | None = None,
) -> list[float]:
    if len(frames) < 2:
        return frames
    refined = [frames[0]]

    def visit(a: float, b: float, depth: int) -> None:
        if depth < _MAX_BEZIER_SUBDIV_DEPTH and _needs_cubic_split(curves, a, b, jumps, eval_quat):
            mid = 0.5 * (a + b)
            visit(a, mid, depth + 1)
            visit(mid, b, depth + 1)
        else:
            refined.append(b)

    for a, b in pairwise(frames):
        visit(a, b, 0)
    return refined


@dataclass
class _ExportGrid:
    frames: list[float]
    probes: list[float]
    jumps: set[float]
    pre_jump_probe: dict[int, int]
    main_len: int

    @classmethod
    def from_curves(
        cls, curves: Iterable[bpy.types.FCurve], *,
        eval_quat: Callable[[float], Quat] | None = None, force_cubic: bool = False,
    ) -> '_ExportGrid':
        curves = list(curves)
        frames = _sample_frames({f for c in curves for f in _curve_frames(c)})
        # Check segment-start keys rather than trailing endpoints so a single final
        # BEZIER key doesn't push an otherwise linear action onto the probe path.
        cubic = force_cubic or any(
            a.interpolation not in {'LINEAR', 'CONSTANT'} for c in curves for a, _ in pairwise(c.keyframe_points)
        )
        jumps = {b.co.x for c in curves for a, b in pairwise(c.keyframe_points)
                 if a.interpolation == 'CONSTANT' and a.co.y != b.co.y}
        probes: list[float] = []
        pre_jump_probe: dict[int, int] = {}
        if len(frames) >= 2 and (cubic or jumps):
            if cubic:
                frames = _refine_cubic_frames(curves, frames, jumps, eval_quat)
            for a, b in pairwise(frames):
                probes.extend((a, a + (b - a) / 3., b - (b - a) / 3.))
            probes.extend(frames[-1:])
            main_len = len(probes)
            for i, (a, b) in enumerate(pairwise(frames)):
                if b in jumps:
                    pre_jump_probe[i] = len(probes)
                    probes.append(_before_jump_frame(a, b))
            return cls(frames, probes, jumps, pre_jump_probe, main_len)
        return cls(frames, frames, jumps, pre_jump_probe, len(frames))

    def keys_group(
        self, series: Iterable[tuple[float, ...]], rate: float, start: float,
    ) -> tuple[list[Keyframe], ...]:
        series_list = list(series)
        if not self.frames:
            return tuple([] for _ in series_list)
        if len(self.frames) == 1 or (self.main_len == len(self.frames) and not self.pre_jump_probe):
            return tuple(_linear_keys(self.frames, values, rate, start) for values in series_list)
        n_comp = len(series_list)
        times = [(self.frames[0] - start) / rate]
        vals = [[values[0]] for values in series_list]
        in_slopes = [[0.0] for _ in range(n_comp)]
        out_slopes = [[0.0] for _ in range(n_comp)]
        for i, (a_f, b_f) in enumerate(pairwise(self.frames)):
            tb = (b_f - start) / rate
            ta = times[-1]
            p_idx = self.pre_jump_probe.get(i)
            need_guard = False
            if p_idx is not None:
                for values in series_list:
                    v, one, two, w = values[i * 3:i * 3 + 4]
                    w_pre = values[p_idx]
                    if abs(w - w_pre) > 1e-7 and max(abs(one - v), abs(two - v), abs(w_pre - v)) >= 1e-7:
                        need_guard = True
                        break
            if need_guard:
                guard_f = max(a_f + 0.5 * (b_f - a_f), b_f - min(1e-3, 0.05 * (b_f - a_f)))
                tg = (guard_f - start) / rate
                u = (guard_f - a_f) / (b_f - a_f)
                times.extend((tg, tb))
                fac_l = 3.0 / (tg - ta)
                fac_r = 3.0 / (tb - tg)
                for c, values in enumerate(series_list):
                    v, one, two, w = values[i * 3:i * 3 + 4]
                    w_pre = values[p_idx]  # type: ignore[index]
                    if abs(w - w_pre) > 1e-7:
                        h1, h2 = cubic_bezier_controls(v, one, two, w_pre)
                        left_seg, _ = _split_bezier(
                            ((a_f, v), (a_f + (b_f - a_f) / 3., h1), (b_f - (b_f - a_f) / 3., h2), (b_f, w_pre)), u
                        )
                        val_g = left_seg[3][1]
                        out_slopes[c][-1] = (left_seg[1][1] - v) * fac_l
                        vals[c].extend((val_g, w))
                        in_slopes[c].extend(((val_g - left_seg[2][1]) * fac_l, float('inf')))
                        out_slopes[c].extend((float('inf'), 0.0))
                    else:
                        h1, h2 = cubic_bezier_controls(v, one, two, w)
                        left_seg, right_seg = _split_bezier(
                            ((a_f, v), (a_f + (b_f - a_f) / 3., h1), (b_f - (b_f - a_f) / 3., h2), (b_f, w)), u
                        )
                        val_g = left_seg[3][1]
                        out_slopes[c][-1] = (left_seg[1][1] - v) * fac_l
                        vals[c].extend((val_g, w))
                        in_slopes[c].extend(((val_g - left_seg[2][1]) * fac_l, (w - right_seg[2][1]) * fac_r))
                        out_slopes[c].extend(((right_seg[1][1] - val_g) * fac_r, 0.0))
            else:
                times.append(tb)
                fac = 3.0 / (tb - ta)
                for c, values in enumerate(series_list):
                    v, one, two, w = values[i * 3:i * 3 + 4]
                    w_pre = values[p_idx] if p_idx is not None else w
                    if abs(w - w_pre) > 1e-7:
                        out_slopes[c][-1] = float('inf')
                        vals[c].append(w)
                        in_slopes[c].append(float('inf'))
                        out_slopes[c].append(0.0)
                    else:
                        h1, h2 = cubic_bezier_controls(v, one, two, w)
                        out_slopes[c][-1] = (h1 - v) * fac
                        vals[c].append(w)
                        in_slopes[c].append((w - h2) * fac)
                        out_slopes[c].append(0.0)
        return tuple(
            [Keyframe(t, v, ins, outs) for t, v, ins, outs in zip(times, vals[c], in_slopes[c], out_slopes[c], strict=True)]
            for c in range(n_comp)
        )

    def keys(self, values: tuple[float, ...], rate: float, start: float) -> list[Keyframe]:
        return self.keys_group((values,), rate, start)[0]

    def align_quaternions(self, rotations: list[Quat]) -> list[Quat]:
        aligned = list(ensure_quat_continuity(rotations[:self.main_len]))
        if not self.pre_jump_probe:
            return aligned
        out = list(aligned)
        for p_idx in range(self.main_len, len(rotations)):
            out.append(rotations[p_idx])
        for i, p_idx in self.pre_jump_probe.items():
            ref = aligned[i * 3 + 2]
            if quat_dot(out[p_idx], ref) < 0.0:
                out[p_idx] = tuple(-v for v in out[p_idx])
        return out


def _export_transform(
    pose_bone: bpy.types.PoseBone, bone: BoneInfo, parent_rest: Mat4 | None,
    fcurves: _FCurves, rate: float, start: float, path: str,
) -> TransformTrack | None:
    groups = {name: _bone_channels(pose_bone, name, count, fcurves) for name, count in _BONE_CHANNELS.items()}
    rotation = _rotation_channel(pose_bone, groups)
    non_quat_rot = rotation != "rotation_quaternion" and any(groups[rotation])
    relative_rest = pose_basis_to_local_transform(_IDENTITY, bone.rest_local, parent_rest)

    def evaluate(name: str, frame: float) -> tuple[float, ...]:
        return _evaluate_channels(groups[name], tuple(getattr(pose_bone, name)), frame)

    def eval_unity_quat(frame: float) -> Quat:
        quat = _basis_rotation(pose_bone, rotation, evaluate(rotation, frame))
        _, local_rot, _ = decompose_trs(mat4_mul(relative_rest, compose_trs((0.0, 0.0, 0.0), quat, _UNIT_SCALE)))
        return blender_quat_to_unity(local_rot)

    grid = _ExportGrid.from_curves(
        (curve for curve in chain.from_iterable(groups.values()) if curve is not None),
        eval_quat=eval_unity_quat if non_quat_rot else None,
        force_cubic=non_quat_rot,
    )
    if not grid.frames:
        return None
    positions: list[Vec3] = []
    rotations: list[Quat] = []
    scales: list[Vec3] = []
    for frame in grid.probes:
        pos = cast(Vec3, evaluate("location", frame))
        scale = cast(Vec3, evaluate("scale", frame))
        quat = _basis_rotation(pose_bone, rotation, evaluate(rotation, frame))
        basis = compose_trs(pos, quat, _UNIT_SCALE)
        local_pos, local_rot, _ = decompose_trs(mat4_mul(relative_rest, basis))
        positions.append(blender_pos_to_unity(local_pos))
        rotations.append(blender_quat_to_unity(local_rot))
        scales.append(blender_scale_to_unity(scale))

    def encode(samples: list[tuple[float, ...]]) -> _Channels:
        return grid.keys_group(list(zip(*samples, strict=True)), rate, start)

    return TransformTrack(
        path,
        position=cast(_VectorChannels, encode(list(positions))),
        rotation=cast(_QuaternionChannels, encode([_xyzw(quat) for quat in grid.align_quaternions(rotations)])),
        scale=cast(_VectorChannels, encode(list(scales))),
    )


def _active_object_rotation_channel(obj: bpy.types.Object) -> str:
    return {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(obj.rotation_mode, "rotation_euler")


def _export_object_transform(
    obj: bpy.types.Object, fcurves: _FCurves, rate: float, start: float,
) -> TransformTrack | None:
    rot_channel = _active_object_rotation_channel(obj)
    active_names = ("location", rot_channel, "scale")
    groups = {name: tuple(fcurves.get((name, index)) for index in range(_BONE_CHANNELS[name])) for name in active_names}
    has_pos = any(groups["location"])
    has_rot = any(groups[rot_channel])
    has_scale = any(groups["scale"])
    if not (has_pos or has_rot or has_scale):
        return None

    has_parent_inv = obj.parent is not None and _is_non_identity(_mat4_from_bpy(obj.matrix_parent_inverse))
    parent_inv = _mat4_from_bpy(obj.matrix_parent_inverse) if has_parent_inv else _IDENTITY
    write_all = has_parent_inv
    non_quat_rot = has_rot and rot_channel != "rotation_quaternion"

    def evaluate(name: str, frame: float) -> tuple[float, ...]:
        return _evaluate_channels(groups[name], tuple(getattr(obj, name)), frame)

    def eval_unity_quat(frame: float) -> Quat:
        quat = _basis_rotation(obj, rot_channel, evaluate(rot_channel, frame))
        if has_parent_inv:
            scl = cast(Vec3, evaluate("scale", frame))
            _, quat, _ = decompose_trs(mat4_mul(parent_inv, compose_trs((0.0, 0.0, 0.0), quat, scl)))
        return blender_quat_to_unity(quat)

    grid = _ExportGrid.from_curves(
        (curve for curve in chain.from_iterable(groups.values()) if curve is not None),
        eval_quat=eval_unity_quat if non_quat_rot else None,
        force_cubic=non_quat_rot,
    )
    if not grid.frames:
        return None

    positions: list[Vec3] = []
    rotations: list[Quat] = []
    scales: list[Vec3] = []
    for frame in grid.probes:
        if has_parent_inv:
            pos = cast(Vec3, evaluate("location", frame))
            rot = _basis_rotation(obj, rot_channel, evaluate(rot_channel, frame))
            scl = cast(Vec3, evaluate("scale", frame))
            l_pos, l_rot, l_scl = decompose_trs(mat4_mul(parent_inv, compose_trs(pos, rot, scl)))
            positions.append(blender_pos_to_unity(l_pos))
            rotations.append(blender_quat_to_unity(l_rot))
            scales.append(blender_scale_to_unity(l_scl))
        else:
            if has_pos:
                positions.append(blender_pos_to_unity(cast(Vec3, evaluate("location", frame))))
            if has_rot:
                rotations.append(blender_quat_to_unity(_basis_rotation(obj, rot_channel, evaluate(rot_channel, frame))))
            if has_scale:
                scales.append(blender_scale_to_unity(cast(Vec3, evaluate("scale", frame))))

    def encode(samples: list[tuple[float, ...]]) -> _Channels:
        return grid.keys_group(list(zip(*samples, strict=True)), rate, start)

    return TransformTrack(
        "",
        position=cast(_VectorChannels, encode(list(positions))) if (write_all or has_pos) else None,
        rotation=cast(_QuaternionChannels, encode([_xyzw(quat) for quat in grid.align_quaternions(rotations)])) if (write_all or has_rot) else None,
        scale=cast(_VectorChannels, encode(list(scales))) if (write_all or has_scale) else None,
    )


def _uniform_rotation(matrix: Matrix) -> tuple[Matrix, float] | None:
    """Identify a proper rotation with positive uniform scale at Blender float precision."""
    linear = matrix.to_3x3()
    if not linear.determinant() > 1e-12:
        return None
    x, y, z = linear.col
    xx, yy, zz = x.length_squared, y.length_squared, z.length_squared
    largest, smallest = max(xx, yy, zz), min(xx, yy, zz)
    tolerance = 8e-7 * largest
    if (not isfinite(tolerance) or smallest <= 0.
            or largest - smallest > tolerance
            or max(abs(x.dot(y)), abs(x.dot(z)), abs(y.dot(z))) > tolerance):
        return None
    return linear, sqrt(xx)


def _orthogonal_quaternion(linear: Matrix, scale: float) -> Quat:
    w, x, y, z = linear.to_quaternion()
    (a, b, c), (d, e, f), (g, h, i) = linear
    # Refine the float32 seed in double precision. Shifting the quaternion
    # eigenproblem by the uniform scale cancels the three non-dominant terms
    # for a scaled rotation, so one step also corrects float32 matrix drift.
    wx, wy, wz = h - f, c - g, d - b
    xy, xz, yz = b + d, c + g, f + h
    trace = a + e + i
    q = quat_normalize(((scale + trace) * w + wx * x + wy * y + wz * z,
                        wx * w + (scale + a - e - i) * x + xy * y + xz * z,
                        wy * w + xy * x + (scale - a + e - i) * y + yz * z,
                        wz * w + xz * x + yz * y + (scale - a - e + i) * z))
    # Match the polar converter's quaternion hemisphere before curve alignment.
    diagonal = tuple(abs(value) for value in q[1:])
    component = 0 if abs(q[0]) > .5 else diagonal.index(max(diagonal)) + 1
    return cast(Quat, tuple(-v for v in q)) if q[component] < 0. else q


def _visual_trs(matrix: Matrix) -> tuple[Vec3, Quat, Vec3]:
    position = blender_pos_to_unity(tuple(matrix.translation))
    if (uniform := _uniform_rotation(matrix)) is not None:
        linear, scale = uniform
        return (position, blender_quat_to_unity(_orthogonal_quaternion(linear, scale)),
                blender_scale_to_unity(tuple(linear.to_scale())))
    rotation = mat3_polar_rotation(matrix)
    # The diagonal of RᵀM is the representable signed scale after removing shear.
    scale = tuple(sum(rotation[i][j] * matrix[i][j] for i in range(3)) for j in range(3))
    return position, blender_quat_to_unity(mat3_to_quat(rotation)), blender_scale_to_unity(scale)


def _visual_grid(
    curves: list[bpy.types.FCurve], scene: bpy.types.Scene, fps: float, rate: float, *,
    frame_range: tuple[float, float] | None = None,
) -> _ExportGrid:
    if frame_range is None:
        ranges = [fc.range() for fc in curves if fc.keyframe_points or fc.sampled_points]
        frame_range = ((min(a for a, _ in ranges), max(b for _, b in ranges)) if ranges else
                       (scene.frame_start, scene.frame_end))
    first, last = frame_range
    count = ceil((last - first) * rate / fps)
    ticks = (first + i * fps / rate for i in range(count))
    jumps = {b.co.x for fc in curves for a, b in pairwise(fc.keyframe_points)
             if first < b.co.x <= last and a.interpolation == 'CONSTANT' and a.co.y != b.co.y}
    frames = sorted({first, last, *jumps, *(t for t in ticks if t < last - 1e-8)})
    probes = [frame for a, b in pairwise(frames) for frame in (a, a + (b - a) / 3., b - (b - a) / 3.)]
    probes.append(last)
    main_len = len(probes)
    pre_jump_probe = {}
    for index, (a, b) in enumerate(pairwise(frames)):
        if b in jumps:
            pre_jump_probe[index] = len(probes)
            probes.append(_before_jump_frame(a, b))
    return _ExportGrid(frames, probes, jumps, pre_jump_probe, main_len)


def _sample_visual_export(
    clip: AnimClipIR, action: bpy.types.Action, armature: bpy.types.Object, rig: RigInfo, frame_start: float,
    include_armature_prefix: bool, include_transforms: bool, include_shapes: bool, *, exclude: set[str] | None = None,
    sample_human: Callable[[bpy.types.Object], None] | None = None,
    frame_range: tuple[float, float] | None = None,
) -> tuple[_ExportGrid, float]:
    """Sample all visual channels in one scene traversal and restore bindings before the playhead."""
    scene = bpy.context.scene
    fps = _action_rate(action, None)
    _validate_rate(fps)
    slot = find_action_slot(action, armature, 'OBJECT')
    bindings = {armature: slot}
    curves = _slot_fcurves(action, slot)
    range_curves = list(curves.values())
    shape_samples = {}
    for mesh in sorted(rig.meshes.values(), key=lambda obj: obj.name):
        keys = mesh.data.shape_keys
        if not keys:
            continue
        key_slot = find_action_slot(action, keys, 'KEY')
        bindings[keys] = key_slot
        authored = _slot_fcurves(action, key_slot)
        range_curves.extend(authored.values())
        if include_shapes:
            paths = _active_driver_paths(keys.animation_data, 'key_blocks[')
            strips = _active_nla_strips(keys.animation_data)
            if strips:
                paths.update(path for path, _ in authored)
                paths.update(path for path, _ in _nla_channels(strips))
            names = {block.name: [] for block in keys.key_blocks if block.path_from_id('value') in paths}
            if names:
                shape_samples[mesh] = names

    sample_range = frame_range
    if not IS_PRO and (action.use_frame_range or not range_curves):
        sample_range = tuple(action.frame_range)
    if frame_range is not None or not IS_PRO:
        ranges = [curve.range() for curve in range_curves if curve.keyframe_points or curve.sampled_points]
        default_start = (sample_range[0] if not IS_PRO and sample_range is not None else
                         min((bounds[0] for bounds in ranges), default=action.frame_range[0]))
        frame_start = float(action.get(_START, default_start))
    grid = _visual_grid(range_curves, scene, fps, clip.sample_rate, frame_range=sample_range)
    bones = [bone for bone in rig.bones.values() if include_transforms and (not exclude or bone.name not in exclude)]
    keyed_paths = {path for path, _ in curves.keys() | _nla_channels(_active_nla_strips(armature.animation_data))}
    keyed = {bone.name for bone in bones if any(armature.pose.bones[bone.name].path_from_id(prop) in keyed_paths
                                                for prop in _BONE_CHANNELS)}
    if sample_human:
        # Hybrid clips own only the extra Transform bindings authored alongside the muscles.
        bones = [bone for bone in bones if bone.name in keyed]
    rest = {bone.name: Matrix(pose_basis_to_local_transform(_IDENTITY, bone.rest_local, _parent_rest(rig, bone)))
            for bone in bones if bone.name not in keyed}
    active = set(keyed)
    samples = {bone.name: [] for bone in bones}
    root_samples = []
    with _visual_evaluation(scene, action, bindings, frame_range=frame_range):
        for sample_index, frame in enumerate(grid.probes):
            whole = floor(frame)
            scene.frame_set(whole, subframe=frame - whole)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            evaluated = armature.evaluated_get(depsgraph)
            if sample_human:
                sample_human(evaluated)
            elif include_transforms:
                root_samples.append(_visual_trs(evaluated.matrix_local))
            for bone in bones:
                pb = evaluated.pose.bones[bone.name]
                local = pb.parent.matrix.inverted_safe() @ pb.matrix if pb.parent else pb.matrix
                values = samples[bone.name]
                if bone.name not in active:
                    neutral = rest[bone.name]
                    if all(abs(local[i][j] - neutral[i][j]) < 1e-5 for i in range(3) for j in range(4)):
                        continue
                    active.add(bone.name)
                    values.extend([_visual_trs(neutral)] * sample_index)
                values.append(_visual_trs(local))
            for mesh, names in shape_samples.items():
                blocks = mesh.evaluated_get(depsgraph).data.shape_keys.key_blocks
                for name, values in names.items():
                    values.append(100. * blocks[name].value)

    def transform(path, trs):
        positions, rotations, scales = zip(*trs)
        xyzw = [_xyzw(q) for q in grid.align_quaternions(list(rotations))]
        return TransformTrack(path, position=grid.keys_group(zip(*positions), fps, frame_start),
                              rotation=grid.keys_group(zip(*xyzw), fps, frame_start),
                              scale=grid.keys_group(zip(*scales), fps, frame_start))

    if root_samples and (keyed_paths.intersection(_BONE_CHANNELS) or armature.constraints or
                         any(sample != root_samples[0] for sample in root_samples[1:])):
        clip.transform_tracks.append(transform('', root_samples))
    for bone in bones:
        if bone.name not in active:
            continue
        path = f'{rig.armature_name}/{bone.path}' if include_armature_prefix else bone.path
        clip.transform_tracks.append(transform(path, samples[bone.name]))
    if include_shapes:
        driven = {(mesh.name, f'blendShape.{name}') for mesh, names in shape_samples.items() for name in names}
        clip.float_tracks.extend(t for t in _export_blendshapes(rig, action, fps, frame_start) if (t.path, t.attribute) not in driven)
        for mesh, names in shape_samples.items():
            for name, values in names.items():
                clip.float_tracks.append(FloatTrack(mesh.name, f'blendShape.{name}', 137, grid.keys(values, fps, frame_start)))
    return grid, frame_start


def _warn_fcurve_export(armature: bpy.types.Object, action: bpy.types.Action,
                        warn: Callable[[str], None] | None) -> None:
    emit_warning = warn or logging.getLogger(__name__).warning
    if not IS_PRO and any(bone.constraints for bone in armature.pose.bones):
        emit_warning(Message('This armature has bone constraints. F-Curve export reads direct bone keyframes only.'))
    if action_has_multiple_layers(action):
        emit_warning(Message('Action has multiple layers; F-Curve export reads the primary layer. '
                             'Use Depsgraph mode to export combined layers.' if IS_PRO else
                             'Action has multiple layers. F-Curve export reads the primary layer.'))


def export_generic_clip(
    action: bpy.types.Action, armature_obj: bpy.types.Object, *, clip_type: ClipType = ClipType.GENERIC,
    sample_rate: float | None = None, frame_start: float = 1.0, include_armature_prefix: bool = True,
    include_extra_transforms: bool = True, include_blendshapes: bool = True, evaluation_mode: str = "AUTO",
    frame_range_mode: str = 'ACTION', warn: Callable[[str], None] | None = None,
) -> AnimClipIR:
    """Export a slotted Action's bone transforms and linked ShapeKeys to a Unity clip."""
    rate = _action_rate(action, sample_rate)
    _validate_settings(clip_type, rate)
    rig = inspect_armature(armature_obj)
    clip = AnimClipIR(action.name, clip_type, rate)
    frame_range = _resolve_export_frame_range(frame_range_mode, bpy.context.scene, warn)
    visual = _use_visual_export(evaluation_mode, armature_obj, rig, action)
    if not visual:
        _warn_fcurve_export(armature_obj, action, warn)
    if visual:
        _, frame_start = _sample_visual_export(clip, action, armature_obj, rig, frame_start, include_armature_prefix,
                                               include_extra_transforms, include_blendshapes, frame_range=frame_range)
        rate = _action_rate(action, None)
    elif include_extra_transforms:
        fcurves = _slot_fcurves(action, find_action_slot(action, armature_obj, 'OBJECT'))
        root_track = _export_object_transform(armature_obj, fcurves, rate, frame_start)
        bone_tracks = _export_extra_transforms(rig, armature_obj, fcurves, rate, frame_start, include_armature_prefix)
        clip.transform_tracks = [root_track, *bone_tracks] if root_track is not None else bone_tracks
    if include_blendshapes and not visual:
        clip.float_tracks = _export_blendshapes(rig, action, rate, frame_start)
    _restore_clip_metadata(action, clip, include_transforms=include_extra_transforms, include_blendshapes=include_blendshapes)
    clip = _crop_export(clip, frame_range, frame_start, rate, visual=visual)
    if any(not track.path for track in clip.transform_tracks):
        clip.has_generic_root_transform = True
    return clip


def _export_extra_transforms(
    rig: RigInfo, armature_obj: bpy.types.Object, fcurves: _FCurves, rate: float, frame_start: float,
    include_armature_prefix: bool, *, exclude: set[str] | None = None,
) -> list[TransformTrack]:
    tracks = []
    for bone in rig.bones.values():
        if exclude is not None and bone.name in exclude:
            continue
        path = f"{rig.armature_name}/{bone.path}" if include_armature_prefix else bone.path
        track = _export_transform(armature_obj.pose.bones[bone.name], bone, _parent_rest(rig, bone), fcurves,
                                  rate, frame_start, path)
        if track is not None:
            tracks.append(track)
    return tracks


def _export_blendshapes(rig: RigInfo, action: bpy.types.Action, rate: float, frame_start: float) -> list[FloatTrack]:
    tracks = []
    for mesh in sorted(rig.meshes.values(), key=lambda obj: obj.name):
        keys = mesh.data.shape_keys
        if keys is None:
            continue
        fcurves = _slot_fcurves(action, find_action_slot(action, keys, 'KEY'))
        for block in keys.key_blocks:
            if (curve := fcurves.get((block.path_from_id("value"), 0))) is not None:
                points = read_fcurve_bezier(curve)
                if points and all(point.interpolation in {"BEZIER", "LINEAR", "CONSTANT"} for point in points):
                    keyframes = blender_bezier_to_unity_keyframes(points, rate, frame_start, 0.01)
                else:
                    frames = _sample_frames(_curve_frames(curve))
                    keyframes = _linear_keys(frames, tuple(curve.evaluate(frame) * 100 for frame in frames), rate, frame_start)
                if keyframes:
                    tracks.append(FloatTrack(mesh.name, f"blendShape.{block.name}", 137, keyframes))
    return tracks
