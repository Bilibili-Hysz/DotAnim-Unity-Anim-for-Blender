# SPDX-License-Identifier: GPL-3.0-or-later
"""Generic and Legacy clips rooted at Blender objects, including camera frames."""

from __future__ import annotations

from math import floor

from ..core.codec.yaml_bindings import binding_key, float_clip_binding
from ..core.ir import AnimClipIR, FloatTrack, TransformTrack
from ..core.math_utils import blender_local_trs_to_unity
from ..platform.action_io import (
    action_has_multiple_layers,
    action_owns_binding,
    hierarchy_bindings,
    is_active_action,
    missing_hierarchy_paths,
)
from ..platform.rig_inspector import SUPPORTED_OBJECT_TYPES, inspect_anim_target
from .clip_metadata import (
    BLENDSHAPE_TO_UNITY,
    is_component_track,
    protected_components,
    restore_clip_metadata,
    set_skipped_sections,
    store_clip_metadata,
)
from .clip_switcher import import_action_bindings
from .curve_export import direct_frame_range, encode_curve, encode_scalar, visual_grid
from .track_codec import (
    OBJECT_DELTA_CHANNELS,
    export_blendshapes,
    export_object_transform,
    has_curve_modifiers,
    import_blendshapes,
    import_hierarchy_transforms,
    object_camera_axes,
    object_rotation_channels,
    shape_key_binding,
)
from .visual_binding import active_driver_channels, slot_fcurves, visual_evaluation


__all__ = ["SUPPORTED_OBJECT_TYPES", "import_hierarchy_clip", "export_hierarchy_clip"]


def import_hierarchy_clip(
    clip,
    root,
    *,
    rate,
    frame_start,
    action_name,
    assign,
    rotation_mode,
    dense_rate,
    exact_source,
    linear_samples,
    transaction,
    scene,
):
    """Create transactional OBJECT and KEY bindings in a single logical clip."""
    rig = inspect_anim_target(root, scene=scene)
    previous = root.animation_data.action if root.animation_data else None
    with import_action_bindings(action_name or clip.name, root, transaction) as (action, bindings, rollback):
        consumed = set()
        unmatched = []
        slot = import_hierarchy_transforms(
            clip,
            root,
            rig,
            action,
            bindings,
            rollback,
            rate,
            frame_start,
            consumed,
            unmatched,
            assign=assign,
            rotation_mode=rotation_mode,
            dense_rate=dense_rate,
            exact_source=exact_source,
            linear_samples=linear_samples,
        )
        if assign and previous:
            for obj in rig.objects.values():
                if obj not in bindings and action_owns_binding(previous, obj):
                    bindings[obj] = None
        import_blendshapes(
            clip,
            rig,
            action,
            rate,
            frame_start,
            bindings if assign else None,
            rollback,
            armature=root,
            scene=scene,
            outgoing_action=previous,
            consumed_floats=consumed,
            dense_rate=dense_rate,
        )
        store_clip_metadata(
            action,
            clip,
            slot=slot,
            rate=rate,
            frame_start=frame_start,
            exclude_float_ids=consumed,
            passthrough_transforms=unmatched,
        )
        # Keep component data in passthrough metadata only. A separate transform copy must disclose omissions.
        protected = protected_components(clip)
        if protected:
            set_skipped_sections(action, dict.fromkeys((*clip.overwrite_blockers, *protected)), slot)
    return action


def _visual_objects(rig, curves, mode):
    result = {}
    for path, obj in rig.objects.items():
        drivers = active_driver_channels(obj.animation_data)
        paths = {name for name, _ in drivers.union(curves.get(obj, {}))}
        fields = set()
        if paths.intersection({"location", "delta_location"}):
            fields.add("position")
        if paths.intersection(object_rotation_channels(obj)):
            fields.add("rotation")
        if paths.intersection({"scale", "delta_scale"}):
            fields.add("scale")
        constrained = mode != "FCURVE" and any(not c.mute for c in obj.constraints)
        if constrained:
            fields.update(("position", "rotation", "scale"))
        if fields:
            result[obj] = (path, {field: [] for field in sorted(fields)})
    return result


def _sample_hierarchy(clip, root, rig, bindings, curves, objects, shapes, scene, start, fps, frame_range):
    grid = visual_grid(
        [curve for group in curves.values() for curve in group.values()],
        scene,
        fps,
        clip.sample_rate,
        start=start,
        frame_range=frame_range,
    )
    with visual_evaluation(scene, root, bindings) as depsgraph:
        for frame in grid.probes:
            whole = floor(frame)
            scene.frame_set(whole, subframe=frame - whole)
            for obj, (_, channels) in objects.items():
                evaluated = obj.evaluated_get(depsgraph)
                matrix = evaluated.matrix_local
                if obj == root and obj.parent and obj.parent_type == "OBJECT":
                    matrix = evaluated.matrix_parent_inverse.inverted() @ matrix
                pos, quat, scale = matrix.decompose()
                sample = blender_local_trs_to_unity(
                    tuple(pos), tuple(quat), tuple(scale), **object_camera_axes(obj, root)
                )
                for field, value in zip(("position", "rotation", "scale"), sample, strict=True):
                    if field in channels:
                        channels[field].append(value)
            for mesh, names in shapes.items():
                blocks = mesh.evaluated_get(depsgraph).data.shape_keys.key_blocks
                for name, values in names.items():
                    values.append(blocks[name].value * BLENDSHAPE_TO_UNITY)
    for path, channels in objects.values():
        track = TransformTrack(path)
        for field, values in channels.items():
            setattr(track, field, encode_curve(grid, values, fps, start, quaternion=field == "rotation"))
        clip.transform_tracks.append(track)
    for path, mesh in rig.objects.items():
        for name, values in shapes.get(mesh, {}).items():
            clip.float_tracks.append(
                FloatTrack(path, f"blendShape.{name}", 137, encode_scalar(grid, values, fps, start))
            )


def export_hierarchy_clip(
    action,
    root,
    rig,
    slot,
    *,
    clip_type,
    rate,
    fps,
    frame_start,
    include_extra_transforms,
    include_blendshapes,
    include_live_shapekeys,
    evaluation_mode,
    visual_frame_range,
    scene,
):
    """Collect relative transforms and Shape Keys across the selected clip and live child bindings."""
    if evaluation_mode not in {"AUTO", "FCURVE", "DEPSGRAPH"}:
        raise ValueError(f"Unknown export evaluation mode {evaluation_mode!r}")
    clip = AnimClipIR(action.name, clip_type, rate)
    active = is_active_action(root, action, slot)
    bindings = hierarchy_bindings(action, rig.objects, slot, include_live=active)
    missing = missing_hierarchy_paths(action, bindings)
    if missing:
        clip.unsupported_sections = tuple(f"Missing object: {path}" for path in missing)
    curves = {obj: slot_fcurves(*binding) for obj, binding in bindings.items()}
    visual = evaluation_mode == "DEPSGRAPH"
    for obj in rig.objects.values():
        group = curves.get(obj, {})
        if any(path in OBJECT_DELTA_CHANNELS for path, _ in group):
            visual = True
        if evaluation_mode == "AUTO" and (
            obj.constraints
            or active_driver_channels(obj.animation_data)
            or (obj.parent and obj.parent_type != "OBJECT")
            or (obj in bindings and action_has_multiple_layers(bindings[obj][0]))
        ):
            visual = True
    shapes = {}
    if include_blendshapes:
        for mesh in rig.meshes.values():
            keys = mesh.data.shape_keys
            if keys is None or keys in bindings:
                continue
            binding = shape_key_binding(action, keys, is_active=active and include_live_shapekeys)
            bindings[keys] = binding
            curves[keys] = slot_fcurves(*binding)
            if evaluation_mode != "FCURVE":
                paths = {p for p, _ in active_driver_channels(keys.animation_data)} if include_live_shapekeys else set()
                paths.update(c.data_path for c in curves[keys].values() if has_curve_modifiers(c))
                if names := {block.name: [] for block in keys.key_blocks if block.path_from_id("value") in paths}:
                    shapes[mesh] = names
                    visual = True
    if visual:
        objects = _visual_objects(rig, curves, evaluation_mode) if include_extra_transforms else {}
        if objects or shapes:
            _sample_hierarchy(
                clip, root, rig, bindings, curves, objects, shapes, scene, frame_start, fps, visual_frame_range
            )
    elif include_extra_transforms:
        for path, obj in rig.objects.items():
            if obj not in bindings:
                continue
            bounds = direct_frame_range(*bindings[obj], scene, visual_frame_range)
            track = export_object_transform(
                obj,
                curves[obj],
                rate,
                frame_start,
                hierarchy_root=root,
                frame_range=bounds,
                sample_cycles=visual_frame_range is not None,
            )
            if track is not None:
                track.path = path
                clip.transform_tracks.append(track)
    if include_blendshapes:
        clip.float_tracks.extend(
            export_blendshapes(
                rig,
                action,
                rate,
                frame_start,
                sampled_shapes=shapes,
                is_active=active,
                include_live_shapekeys=include_live_shapekeys,
                sample_cycles=visual_frame_range is not None,
                modifier_frame_range=direct_frame_range(action, slot, scene, visual_frame_range),
            )
        )
    restore_clip_metadata(
        action,
        clip,
        slot=slot,
        include_transforms=include_extra_transforms,
        include_blendshapes=include_blendshapes,
    )
    omitted = {binding_key(float_clip_binding(track)) for track in clip.float_tracks if is_component_track(track)}
    clip.bindings = tuple(binding for binding in clip.bindings if binding_key(binding) not in omitted)
    clip.float_tracks = [track for track in clip.float_tracks if not is_component_track(track)]
    clip.passthrough_sections = [
        (track, field)
        for track, field in clip.passthrough_sections
        if not isinstance(track, FloatTrack) or not is_component_track(track)
    ]
    if any(not track.path for track in clip.transform_tracks):
        clip.has_generic_root_transform = True
    return clip
