# SPDX-License-Identifier: GPL-3.0-or-later
"""Generic and Legacy clips rooted at Blender objects, including camera frames."""

from __future__ import annotations

from dataclasses import replace
from math import floor

from mathutils import Quaternion

from ..core.codec.yaml_bindings import binding_key, float_clip_binding, is_activation_float_track
from ..core.ir import AnimClipIR, FloatTrack, TransformTrack
from ..core.math_utils import blender_local_trs_to_unity, quat_mul
from ..platform import edition_hooks
from ..platform.action_io import (
    action_has_multiple_layers,
    action_owns_binding,
    hierarchy_bindings,
    hierarchy_slot_paths,
    is_active_action,
    slot_channelbag,
)
from ..platform.rig_inspector import SUPPORTED_OBJECT_TYPES, inspect_anim_target
from .clip_metadata import (
    append_activation_tracks,
    BLENDSHAPE_TO_UNITY,
    get_skipped_sections,
    is_component_track,
    protected_components,
    restore_clip_metadata,
    set_skipped_sections,
    store_clip_metadata,
)
from .activation_tracks import export_activation_tracks, import_activation_tracks
from .options import ExportBuildContext
from .clip_switcher import import_action_bindings
from .curve_export import direct_frame_range, encode_curve, encode_scalar, visual_grid
from .curve_infinity import CLAMPED, shared_curve_infinity
from .track_codec import (
    OBJECT_DELTA_CHANNELS,
    basis_rotation,
    blendshape_export_path,
    blendshape_paths,
    export_blendshapes,
    export_object_transform,
    has_curve_modifiers,
    has_linear_transform,
    import_blendshapes,
    import_hierarchy_transforms,
    object_camera_axes,
    object_rotation_channels,
    polar_rotation_scale,
    shape_key_binding,
    shear_reporter,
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
    include_activation_tracks=False,
    unmatched_paths=None,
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
        if unmatched_paths is not None:
            unmatched_paths.update(track.path for track in unmatched)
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
        bridged_paths = import_activation_tracks(
            action, clip, root, rig, root_slot=slot, root_bag=slot_channelbag(action, slot),
            bindings=bindings, assign=assign, rate=rate, frame_start=frame_start,
            consumed_floats=consumed, transaction=rollback,
            include_activation_tracks=include_activation_tracks, scene=scene,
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
        protected = protected_components(replace(clip, opaque_sections=None), editable_activation_paths=bridged_paths)
        if protected:
            set_skipped_sections(action, dict.fromkeys((*get_skipped_sections(action, slot), *protected)), slot)
    return action


def _visual_objects(root, rig, bindings, curves, mode):
    result = {}
    for path, obj in rig.objects.items():
        drivers = active_driver_channels(obj.animation_data)
        paths = {name for name, _ in drivers.union(curves.get(obj, {}))}
        constrained = mode != "FCURVE" and any(not c.mute for c in obj.constraints)
        reparented = obj != root and obj.parent != rig.objects.get(rig.nodes[path].parent_path)
        visual = reparented or mode == "DEPSGRAPH" or not paths.isdisjoint(OBJECT_DELTA_CHANNELS)
        if mode == "AUTO":
            visual = visual or constrained or drivers or (obj.parent and obj.parent_type != "OBJECT") or (
                obj in bindings and (
                    action_has_multiple_layers(bindings[obj][0])
                    or edition_hooks.active_combine_strips(obj, bindings[obj][0])
                )
            )
        if not visual:
            continue
        properties = {
            "position": ("location", "delta_location"),
            "rotation": object_rotation_channels(obj),
            "scale": ("scale", "delta_scale"),
        }
        if reparented:
            # A skipped parent can animate any channel, independently of the child's keys or cycles.
            result[obj] = path, {field: [] for field in properties}, {}
            continue
        fields = {field: [] for field, names in properties.items() if constrained or paths.intersection(names)}
        if fields:
            # The root excludes its parent inverse. A translation alone shifts
            # keyed positions, while a linear inverse requires the full TRS.
            if (
                obj != root and obj.parent and obj.parent_type == "OBJECT"
                and has_linear_transform(obj.matrix_parent_inverse)
            ):
                fields = {field: [] for field in properties}
                coupled = (*properties["rotation"], *properties["scale"])
                properties["rotation"] = properties["scale"] = coupled
            cycles = {}
            for field in fields:
                group = [curve for (name, _), curve in curves.get(obj, {}).items() if name in properties[field]]
                if (infinity := shared_curve_infinity(group)) != CLAMPED:
                    cycles[field] = infinity, tuple(group[0].range())
            result[obj] = path, fields, cycles
    return result


def _hierarchy_matrix(evaluated, is_root, unity_parent):
    parent = evaluated.parent
    if parent and parent.type == "ARMATURE" and evaluated.parent_type == "BONE":
        bone = parent.pose.bones.get(evaluated.parent_bone)
        if bone is not None:
            return (parent.matrix_world @ bone.matrix).inverted_safe() @ evaluated.matrix_world
    if not is_root and parent != unity_parent:
        if unity_parent is None:
            return evaluated.matrix_world
        return unity_parent.matrix_world.inverted_safe() @ evaluated.matrix_world
    if not evaluated.parent or evaluated.parent_type != "OBJECT":
        return evaluated.matrix_local
    inverse = evaluated.matrix_parent_inverse
    if not evaluated.constraints and not evaluated.rigid_body:
        # matrix_local loses axes when the parent's animated scale crosses zero.
        basis = evaluated.matrix_basis
        return basis if is_root else inverse @ basis
    local = evaluated.matrix_local
    return inverse.inverted_safe() @ local if is_root else local


def _signed_scale(evaluated, matrix, is_root):
    channel, *delta = object_rotation_channels(evaluated)
    rotation = basis_rotation(evaluated, channel, tuple(getattr(evaluated, channel)))
    if delta:
        offset = basis_rotation(evaluated, channel, tuple(getattr(evaluated, delta[0])))
        rotation = quat_mul(offset, rotation)
    axes = Quaternion(rotation).to_matrix()
    if not is_root and evaluated.parent and evaluated.parent_type == "OBJECT":
        # Only the child's inverse belongs to the clip. A half turn can look
        # like two scale sign changes, even when the resulting matrix is diagonal.
        inherited = axes.transposed() @ evaluated.matrix_parent_inverse.to_3x3() @ axes
        if any(inherited[i][i] < 0 for i in range(3)):
            return None
    local = axes.transposed() @ matrix.to_3x3()
    if all(abs(local[i][j]) <= 1e-5 * max(1, abs(local[j][j])) for i in range(3) for j in range(3) if i != j):
        return rotation, tuple(local[i][i] for i in range(3))
    return None


def _sample_hierarchy(
    clip, root, rig, bindings, curves, objects, shapes, scene, start, fps, frame_range,
    preserve_imported_paths, original_paths, on_shear,
):
    grid = visual_grid(
        [curve for group in curves.values() for curve in group.values()],
        scene,
        fps,
        clip.sample_rate,
        start=start,
        cycle_bounds=(t for _, _, cycles in objects.values() for _, bounds in cycles.values() for t in bounds),
        frame_range=frame_range,
    )
    # Keep earlier rotation probes in case a later sample requires a compensating rotation.
    rotations = {obj: [] for obj, (_, fields, _) in objects.items() if "scale" in fields and "rotation" not in fields}
    with visual_evaluation(scene, root, bindings) as depsgraph:
        for frame in grid.probes:
            whole = floor(frame)
            scene.frame_set(whole, subframe=frame - whole)
            for obj, (path, channels, _) in objects.items():
                evaluated = obj.evaluated_get(depsgraph)
                parent = rig.objects.get(rig.nodes[path].parent_path)
                parent_eval = parent.evaluated_get(depsgraph) if parent is not None else None
                matrix = _hierarchy_matrix(evaluated, obj == root, parent_eval)
                if obj in rotations and (signed := _signed_scale(evaluated, matrix, obj == root)):
                    quat, scale = signed
                else:
                    if obj in rotations:
                        channels["rotation"] = rotations.pop(obj)
                    quat, scale = polar_rotation_scale(
                        matrix, evaluated.scale * evaluated.delta_scale, on_shear=on_shear,
                    )
                sample = blender_local_trs_to_unity(
                    tuple(matrix.translation), quat, scale, **object_camera_axes(obj, root)
                )
                if obj in rotations:
                    rotations[obj].append(sample[1])
                for field, value in zip(("position", "rotation", "scale"), sample, strict=True):
                    if field in channels:
                        channels[field].append(value)
            for mesh, names in shapes.items():
                blocks = mesh.evaluated_get(depsgraph).data.shape_keys.key_blocks
                for name, values in names.items():
                    values.append(blocks[name].value * BLENDSHAPE_TO_UNITY)
    for path, channels, cycles in objects.values():
        track = TransformTrack(path)
        for field, values in channels.items():
            field_grid = grid
            if frame_range is None and field in cycles:
                infinity, bounds = cycles[field]
                field_grid, indices = grid.visual_subrange(*bounds)
                values = [values[index] for index in indices]
                track.section_meta[field] = (*infinity, track.rotation_order)
            setattr(track, field, encode_curve(field_grid, values, fps, start, quaternion=field == "rotation"))
        clip.transform_tracks.append(track)
    for mesh, samples in shapes.items():
        keys = mesh.data.shape_keys
        paths = blendshape_paths(*bindings[keys])
        for name, values in samples.items():
            source = blendshape_export_path(
                rig, mesh, paths.get(keys.key_blocks[name].path_from_id("value")), preserve_imported_paths, original_paths,
            )
            clip.float_tracks.append(
                FloatTrack(source, f"blendShape.{name}", 137, encode_scalar(grid, values, fps, start))
            )


def hierarchy_export_channels(
    action, root, rig, slot, evaluation_mode, include_extra_transforms, include_blendshapes, include_live_shapekeys,
):
    """Resolve bindings and visual channels without evaluating or rebinding the scene."""
    if evaluation_mode not in {"AUTO", "FCURVE", "DEPSGRAPH"}:
        raise ValueError(f"Unknown export evaluation mode {evaluation_mode!r}")
    active = is_active_action(root, action, slot)
    bindings = hierarchy_bindings(action, rig.objects, slot, include_live=active)
    curves = {obj: slot_fcurves(*binding) for obj, binding in bindings.items()}
    objects = _visual_objects(root, rig, bindings, curves, evaluation_mode) if include_extra_transforms else {}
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
    return active, bindings, curves, objects, shapes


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
    preserve_imported_paths=False,
    evaluation_mode,
    visual_frame_range,
    scene,
    context: ExportBuildContext | None = None,
    warn=None,
    include_activation_tracks=False,
):
    """Collect relative transforms and Shape Keys across the selected clip and live child bindings."""
    clip = AnimClipIR(action.name, clip_type, rate)
    on_shear = shear_reporter(clip, warn)
    active, bindings, curves, objects, shapes = hierarchy_export_channels(
        action, root, rig, slot, evaluation_mode, include_extra_transforms, include_blendshapes, include_live_shapekeys,
    )
    original_paths = hierarchy_slot_paths(action, bindings)
    if objects or shapes:
        _sample_hierarchy(
            clip, root, rig, bindings, curves, objects, shapes, scene, frame_start, fps, visual_frame_range,
            preserve_imported_paths, original_paths, on_shear,
        )
    if include_extra_transforms:
        for path, obj in rig.objects.items():
            if obj not in bindings or obj in objects:
                continue
            bounds = direct_frame_range(*bindings[obj], scene, visual_frame_range)
            track = export_object_transform(
                obj,
                curves[obj],
                fps,
                frame_start,
                is_active=is_active_action(obj, *bindings[obj]),
                hierarchy_root=root,
                sample_rate=rate,
                on_shear=on_shear,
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
                fps,
                frame_start,
                sampled_shapes=shapes,
                preserve_imported_paths=preserve_imported_paths,
                original_paths=original_paths,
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
        rig=rig,
        hierarchy_bindings=bindings,
        preserve_imported_paths=preserve_imported_paths,
        include_transforms=include_extra_transforms,
        include_blendshapes=include_blendshapes,
        context=context,
    )
    activation, editable, blockers = export_activation_tracks(
        action, root, rig, slot, rate=fps, frame_start=frame_start,
        include_activation_tracks=include_activation_tracks, scene=scene,
    )
    append_activation_tracks(action, slot, clip, activation)
    if context is not None:
        context.bridged_activation_paths.update(editable)
        for blocker in blockers:
            context.add_blocker(blocker)
    bridged = context.bridged_activation_paths if context is not None else editable
    def is_bridged_activation(track):
        return is_activation_float_track(track) and track.path in bridged

    omitted = {binding_key(float_clip_binding(track)) for track in clip.float_tracks if is_component_track(track) and not is_bridged_activation(track)}
    clip.bindings = tuple(binding for binding in clip.bindings if binding_key(binding) not in omitted)
    clip.float_tracks = [track for track in clip.float_tracks if not is_component_track(track) or is_bridged_activation(track)]
    if context is not None:
        context.passthrough_sections = [
            (track, field)
            for track, field in context.passthrough_sections
            if not isinstance(track, FloatTrack)
            or not is_component_track(track)
            or is_bridged_activation(track)
        ]
    if any(not track.path for track in clip.transform_tracks):
        clip.has_generic_root_transform = True
    return clip
