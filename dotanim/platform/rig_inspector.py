# SPDX-License-Identifier: GPL-3.0-or-later
"""Inspect Blender armatures and resolve Unity animation bindings."""

from __future__ import annotations

from array import array
from collections import defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from math import isfinite
import re
from typing import cast
import warnings

import bpy
from mathutils import Matrix, Vector

from ..core.codec.yaml_bindings import is_blendshape_float_track
from ..core.hierarchy import HierarchyNode, build_hierarchy_index, normalize_unity_path, resolve_hierarchy_node
from ..core.ir import AnimClipIR
from ..core.math_utils import Mat4
from .blend_schema import UNITY_NAME_KEY
from .i18n_catalog import CONTEXT

SUPPORTED_OBJECT_TYPES = frozenset({"ARMATURE", "EMPTY", "MESH", "CAMERA", "LIGHT"})


def has_explicit_unity_name(obj_or_bone) -> bool:
    return isinstance(obj_or_bone.get(UNITY_NAME_KEY), str)


def object_unity_name(obj) -> str:
    name = obj.get(UNITY_NAME_KEY)
    return name if isinstance(name, str) else obj.name


def bone_unity_name(bone) -> str:
    return object_unity_name(bone) or bone.name


def mesh_unity_name(mesh) -> str:
    return object_unity_name(mesh) or mesh.name


def sibling_unity_names(siblings, *, resolved=None) -> dict[str, str]:
    """Fall back together for copied overrides, including collisions with the fallback names."""
    names = {item.name: object_unity_name(item) or item.name for item in siblings}
    if resolved:
        names.update((name, resolved[name]) for name in names if name in resolved)
    by_segment = defaultdict(list)
    for name, segment in names.items():
        by_segment[segment].append(name)
    pending = [seg for seg, group in by_segment.items() if len(group) > 1]
    if pending:
        warnings.warn(f"Duplicate Unity names {pending!r}, using Blender names for siblings", UserWarning, stacklevel=2)
    while pending:
        for name in by_segment.pop(pending.pop(), ()):
            names[name] = name
            if name in by_segment:
                pending.append(name)
    return names


def save_pose_matrices(
    rows: bpy.types.bpy_prop_collection,
    bones: Iterable[bpy.types.Bone | bpy.types.PoseBone],
    attribute: str,
) -> None:
    """Copy pose matrices into an RNA snapshot collection."""
    rows.clear()
    for bone in bones:
        item = rows.add()
        item.name = bone.name
        item.matrix = tuple(value for row in getattr(bone, attribute) for value in row)


@dataclass(slots=True)
class BoneInfo:
    """A bone's hierarchy path, armature-space rest matrix, and deform flag."""

    name: str
    parent_name: str | None
    path: str
    rest_local: Mat4
    use_deform: bool = True


@dataclass(slots=True)
class _BonePaths:
    by_path: dict[str, str]
    parents: dict[str, str | None]
    aliases: tuple[tuple[str, ...], ...]
    armature_names: tuple[str, ...]
    leaves: dict[str, str | None] = field(init=False, default_factory=dict)
    parent_leaves: dict[str, str] = field(init=False, default_factory=dict)
    prefixes: set[str] = field(init=False)

    def __post_init__(self):
        self.prefixes = set(self.armature_names)
        for group in self.aliases:
            self.prefixes.update(group)
        for path, name in self.by_path.items():
            prefix, _, leaf = path.rpartition("/")
            self.leaves[leaf] = None if leaf in self.leaves else name
            self.parent_leaves[name] = prefix.rsplit("/", 1)[-1]

    def exact(self, path: str) -> str | None:
        if not path:
            return None
        if exact := self.by_path.get(path):
            return exact
        # Each suffix of the ancestor chain can start a path. A synthetic wrapper
        # consumes either its Blender name or zero segments.
        remaining = {path}
        for group in self.aliases:
            following = {path}
            if "" in group:
                following.update(remaining)
            for candidate in remaining:
                prefix, _, relative = candidate.partition("/")
                if prefix in group:
                    following.add(relative)
            remaining = following
        for relative in sorted(remaining, key=len):
            if name := self.by_path.get(relative):
                return name
        prefix, _, relative = path.partition("/")
        if prefix in self.armature_names:
            return self.by_path.get(relative)
        return None

    def resolve(self, path: str) -> str | None:
        if exact := self.exact(path):
            return exact
        candidate = path.partition("/")[2]
        while "/" in candidate:
            if name := self.by_path.get(candidate):
                return name
            candidate = candidate.partition("/")[2]
        prefix, _, leaf = path.rpartition("/")
        name = self.leaves.get(leaf)
        if name is None:
            return None
        parent = prefix.rsplit("/", 1)[-1]
        actual = self.parents[name]
        if actual and parent and parent != actual and parent not in self.prefixes:
            if parent != self.parent_leaves[name] and (parent in self.parents or parent in self.leaves):
                return None
        return name


@dataclass(slots=True)
class RigInfo:
    """Binding lookup tables for an armature and its associated meshes."""

    armature_name: str
    bones: dict[str, BoneInfo]
    path_to_bone: dict[str, str]
    meshes: dict[str, bpy.types.Object]
    humanoid_basis: Matrix | None = None
    objects: dict[str, bpy.types.Object] = field(default_factory=dict)
    nodes: dict[str, HierarchyNode] = field(default_factory=dict)
    leaves: dict[str, HierarchyNode | None] = field(default_factory=dict)
    ancestor_names: tuple[str, ...] = ()
    unity_armature_name: str | None = None
    ancestor_aliases: tuple[tuple[str, ...], ...] = ()
    mesh_paths: dict[str, str] = field(init=False)
    descendant_bones: list[_BonePaths] = field(default_factory=list)
    bone_index: _BonePaths = field(init=False)

    def __post_init__(self):
        if self.unity_armature_name is None:
            self.unity_armature_name = self.armature_name
        self.mesh_paths = _armature_mesh_paths(self)
        self.bone_index = _BonePaths(
            self.path_to_bone, {name: bone.parent_name for name, bone in self.bones.items()},
            self.ancestor_aliases or tuple((name,) for name in self.ancestor_names),
            (self.armature_name, self.unity_armature_name, "Armature"),
        )

    def object_path(self, path: str, *, transform: bool = False) -> str | None:
        node = resolve_hierarchy_node(path, self.nodes, self.leaves)
        if node is None:
            return None
        if transform and self.descendant_bones:
            normalized = normalize_unity_path(path)
            if ("/" in normalized and normalized not in self.nodes
                    and any(index.resolve(normalized) for index in self.descendant_bones)):
                return None
        return node.path

    @property
    def humanoid_unit_scale(self) -> float:
        return self.humanoid_basis.col[0].length if self.humanoid_basis is not None else 1.0


def bone_export_path(rig: RigInfo, bone: BoneInfo | str, include_armature_prefix: bool) -> str:
    if isinstance(bone, str):
        bone = rig.bones[bone]
    if include_armature_prefix and rig.unity_armature_name:
        return f"{rig.unity_armature_name}/{bone.path}"
    return bone.path


def _humanoid_basis(world: Matrix) -> Matrix | None:
    """Freeze the origin-free object basis, retaining local space for unsupported affine transforms."""
    linear = world.to_3x3()
    if linear.is_identity or not linear.determinant() > 0.0:
        return None
    first, second, third = linear.col
    lengths = (first.length_squared, second.length_squared, third.length_squared)
    tolerance = 1e-6 * max(lengths)
    if not isfinite(tolerance) or min(lengths) <= 0.0 or max(lengths) - min(lengths) > tolerance:
        return None
    if max(abs(first.dot(second)), abs(second.dot(third)), abs(third.dot(first))) > tolerance:
        return None
    return linear.to_4x4()


def _armature_parents(obj: bpy.types.Object) -> Iterable[bpy.types.Object]:
    parent = obj.parent
    while parent is not None:
        if parent.type == "ARMATURE":
            yield parent
        parent = parent.parent


def mesh_armatures(obj: bpy.types.Object) -> set[bpy.types.Object]:
    """Read the mesh's armature modifiers and parent chain."""
    rigs = {mod.object for mod in obj.modifiers if mod.type == "ARMATURE" and mod.object is not None}
    rigs.update(_armature_parents(obj))
    return rigs


def _bone_parent_path(obj, armature_paths):
    parent = obj.parent
    if parent is None or obj.parent_type != "BONE" or parent.type != "ARMATURE":
        return ""
    if parent.name not in armature_paths:
        armature_paths[parent.name] = bone_unity_paths(parent.data.bones)
    return armature_paths[parent.name].get(obj.parent_bone, "")


def _armature_mesh_paths(rig: RigInfo) -> dict[str, str]:
    """Resolve segments once per sibling group, including ancestors of external skins."""
    siblings = defaultdict(dict)
    chains = {}
    armature_paths = {}
    for mesh in rig.meshes.values():
        chain = []
        current = mesh
        while current is not None and current.name != rig.armature_name:
            parent = current.parent
            bone = _bone_parent_path(current, armature_paths)
            parent_name = parent.name if parent is not None and parent.name != rig.armature_name else None
            siblings[parent_name, bone][current.name] = current
            chain.append((bone, current.name))
            current = parent
        chains[mesh.name] = chain
    segments = {}
    for group in siblings.values():
        segments.update(sibling_unity_names(group.values()))
    paths = {}
    for name, chain in chains.items():
        parts = (part for bone, item in reversed(chain) for part in (bone, segments[item]) if part)
        paths[name] = normalize_unity_path("/".join(parts))
    return paths


def _hierarchy_children(obj, rig, scene, armature_paths):
    """Promote synthetic wrappers' children before disambiguating siblings."""
    children = defaultdict(list)
    pending = list(obj.children)
    for child in pending:
        if scene.objects.get(child.name) != child:
            continue
        if child.type == "ARMATURE":
            paths = bone_unity_paths(child.data.bones)
            armature_paths[child.name] = paths
            rig.descendant_bones.append(_BonePaths(
                {paths[bone.name]: bone.name for bone in child.data.bones if bone.length > 0},
                {bone.name: bone.parent.name if bone.parent else None for bone in child.data.bones},
                _ancestor_aliases(child), (child.name, object_unity_name(child), "Armature"),
            ))
            if not object_unity_name(child):
                pending.extend(child.children)
                continue
        children[_bone_parent_path(child, armature_paths)].append(child)
    return children


def inspect_anim_target(root: bpy.types.Object, *, scene: bpy.types.Scene | None = None) -> RigInfo:
    """Collect scene-linked objects in parent-first order relative to the selected root."""
    if root.type == "ARMATURE":
        return inspect_armature(root, scene=scene)
    if root.type not in SUPPORTED_OBJECT_TYPES:
        raise ValueError("Select an animation target")
    scene = scene or bpy.context.scene
    rig = RigInfo(root.name, {}, {}, {}, unity_armature_name=object_unity_name(root))
    nodes = []
    armature_paths = {}
    pending = [(root, "", None)]
    while pending:
        obj, path, parent_path = pending.pop()
        if scene.objects.get(obj.name) != obj:
            continue
        rig.objects[path] = obj
        is_mesh = obj.type == "MESH"
        if is_mesh:
            rig.meshes[obj.name] = obj
            rig.mesh_paths[obj.name] = path
        nodes.append(HierarchyNode(
            path.rsplit("/", 1)[-1] or object_unity_name(obj) or obj.name, path, parent_path,
            obj.type == "CAMERA", is_mesh, is_mesh and obj.data.shape_keys is not None,
        ))
        for bone, children in _hierarchy_children(obj, rig, scene, armature_paths).items():
            prefix = normalize_unity_path(f"{path}/{bone}")
            segments = sibling_unity_names(children)
            for child in reversed(children):
                segment = segments[child.name]
                pending.append((child, f"{prefix}/{segment}" if prefix else segment, prefix))
    rig.nodes, rig.leaves = build_hierarchy_index(nodes)
    if "" not in rig.objects:
        raise ValueError("Select an animation target")
    return rig


def shared_shape_keys(keys, armature, scene) -> set[bpy.types.Key]:
    """Find read-only ShapeKeys and those used outside this rig or scene."""
    scene = scene if scene is not None else getattr(bpy.context, "scene", None)
    if not keys:
        return set()
    read_only = {key for key in keys if not getattr(key, "is_editable", key.library is None)}

    def outside_target(obj):
        if armature.type == "ARMATURE":
            return mesh_armatures(obj) != {armature}
        while obj is not None and obj != armature:
            obj = obj.parent
        return obj is None

    return read_only | {
        key
        for obj in bpy.data.objects
        if obj.type == "MESH"
        and (key := obj.data.shape_keys) in keys
        and (obj.users_scene != (scene,) or outside_target(obj))
    }


def bone_hierarchy_path(bone: bpy.types.Bone | bpy.types.EditBone) -> str:
    return "/".join(bone_unity_name(item) for item in (*reversed(bone.parent_recursive), bone))


def ancestor_unity_prefix(obj: bpy.types.Object) -> str:
    names = []
    while obj is not None:
        if name := object_unity_name(obj):
            names.append(name)
        obj = obj.parent
    return normalize_unity_path("/".join(reversed(names)))


def _ancestor_aliases(current):
    chain = []
    while current is not None:
        chain.append(tuple(dict.fromkeys((current.name, object_unity_name(current)))))
        current = current.parent
    return tuple(reversed(chain))


def bone_unity_paths(bones) -> dict[str, str]:
    """Resolve sibling collisions identically for Bone and EditBone collections."""
    siblings = defaultdict(list)
    for bone in bones:
        siblings[bone.parent.name if bone.parent else None].append(bone)
    segments = {}
    for group in siblings.values():
        segments.update(sibling_unity_names(group))
    return {bone.name: "/".join(segments[b.name] for b in (*reversed(bone.parent_recursive), bone))
            for bone in bones}


def inspect_armature(armature_obj: bpy.types.Object, *, scene: bpy.types.Scene | None = None) -> RigInfo:
    """Collect bone rest matrices, hierarchy paths, and linked meshes."""
    if armature_obj.type != "ARMATURE":
        raise ValueError("Expected an armature object")

    chain = _ancestor_aliases(armature_obj)
    paths = bone_unity_paths(armature_obj.data.bones)
    bones = {}
    for bone in armature_obj.data.bones:
        if bone.length <= 0.0:
            continue
        parent = next((parent for parent in bone.parent_recursive if parent.length > 0.0), None)
        path = paths[bone.name]
        rest = cast(Mat4, tuple(tuple(row) for row in bone.matrix_local))
        bones[bone.name] = BoneInfo(bone.name, parent.name if parent else None, path, rest, use_deform=bone.use_deform)

    scene = scene if scene is not None else getattr(bpy.context, "scene", None)
    meshes = {}
    for obj in scene.objects if scene is not None else ():
        if obj.type == "MESH" and armature_obj in mesh_armatures(obj):
            meshes[obj.name] = obj
    return RigInfo(
        armature_obj.name,
        bones,
        {bone.path: bone.name for bone in bones.values()},
        meshes,
        humanoid_basis=_humanoid_basis(armature_obj.matrix_world),
        ancestor_names=tuple(dict.fromkeys(name for aliases in chain for name in aliases if name)),
        unity_armature_name=object_unity_name(armature_obj),
        ancestor_aliases=chain,
    )


def _ground_meshes(rig_info: RigInfo, armature_obj: bpy.types.Object) -> list[bpy.types.Object]:
    skinned = []
    parented = []
    for mesh in rig_info.meshes.values():
        if not mesh.data.vertices or not mesh.visible_get():
            continue
        active = [mod for mod in mesh.modifiers if mod.type == "ARMATURE" and mod.show_viewport and mod.object]
        if any(mod.object == armature_obj and mod.use_vertex_groups for mod in active):
            skinned.append(mesh)
        elif not active and armature_obj in _armature_parents(mesh):
            # With all skins off, visible parented geometry still supplies the rest minimum.
            parented.append(mesh)
    return skinned or parented


def _ground_box_above(mesh, matrix, up, lowest, coordinates):
    # Bound each transformed component separately. Taking its extreme in the
    # up direction is conservative even with float32 cancellation in dot().
    box = tuple(tuple(point) for point in mesh.bound_box)
    corners = [matrix @ Vector(point) for point in box]
    if up is None:
        lower = min(point.z for point in corners)
    else:
        extreme = Vector(tuple(
            (min if weight >= 0 else max)(axis) for weight, axis in zip(up, zip(*corners), strict=True)
        ))
        lower = up.dot(extreme)
    if not lower >= lowest:
        return False
    # Object bounds may describe evaluated geometry or lag rest-mesh edits.
    for index, axis in enumerate(zip(*box)):
        values = coordinates[index::3]
        if min(values) < min(axis) or max(values) > max(axis):
            return False
    return True


def _ground_heights(coordinates, matrix, up):
    if up is None and tuple(matrix[2]) == (0.0, 0.0, 1.0, 0.0):
        return coordinates[2::3]
    # Retain mathutils' rounding at both the affine transform and projection.
    values = iter(coordinates)
    points = (matrix @ Vector(xyz) for xyz in zip(values, values, values, strict=True))
    if up is None:
        return (point.z for point in points)
    return map(up.dot, points)


def estimate_rig_ground_y_unity(
    rig_info: RigInfo,
    armature_obj: bpy.types.Object,
    *,
    up_axis_blender: tuple[float, float, float] = (0.0, 0.0, 1.0),
    foot_bones: Collection[str] = (),
) -> float | None:
    """Prefer foot-weighted rest vertices, falling back to the whole rig's minimum height."""
    world = armature_obj.matrix_world
    to_rig = Matrix.Translation(-world.translation) if rig_info.humanoid_basis is not None else world.inverted_safe()
    up = None if up_axis_blender == (0.0, 0.0, 1.0) else Vector(up_axis_blender)
    foot_set = {name for name in foot_bones if name in rig_info.bones and rig_info.bones[name].use_deform}
    all_lowest = foot_lowest = None
    meshes = _ground_meshes(rig_info, armature_obj) if foot_bones else rig_info.meshes.values()
    for mesh in meshes:
        if not mesh.data.vertices:
            continue
        to_humanoid = to_rig @ mesh.matrix_world
        foot_groups = {group.index for group in mesh.vertex_groups if group.name in foot_set} if foot_set else set()
        if foot_lowest is not None and not foot_groups:
            continue
        vertices = mesh.data.vertices
        coordinates = array("f", [0.0]) * (3 * len(vertices))
        vertices.foreach_get("co", coordinates)
        threshold = foot_lowest if foot_groups else all_lowest
        if threshold is not None and _ground_box_above(mesh, to_humanoid, up, threshold, coordinates):
            continue
        heights = _ground_heights(coordinates, to_humanoid, up)
        if not foot_groups:
            lowest = min(heights)
            if all_lowest is None or lowest < all_lowest:
                all_lowest = lowest
            continue
        for index, height in enumerate(heights):
            if foot_lowest is not None and height >= foot_lowest:
                continue
            if all_lowest is None or height < all_lowest:
                all_lowest = height
            if any(item.group in foot_groups and item.weight > 0.0 for item in vertices[index].groups):
                foot_lowest = height
    return foot_lowest if foot_lowest is not None else all_lowest


def _frame_axes(world: Matrix) -> Matrix | None:
    """Distinguish a valid identity frame from an unsupported Humanoid basis."""
    if not all(isfinite(value) for row in world for value in row):
        return None
    linear = world.to_3x3()
    if linear.is_identity:
        return linear
    return linear.normalized() if _humanoid_basis(world) is not None else None


def _world_aligned(axes: Matrix) -> bool:
    return all((axis - unit).length <= 1e-5 for axis, unit in zip(axes.col, Matrix.Identity(3).col))


def _unrotated_chain(obj: bpy.types.Object | None, stop: bpy.types.Object | None = None) -> bool:
    """Allow translation and positive uniform scale, including FBX roundoff."""
    while obj is not None and obj != stop:
        axes = _frame_axes(obj.matrix_world)
        if axes is None or not _world_aligned(axes):
            return False
        obj = obj.parent
    return True


def _static_chain(
    obj: bpy.types.Object, *, stop: bpy.types.Object | None = None, action_owner: bpy.types.Object | None = None
) -> bool:
    """Do not infer a rest frame from a coincident sample of an animated skin or wrapper."""
    while obj is not None and obj != stop:
        if obj.constraints or (obj.parent is not None and obj.parent_type != "OBJECT"):
            return False
        if animation := obj.animation_data:
            if obj != action_owner and (animation.action or animation.nla_tracks):
                return False
            if any(not driver.data_path.startswith("pose.") for driver in animation.drivers):
                return False
        obj = obj.parent
    return True


def estimate_mesh_origin_y_unity(
    rig_info: RigInfo, armature_obj: bpy.types.Object, torso_height: float, *, allow_z_up: bool = True
) -> float | None:
    """Corroborate zero only with independent upright skins coincident with the armature."""
    if not isfinite(torso_height) or torso_height <= 0.0 or not _unrotated_chain(armature_obj):
        return None
    origin = armature_obj.matrix_world.translation
    tolerance = 1e-4 * torso_height
    heights = [0.0]
    skins = set()
    lateral = None
    z_up = None
    for mesh in rig_info.meshes.values():
        if not mesh.data.vertices:
            continue
        modifiers = [
            mod for mod in mesh.modifiers
            if mod.type == "ARMATURE" and mod.show_viewport and mod.object is not None
            and (mod.use_vertex_groups or mod.use_bone_envelopes)
        ]
        targets = {mod.object for mod in modifiers}
        if armature_obj not in targets:
            continue
        if not any(mod.use_bone_envelopes for mod in modifiers):
            groups = {
                group.index for group in mesh.vertex_groups
                if (bone := rig_info.bones.get(group.name)) and bone.use_deform
            }
            if not groups or not any(
                item.group in groups and item.weight > 0.0 for vertex in mesh.data.vertices for item in vertex.groups
            ):
                continue
        world = mesh.matrix_world
        axes = _frame_axes(world)
        if len(targets) != 1 or axes is None or not _unrotated_chain(mesh.parent, armature_obj):
            return None
        offset = world.translation - origin
        if not offset.length <= tolerance:
            return None
        heights.append(offset.z)
        aligned = _world_aligned(axes)
        if z_up is None:
            z_up = aligned
        if aligned != z_up or (aligned and not _static_chain(mesh, stop=armature_obj)):
            return None
        if not aligned and axes.col[1].z < 1.0 - 1e-6:
            return None
        if lateral is not None and lateral.dot(axes.col[0]) < 1.0 - 1e-6:
            return None
        if lateral is None:
            lateral = axes.col[0].copy()
        skins.add(mesh.data)
    if z_up and (not allow_z_up or not _static_chain(armature_obj, action_owner=armature_obj)):
        return None
    return 0.0 if len(skins) >= 2 and max(heights) - min(heights) <= tolerance else None


def exact_bone_name(rig: RigInfo, path: str) -> str | None:
    """Resolve a normalized path using only the rig and its known object prefixes."""
    return rig.bone_index.exact(path)


def resolve_bone_name(rig_info: RigInfo, unity_path: str) -> str | None:
    """Prefer known object prefixes and complete bone chains over leaf aliases."""
    return rig_info.bone_index.resolve(normalize_unity_path(unity_path))


def clip_object_paths(clip: AnimClipIR) -> Iterable[str]:
    yield from (track.path for track in clip.transform_tracks)
    yield from (track.path for track in clip.float_tracks if is_blendshape_float_track(track))


def find_blender_rename_risks(
    target_obj, rig_info: RigInfo, planned_paths: Iterable[str], *, scene=None,
) -> tuple[str, ...]:
    """Warn only for exported object names with an existing unsuffixed counterpart."""
    segments = {
        part for path in planned_paths for part in normalize_unity_path(path).split("/")
        if re.fullmatch(r".+\.\d{3}", part)
    }
    if not segments:
        return ()
    names = {name for name, path in rig_info.mesh_paths.items() if name == path.rsplit("/", 1)[-1]}
    names.update(obj.name for path, obj in rig_info.objects.items() if path.rsplit("/", 1)[-1] == obj.name)
    while target_obj is not None:
        if object_unity_name(target_obj) == target_obj.name:
            names.add(target_obj.name)
        target_obj = target_obj.parent
    risks = sorted(name for name in segments & names if name[:-4] in bpy.data.objects)
    if not risks:
        return ()
    message = bpy.app.translations.pgettext_iface(
        "Blender may have renamed objects in exported Unity paths. Check these names: {names}", CONTEXT,
    )
    return (message.format(names=", ".join(risks)),)


def resolve_mesh_object(rig_info: RigInfo, unity_path: str, *, shape_key: str | None = None) -> bpy.types.Object | None:
    """Prefer the bound mesh, then an unambiguous ShapeKey owner or matching leaf."""
    if rig_info.objects:
        obj = rig_info.objects.get(rig_info.object_path(unity_path))
        return obj if obj is not None and obj.type == "MESH" else None
    unity_path = normalize_unity_path(unity_path)
    leaf = unity_path.rsplit("/", 1)[-1]
    if unity_path:
        paths = rig_info.mesh_paths
        folded = leaf.casefold()
        folded_path = unity_path.casefold()
        # Never let a Blender name break a tie between identical Unity leaves.
        matches = (
            [name for name, path in paths.items() if path == unity_path]
            or [name for name, path in paths.items() if path.casefold() == folded_path]
            or [name for name, path in paths.items() if path.rsplit("/", 1)[-1].casefold() == folded]
            or [name for name in paths if name.casefold() == folded]
        )
        if matches:
            return rig_info.meshes[matches[0]] if len(matches) == 1 else None
        if shape_key is None:
            return None
    matches = [
        obj
        for obj in rig_info.meshes.values()
        if obj.data.shape_keys is not None and (shape_key is None or shape_key in obj.data.shape_keys.key_blocks)
    ]
    if len(matches) > 1 and leaf:
        folded = leaf.casefold()
        matches = [
            obj for obj in matches if folded in obj.name.casefold()
            or folded in rig_info.mesh_paths[obj.name].rsplit("/", 1)[-1].casefold()
        ]
    return matches[0] if len(matches) == 1 else None
