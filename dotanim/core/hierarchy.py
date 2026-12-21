# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Resolve Unity animation bindings relative to one prefab root."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class HierarchyNode:
    name: str
    path: str
    parent_path: str | None
    is_camera: bool = False
    is_mesh: bool = False
    has_shape_keys: bool = False


def normalize_unity_path(path: str) -> str:
    return "/".join(part for part in path.replace("\\", "/").split("/") if part)


def build_hierarchy_index(
    nodes: Iterable[HierarchyNode],
) -> tuple[dict[str, HierarchyNode], dict[str, HierarchyNode | None]]:
    by_path = {}
    unique_by_leaf = {}
    for node in nodes:
        path = normalize_unity_path(node.path)
        if path in by_path:
            raise ValueError(f"Duplicate hierarchy path {path!r}")
        by_path[path] = node
        unique_by_leaf[node.name] = None if node.name in unique_by_leaf else node
    return by_path, unique_by_leaf


def resolve_hierarchy_node(
    track_path: str,
    by_path: Mapping[str, HierarchyNode],
    unique_by_leaf: Mapping[str, HierarchyNode | None],
) -> HierarchyNode | None:
    path = normalize_unity_path(track_path)
    if path in by_path or not path:
        return by_path.get(path)
    return unique_by_leaf.get(path.rsplit("/", 1)[-1])
