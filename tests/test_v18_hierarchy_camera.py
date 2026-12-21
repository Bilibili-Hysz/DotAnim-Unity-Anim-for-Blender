# SPDX-License-Identifier: GPL-3.0-or-later
"""Coordinate and path invariants for mixed object hierarchies."""

import math
from random import Random
import unittest

import _core_import  # noqa: F401
from dotanim.core.hierarchy import HierarchyNode, build_hierarchy_index, normalize_unity_path, resolve_hierarchy_node
from dotanim.core.math_utils import (
    CAMERA_LOCAL_OFFSET_MAT4,
    blender_local_trs_to_unity,
    compose_trs,
    mat4_mul,
    quat_normalize,
    quat_to_mat3,
    unity_euler_to_quat,
    unity_local_trs_to_blender,
    unity_pos_to_blender,
    unity_quat_to_blender,
    unity_scale_to_blender,
)


class HierarchyTests(unittest.TestCase):
    def assertVector(self, actual, expected):
        self.assertLess(max(abs(a - b) for a, b in zip(actual, expected, strict=True)), 1e-13)

    def test_round_trip(self):
        random = Random(1803)
        for i in range(80):
            pos = tuple(random.uniform(-10, 10) for _ in range(3))
            quat = quat_normalize(tuple(random.uniform(-1, 1) for _ in range(4)))
            scale = tuple(random.uniform(-3, 3) for _ in range(3)) if i else (0, 0, 0)
            self.assertEqual(
                unity_local_trs_to_blender(pos, quat, scale),
                (
                    unity_pos_to_blender(pos),
                    unity_quat_to_blender(quat),
                    unity_scale_to_blender(scale),
                ),
            )
            for camera in (True, False):
                for parent in (True, False):
                    flags = dict(is_camera=camera, parent_is_camera=parent)
                    result = unity_local_trs_to_blender(pos, quat, scale, **flags)
                    restored = blender_local_trs_to_unity(*result, **flags)
                    for actual, expected in zip(restored, (pos, quat, scale), strict=True):
                        self.assertVector(actual, expected)

    def test_camera_directions(self):
        def axes(x=0, y=0, z=0):
            _, quat, _ = unity_local_trs_to_blender(
                (0, 0, 0),
                unity_euler_to_quat(x, y, z),
                (1, 1, 1),
                is_camera=True,
            )
            right, up, back = zip(*quat_to_mat3(quat))
            return tuple(-v for v in back), up, right

        forward, up, right = axes()
        self.assertVector(forward, (0, -1, 0))
        self.assertVector(up, (0, 0, 1))
        self.assertVector(right, (-1, 0, 0))
        self.assertVector(axes(y=90)[0], (-1, 0, 0))
        self.assertVector(axes(x=30)[0], (0, -math.sqrt(0.75), -0.5))
        roll = math.radians(20)
        self.assertVector(axes(z=20)[1], (math.sin(roll), 0, math.cos(roll)))

    def test_camera_chain(self):
        basis = ((-1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1))
        inverse = tuple(zip(*basis))
        unity = blender = mat4_mul(basis, inverse)
        parent = False
        for i, camera in enumerate((False, True, False, True), 1):
            trs = (i, 2, -i), unity_euler_to_quat(i * 13, -39, i * 10), (1.5, 0.7, -0.95)
            unity = mat4_mul(unity, compose_trs(*trs))
            local = unity_local_trs_to_blender(*trs, is_camera=camera, parent_is_camera=parent)
            blender = mat4_mul(blender, compose_trs(*local))
            expected = mat4_mul(mat4_mul(basis, unity), inverse)
            if camera:
                expected = mat4_mul(expected, CAMERA_LOCAL_OFFSET_MAT4)
            for row, reference in zip(blender, expected, strict=True):
                self.assertVector(row, reference)
            parent = camera

    def test_bindings(self):
        nodes = [
            HierarchyNode("Root", "", None),
            HierarchyNode("Lens", "A/Lens", "A"),
            HierarchyNode("Lens", "B/Lens", "B"),
            HierarchyNode("Prop", "A/Prop", "A"),
        ]
        index = build_hierarchy_index(iter(nodes))
        self.assertEqual(normalize_unity_path("/A//Prop/"), "A/Prop")
        self.assertIs(resolve_hierarchy_node("", *index), nodes[0])
        self.assertIs(resolve_hierarchy_node(r"/B\Lens/", *index), nodes[2])
        self.assertIs(resolve_hierarchy_node("Old/Prop", *index), nodes[3])
        self.assertIsNone(index[1]["Lens"])
        self.assertIsNone(resolve_hierarchy_node("Lens", *index))
        self.assertIsNone(resolve_hierarchy_node("A/Missing", *index))
        self.assertIsNone(resolve_hierarchy_node("", {}, index[1]))
