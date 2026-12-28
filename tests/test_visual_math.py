# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare visual samples with polar decomposition in Python and Blender."""

from itertools import product
from math import cos, hypot, inf, nan, pi, sin
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[1]
IN_BLENDER = hasattr(sys.modules.get('bpy'), 'context')
if IN_BLENDER:
    sys.path.insert(0, str(ROOT))
else:
    import _core_import  # noqa: F401

from dotanim.core.humanoid.visual_pose import visual_rotation_quat  # noqa: E402
from dotanim.core.math_utils import (  # noqa: E402
    blender_bone_quat_to_unity, blender_quat_to_unity, blender_scale_to_unity, compose_trs,
    cross, dot, float32, mat3_to_quat, mat4_mul, quat_dot,
)


if IN_BLENDER:
    from mathutils import Matrix
    from dotanim.pipeline import visual_math as visual
else:
    pipeline = ModuleType('dotanim.pipeline')
    pipeline.__path__ = [str(ROOT / 'dotanim' / 'pipeline')]
    stubs = {f'dotanim.{name}': MagicMock() for name in (
        'platform.rig_inspector', 'state', 'pipeline.visual_binding',
    )}
    stubs['dotanim.pipeline'] = pipeline
    stubs['idprop.types'] = SimpleNamespace(IDPropertyGroup=dict, IDPropertyArray=list)
    with patch.dict(sys.modules, stubs, bpy=MagicMock(), mathutils=MagicMock()):
        from dotanim.pipeline import visual_math as visual

    class Axis(tuple):
        def dot(self, other):
            return sum(float32(a * b) for a, b in zip(self, other, strict=True))

        @property
        def length_squared(self):
            return self.dot(self)

    class Matrix(tuple):
        """Minimal affine matrix with float32 components and a rounded quaternion seed."""

        def __new__(cls, rows):
            return super().__new__(cls, (tuple(map(float32, row)) for row in rows))

        @property
        def translation(self):
            return tuple(row[3] for row in self[:3])

        @property
        def col(self):
            return tuple(Axis(column) for column in zip(*self, strict=True))

        def to_3x3(self):
            return Matrix(row[:3] for row in self[:3])

        def determinant(self):
            return dot(self[0], cross(self[1], self[2]))

        def to_scale(self):
            return tuple(float32(hypot(*axis)) for axis in self.col)

        def to_quaternion(self):
            scales = self.to_scale()
            rows = tuple(tuple(v / s for v, s in zip(row, scales, strict=True)) for row in self)
            return tuple(map(float32, mat3_to_quat(rows)))


POSITION = (2., 3., -4.)
IDENTITY = (1., 0., 0., 0.)


class VisualMathTests(unittest.TestCase):
    def assert_components(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            self.assertLessEqual(abs(a - b), 1e-12, (actual, expected))

    def check_uniform(self, matrix):
        uniform = visual.uniform_rotation(matrix)
        self.assertIsNotNone(uniform)
        expected = visual_rotation_quat(matrix)
        self.assert_components(visual.orthogonal_quaternion(*uniform), expected)
        position, rotation, scale = visual.visual_trs(matrix)
        self.assert_components(position, (-2., -4., -3.))
        self.assert_components(rotation, blender_quat_to_unity(expected))
        # Fast scale retains Blender's axis lengths, including float32 rounding.
        self.assert_components(scale, blender_scale_to_unity(matrix.to_3x3().to_scale()))

    def test_half_turns_and_major_component_switches(self):
        for delta in (-1e-5, -1e-7, 1e-7, 1e-5):
            for q in ((delta, 1., -1. + delta, .1), (delta, .1, 1., -1. + delta),
                      (delta, -1. + delta, .1, 1.), (.5 + delta, -.5, .5, .5)):
                for scale in (1.01e-4, .25, 1., 1e4):
                    with self.subTest(q=q, scale=scale):
                        self.check_uniform(Matrix(compose_trs(POSITION, q, (scale,) * 3)))

    def test_determinant_and_axis_length_boundaries(self):
        for scale in (0., 1e-4):
            self.assertIsNone(visual.uniform_rotation(Matrix(compose_trs(POSITION, IDENTITY, (scale,) * 3))))
        for axis in range(3):
            for ulps, accepted in ((3, True), (4, False)):
                scales = [1.] * 3
                scales[axis] += ulps * 2**-23
                matrix = Matrix(compose_trs(POSITION, IDENTITY, scales))
                if accepted:
                    self.check_uniform(matrix)
                else:
                    self.assertIsNone(visual.uniform_rotation(matrix))

    def test_pairwise_orthogonality_boundaries(self):
        for row, col in ((0, 1), (0, 2), (1, 2)):
            for shear in (7.99e-7, -7.99e-7, 8.01e-7, -8.01e-7):
                rows = list(map(list, compose_trs(POSITION, IDENTITY, (1.,) * 3)))
                rows[row][col] = shear
                matrix = Matrix(rows)
                if abs(shear) < 8e-7:
                    self.check_uniform(matrix)
                else:
                    self.assertIsNone(visual.uniform_rotation(matrix))

    def test_nonfinite_linear_parts(self):
        for value in (inf, nan, -inf):
            rows = list(map(list, compose_trs(POSITION, IDENTITY, (1.,) * 3)))
            rows[0][0] = value
            self.assertIsNone(visual.uniform_rotation(Matrix(rows)))

    def test_parent_stretch_shear_mirror_and_rank_loss(self):
        child = compose_trs(POSITION, (.7, .1, .3, .4), (1., 1., 1.))
        for stretch in ((2., 3., 4.), (1., -1., 1.), (1., 0., 2.), (0., 0., 0.)):
            parent = compose_trs(POSITION, IDENTITY, stretch)
            matrix = Matrix(mat4_mul(parent, child))
            self.assertIsNone(visual.uniform_rotation(matrix))
            expected, scales = visual.polar_rotation_scale(matrix)
            _, rotation, scale = visual.visual_trs(matrix)
            self.assert_components(rotation, blender_quat_to_unity(expected))
            self.assert_components(scale, blender_scale_to_unity(scales))

    def test_signed_object_and_bone_axes(self):
        for signs in product((-1., 1.), repeat=3):
            for lengths in ((1., 1., 1.), (.25, 3., 1e4)):
                scales = tuple(a * b for a, b in zip(signs, lengths, strict=True))
                matrix = Matrix(compose_trs(POSITION, (.8, -.3, .25, .4), scales))
                expected, projected = visual.polar_rotation_scale(matrix, scales)
                if signs == (1., 1., 1.) and lengths == (1., 1., 1.):
                    projected = matrix.to_3x3().to_scale()
                with self.subTest(scales=scales):
                    _, rotation, scale = visual.visual_trs(matrix, authored_scale=scales)
                    self.assert_components(rotation, blender_quat_to_unity(expected))
                    self.assert_components(scale, blender_scale_to_unity(projected))
                    _, rotation, scale = visual.visual_bone_trs(matrix, scales)
                    self.assert_components(rotation, blender_bone_quat_to_unity(expected))
                    self.assert_components(scale, projected)

    def test_encoded_quaternion_continuity_across_hemisphere_switch(self):
        root = visual.VisualTrack(None, {'rotation': []}, {})
        frames = [0., 1., 2.]
        for index, angle in enumerate((pi / 3 - .01, pi / 3, pi / 3 + .01)):
            matrix = Matrix(compose_trs(POSITION, (cos(angle), -sin(angle), 0., 0.), (1.,) * 3))
            root.append(visual.visual_trs(matrix), index)
        grid = visual.ExportGrid(frames, frames, {}, len(frames))
        output = visual.encode_visual_object(root, grid, 30., 0.)
        samples = [tuple(key.value for key in keys) for keys in zip(*output.rotation, strict=True)]
        self.assertEqual(len(samples), 3)
        for first, second in zip(samples, samples[1:]):
            self.assertGreater(quat_dot(first, second), .999)


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(VisualMathTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
