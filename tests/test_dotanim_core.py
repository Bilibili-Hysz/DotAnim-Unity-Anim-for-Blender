# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Standalone core tests. Run with python -m unittest discover -s tests."""

from io import BytesIO, StringIO
from math import acos, inf, isfinite, isnan
import os
from pathlib import Path
from stat import S_IFIFO
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import _core_import  # noqa: F401 - expose standalone modules before importing dotanim

from dotanim.core.codec import (
    AnimHeaderPreview, inspect_anim_header, inspect_anim_preview, parse_anim_file, parse_anim_text, parse_clip,
    write_anim_file, write_anim_stream, write_anim_text,
)
from dotanim.core.yaml_lexer import parse_bool, parse_float, parse_vector, read_bounded_text
from dotanim.core.evaluator import align_keys, bezier_parameter, evaluate_curve
from dotanim.core.humanoid import (
    HUD_FOOTER_TOP, HUD_HEADER_BOTTOM, HUMAN_BONES, HUMAN_BONE_PARENTS, REQUIRED_HUMAN_BONES,
    HumanDescription, HumanLimit, SkeletonBonePose, calibrate_humanoid_rig, hit_test_header_control,
    hit_test_silhouette_node, hud_header_controls, load_bone_map_preset, mirror_human_bone_name,
    parse_human_description_file, parse_human_description_text, parse_human_template_file,
    silhouette_contours, silhouette_edges, silhouette_nodes, solve_humanoid_frame_forward, solve_humanoid_frame_inverse,
    write_fbx_meta_file, write_human_template_file,
)
from dotanim.core.ir import AnimClipIR, AnimEvent, ClipSettings, ClipType, FloatTrack, Keyframe, TransformTrack
from dotanim.core.math_utils import compose_trs, quat_dot, unity_keyframes_to_blender_bezier


class FbxBoneBasis(unittest.TestCase):
    def test_bone_mirror_is_an_involution_and_preserves_composition(self):
        from dotanim.core.math_utils import (
            blender_bone_pos_to_unity, blender_bone_quat_to_unity, blender_bone_scale_to_unity,
            mat4_mul, quat_mul, quat_normalize,
            unity_bone_pos_to_blender, unity_bone_quat_to_blender, unity_bone_scale_to_blender,
        )

        position = (1.5, -2., 3.)
        a = quat_normalize((1., 2., -3., 4.))
        b = quat_normalize((5., -4., 3., 2.))
        mirror = compose_trs((0., 0., 0.), (1., 0., 0., 0.), (-1., 1., 1.))
        for to_pos, to_quat, to_scale in (
            (unity_bone_pos_to_blender, unity_bone_quat_to_blender, unity_bone_scale_to_blender),
            (blender_bone_pos_to_unity, blender_bone_quat_to_unity, blender_bone_scale_to_unity),
        ):
            self.assertEqual(to_pos(position), (-1.5, -2., 3.))
            self.assertEqual(to_pos(to_pos(position)), position)
            self.assertEqual(to_quat(a), (a[0], a[1], -a[2], -a[3]))
            self.assertEqual(to_quat(to_quat(a)), a)
            self.assertEqual(to_quat(quat_mul(a, b)), quat_mul(to_quat(a), to_quat(b)))
            for scale in ((.25, 2., 3.), (-1., 2., .75), (1., -2., -3.)):
                self.assertEqual(to_scale(scale), scale)
                expected = mat4_mul(mat4_mul(mirror, compose_trs(position, a, scale)), mirror)
                self.assertEqual(compose_trs(to_pos(position), to_quat(a), to_scale(scale)), expected)


class GenericRootMotion(unittest.TestCase):
    def test_mixed_scalar_and_packed_rotation_conflicts_are_path_scoped(self):
        for field, width, attribute in (('rotation', 4, 'localEulerAnglesRaw.z'),
                                        ('rotation', 4, 'localEulerAnglesBaked.x'),
                                        ('euler', 3, 'm_LocalRotation.w')):
            packed = TransformTrack('Bone', **{field: tuple([Keyframe(0, 1)] for _ in range(width))})
            for path in ('Bone', 'Other'):
                with self.subTest(field=field, attribute=attribute, path=path):
                    scalar = FloatTrack(path, attribute, 4, [Keyframe(0, 1)])
                    clip = AnimClipIR('Mixed', transform_tracks=[packed], float_tracks=[scalar])
                    parsed = parse_anim_text(write_anim_text(clip))
                    self.assertEqual('dual rotation/euler curves' in parsed.unsupported_sections, path == 'Bone')
        scalars = [FloatTrack('', name, 4, [Keyframe(0, 1)])
                   for name in ('m_LocalRotation.w', 'localEulerAnglesRaw.x')]
        parsed = parse_anim_text(write_anim_text(AnimClipIR('Scalar', float_tracks=scalars)))
        self.assertIn('dual rotation/euler curves', parsed.overwrite_blockers)

    def test_multiline_string_fields_block_overwrite_and_keep_following_fields(self):
        for start in ('', 'Parent', '|-', '|', '>', '>-'):
            with self.subTest(start=start):
                parsed = parse_anim_text(f'''AnimationClip:
  m_PositionCurves:
  - path: {start}
      Child
  m_FloatCurves:
  - path: {start}
      Parent/Child
    attribute: Skipped
    classID: 114
  - path: Sibling
    attribute: Enabled
    classID: 114
  m_Events:
  - time: 0
    data: {start}
      Hello world
    intParameter: 42
''')
                for section in ('m_PositionCurves', 'm_FloatCurves', 'm_Events'):
                    self.assertIn(section, parsed.overwrite_blockers)
                self.assertEqual(parsed.events[0].int_parameter, 42)
                self.assertEqual(parsed.transform_tracks, [])
                self.assertEqual([track.path for track in parsed.float_tracks], ['Sibling'])
                self.assertEqual(parsed.float_tracks[0].attribute, 'Enabled')
        single = parse_anim_text('AnimationClip:\n  m_Events:\n  - data: "|-"\n    time: 0\n')
        self.assertEqual(single.overwrite_blockers, ())
        self.assertEqual(single.events[0].data, '|-')

    def test_v6_binding_requires_one_class_identifier(self):
        header = 'AnimationClip:\n  serializedVersion: 6\n  m_ClipBindingConstant:\n    genericBindings:\n'
        for version in ('', 'serializedVersion: 2\n      '):
            row = header + f'    - {version}path: 123\n      attribute: 1\n'
            for ids in ('classID: 4', 'typeID: 4', 'classID: 4\n      typeID: 4', ''):
                with self.subTest(version=version, ids=ids):
                    clip = parse_anim_text(row + '      ' + ids + '\n')
                    if ids in ('classID: 4', 'typeID: 4'):
                        self.assertEqual(clip.unsupported_sections, ())
                        binding, = clip.bindings
                        self.assertEqual((binding.path, binding.attribute, binding.class_id), (123, 1, 4))
                    else:
                        self.assertEqual(clip.unsupported_sections, ('m_ClipBindingConstant',))
                        self.assertFalse(clip.bindings)

    def test_v6_runtime_bindings_require_verified_track_keys(self):
        from dotanim.core.codec.yaml_bindings import binding_hash

        path = 'path_123'
        source = (
            'AnimationClip:\n  serializedVersion: 6\n  m_SampleRate: 24\n  m_PositionCurves:\n'
            '  - curve:\n      m_Curve:\n      - time: 0\n        value: {x: 1, y: 2, z: 3}\n'
            f'    path: {path}\n'
        )
        table = source + '  m_ClipBindingConstant:\n    genericBindings:\n'
        self.assertFalse(parse_anim_text(source).overwrite_blockers)
        for field in ('typeID', 'classID'):
            row = f'    - path: {binding_hash(path)}\n      attribute: 1\n      {field}: 4\n      customType: 22\n'
            valid = parse_anim_text(table + row)
            self.assertFalse(valid.overwrite_blockers)
            self.assertEqual(valid.bindings[0].custom_type, 22)
            self.assertEqual(parse_anim_text(write_anim_text(valid)).bindings, valid.bindings)
            for invalid in (row.replace(str(binding_hash(path)), '123'), row.replace('attribute: 1', 'attribute: 3'),
                            row.replace(str(binding_hash(path)), 'abc'), row + '      isIntCurve: 7\n',
                            row.replace(str(binding_hash(path)), str(binding_hash(path) + 2**32)),
                            row + row, row + row.replace('22\n', '0\n'), row + '      attribute: 1\n',
                            row.replace(f'{field}: 4', 'isPPtrCurve: 1')):
                with self.subTest(row=invalid):
                    parsed = parse_anim_text(table + invalid)
                    self.assertEqual(parsed.overwrite_blockers, ('m_ClipBindingConstant',))
                    self.assertEqual(parsed.transform_tracks, valid.transform_tracks)
                    self.assertEqual(write_anim_text(parsed).count('      attribute: '), 1)

    def test_packed_rotation_holds_only_the_stepped_interval(self):
        from math import nextafter
        from dotanim.core.evaluator import evaluate_quaternion_channels, packed_rotation_samples

        left, right = .2500019, .5166683
        channels = tuple([
            Keyframe(left, a, out_slope=outgoing, weighted_mode=2, out_weight=.25),
            Keyframe(right, b, in_slope=incoming, out_slope=.2), Keyframe(1, c),
        ] for a, b, c, outgoing, incoming in zip(
            (0, 0, -.3135, .9496), (0, 0, -.0071, 1), (0, 0, .6, .8),
            (0, 0, 1.798, .5955), (-inf, inf, .30540004, .0024000765), strict=True,
        ))
        clip = AnimClipIR('Packed', transform_tracks=[TransformTrack('Bone', rotation=channels)])
        original = write_anim_text(clip)
        times = [left, .5083333, nextafter(right, left), right, .75]

        def sample(curves):
            return evaluate_quaternion_channels([(keys, 2, 2) for keys in curves], times)

        scalar = sample(channels)
        held = sample(packed_rotation_samples(channels))
        self.assertEqual(held[:3], [scalar[0]] * 3)
        self.assertAlmostEqual(held[1][2], -.3134965, places=6)
        self.assertNotEqual(scalar[1], held[1])
        self.assertEqual(held[3:], scalar[3:])
        self.assertNotEqual(held[3], held[4])
        self.assertEqual(write_anim_text(clip), original)
        self.assertEqual(channels[0][1].in_slope, -inf)
        partial = (*channels[:3], [])
        staggered = (*channels[:3], [Keyframe(0, 1), *channels[3][1:]])
        for curves in (partial, staggered):
            self.assertIs(packed_rotation_samples(curves), curves)
        for keys in channels[:2]:
            keys[1].in_slope = 0
        self.assertIs(packed_rotation_samples(channels), channels)
        channels[0][0].out_slope = -inf
        self.assertEqual(sample(packed_rotation_samples(channels)), held)

    def test_parser_and_preview_classification(self):
        keys = [Keyframe(0, .25)]
        root = TransformTrack('', position=(keys, keys, keys))
        bone = TransformTrack('Hips', position=(keys, keys, keys))
        scalar = FloatTrack('Hips', 'm_LocalPosition.x', 4, keys)
        motion = [FloatTrack('', name, 95, keys) for name in ('RootT.x', 'RootQ.w')]
        generic, human = ClipType.GENERIC, ClipType.HUMANOID
        cases = [
            ([bone], motion, generic), ([root, bone], motion, generic), ([root], motion, human),
            ([], motion, human), ([], [*motion, scalar], generic),
            ([bone], [FloatTrack('', 'MotionQ.z', 95, keys)], generic),
            ([bone], [*motion, FloatTrack('', 'Spine Front-Back', 95, keys)], ClipType.LEGACY),
        ]
        for name in ('Spine Front-Back', 'LeftFootQ.w', 'ChestTDOF.x'):
            cases.append(([bone], [*motion, FloatTrack('', name, 95, keys)], human))
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'motion.anim')
            for tracks, floats, expected in cases:
                text = write_anim_text(AnimClipIR('Motion', expected, 24, tracks, floats))
                for padded in (False, True):
                    with self.subTest(paths=[t.path for t in tracks], last=floats[-1].attribute, padded=padded):
                        data = text + ('# padding\n' * 53000 if padded else '')
                        path.write_bytes(data.encode())
                        self.assertEqual(parse_anim_text(data).clip_type, expected)
                        self.assertEqual(parse_anim_file(path).clip_type, expected)
                        preview = inspect_anim_preview(path)
                        self.assertEqual(preview.complete, not padded)
                        kind = expected.value.title()
                        if padded and expected != ClipType.LEGACY and (expected == generic or tracks == [root]):
                            kind = 'Type pending import'
                        self.assertEqual(preview.clip_type, kind)

    def test_preview_finds_muscle_beyond_first_window_after_root_motion(self):
        head = ('AnimationClip:\n  m_Legacy: 0\n  m_PositionCurves:\n  - path: Hips\n'
                '  m_FloatCurves:\n  - attribute: RootT.x\n    classID: 95\n  - curve:\n')
        middle = '    # padding\n' * 12000 + '    attribute: Spine Front-Back\n    classID: 95\n  m_SampleRate: 24\n'
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'hybrid.anim')
            path.write_bytes((head + middle + '# padding\n' * 53000).encode())
            self.assertEqual(inspect_anim_preview(path).clip_type, 'Humanoid')


class QuaternionSamplingTests(unittest.TestCase):
    def test_staggered_root_quaternion_keeps_wrapped_component_period(self):
        from dotanim.core.evaluator import align_quaternion_keys
        from dotanim.core.math_utils import quat_normalize
        from math import degrees

        x = [Keyframe(1, 0), Keyframe(2, .6)]
        w = [Keyframe(t, value) for t, value in enumerate((-1, 1, .8, 1))]
        channels = (x, [], [], w)
        for mode in (1, 3, 0, 4):
            modes = [(2, mode), (2, 2), (2, 2), (2, 2)]
            aligned = align_quaternion_keys(channels, modes)
            for time in (0, .5, 1, 1.5, 2, 2.00001, 2.25, 2.50, 2.75, 3, 3.25, 4.75):
                with self.subTest(mode=mode, time=time):
                    expected = quat_normalize((evaluate_curve(x, time, 2, mode), 0, 0,
                                               evaluate_curve(w, time) if time >= 1 else 1))
                    actual = quat_normalize(tuple(evaluate_curve(keys, time, *wrap)
                                                  for keys, wrap in zip(aligned, modes, strict=True)))
                    self.assertLess(degrees(2 * acos(min(1., abs(quat_dot(actual, expected))))), 1e-4)

    def test_exterior_sign_change_keeps_repeated_segments_and_seams(self):
        from dotanim.core.evaluator import align_quaternion_keys

        x = [Keyframe(1, .1, out_slope=.1, weighted_mode=2, out_weight=.48),
             Keyframe(1.4, .4, out_slope=.2), Keyframe(2, .6)]
        w = [Keyframe(t, value) for t, value in enumerate((-1, 1, .8, 1, 1))]
        for mode in (0, 1):
            modes = [(2, mode), (2, 2), (2, 2), (2, 2)]
            aligned = align_quaternion_keys((x, [], [], w), modes)[0]
            self.assertAlmostEqual(evaluate_curve(aligned, 0), .1)
            for time in (1, 1.25, 2, 2.001, 2.25, 2.6, 2.99, 3, 3.25, 3.75, 4):
                with self.subTest(mode=mode, time=time):
                    self.assertAlmostEqual(evaluate_curve(aligned, time), -evaluate_curve(x, time, 2, mode), places=10)

    def test_fractional_wrapped_knots_keep_split_tangents_and_reversed_steps(self):
        from dotanim.core.evaluator import align_quaternion_keys

        w = [Keyframe(-.5, 1), Keyframe(-.3, -1), Keyframe(.9, -1)]
        for mode in (0, 1):
            for slope in (1.5, inf):
                x = [Keyframe(.1, .1), Keyframe(.18, .4, out_slope=slope), Keyframe(.3, .6)]
                modes = [(mode, mode), (2, 2), (2, 2), (2, 2)]
                aligned = align_quaternion_keys((x, [], [], w), modes)[0]
                for time in (-.29, -.23, -.15, -.05, .15, .31, .47, .55, .62, .78, .89):
                    with self.subTest(mode=mode, slope=slope, time=time):
                        self.assertAlmostEqual(evaluate_curve(aligned, time),
                                               -evaluate_curve(x, time, mode, mode), places=10)

    def test_staggered_knots_flip_all_components(self):
        from dotanim.core.evaluator import align_quaternion_keys, evaluate_quaternion_channels

        channels = ([], [Keyframe(0, .6), Keyframe(2, .6)], [], [Keyframe(0, .8), Keyframe(1, -.8)])
        times = [0, 1, 2]
        aligned = align_quaternion_keys(channels)
        self.assertEqual([[key.time for key in keys] for keys in aligned], [times] * 4)
        self.assertEqual([[key.time for key in keys] for keys in channels], [[], [0, 2], [], [0, 1]])
        self.assertEqual(tuple(keys[1].value for keys in aligned), (0., -.6, 0., .8))
        control = [
            [Keyframe(time, value) for time, value in zip(times, values, strict=True)]
            for values in ((0, 0, 0), (.6, .6, .6), (0, 0, 0), (.8, -.8, -.8))
        ]
        probes = [0, .5, 1, 1.5, 2]
        samples = evaluate_quaternion_channels([(keys, 2, 2) for keys in channels], probes)
        expected = evaluate_quaternion_channels([(keys, 2, 2) for keys in control], probes)
        for sample, target in zip(samples, expected, strict=True):
            error = 2 * acos(min(1., abs(quat_dot(sample, target))))
            self.assertLess(error, 1e-4)
        no_flip = (*channels[:3], [Keyframe(0, .8), Keyframe(1, .8)])
        self.assertIs(align_quaternion_keys(no_flip), no_flip)
        self.assertTrue(all(len(keys) == len(times) for keys in align_quaternion_keys(control)))

    def test_aligned_tangents_and_antipodal_half_turn(self):
        from dotanim.core.evaluator import align_quaternion_keys, evaluate_quaternion_channels
        from dotanim.core.ir import Keyframe
        channels = [[Keyframe(0, v), Keyframe(1, -v, in_slope=-i, out_slope=i)]
                    for i, v in enumerate((1, 0, 0, 0))]
        aligned = align_quaternion_keys(channels)
        for i, keys in enumerate(aligned):
            self.assertEqual((keys[1].in_slope, keys[1].out_slope), (i, -i))
            self.assertEqual(channels[i][1].in_slope, -i)
        for keys in channels:
            keys[1].in_slope = 0
        channels[1].insert(1, Keyframe(.5, 0))
        samples = evaluate_quaternion_channels([(keys, 2, 2) for keys in channels], [0, .25, .5, .75, 1])
        self.assertEqual(samples, [(1., 0., 0., 0.)] * 5)


class SilhouetteLayout(unittest.TestCase):
    def test_nodes_cover_the_human_schema_and_clear_header_and_footer(self):
        all_names = set()
        for tab in ('BODY', 'HANDS', 'FACE'):
            nodes = silhouette_nodes(tab)
            names = {node.human_bone for node in nodes}
            self.assertEqual(len(names), len(nodes))
            all_names.update(names)
            for node in nodes:
                with self.subTest(tab=tab, joint=node.human_bone):
                    self.assertEqual(node.tab, tab)
                    self.assertEqual(node.parent_bone, HUMAN_BONE_PARENTS[node.human_bone])
                    self.assertEqual(node.required, node.human_bone in REQUIRED_HUMAN_BONES)
                    self.assertEqual(node.radius, .027 if node.required else .022)
                    self.assertLess(HUD_FOOTER_TOP, node.y - node.radius)
                    self.assertLess(node.y + node.radius, HUD_HEADER_BOTTOM)
                    self.assertLess(0, node.x - node.radius)
                    self.assertLess(node.x + node.radius, 1)
                    self.assertIs(hit_test_silhouette_node(tab, node.x, node.y), node)
        self.assertEqual(all_names, set(HUMAN_BONES))

    def test_edges_connect_visible_parent_and_child_with_the_correct_weight(self):
        for tab, weights in (('BODY', {'TRUNK', 'LIMB'}), ('HANDS', {'FINGER'}), ('FACE', {'FACE'})):
            with self.subTest(tab=tab):
                nodes = {node.human_bone: node for node in silhouette_nodes(tab)}
                edges = silhouette_edges(tab)
                self.assertEqual({edge.weight for edge in edges}, weights)
                self.assertEqual({(edge.start, edge.end) for edge in edges}, {
                    (nodes[node.parent_bone], node) for node in nodes.values() if node.parent_bone in nodes
                })
                self.assertTrue(all(edge.weight == edge.end.group for edge in edges))

    def test_contours_are_closed_normalized_convex_polygons(self):
        for tab in ('BODY', 'HANDS', 'FACE'):
            contours = silhouette_contours(tab)
            self.assertTrue(contours)
            for index, polygon in enumerate(contours):
                with self.subTest(tab=tab, contour=index):
                    self.assertGreaterEqual(len(polygon), 4)
                    self.assertEqual(polygon[0], polygon[-1])
                    vertices = polygon[:-1]
                    self.assertEqual(len(vertices), len(set(vertices)))
                    self.assertTrue(all(0 <= x <= 1 and 0 <= y <= 1 for x, y in vertices))
                    turns = [(b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
                             for a, b, c in zip(vertices, vertices[1:] + vertices[:1], vertices[2:] + vertices[:2])]
                    winding = sum(turns)
                    self.assertNotEqual(winding, 0)
                    self.assertTrue(all(turn * winding >= -1e-10 for turn in turns))

    def test_header_controls_are_individually_pickable(self):
        controls = hud_header_controls()
        self.assertEqual([control.control_id for control in controls], ['BODY', 'HANDS', 'FACE', 'CLOSE'])
        self.assertEqual(controls[-1].label, '×')
        for control in controls:
            with self.subTest(control=control.control_id):
                self.assertTrue(0 <= control.x0 < control.x1 <= 1)
                self.assertTrue(HUD_HEADER_BOTTOM < control.y0 < control.y1 <= 1)
                self.assertEqual(hit_test_header_control(control.x0, control.y0), control.control_id)
                self.assertEqual(hit_test_header_control(control.x1, control.y1), control.control_id)
        self.assertIsNone(hit_test_header_control(.8, .93))
        self.assertIsNone(hit_test_header_control(.1, .5))

    def test_hit_testing_accepts_unmapped_joints_and_can_filter_them(self):
        node = next(node for node in silhouette_nodes('BODY') if node.human_bone == 'Hips')
        self.assertIs(hit_test_silhouette_node('BODY', node.x, node.y), node)
        self.assertIs(hit_test_silhouette_node('BODY', node.x + node.radius * .9, node.y, {'Hips': 'pelvis'}), node)
        for mapping in ({}, {'Hips': ''}, {'Spine': 'spine'}):
            self.assertIsNone(hit_test_silhouette_node('BODY', node.x, node.y, mapping))
        self.assertIsNone(hit_test_silhouette_node('BODY', node.x + 2 * node.radius, node.y))

    def test_mirror_swaps_sided_bones_and_retains_center_bones(self):
        self.assertEqual(mirror_human_bone_name('LeftIndexDistal'), 'RightIndexDistal')
        self.assertEqual(mirror_human_bone_name('RightLowerLeg'), 'LeftLowerLeg')
        self.assertEqual(mirror_human_bone_name('UpperChest'), 'UpperChest')
        for name in HUMAN_BONES:
            self.assertIn(mirror_human_bone_name(name), HUMAN_BONES)
            self.assertEqual(mirror_human_bone_name(mirror_human_bone_name(name)), name)


class CoreRoundTrips(unittest.TestCase):
    def test_clip_document_identity_and_siblings(self):
        sibling = '--- !u!1 &other\nGameObject:\n  m_Name: Other\n'
        header = '--- !u!74 &7412345 stripped\nAnimationClip:\n'
        fields = '  m_Name: First\n  m_PPtrCurves: [{}]\n'
        cases = (
            ('single', header + fields, '7412345', 'First', False),
            ('before', sibling + header + fields, '7412345', 'First', True),
            ('after', header + fields + sibling, '7412345', 'First', True),
            ('both', sibling + header + fields + sibling, '7412345', 'First', True),
            ('empty first clip', header + '---\nAnimationClip:\n  m_Name: Second\n', '7412345', '', True),
            ('plain separator', sibling + '--- # &ignored\nAnimationClip:\n', '7400000', '', True),
            ('implicit first document', 'GameObject: {}\n' + header, '7412345', '', True),
            ('implicit clip', 'AnimationClip:\n  # ---\n  m_Name: First\n', '7400000', 'First', False),
            ('symbolic anchor', '--- !u!74 &clip_A-1\nAnimationClip:\n', 'clip_A-1', '', False),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory, 'clip.anim')
            for label, text, file_id, name, multiple in cases:
                with self.subTest(case=label):
                    path.write_text(text, encoding='utf-8')
                    sections = ('m_PPtrCurves',) if fields in text else ()
                    if multiple:
                        sections += ('multiple_yaml_documents',)
                    for clip in (parse_anim_text(text), parse_anim_file(path)):
                        self.assertEqual(clip.name, name)
                        self.assertEqual(clip.document_file_id, file_id)
                        self.assertIs(clip.has_multiple_documents, multiple)
                        self.assertEqual(clip.unsupported_sections, sections)
                        self.assertIn(f'\n--- !u!74 &{file_id}\n', write_anim_text(clip))

    def test_clip_object_hide_flags_round_trip_and_default(self):
        clip = parse_anim_text('AnimationClip:\n  serializedVersion: 7\n  m_ObjectHideFlags: 3\n')
        self.assertEqual(clip.object_hide_flags, 3)
        self.assertIn('  m_ObjectHideFlags: 3\n', write_anim_text(clip))
        self.assertEqual(parse_anim_text(write_anim_text(clip)).object_hide_flags, 3)
        self.assertEqual(parse_anim_text('AnimationClip:\n  m_Name: Default\n').object_hide_flags, 0)

    def test_writer_defaults_invalid_document_anchors(self):
        for invalid in ('', 'bad anchor', 'bad\n---', None, 7412345):
            with self.subTest(invalid=invalid):
                clip = AnimClipIR('Clip', document_file_id=invalid)
                self.assertIn('\n--- !u!74 &7400000\n', write_anim_text(clip))

    def test_bezier_parameter_inverts_normalized_control_times(self):
        for outgoing, incoming in ((1/3, 2/3), (.98, .03), (.001, .06), (0., 1.)):
            for parameter in (0., .001, .13, .5, .79, .999, 1.):
                with self.subTest(controls=(outgoing, incoming), parameter=parameter):
                    other = 1 - parameter
                    time = 3 * other**2 * parameter * outgoing + 3 * other * parameter**2 * incoming + parameter**3
                    self.assertAlmostEqual(bezier_parameter(time, outgoing, incoming), parameter, places=12)

    def test_yaml_versions(self):
        keys = [Keyframe(0, 0, out_slope=2), Keyframe(1, 2, in_slope=2)]
        for version in (6, 7, 8):
            with self.subTest(version=version):
                clip = AnimClipIR('Clip #1', sample_rate=24, yaml_version=version,
                                  transform_tracks=[TransformTrack('Hips/Spine', position=(keys, keys, keys))],
                                  float_tracks=[FloatTrack('Face', 'blendShape.Smile', 137, keys)],
                                  events=[AnimEvent(time=0.5, function_name='Step')],
                                  settings=ClipSettings(stop_time=1, loop_time=True))
                text = write_anim_text(clip)
                self.assertIn(f'\n  serializedVersion: {version}\n', text)
                self.assertEqual(parse_anim_text(text), clip)

    def test_unknown_yaml_version_warns_and_uses_version_seven(self):
        with self.assertWarnsRegex(UserWarning, r'serializedVersion 9.*Defaulting to 7'):
            clip = parse_anim_text('AnimationClip:\n  serializedVersion: 9\n  m_Name: Future\n')
        self.assertEqual(clip.yaml_version, 7)
        self.assertEqual(clip.name, 'Future')
        self.assertEqual(clip.unsupported_sections, ('serializedVersion',))

    def test_invalid_yaml_version_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, r'serializedVersion must be an integer.*oops'):
            parse_anim_text('AnimationClip:\n  serializedVersion: oops\n')

    def test_unlimited_streaming_and_overwrite_limit(self):
        clip = AnimClipIR('Streaming')
        stream = StringIO()
        write_anim_stream(clip, stream)
        self.assertEqual(stream.getvalue(), write_anim_text(clip))
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'stream.anim')
            write_anim_file(clip, path)
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'size limit'):
                write_anim_file(AnimClipIR('Too small'), path, max_bytes=len(original) - 1)
            self.assertEqual(path.read_bytes(), original)
            with patch('dotanim.core.codec.yaml_parser.read_anim_bytes', side_effect=AssertionError):
                write_anim_file(clip, path, max_bytes=None)
                self.assertEqual(parse_anim_file(path, max_bytes=None).name, clip.name)
                path.write_bytes(original + b'--- !u!1 &1\n' + b'# comment\n' * 16000 + b'\0')
                for limit in (None, path.stat().st_size):
                    with self.assertRaises(ValueError):
                        parse_anim_file(path, max_bytes=limit)

    def test_parse_anim_file_size_limit(self):
        text = b'AnimationClip:\n  m_Name: Sized Clip\n'
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'clip.anim')
            path.write_bytes(text)

            with self.assertRaises(ValueError) as raised:
                parse_anim_file(path, max_bytes=16)
            message = raised.exception.args[0]
            self.assertIs(type(message), str)
            self.assertEqual(message, f'AnimationClip file exceeds the size limit ({len(text)} > 16 bytes)')
            self.assertEqual(parse_anim_file(path, max_bytes=None).name, 'Sized Clip')
            self.assertEqual(parse_anim_file(path, max_bytes=len(text)).name, 'Sized Clip')

    def test_parse_anim_file_rejects_invalid_size_limits(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'clip.anim')
            for limit in (0, -1, True, False, float('nan'), 1.0):
                with self.subTest(limit=limit):
                    with self.assertRaises(ValueError) as raised:
                        parse_anim_file(path, max_bytes=limit)
                    message = raised.exception.args[0]
                    self.assertIs(type(message), str)
                    self.assertEqual(message, 'max_bytes must be a positive integer')

    def test_parse_anim_file_checks_bytes_added_after_stat(self):
        text = b'AnimationClip:\n  m_Name: Growing Clip\n--- !u!1 &1\nGameObject:\n'
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'growing.anim')
            path.write_bytes(text)
            open_file = Path.open
            limit = 16 * 1024

            def open_after_growth(file_path, *args, **kwargs):
                with open_file(file_path, 'ab') as destination:
                    destination.write(b'#' * limit)
                return open_file(file_path, *args, **kwargs)

            with patch.object(Path, 'open', autospec=True, side_effect=open_after_growth):
                with self.assertRaises(ValueError) as raised:
                    parse_anim_file(path, max_bytes=limit)
            message = raised.exception.args[0]
            self.assertIs(type(message), str)
            self.assertEqual(message, f'AnimationClip file exceeds the size limit ({limit + 1} > {limit} bytes)')

    def test_parse_and_preview_reject_nonregular_files_before_opening(self):
        with TemporaryDirectory(suffix='.anim') as tmp, patch.object(Path, 'open') as open_file:
            for read in (parse_anim_file, inspect_anim_header, inspect_anim_preview):
                with self.subTest(reader=read.__name__):
                    with self.assertRaises(ValueError) as raised:
                        read(tmp)
                    message = raised.exception.args[0]
                    self.assertIs(type(message), str)
                    self.assertEqual(message, 'AnimationClip path must be a regular file')
            open_file.assert_not_called()

    def test_preview_rejects_fifo_before_opening(self):
        with TemporaryDirectory() as tmp, patch.object(Path, 'open') as open_file:
            pipe = Path(tmp, 'pipe.anim')
            if hasattr(os, 'mkfifo'):
                os.mkfifo(pipe)
                with self.assertRaisesRegex(ValueError, 'must be a regular file'):
                    inspect_anim_preview(pipe)
            else:
                with patch.object(Path, 'stat', return_value=SimpleNamespace(st_mode=S_IFIFO)):
                    with self.assertRaisesRegex(ValueError, 'must be a regular file'):
                        inspect_anim_preview(pipe)
            open_file.assert_not_called()

    def test_parse_clip_forwards_size_limit(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'clip.anim')
            path.write_bytes(b'AnimationClip:\n  m_Name: Sized Clip\n')
            with self.assertRaisesRegex(ValueError, r'AnimationClip file exceeds the size limit \(\d+ > 16 bytes\)'):
                parse_clip(path, max_bytes=16)
            self.assertEqual(parse_clip(path, max_bytes=None).name, 'Sized Clip')

    def test_inspect_anim_header(self):
        cases = [
            (ClipType.LEGACY, [], 'Legacy'),
            (ClipType.GENERIC, [FloatTrack('Face', 'blendShape.Smile', 137)], 'Generic'),
            (ClipType.HUMANOID, [FloatTrack('', 'Spine Front-Back', 95)], 'Humanoid'),
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'clip.anim')
            for clip_type, tracks, label in cases:
                with self.subTest(clip_type=clip_type):
                    clip = AnimClipIR('Clip #1', clip_type, 24, float_tracks=tracks)
                    write_anim_file(clip, path)
                    self.assertEqual(inspect_anim_header(path), ('Clip #1', label, 24.0))

    def test_only_unbacked_keyed_editor_curves_are_unsupported(self):
        position = tuple([Keyframe(0, value)] for value in (0, 1, 2))
        rotation = tuple([Keyframe(0, value)] for value in (0, 0, 0, 1))
        runtime = write_anim_text(AnimClipIR('Mirrors', transform_tracks=[
            TransformTrack('Hips', position=position, rotation=rotation, scale=position),
        ], float_tracks=[FloatTrack('Face', 'blendShape.Smile', 137, [Keyframe(0, 25)])]))

        def editor(attribute, path='Hips', value=1, class_id=4, keys=None):
            if keys is None:
                keys = f'[{{time: 0, value: {value}}}]'
            return (f'  - curve:\n      m_Curve: {keys}\n    attribute: {attribute}\n'
                    f'    path: {path}\n    classID: {class_id}\n')

        normal = runtime.replace('  m_EditorCurves: []\n', '  m_EditorCurves:\n'
                                 + editor('m_LocalPosition.x', value=0) + editor('m_LocalRotation.w')
                                 + editor('m_LocalScale.y') + editor('blendShape.Smile', 'Face', 25, 137))
        for name in ('localEulerAnglesRaw', 'localEulerAngles', 'localEulerAnglesBaked',
                     'm_LocalEulerAngles', 'm_LocalEulerAnglesBaked'):
            with self.subTest(name=name):
                text = normal.replace('m_EulerEditorCurves: []', 'm_EulerEditorCurves: [\n'
                                      f'    {{curve: {{m_Curve: [{{time: 0, value: 0}}]}}, path: Hips, '
                                      f'attribute: {name}.z, classID: 4}}]')
                self.assertEqual(parse_anim_text(text).unsupported_sections, ())
        for section, entry in (('m_EditorCurves', editor('m_LocalPosition.x', 'Missing')),
                               ('m_EulerEditorCurves', editor('localEulerAngles.x', 'Missing')),
                               ('m_EditorCurves', editor('m_LocalPosition.w')),
                               ('m_EditorCurves', editor('m_LocalPosition.x', value=42)),
                               ('m_EditorCurves', editor('m_LocalPosition.x', keys='[]')),
                               ('m_EditorCurves', editor('m_LocalPosition.x', keys='[{time: 0}]')),
                               ('m_EditorCurves', '  - unknown scalar\n')):
            with self.subTest(section=section, entry=entry):
                text = runtime.replace(f'{section}: []\n', f'{section}:\n' + entry)
                self.assertEqual(parse_anim_text(text).unsupported_sections, (section,))

    def test_editor_transform_mirror_rejects_slope_only_change(self):
        position = tuple([Keyframe(0, 0), Keyframe(1, 0)] for _ in 'xyz')
        runtime = write_anim_text(AnimClipIR('Editor tangent', transform_tracks=[
            TransformTrack('Rig', position=position),
        ]))
        editor = (
            'm_EditorCurves:\n  - curve:\n      m_Curve:\n'
            '      - {time: 0, value: 0, outSlope: 0}\n      - {time: 1, value: 0}\n'
            '    path: Rig\n    attribute: m_LocalPosition.x\n    classID: 4'
        )
        self.assertEqual(parse_anim_text(runtime.replace('m_EditorCurves: []', editor)).unsupported_sections, ())
        changed = runtime.replace('m_EditorCurves: []', editor.replace('outSlope: 0', 'outSlope: 8'))
        self.assertEqual(parse_anim_text(changed).unsupported_sections, ('m_EditorCurves',))

    def test_weighted_vector_accepts_unweighted_flat_editor_components(self):
        position = tuple([
            Keyframe(0, 0, weighted_mode=3, out_weight=.6 if axis == 'x' else 0),
            Keyframe(1, int(axis == 'x'), weighted_mode=3, in_weight=.2 if axis == 'x' else 0),
        ] for axis in 'xyz')
        runtime = write_anim_text(AnimClipIR('Weighted position', transform_tracks=[
            TransformTrack('Rig', position=position),
        ]))
        editor = 'm_EditorCurves:\n' + ''.join(
            f'  - curve: {{m_Curve: [{first}, {last}]}}\n'
            f'    path: Rig\n    attribute: m_LocalPosition.{axis}\n    classID: 4\n'
            for axis, first, last in (
                ('x', '{time: 0, value: 0, weightedMode: 3, outWeight: 0.6}',
                 '{time: 1, value: 1, weightedMode: 3, inWeight: 0.2}'),
                ('y', '{time: 0, value: 0, weightedMode: 0}', '{time: 1, value: 0, weightedMode: 0}'),
                ('z', '{time: 0, value: 0, weightedMode: 0}', '{time: 1, value: 0, weightedMode: 0}'),
            )
        )
        text = runtime.replace('m_EditorCurves: []\n', editor)
        self.assertEqual(parse_anim_text(text).unsupported_sections, ())
        changed = text.replace('outWeight: 0.6}', 'outWeight: 0.61}')
        self.assertEqual(parse_anim_text(changed).unsupported_sections, ('m_EditorCurves',))

    def test_editor_scalar_tangent_difference_is_checked_as_segment_motion(self):
        keys = [Keyframe(0, 0), Keyframe(216, 0)]
        clip = AnimClipIR('Flat scalar', float_tracks=[FloatTrack('Rig', 'speed', 114, keys)])
        editor = ('m_EditorCurves:\n  - curve: {m_Curve: [{time: 0, value: 0, outSlope: 0.005}, '
                  '{time: 216, value: 0}]}\n    path: Rig\n    attribute: speed\n    classID: 114')
        self.assertAlmostEqual(evaluate_curve([Keyframe(0, 0, out_slope=.005), keys[-1]], 108), .135)
        text = write_anim_text(clip).replace('m_EditorCurves: []', editor)
        self.assertEqual(parse_anim_text(text).unsupported_sections, ('m_EditorCurves',))

    def test_scalar_transform_float_curves_back_identical_editor_mirrors(self):
        for attribute in ('m_LocalPosition.x', 'localEulerAnglesRaw.x'):
            with self.subTest(attribute=attribute):
                entry = (
                    '  - curve:\n      m_Curve:\n'
                    '      - time: 0\n        value: 0\n'
                    '        inSlope: -2\n        outSlope: 8\n'
                    '        weightedMode: 3\n        inWeight: 0.25\n        outWeight: 0.5\n'
                    '      - time: 1\n        value: 1\n'
                    '      m_PreInfinity: 2\n      m_PostInfinity: 4\n'
                    f'    path: Rig\n    attribute: {attribute}\n    classID: 4\n    script: {{fileID: 0}}\n'
                )
                text = f'AnimationClip:\n  m_FloatCurves:\n{entry}  m_EditorCurves:\n{entry}'
                self.assertEqual(parse_anim_text(text).unsupported_sections, ())

    def test_empty_runtime_curves_do_not_back_keyed_editor_curves(self):
        for runtime, editor, attribute in (
            ('Position', 'Editor', 'm_LocalPosition.x'),
            ('Rotation', 'EulerEditor', 'localEulerAngles.x'),
            ('Float', 'Editor', 'blendShape.Smile'),
        ):
            with self.subTest(runtime=runtime):
                binding = f'    attribute: {attribute}\n    path: Hips\n'
                text = (f'AnimationClip:\n  m_{runtime}Curves:\n  - curve:\n      m_Curve: []\n'
                        f'{binding}  m_{editor}Curves:\n  - curve:\n'
                        f'      m_Curve: [{{time: 0, value: 1}}]\n{binding}')
                self.assertEqual(parse_anim_text(text).unsupported_sections, (f'm_{editor}Curves',))

    def test_editor_float_mirror_requires_exact_component_identity_and_matching_keys(self):
        script_a = '{fileID: 11500000, guid: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa, type: 3}'
        script_b = script_a.replace('aaaaaaaa', 'bbbbbbbb')
        runtime = write_anim_text(AnimClipIR('Component identity', float_tracks=[
            FloatTrack('Rig', 'speed', 114, [Keyframe(0, 1)], script=script_a),
        ]))
        for class_id, script, time, value, expected in (
            (114, script_b, 0, 42, ('m_EditorCurves',)),
            (114, script_b, 0, 1, ('m_EditorCurves',)),
            (115, script_a, 0, 1, ('m_EditorCurves',)),
            (114, script_a, 0, 42, ('m_EditorCurves',)),
            (114, script_a, .001, 1, ('m_EditorCurves',)),
            (114, '{type: 3, guid: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa, fileID: 11500000}', 0, 1, ()),
        ):
            with self.subTest(class_id=class_id, script=script, time=time, value=value):
                entry = (f'\n  - curve: {{m_Curve: [{{time: {time}, value: {value}}}]}}\n'
                         f'    path: Rig\n    attribute: speed\n    classID: {class_id}\n    script: {script}')
                text = runtime.replace('m_EditorCurves: []', f'm_EditorCurves:{entry}')
                self.assertEqual(parse_anim_text(text).unsupported_sections, expected)

    def test_editor_euler_mirror_matches_runtime_orientations_between_keys(self):
        identity = tuple([Keyframe(0, value), Keyframe(1, value)] for value in (0, 0, 0, 1))
        for section in ('m_EditorCurves', 'm_EulerEditorCurves'):
            for value in (180, 360, 720):
                with self.subTest(section=section, value=value):
                    rotation = identity if value != 180 else tuple([Keyframe(0, v)] for v in (0, 0, 1, 0))
                    runtime = write_anim_text(AnimClipIR('Editor winding', transform_tracks=[
                        TransformTrack('Rig', rotation=rotation),
                    ]))
                    entry = (f'{section}:\n  - curve:\n      m_Curve: [{{time: 0, value: 0}}, '
                             f'{{time: 1, value: {value}}}]\n    attribute: localEulerAnglesRaw.z\n'
                             '    classID: 4\n    path: Rig')
                    text = runtime.replace(f'{section}: []', entry)
                    self.assertEqual(parse_anim_text(text).unsupported_sections, (section,))
        # The two authored knots match, but their tangents create a different midpoint.
        runtime = write_anim_text(AnimClipIR('Editor rotation', transform_tracks=[
            TransformTrack('Rig', rotation=identity),
        ]))
        for tangent, expected in ((0, ()), (720, ('m_EulerEditorCurves',))):
            entry = f'''m_EulerEditorCurves:
  - curve:
      m_Curve:
      - time: 0
        value: 0
        outSlope: {tangent}
      - time: 1
        value: 0
        inSlope: {-tangent}
    attribute: localEulerAngles.z
    classID: 4
    path: Rig'''
            self.assertEqual(parse_anim_text(runtime.replace('m_EulerEditorCurves: []', entry)).unsupported_sections,
                             expected)

    def test_editor_euler_excursion_is_not_backed_by_stationary_quaternion(self):
        rotation = tuple([Keyframe(time, value) for time in (0, .5, 1)] for value in (0, 0, 0, 1))
        runtime = write_anim_text(AnimClipIR('Stationary rotation', transform_tracks=[
            TransformTrack('Rig', rotation=rotation),
        ]))
        for values in (
            '{time: 0, value: 0}, {time: 0.5, value: 4}, {time: 1, value: 0}',
            '{time: 0, value: 0, outSlope: 32}, {time: 0.5, value: 0, inSlope: -32}, {time: 1, value: 0}',
        ):
            with self.subTest(values=values):
                flat = '{time: 0, value: 0}, {time: 0.5, value: 0}, {time: 1, value: 0}'
                editor = 'm_EulerEditorCurves:\n' + ''.join(
                    f'  - curve: {{m_Curve: [{values if axis == "z" else flat}]}}\n'
                    f'    path: Rig\n    attribute: localEulerAngles.{axis}\n    classID: 4\n    flags: 0\n'
                    for axis in 'xyz'
                )
                text = runtime.replace('m_EulerEditorCurves: []\n', editor)
                self.assertEqual(parse_anim_text(text).unsupported_sections, ('m_EulerEditorCurves',))

    def test_unity_baked_euler_triplet_matches_quaternion_knots(self):
        from dotanim.core.math_utils import unity_euler_to_quat

        angles = (15, 30, 45)
        rotation = tuple([Keyframe(0, start), Keyframe(.5, end)] for start, end in
                         zip((1, 0, 0, 0), unity_euler_to_quat(*angles), strict=True))
        runtime = write_anim_text(AnimClipIR('Baked triplet', transform_tracks=[
            TransformTrack('Rig', rotation=(*rotation[1:], rotation[0])),
        ]))
        editor = 'm_EulerEditorCurves:\n' + ''.join(
            f'  - curve: {{m_Curve: [{{time: 0, value: 0}}, {{time: 0.5, value: {angle}}}]}}\n'
            f'    path: Rig\n    attribute: localEulerAngles.{axis}\n    classID: 4\n    flags: 0\n'
            for axis, angle in zip('xyz', angles, strict=True)
        )
        text = runtime.replace('m_EulerEditorCurves: []\n', editor)
        self.assertEqual(parse_anim_text(text).unsupported_sections, ())

    def test_baked_euler_mirror_crosses_unitys_signed_angle_boundary(self):
        from dotanim.core.math_utils import unity_euler_to_quat

        angles = (175, -175)
        quaternions = [unity_euler_to_quat(0, 0, angle) for angle in angles]
        rotation = tuple([Keyframe(time, quat[index]) for time, quat in enumerate(quaternions)]
                         for index in (1, 2, 3, 0))
        runtime = write_anim_text(AnimClipIR('Baked wrap', transform_tracks=[TransformTrack('Rig', rotation=rotation)]))
        section = 'm_EulerEditorCurves:\n' + ''.join(
            f'  - curve: {{m_Curve: [{{time: 0, value: {first}}}, {{time: 1, value: {last}}}]}}\n'
            f'    path: Rig\n    attribute: localEulerAngles.{axis}\n    classID: 4\n    flags: 0\n'
            for axis, (first, last) in zip('xyz', ((0, 0), (0, 0), angles), strict=True)
        )
        self.assertEqual(parse_anim_text(runtime.replace('m_EulerEditorCurves: []', section)).unsupported_sections, ())

    def test_small_preview_flags_unbacked_editor_curve(self):
        clip = AnimClipIR('Preview with editor data', float_tracks=[FloatTrack('Rig', 'speed', 114, [Keyframe(0, 1)])])
        runtime = write_anim_text(clip)
        editor = ('m_EditorCurves:\n  - curve: {m_Curve: [{time: 0, value: 42}]}\n'
                  '    path: Rig\n    attribute: speed\n    classID: 114')
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'preview.anim')
            path.write_text(runtime.replace('m_EditorCurves: []', editor), encoding='utf-8')
            self.assertEqual(inspect_anim_preview(path).unsupported_sections, ('m_EditorCurves',))
            path.write_text(runtime.replace('m_EditorCurves: []', editor.replace('42', '1')), encoding='utf-8')
            self.assertEqual(inspect_anim_preview(path).unsupported_sections, ())

    def test_small_preview_reads_complete_clip_facts(self):
        keys = [Keyframe(.25, 0), Keyframe(1.25, 100)]
        clip = AnimClipIR('Preview', ClipType.HUMANOID, 30, float_tracks=[
            FloatTrack('', 'Spine Front-Back', 95, keys), FloatTrack('Face', 'blendShape.Smile', 137, keys),
        ], events=[AnimEvent(time=.5, function_name='Step')],
            settings=ClipSettings(start_time=.25, stop_time=1.25, loop_time=True))
        text = write_anim_text(clip).replace('m_PPtrCurves: []', 'm_PPtrCurves:\n  - curve: []')
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'preview.anim')
            path.write_text(text, encoding='utf-8')
            self.assertEqual(inspect_anim_preview(path), AnimHeaderPreview(
                'Preview', 'Humanoid', 30.0, .25, 1.25, True, True, True, 1, ('m_PPtrCurves',), True,
            ))

    def test_large_preview_reads_windows_and_checks_middle_for_integer_curves(self):
        head = (
            b'AnimationClip:\n  m_Name: Large Clip\n  m_PositionCurves:\n  - path: Hips\n'
            b'  m_FloatCurves:\n  - attribute: blendShape.Blink\n    classID: 137\n    path: Face\n'
            b'  m_EditorCurves:\n  - curve:\n      m_Curve:\n'
        )
        middle = b'      - time: 0\n        m_SampleRate: invalid\n' * 15000
        tail = (
            b'  m_SampleRate: 48\n  m_Legacy: 1\n  m_CompressedRotationCurves: [unsupported]\n'
            b'  m_AnimationClipSettings:\n    m_StartTime: .5\n    m_StopTime: 2.5\n    m_LoopTime: 0\n'
            b'  m_Events:\n  - time: 1\n    functionName: Step\n  - time: 2\n    functionName: Stop\n'
        )
        data = head + middle + tail
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'large.anim')
            path.write_bytes(data)
            stream = BytesIO(data)
            with (
                path.open('rb') as descriptor,
                patch.object(stream, 'fileno', return_value=descriptor.fileno()),
                patch.object(Path, 'open', return_value=stream),
                patch.object(stream, 'read', wraps=stream.read) as read,
                patch.object(stream, 'seek', wraps=stream.seek) as seek,
            ):
                preview = inspect_anim_preview(path)
            head_end, tail_start = 512 * 1024 + 1, len(data) - 128 * 1024
            self.assertEqual([call.args for call in read.call_args_list],
                             [(head_end,), (128 * 1024 + 1,), (tail_start - head_end + 4096,)])
            self.assertEqual([call.args for call in seek.call_args_list],
                             [(0, os.SEEK_END), (tail_start - 1,), (head_end,)])
            self.assertEqual(preview, AnimHeaderPreview(
                'Large Clip', 'Legacy', 48.0, .5, 2.5, False, True, True, 2,
                ('m_CompressedRotationCurves',), False,
            ))
            self.assertEqual(preview.stop_time - preview.start_time, 2.0)

    def test_large_preview_rejects_a_later_document_in_the_tail(self):
        first = b'AnimationClip:\n  m_Name: First\n  m_SampleRate: 24\n  m_Legacy: 0\n'
        second = b'--- !u!74 &2\nAnimationClip:\n'
        padding = b'  # padding inside an AnimationClip\n' * 10000
        later_fields = (b'  m_Name: Second\n  m_SampleRate: broken\n  m_Legacy: 1\n'
                        b'  m_AnimationClipSettings:\n    m_StopTime: 3\n')
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'multi.anim')
            for rate in (b'120', b'broken'):
                with self.subTest(rate=rate):
                    path.write_bytes(first + padding + second + padding + later_fields.replace(b'broken', rate))
                    preview = inspect_anim_preview(path)
                    self.assertFalse(preview.complete)
                    self.assertEqual((preview.name, preview.sample_rate, preview.stop_time), ('First', 24., None))
                    self.assertNotEqual(preview.clip_type, 'Legacy')

    def test_large_unity_humanoid_preview_recovers_middle_timing(self):
        keys = b'      - time: 0\n        value: 0\n' * 25_000
        data = (
            b'AnimationClip:\n  m_Name: Humanoid\n  m_Legacy: 0\n  m_FloatCurves:\n'
            b'  - attribute: RootT.x\n    classID: 95\n  - curve:\n      m_Curve:\n' + keys
            + b'    attribute: RootT.y\n    classID: 95\n  m_SampleRate: 30 # FPS\n'
            b'  m_AnimationClipSettings:\n    m_StartTime: .25\n    m_StopTime: 13.5\n    m_LoopTime: 1\n'
            b'  m_EditorCurves:\n  - curve:\n      m_Curve:\n' + keys
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'humanoid.anim')
            path.write_bytes(data)
            self.assertEqual(inspect_anim_preview(path), AnimHeaderPreview(
                'Humanoid', 'Humanoid', 30., .25, 13.5, True, True, False, 0, (), False,
            ))

    def test_large_unity_generic_preview_recovers_split_middle_fields(self):
        head = (b'AnimationClip:\r\n  m_Name: Generic\r\n  m_Legacy: 0\r\n'
                b'  m_RotationCurves:\r\n  - path: Hips\r\n')
        runtime_end = b'  m_FloatCurves: [ ] # no float tracks\r\n'
        rate = b'  m_SampleRate: 60\r\n'
        first_read_end = 512 * 1024 + 1 + 256 * 1024
        rate_offset = first_read_end - 7
        data = (head + b'    #').ljust(rate_offset - len(runtime_end) - 2, b'x') + b'\r\n' + runtime_end + rate
        settings_start = b'  m_AnimationClipSettings:\r\n    m_StartTime: 0'
        settings_offset = first_read_end + 256 * 1024 - len(settings_start)
        data = (
            (data + b'  #').ljust(settings_offset - 2, b'x') + b'\r\n' + settings_start
            + b'\r\n    m_StopTime: 0.0001\r\n    m_LoopTime: 0\r\n'
            b'  m_EditorCurves:\r\n  - curve:\r\n      m_Curve:\r\n'
            + b'      - time: 0\r\n        value: 0\r\n' * 25_000
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'generic.anim')
            path.write_bytes(data)
            self.assertEqual(inspect_anim_preview(path), AnimHeaderPreview(
                'Generic', 'Generic', 60., 0., .0001, False, True, False, 0, (), False,
            ))

    def test_large_preview_closes_first_float_track_using_initial_read(self):
        track = (b'  - serializedVersion: 2\n    curve:\n      m_Curve:\n'
                 + b'      - time: 0\n        value: 0\n' * 5_200)
        data = (b'AnimationClip:\n  m_Name: AssetRipper\n  m_Legacy: 0\n  m_FloatCurves:\n'
                + track + b'    attribute: RootT.x\n    classID: 95\n    path: ""\n' + track * 3
                + b'    attribute: RootT.y\n    classID: 95\n  m_SampleRate: 30\n'
                b'  m_AnimationClipSettings:\n    m_StartTime: 0\n    m_StopTime: 2\n    m_LoopTime: 0\n')
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'assetripper.anim')
            path.write_bytes(data)
            with (
                path.open('rb') as stream,
                patch.object(Path, 'open', return_value=stream),
                patch.object(stream, 'read', wraps=stream.read) as read,
                patch.object(stream, 'seek', wraps=stream.seek) as seek,
            ):
                preview = inspect_anim_preview(path)
            head_end, tail_start = 512 * 1024 + 1, len(data) - 128 * 1024
            self.assertEqual([call.args for call in read.call_args_list],
                             [(head_end,), (128 * 1024 + 1,), (tail_start - head_end + 4096,)])
            self.assertEqual([call.args for call in seek.call_args_list],
                             [(0, os.SEEK_END), (tail_start - 1,), (head_end,)])
            self.assertEqual(preview, AnimHeaderPreview(
                'AssetRipper', 'Humanoid', 30., 0., 2., False, True, False, 0, (), False,
            ))

    def test_large_preview_stops_at_middle_document_boundary(self):
        head = b'AnimationClip:\r\n  m_Name: First\r\n  m_Legacy: 0\r\n  m_FloatCurves:\r\n'
        second = (b'--- !u!74 &2\r\nAnimationClip:\r\n  m_FloatCurves:\r\n'
                  b'  - attribute: RootT.x\r\n    classID: 95\r\n'
                  b'  m_SampleRate: 60\r\n  m_AnimationClipSettings:\r\n    m_StopTime: 3\r\n    m_LoopTime: 1\r\n')
        tail = b'  m_EditorCurves:\r\n  - curve:\r\n      m_Curve:\r\n' + b'      - time: 0\r\n' * 25_000
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'multi.anim')
            for boundary_offset in (250 * 1024, 512 * 1024 - 1, 768 * 1024 - 1):
                with self.subTest(boundary_offset=boundary_offset):
                    path.write_bytes((head + b'  #').ljust(boundary_offset - 2, b'x') + b'\r\n' + second + tail)
                    self.assertEqual(inspect_anim_preview(path), AnimHeaderPreview(
                        'First', 'Type pending import', None, None, None, None, False, False, 0, (), False,
                    ))

    def test_large_preview_caps_streaming_before_middle_metadata(self):
        from dotanim.core.codec import yaml_parser

        head_limit, window, cap = 512 * 1024, 128 * 1024, 768 * 1024
        head = b'AnimationClip:\n  m_Name: Capped\n  m_Legacy: 0\n  m_RotationCurves:\n  - path: Hips\n'
        padding = b'    # padding\n' * 75_000
        metadata = (b'  m_FloatCurves: []\n  m_SampleRate: 60\n'
                    b'  m_AnimationClipSettings:\n    m_StartTime: 0\n    m_StopTime: 3\n    m_LoopTime: 1\n')
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'capped.anim')
            path.write_bytes(head + padding + metadata + b'  m_EditorCurves:\n' + padding)
            with (
                path.open('rb') as stream,
                patch.object(Path, 'open', return_value=stream),
                patch.object(yaml_parser, '_MIDDLE_SCAN_LIMIT', cap),
                patch.object(stream, 'read', wraps=stream.read) as read,
                patch.object(stream, 'seek', wraps=stream.seek) as seek,
            ):
                preview = inspect_anim_preview(path)
            self.assertEqual(seek.call_args_list[-1].args, (head_limit + 1,))
            reads = [call.args[0] for call in read.call_args_list]
            self.assertEqual(reads[:2], [head_limit + 1, window + 1])
            self.assertEqual(reads[2:], [256 * 1024, window + cap - (head_limit + 1) - 256 * 1024])
            self.assertEqual(preview, AnimHeaderPreview(
                'Capped', 'Type pending import', None, None, None, None, True, False, 0, (), False,
            ))

    def test_growing_preview_file_stays_bounded_after_descriptor_validation(self):
        from dotanim.core.codec import yaml_parser

        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'growing.anim')
            path.write_bytes(b'AnimationClip:\n  m_Name: Growing\n')
            with path.open('rb') as stream, path.open('ab') as writer:
                def grow_after_stat(fd):
                    info = os.fstat(fd)
                    writer.write(b'  # padding\n' * 50000)
                    writer.flush()
                    return info

                with (
                    patch.object(Path, 'open', return_value=stream),
                    patch.object(yaml_parser, 'fstat', side_effect=grow_after_stat),
                    patch.object(stream, 'read', wraps=stream.read) as read,
                ):
                    preview = inspect_anim_preview(path)
            self.assertFalse(preview.complete)
            self.assertEqual(preview.name, 'Growing')
            self.assertEqual([call.args for call in read.call_args_list], [(512 * 1024 + 1,), (128 * 1024 + 1,)])

    def test_large_preview_keeps_first_complete_tail_line(self):
        head = b'AnimationClip:\n  m_Name: Boundary\n'
        rate = b'  m_SampleRate: 48\n'
        tail = rate + b'  #' + b'x' * (128 * 1024 - len(rate) - 4) + b'\n'
        self.assertEqual(len(tail), 128 * 1024)
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'tail.anim')
            path.write_bytes(head + b'  # middle\n' * 50000 + tail)
            preview = inspect_anim_preview(path)
            self.assertFalse(preview.complete)
            self.assertEqual(preview.sample_rate, 48.)

    def test_inspect_anim_header_without_reading_key_values(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'preview.anim')
            path.write_text(
                'AnimationClip:\n  m_Name: Preview\n  m_FloatCurves:\n'
                '  - curve:\n      m_Curve:\n      - time: broken\n'
                '    attribute: Spine Front-Back\n    path: ""\n    classID: 95\n',
                encoding='utf-8',
            )
            self.assertEqual(inspect_anim_header(path), ('Preview', 'Humanoid', None))
            path.write_text('GameObject:\n  m_Name: Other\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'No AnimationClip mapping'):
                inspect_anim_header(path)

    def test_inspect_anim_header_keeps_float_path_across_nested_keys(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'preview.anim')
            path.write_text(
                'AnimationClip:\n  m_Name: Preview\n  m_FloatCurves:\n'
                '  - path: ChildMesh\n    curve:\n      m_Curve:\n'
                '      - serializedVersion: 3\n        time: 0\n'
                '      - serializedVersion: 3\n        time: 1\n'
                '    attribute: RootT.x\n    classID: 95\n  m_SampleRate: 24\n',
                encoding='utf-8',
            )
            self.assertEqual(inspect_anim_header(path), ('Preview', 'Generic', 24.0))

    def test_inspect_anim_header_recognizes_class_and_script_bindings(self):
        cases = (
            ('114 # MonoBehaviour', '    script: {fileID: 0}\n', 'Generic'),
            ('95', '    script: # Object reference\n      fileID: 11500000\n      guid: abc123\n      type: 3\n',
             'Generic'),
            ('95', '    script:\n      fileID: 0\n', 'Humanoid'),
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'preview.anim')
            for class_id, script, kind in cases:
                with self.subTest(class_id=class_id, script=script):
                    path.write_text(
                        'AnimationClip:\n  m_Name: Preview\n  m_FloatCurves:\n'
                        f'  - attribute: RootT.x\n    classID: {class_id}\n{script}'
                        '    path: ""\n  m_SampleRate: 24\n', encoding='utf-8',
                    )
                    self.assertEqual(inspect_anim_header(path), ('Preview', kind, 24.0))

    def test_inspect_anim_header_defers_classification_for_truncated_float_track(self):
        prefix = (
            b'AnimationClip:\n  m_Name: Preview\n  m_SampleRate: 24\n  m_FloatCurves:\n'
            b'  - attribute: RootT.x\n    classID: 95\n'
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'preview.anim')
            padding = b'    # Padding inside the track\n' * 10000
            path.write_bytes(prefix + padding + b'    script:\n      fileID: 11500000\n' + padding)
            self.assertEqual(inspect_anim_header(path), ('Preview', 'Type pending import', 24.0))
            path.write_bytes(prefix + b'    script:\n      fileID: 11500000\n')
            self.assertEqual(inspect_anim_header(path), ('Preview', 'Generic', 24.0))

    def test_truncated_humanoid_preview_waits_for_legacy_flag(self):
        prefix = (b'AnimationClip:\n  m_FloatCurves:\n  - attribute: RootT.x\n'
                  b'    classID: 95\n  m_Name: Preview\n  m_SampleRate: 24\n')
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'preview.anim')
            padding = b'  # Padding between metadata fields\n' * 9000
            path.write_bytes(prefix + padding + b'  m_Legacy: 1\n' + padding)
            self.assertEqual(inspect_anim_header(path), ('Preview', 'Type pending import', 24.0))
            path.write_bytes(prefix + padding + padding + b'  m_Legacy: 1\n')
            self.assertEqual(inspect_anim_header(path), ('Preview', 'Legacy', 24.0))
            path.write_bytes(prefix + padding + padding + b'  m_Legacy: 0\n')
            self.assertEqual(inspect_anim_header(path), ('Preview', 'Humanoid', 24.0))
            path.write_bytes(prefix + b'  m_Legacy: 1\n')
            self.assertEqual(inspect_anim_header(path), ('Preview', 'Legacy', 24.0))
            self.assertEqual(parse_anim_file(path).clip_type, ClipType.LEGACY)

    def test_generic_parameter_with_humanoid_prefix(self):
        track = FloatTrack('', 'LeftHand.GripStrength', 95, [Keyframe(0, 0), Keyframe(1, 1)])
        clip = AnimClipIR('Grip', float_tracks=[track])
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'grip.anim')
            write_anim_file(clip, path)
            self.assertEqual(parse_anim_file(path).clip_type, ClipType.GENERIC)
            self.assertEqual(inspect_anim_header(path)[1], 'Generic')

    def test_invalid_sample_rate_rejected_by_parser_and_preview(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'bad-rate.anim')
            for rate in ('-5', '0', '.nan', '.inf', '-Infinity'):
                path.write_text(f'AnimationClip:\n  m_SampleRate: {rate}\n', encoding='utf-8')
                for reader in (parse_anim_file, inspect_anim_header):
                    with self.subTest(rate=rate, reader=reader.__name__):
                        with self.assertRaisesRegex(ValueError, 'sample rate must be a positive finite number'):
                            reader(path)

    def test_boolean_fields_reject_invalid_tokens(self):
        for expected, tokens in ((True, ('1', 'true', 'yes', 'y', 'on')), (False, ('0', 'false', 'no', 'n', 'off'))):
            for token in tokens:
                with self.subTest(token=token):
                    self.assertIs(parse_bool(f'{token.upper()} # comment'), expected)
        for reader, text in ((parse_anim_text, 'AnimationClip:\n  m_Legacy: typo\n'),
                             (parse_human_description_text, 'humanDescription:\n  hasTranslationDoF: typo\n')):
            with self.subTest(reader=reader.__name__):
                with self.assertRaisesRegex(ValueError, "Invalid boolean value: 'typo'"):
                    reader(text)

    def test_keyframe_tangents_and_weights_are_validated(self):
        for section, scalar in (('m_FloatCurves', '{}'), ('m_PositionCurves', '{{x: {}, y: 0, z: 0}}')):
            def read(field, value):
                return parse_anim_text(f'AnimationClip:\n  {section}:\n  - curve:\n      m_Curve:\n'
                                       f'      - time: 0\n        value: {scalar.format(1)}\n'
                                       f'        {field}: {scalar.format(value)}\n')

            for field in ('inSlope', 'outSlope', 'inWeight', 'outWeight'):
                invalid = ('.nan',) if field.endswith('Slope') else ('.nan', '.inf', '-Infinity')
                for number in invalid:
                    with self.subTest(section=section, field=field, number=number):
                        with self.assertRaisesRegex(ValueError, 'keyframe values must be finite'):
                            read(field, number)
            for number in ('Infinity', '-Infinity'):
                clip = read('outSlope', number)
                keys = clip.float_tracks[0].keyframes if clip.float_tracks else clip.transform_tracks[0].position[0]
                self.assertEqual(keys[0].out_slope, float(number))
                self.assertEqual(evaluate_curve([*keys, Keyframe(1, 2)], 0.5), 1)

    def test_unicode_and_legacy_infinity_float_spellings(self):
        for token, expected in (
            ('∞', inf), ('+∞', inf), ('-∞', -inf), ('\u2212∞', -inf), ('∞ # comment', inf),
            ('.inf', inf), ('+.inf', inf), ('-.inf', -inf), ('.Inf', inf),
            ('1.#INF', inf), ('+1.#INF', inf), ('-1.#INF', -inf),
        ):
            with self.subTest(token=token):
                self.assertEqual(parse_float(token), expected)
        for token in ('.nan', '.NaN', '1.#QNAN', '-1.#QNAN', '1.#IND', '-1.#IND', '1.#SNAN'):
            with self.subTest(nan_token=token):
                self.assertTrue(isnan(parse_float(token)))
        self.assertEqual(parse_vector('{x: ∞, y: -∞, z: \u2212∞}', 'xyz'), (inf, -inf, -inf))

        clip = parse_anim_text('''AnimationClip:
  m_Name: AssetRipperInfinity
  m_SampleRate: 30
  m_PositionCurves:
  - curve:
      m_Curve:
      - time: 0
        value: {x: 0.1, y: 0.2, z: 0.3}
        inSlope: {x: ∞, y: ∞, z: ∞}
        outSlope: {x: 0.5, y: 0.0, z: -0.5}
      - time: 1
        value: {x: 0.6, y: 0.2, z: -0.2}
        inSlope: {x: 0.5, y: 0.0, z: -0.5}
        outSlope: {x: 0, y: 0, z: 0}
    path: path_2033799690
  m_FloatCurves:
  - curve:
      m_Curve:
      - time: 0
        value: 0.25
        inSlope: ∞
        outSlope: -∞
      - time: 1
        value: 0.75
        inSlope: \u2212∞
        outSlope: 0
    attribute: Spine Front-Back
    path:
    classID: 95
''')
        pos_x = clip.transform_tracks[0].position[0]
        self.assertEqual(pos_x[0].in_slope, inf)
        self.assertAlmostEqual(evaluate_curve(pos_x, 0.5), 0.35, places=6)
        float_keys = clip.float_tracks[0].keyframes
        self.assertEqual((float_keys[0].in_slope, float_keys[0].out_slope, float_keys[1].in_slope), (inf, -inf, -inf))
        self.assertEqual(evaluate_curve(float_keys, 0.5), 0.25)
        for keys in (pos_x, float_keys):
            for point in unity_keyframes_to_blender_bezier(keys, 30.0):
                self.assertTrue(all(isfinite(v) for v in (
                    point.frame, point.value, *point.handle_left, *point.handle_right,
                )))
        for bad_yaml in (
            'AnimationClip:\n  m_SampleRate: ∞\n',
            'AnimationClip:\n  m_FloatCurves:\n  - curve:\n      m_Curve:\n      - time: ∞\n        value: 0\n',
            'AnimationClip:\n  m_FloatCurves:\n  - curve:\n      m_Curve:\n      - time: 0\n        value: ∞\n',
            'AnimationClip:\n  m_FloatCurves:\n  - curve:\n      m_Curve:\n      - time: 0\n        value: 0\n        inWeight: ∞\n',
            'AnimationClip:\n  m_FloatCurves:\n  - curve:\n      m_Curve:\n      - time: 0\n        value: 0\n        inSlope: 1.#QNAN\n',
        ):
            with self.subTest(bad_yaml=bad_yaml):
                with self.assertRaises(ValueError):
                    parse_anim_text(bad_yaml)

    def test_block_object_references_round_trip(self):
        clip = parse_anim_text('''AnimationClip:
  m_Name: References
  m_FloatCurves:
  - attribute: ScriptValue
    classID: 114
    script:
      fileID: 11500000
      guid: abc12300000000000000000000000000
      type: 3
  m_AnimationClipSettings:
    m_AdditiveReferencePoseClip:
      fileID: 7400000
      guid: def45611111111111111111111111111 # Pose clip
      type: 2
    m_HasAdditiveReferencePose: 1
  m_Events:
  - objectReferenceParameter:
      fileID: 2100000
      guid: fed32122222222222222222222222222
      type: 2
    functionName: ApplyReference
''')
        event, = clip.events
        track, = clip.float_tracks
        self.assertEqual(event.object_reference_parameter.to_yaml(),
                         '{fileID: 2100000, guid: fed32122222222222222222222222222, type: 2}')
        self.assertEqual(clip.settings.additive_reference_pose_clip.to_yaml(),
                         '{fileID: 7400000, guid: def45611111111111111111111111111, type: 2}')
        self.assertTrue(clip.settings.has_additive_reference_pose)
        self.assertEqual(event.function_name, 'ApplyReference')
        self.assertEqual(track.script.to_yaml(),
                         '{fileID: 11500000, guid: abc12300000000000000000000000000, type: 3}')
        self.assertEqual(parse_anim_text(write_anim_text(clip)), clip)

    def test_multiline_flow_object_references_strip_only_comments(self):
        clip = parse_anim_text('''AnimationClip:
  m_FloatCurves:
  - attribute: ScriptValue
    classID: 114
    script: {fileID: 11500000, # ignore this closing brace }
      guid: deadbeef, # script GUID
      type: 3} # script type
  m_AnimationClipSettings:
    m_AdditiveReferencePoseClip: {fileID: 7400000, # pose
      guid: "abc #def}", type: 2} # keep the quoted hash
  m_Events:
  - objectReferenceParameter: {fileID: 2100000, # audio
      guid: 'fed'' #321}', # reference GUID
      type: 2}
    functionName: ApplyReference
''')
        self.assertEqual(clip.float_tracks[0].script.to_yaml(), '{fileID: 11500000, guid: deadbeef, type: 3}')
        self.assertEqual(clip.settings.additive_reference_pose_clip.to_yaml(), '{fileID: 7400000, guid: "abc #def}", type: 2}')
        self.assertEqual(clip.events[0].object_reference_parameter.to_yaml(), "{fileID: 2100000, guid: 'fed'' #321}', type: 2}")
        with self.assertRaisesRegex(ValueError, 'Invalid Unity object reference'):
            write_anim_text(clip)

    def test_align_keys_preserves_weighted_cubic_and_knot_derivatives(self):
        keys = [Keyframe(0., -1., out_slope=4., weighted_mode=2, out_weight=.65),
                Keyframe(2., 2., in_slope=-3., weighted_mode=1, in_weight=.18)]
        times = [0., .23, .71, 1.8, 2.]
        aligned = align_keys(keys, times, 2, 2)
        self.assertEqual([key.time for key in aligned], times)
        for i in range(101):
            time = i / 50
            self.assertAlmostEqual(evaluate_curve(aligned, time), evaluate_curve(keys, time), places=12)
        for key in aligned[1:-1]:
            h = 1e-6
            slope = (evaluate_curve(keys, key.time + h) - evaluate_curve(keys, key.time - h)) / (2 * h)
            self.assertAlmostEqual(key.in_slope, slope, places=8)
            self.assertAlmostEqual(key.out_slope, slope, places=8)
            self.assertEqual(key.weighted_mode, 3)
        self.assertEqual((keys[0].out_weight, keys[1].in_weight), (.65, .18))

    def test_align_periodic_derivatives_and_unweighted_subdivision(self):
        for weighted in (False, True):
            keys = [Keyframe(0, 0, out_slope=3), Keyframe(1, 0, in_slope=-1)]
            if weighted:
                keys[0].weighted_mode, keys[0].out_weight = 2, .45
                keys[1].weighted_mode, keys[1].in_weight = 1, .15
            for mode in (0, 1, 3, 4):
                with self.subTest(weighted=weighted, mode=mode):
                    times = [-1, -.8, -.3, 0, .6, 1, 1.2, 1.7, 2]
                    aligned = align_keys(keys, times, mode, mode)
                    if not weighted:
                        self.assertTrue(all(key.weighted_mode == 0 for key in aligned))
                    for index in (1, 2, 4, 6, 7):
                        key = aligned[index]
                        h = 1e-6
                        slope = (evaluate_curve(keys, key.time + h, mode, mode)
                                 - evaluate_curve(keys, key.time - h, mode, mode)) / (2 * h)
                        self.assertAlmostEqual(key.in_slope, slope, places=8)
                        self.assertAlmostEqual(key.out_slope, slope, places=8)
                    for i in range(-99, 200):
                        time = i / 100
                        self.assertAlmostEqual(evaluate_curve(aligned, time),
                                               evaluate_curve(keys, time, mode, mode), places=11)

    def test_align_fractional_ping_pong_turns(self):
        keys = [Keyframe(.1, 0, out_slope=2), Keyframe(.1 + .2, 1, in_slope=3)]
        times = [.1 + i * .2 for i in range(-4, 5)]
        aligned = align_keys(keys, times, 0, 0)
        for i, key in enumerate(aligned[1:-1], 1):
            self.assertEqual((key.in_slope, key.out_slope), (3, -3) if i % 2 else (-2, 2))

    def test_align_sparse_periodic_knots_across_seams(self):
        keys = [Keyframe(0, 0), Keyframe(1, 1)]
        for mode, sign in ((0, -1), (1, 1)):
            aligned = align_keys(keys, [-2, -.25, 0, 1, 1.25, 3], mode, mode)
            for key in (aligned[1], aligned[-2]):
                self.assertAlmostEqual(key.in_slope, sign * 1.125)
                self.assertAlmostEqual(key.out_slope, sign * 1.125)
        clamped = align_keys(keys, [-1, 0, .25, 1, 2], 2, 2)
        self.assertEqual((clamped[0].out_slope, clamped[-1].in_slope), (0, 0))

    def test_weights_clamp_only_during_evaluation_and_handle_conversion(self):
        for outgoing, incoming in ((-.5, 2.5), (2.5, -.5), (.2, .6)):
            keys = [Keyframe(0, 0, weighted_mode=2, out_weight=outgoing),
                    Keyframe(1, 1, weighted_mode=1, in_weight=incoming)]
            values = [evaluate_curve(keys, i / 100) for i in range(101)]
            self.assertEqual(values, sorted(values))
            points = unity_keyframes_to_blender_bezier(keys, 30, 0)
            self.assertEqual(len(points), 2)
            self.assertAlmostEqual(points[0].handle_right[0], 30 * min(1, max(0, outgoing)))
            self.assertAlmostEqual(points[1].handle_left[0], 30 * (1 - min(1, max(0, incoming))))
            for point in points:
                self.assertTrue(all(map(isfinite, (*point.handle_left, *point.handle_right))))
            self.assertEqual((keys[0].out_weight, keys[1].in_weight), (outgoing, incoming))

    def test_curve_infinity(self):
        keys = [Keyframe(0, 0, out_slope=4), Keyframe(1, 4, in_slope=4)]
        # Unity 6000.6.11f1 AnimationCurve.Evaluate wraps 0 as PingPong and 1 as Loop.
        # Code 4 is a compatibility expectation. SampleAnimation clamps this probe.
        for mode, expected in ((0, (1, 3)), (1, (3, 1)), (2, (0, 4)), (3, (3, 1)), (4, (1, 3))):
            with self.subTest(mode=mode):
                self.assertAlmostEqual(evaluate_curve(keys, -0.25, pre_infinity=mode), expected[0])
                self.assertAlmostEqual(evaluate_curve(keys, 1.25, post_infinity=mode), expected[1])

    def test_mixed_curve_infinity_on_offset_ramp(self):
        keys = [Keyframe(.125, 0, out_slope=1), Keyframe(1.125, 1, in_slope=1)]
        for pre, post, before, after in ((0, 1, .125, .25), (1, 0, .875, .75), (2, 1, 0, .25), (0, 2, .125, 1)):
            with self.subTest(pre=pre, post=post):
                self.assertAlmostEqual(evaluate_curve(keys, 0, pre, post), before)
                self.assertAlmostEqual(evaluate_curve(keys, .375, pre, post), .25)
                self.assertAlmostEqual(evaluate_curve(keys, 1.375, pre, post), after)

    def test_raw_infinity_codes_survive_yaml_round_trip(self):
        for pre, post in ((0, 1), (1, 0), (3, 0), (1, 4), (4, 3), (2, 2)):
            with self.subTest(pre=pre, post=post):
                fields = f'      m_PreInfinity: {pre}\n      m_PostInfinity: {post}\n'
                clip = parse_anim_text(
                    'AnimationClip:\n  m_FloatCurves:\n  - curve:\n'
                    '      m_Curve:\n      - time: 0\n        value: 0\n      - time: 1\n        value: 1\n'
                    f'{fields}    path: Mesh\n    attribute: blendShape.Smile\n    classID: 137\n'
                )
                text = write_anim_text(clip)
                self.assertIn(fields, text)
                track, = parse_anim_text(text).float_tracks
                self.assertEqual((track.pre_infinity, track.post_infinity), (pre, post))
                self.assertEqual([(key.time, key.value) for key in track.keyframes], [(0, 0), (1, 1)])

    def test_write_anim_file_keeps_destination_on_serialization_error(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'existing.anim')
            original = b'animation already on disk\n'
            path.write_bytes(original)
            track = TransformTrack('Hips', position=([Keyframe(0., 1.)], [], []))
            clip = AnimClipIR('Invalid', transform_tracks=[track])
            with self.assertRaisesRegex(ValueError, 'requires equal component key counts'):
                write_anim_file(clip, path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_muscles_and_root(self):
        mapping = {'Hips': 'pelvis', 'Spine': 'spine'}
        identity = (1., 0., 0., 0.)
        rest = {name: compose_trs((0., height, 0.), identity, (1., 1., 1.))
                for name, height in [('pelvis', 1.), ('spine', 1.3)]}
        calibration = calibrate_humanoid_rig(rest, mapping, parent_map={'pelvis': None, 'spine': 'pelvis'})
        muscles = {'Spine Front-Back': 0.42, 'Spine Left-Right': -0.25, 'Spine Twist Left-Right': 0.17}
        root_t, root_q = (0.7, 1.2, -0.3), (0.8, 0., 0.6, 0.)
        pose = solve_humanoid_frame_forward(muscles, root_t, root_q, calibration)
        solved, position, orientation = solve_humanoid_frame_inverse(pose, calibration)
        for name, value in muscles.items():
            self.assertAlmostEqual(solved[name], value)
        for actual, expected in zip(position, root_t, strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(abs(quat_dot(orientation, root_q)), 1.)

    def test_human_template(self):
        mapping = {'Hips': 'Root #1', 'LeftThumbProximal': 'Left Thumb: base'}
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'Avatar.ht')
            write_human_template_file(mapping, path)
            self.assertIn('Left Thumb Proximal:', path.read_text('utf-8'))
            self.assertEqual(parse_human_template_file(path), mapping)


class AvatarMetadata(unittest.TestCase):
    def test_fbx_writer_rejects_empty_human_bone_keys(self):
        path = Path(self.enterContext(TemporaryDirectory())) / 'avatar.fbx.meta'
        for name in ('', '  '):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'Unknown human bone'):
                write_fbx_meta_file({name: 'Root'}, path)
            self.assertFalse(path.exists())

    def test_flow_style_human_description_preserves_authored_limits(self):
        text = (
            'ModelImporter:\n  humanDescription:\n'
            '    human: [{boneName: Root, humanName: Hips, limit: {length: 0.44, modified: 1}}]\n'
            '    skeleton: [{name: Root, position: {x: 1, y: 2, z: 3}, rotation: {x: 0, y: 0, z: 0, w: 1}, '
            'scale: {x: 1, y: 1, z: 1}}]\n'
        )
        path = Path(self.enterContext(TemporaryDirectory())) / 'avatar.fbx.meta'
        path.write_text(text, encoding='utf-8')
        source = parse_human_description_file(path)
        self.assertEqual(source.bone_map, {'Hips': 'Root'})
        self.assertEqual(source.limits['Hips'], HumanLimit(length=.44, modified=True))
        self.assertEqual(source.skeleton['Root'].position, (1., 2., 3.))
        write_fbx_meta_file({'Hips': 'Root'}, path)
        updated = parse_human_description_file(path)
        self.assertEqual(updated.limits, source.limits)
        self.assertEqual(updated.skeleton, source.skeleton)

    def test_flow_human_description_is_rejected_without_replacing_importer_settings(self):
        path = Path(self.enterContext(TemporaryDirectory())) / 'Model.fbx.meta'
        for value in (b' {armTwist: 0.125}', b'\n    {armTwist: 0.125}'):
            with self.subTest(value=value):
                original = b'ModelImporter:\n  humanDescription:' + value + b'\n'
                path.write_bytes(original)
                with self.assertRaisesRegex(ValueError, 'Unsupported flow-style humanDescription in FBX metadata'):
                    write_fbx_meta_file({'Hips': 'pelvis'}, path, description=HumanDescription())
                self.assertEqual(path.read_bytes(), original)

    def test_flow_limit_survives_update_of_unchanged_bone(self):
        text = '''ModelImporter:
  humanDescription:
    human:
    - boneName: pelvis
      humanName: Hips
      limit: {min: {x: -1, y: -2, z: -3},
        length: 0.25, modified: 1} # authored
'''
        expected = HumanLimit(min=(-1., -2., -3.), length=.25, modified=True)
        self.assertEqual(parse_human_description_text(text).limits['Hips'], expected)
        path = Path(self.enterContext(TemporaryDirectory())) / 'Model.fbx.meta'
        path.write_text(text, encoding='utf-8')
        write_fbx_meta_file({'Hips': 'pelvis', 'Spine': 'spine'}, path, description=HumanDescription())
        self.assertEqual(parse_human_description_file(path).limits['Hips'], expected)

    def test_description_ignores_user_data_block_scalar(self):
        text = '''ModelImporter:
  userData: |
    humanDescription:
      armTwist: 0.35
'''
        with self.assertRaisesRegex(ValueError, 'No humanDescription mapping'):
            parse_human_description_text(text)
        actual = parse_human_description_text(text + '  humanDescription:\n    armTwist: 0.625\n')
        self.assertEqual(actual.upper_arm_twist, .625)

    def test_unknown_human_bone_keeps_destination(self):
        path = Path(self.enterContext(TemporaryDirectory())) / 'Model.fbx.meta'
        write_fbx_meta_file({'Hips': 'pelvis'}, path)
        original = path.read_bytes()
        for value in ('pelvis', ''):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'Unknown human bone.*Hipz'):
                write_fbx_meta_file({'Hipz': value}, path)
            self.assertEqual(path.read_bytes(), original)

    def test_fbx_meta_exclusive_creation_cleans_up_after_write_or_close_failure(self):
        path = Path(self.enterContext(TemporaryDirectory())) / 'Model.fbx.meta'
        original_open = Path.open

        for failure in ('write', 'close'):
            def open_with_failure(destination, mode='r', **kwargs):
                output = original_open(destination, mode, **kwargs)
                if mode != 'x':
                    return output

                def write(contents):
                    output.write(contents[:16])
                    if failure == 'write':
                        raise OSError('metadata write failed')

                def close(*exc_info):
                    output.__exit__(*exc_info)
                    if failure == 'close':
                        raise OSError('metadata close failed')

                stream = MagicMock()
                stream.__enter__.return_value = stream
                stream.__exit__.side_effect = close
                stream.write.side_effect = write
                return stream

            with self.subTest(failure=failure):
                with patch.object(Path, 'open', open_with_failure):
                    with self.assertRaisesRegex(OSError, f'metadata {failure} failed'):
                        write_fbx_meta_file({'Hips': 'Pelvis'}, path)
                self.assertFalse(path.exists())

    def test_fbx_meta_exclusive_creation_preserves_concurrent_unity_guid(self):
        from dotanim.core.humanoid import avatar_meta

        path = Path(self.enterContext(TemporaryDirectory())) / 'Model.fbx.meta'
        concurrent = b'fileFormatVersion: 2\nguid: 0123456789abcdef0123456789abcdef\nModelImporter:\n'
        read_source = avatar_meta._read_meta_source

        def create_after_read(destination):
            raw, stamp = read_source(destination)
            self.assertIsNone(stamp)
            path.write_bytes(concurrent)
            return raw, stamp

        with patch.object(avatar_meta, '_read_meta_source', side_effect=create_after_read):
            with self.assertRaisesRegex(ValueError, 'metadata changed on disk'):
                write_fbx_meta_file({'Hips': 'Pelvis'}, path)
        self.assertEqual(path.read_bytes(), concurrent)

    def test_fbx_meta_write_detects_concurrent_changes_even_with_matching_mtime(self):
        from dotanim.core.humanoid import avatar_meta

        path = Path(self.enterContext(TemporaryDirectory())) / 'Model.fbx.meta'
        write_fbx_meta_file({'Hips': 'Pelvis'}, path)
        concurrent = path.read_bytes().replace(b'Pelvis', b'Edited')
        before = path.stat()
        temporary_file = avatar_meta.NamedTemporaryFile

        def modify_source(*args, **kwargs):
            path.write_bytes(concurrent)
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            return temporary_file(*args, **kwargs)

        with patch.object(avatar_meta, 'NamedTemporaryFile', side_effect=modify_source):
            with self.assertRaisesRegex(ValueError, 'metadata changed on disk'):
                write_fbx_meta_file({'Hips': 'Updated'}, path)
        self.assertEqual(path.read_bytes(), concurrent)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_numeric_settings_are_finite_in_text_and_constructed_descriptions(self):
        for field, attribute in (('armStretch', 'arm_stretch'), ('legStretch', 'leg_stretch'),
                                 ('upperArmTwist', 'upper_arm_twist'), ('lowerArmTwist', 'lower_arm_twist'),
                                 ('upperLegTwist', 'upper_leg_twist'), ('lowerLegTwist', 'lower_leg_twist'),
                                 ('feetSpacing', 'feet_spacing')):
            for text, number in (('.nan', float('nan')), ('-.inf', float('-inf')), ('Infinity', float('inf'))):
                with self.subTest(field=field, text=text):
                    with self.assertRaisesRegex(ValueError, f'{field} must be finite'):
                        parse_human_description_text(f'humanDescription:\n  {field}: {text}\n')
                    with self.assertRaisesRegex(ValueError, f'{attribute} must be finite'):
                        HumanDescription(**{attribute: number})

    def test_mapping_files_reject_directories_and_oversized_files_before_opening(self):
        readers = ((parse_human_description_file, 64), (parse_human_template_file, 16),
                   (load_bone_map_preset, 16), (lambda path: write_fbx_meta_file({}, path), 64))
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'oversized')
            with path.open('wb') as output:
                output.truncate(64 * 1024 * 1024 + 1)
            with patch.object(Path, 'open') as open_file:
                for reader, limit_mib in readers:
                    with self.subTest(reader=reader.__name__):
                        with self.assertRaisesRegex(ValueError, 'must be a regular file'):
                            reader(tmp)
                        with self.assertRaisesRegex(ValueError, f'size limit .* > {limit_mib * 1024 * 1024} bytes'):
                            reader(path)
                open_file.assert_not_called()

    def test_bounded_text_rechecks_size_after_stat_and_reads_bom(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'mapping')
            data = b'\xef\xbb\xbfTest\r\n'
            path.write_bytes(data)
            self.assertEqual(read_bounded_text(path, max_bytes=len(data)), 'Test\n')
            self.assertEqual(read_bounded_text(path, max_bytes=None), 'Test\n')
            with patch.object(Path, 'stat', return_value=path.stat()) as stat:
                path.write_bytes(data + b'1234')
                with self.assertRaisesRegex(ValueError, r'10 > 9 bytes'):
                    read_bounded_text(path, max_bytes=len(data))
                stat.assert_called_once()
            for limit in (False, True, 0, -2, 1.5):
                with self.subTest(limit=limit):
                    with self.assertRaisesRegex(ValueError, 'max_bytes must be a positive integer'):
                        read_bounded_text(path, max_bytes=limit)

    def test_upgrade_avatar_setup(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'rig.fbx.meta')
            for previous, expected in ((0, 1), (1, 1), (2, 2)):
                with self.subTest(previous=previous):
                    path.write_text(f'ModelImporter:\n  animationType: 2\n  avatarSetup: {previous} # setup\n', 'utf-8')
                    write_fbx_meta_file({'Hips': 'pelvis'}, path)
                    self.assertIn('  animationType: 3\n', path.read_text('utf-8'))
                    self.assertIn(f'  avatarSetup: {expected} # setup\n', path.read_text('utf-8'))

    def test_duplicate_model_importer_fields_keep_destination(self):
        fields = {
            'humanDescription': '  humanDescription:\n    human: []\n',
            'animationType': '  animationType: 2\n',
            'avatarSetup': '  avatarSetup: 0\n',
        }
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'rig.fbx.meta')
            for name, field in fields.items():
                with self.subTest(field=name):
                    original = ('ModelImporter:\n' + ''.join(fields.values()) + field).replace('\n', '\r\n').encode()
                    path.write_bytes(original)
                    with self.assertRaisesRegex(ValueError, f'exactly one {name}') as raised:
                        write_fbx_meta_file({'Hips': 'pelvis'}, path)
                    message = raised.exception.args[0]
                    self.assertIs(type(message), str)
                    self.assertEqual(message, f'Expected exactly one {name} field in ModelImporter')
                    self.assertEqual(path.read_bytes(), original)
                    self.assertEqual(list(path.parent.iterdir()), [path])

    def test_update_across_blank_lines_and_comments(self):
        source = '''fileFormatVersion: 2
guid: 0123456789abcdef0123456789abcdef
ModelImporter: # importer
  serializedVersion: 22200


# importer note
  avatarSetup: 2
  humanDescription: # avatar
    serializedVersion: 3

# bindings follow
    human: # humanoid bones
    - boneName: "old # pelvis" # old binding


# note within entry
      humanName: Hips
    - boneName: keep
      humanName: Spine
      limit:
        length: 0.125
        modified: 1

# after bones
    armStretch: 0.125
    hasTranslationDoF: 0 # user preference
    skeleton: []
  animationType: 2 # rig type
  meshes:
    globalScale: 3
otherTopLevel: keep
'''
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'rig.fbx.meta')
            path.write_bytes(source.replace('\n', '\r\n').encode())
            for name, tdof in [('new # pelvis', True), ('final', False)]:
                mapping = {'Hips': name, 'Spine': 'keep'}
                write_fbx_meta_file({**mapping, 'Chest': ''}, path, has_translation_dof=tdof)
                output = path.read_bytes().decode()
                self.assertNotIn('\r', output)
                for key in ('human:', 'hasTranslationDoF:', 'avatarSetup:'):
                    self.assertEqual(sum(line.lstrip().startswith(key) for line in output.splitlines()), 1)
                for fragment in ('guid: 0123456789abcdef0123456789abcdef', '\n\n\n# importer note',
                                 '\n\n\n# note within entry', '# after bones', '# bindings follow', '# old binding',
                                 'human: # humanoid bones', f'hasTranslationDoF: {int(tdof)} # user preference',
                                 'avatarSetup: 2', '    armStretch: 0.125', '    skeleton: []',
                                 '  animationType: 3 # rig type', '  meshes:\n    globalScale: 3\notherTopLevel: keep'):
                    self.assertIn(fragment, output)
                parsed = parse_human_description_text(output)
                self.assertEqual(parsed.bone_map, mapping)
                self.assertIs(parsed.has_translation_dof, tdof)
                self.assertEqual(parsed.limits['Spine'], HumanLimit(length=0.125, modified=True))
                self.assertNotIn('old # pelvis', output)

    def test_failed_verification_keeps_destination(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'rig.fbx.meta')
            for duplicate in ('human: []', 'hasTranslationDoF: 0'):
                with self.subTest(duplicate=duplicate):
                    source = f'ModelImporter:\n  humanDescription:\n    {duplicate}\n# gap\n    {duplicate}\n'
                    original = source.replace('\n', '\r\n').encode()
                    path.write_bytes(original)
                    with self.assertRaisesRegex(ValueError, 'exactly one'):
                        write_fbx_meta_file({'Hips': 'pelvis'}, path)
                    self.assertEqual(path.read_bytes(), original)
                    self.assertEqual(list(path.parent.iterdir()), [path])

    def test_description_is_written_to_model_importer(self):
        source = b'other:\n  humanDescription:\n    human: []\nModelImporter:\n  avatarSetup: 2\n'
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'ambiguous.fbx.meta')
            path.write_bytes(source)
            write_fbx_meta_file({'Hips': 'pelvis'}, path)
            self.assertTrue(path.read_bytes().startswith(source.split(b'ModelImporter:', 1)[0]))
            self.assertEqual(parse_human_description_file(path).bone_map, {'Hips': 'pelvis'})

    def test_new_and_empty_mapping(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'new.fbx.meta')
            write_fbx_meta_file({'Hips': 'pelvis'}, path)
            guid = path.read_text('utf-8').splitlines()[1]
            write_fbx_meta_file({}, path, has_translation_dof=True)
            output = path.read_text('utf-8')
            self.assertIn(guid, output)
            self.assertIn('    human: []\n', output)
            parsed = parse_human_description_text(output)
            self.assertEqual(parsed.bone_map, {})
            self.assertTrue(parsed.has_translation_dof)

    def test_idproperty_value_types(self):
        vector = [1, 2, 3]
        limit = HumanLimit(vector, vector, vector, '0.5', 1)
        pose = SkeletonBonePose('spine', vector, [1, 0, 0, 0], vector)
        vector[0] = 42
        for field in (limit.min, limit.max, limit.value, pose.position, pose.scale):
            self.assertEqual(field, (1., 2., 3.))
            self.assertTrue(all(type(x) is float for x in field))
        self.assertEqual(pose.rotation, (1., 0., 0., 0.))
        self.assertEqual(limit.length, 0.5)
        self.assertIs(limit.modified, True)
        self.assertEqual(len({limit, pose}), 2)
        for invalid in ([1, 2], [1, 2, float('inf')], [float('nan'), 2, 3]):
            with self.assertRaises(ValueError):
                HumanLimit(max=invalid)
        with self.assertRaises(ValueError):
            SkeletonBonePose('spine', vector, [1, 0, 0], vector)


if __name__ == '__main__':
    unittest.main()


class NamespacedBoneMapping(unittest.TestCase):
    def test_pipe_namespaces_map_to_humanoid_slots(self):
        from dotanim.core.humanoid.bone_mapper import auto_map_humanoid_bones

        expected = {'Hips': 'Armature|Hips', 'LeftUpperArm': 'Hero:Armature|LeftUpperArm'}
        self.assertEqual(auto_map_humanoid_bones(expected.values()), expected)

    def test_duplicate_existing_rig_bones_are_reported_per_slot(self):
        from dotanim.core.humanoid.bone_mapper import DuplicateBoneBinding, validate_bone_map

        mapping = {'Hips': 'Root', 'Spine': 'Root', 'Head': 'Missing', 'Neck': 'Missing', 'unknown': 'Root'}
        _, invalid = validate_bone_map(mapping, ['Root'])
        expected = ['Missing', DuplicateBoneBinding('Hips', 'Root'), DuplicateBoneBinding('Spine', 'Root')]
        self.assertEqual(invalid, expected)

    def test_namespaced_humanoid_bone_names(self):
        from dotanim.core.humanoid.bone_mapper import auto_map_humanoid_bones

        expected = {human: f'Hero:{human}' for human in HUMAN_BONES}
        self.assertEqual(auto_map_humanoid_bones(expected.values()), expected)

    def test_rig_specific_aliases(self):
        from dotanim.core.humanoid.bone_mapper import auto_map_humanoid_bones

        cases = {
            'Mixamo': {'Hips': 'mixamorig:Hips', 'LeftUpperArm': 'mixamorig:LeftArm'},
            'Character Creator': {'Spine': 'CC_Base_Waist', 'Chest': 'CC_Base_Spine01'},
            'PMX': {'Hips': '\u4e0b\u534a\u8eab', 'Head': '\u982d', 'LeftHand': '\u5de6\u624b\u9996'},
            'Auto-Rig Pro': {'Hips': 'root.x', 'Spine': 'spine_01.x', 'LeftUpperArm': 'arm_stretch.l'},
        }
        for rig, expected in cases.items():
            with self.subTest(rig=rig):
                self.assertEqual(auto_map_humanoid_bones(expected.values()), expected)


class Wave3CodecTests(unittest.TestCase):
    def test_large_preview_detects_populated_integer_curves_in_middle(self):
        head = (
            b'AnimationClip:\n  m_Name: Integer Curves\n  m_SampleRate: 24\n'
            b'  m_AnimationClipSettings:\n    m_StartTime: 0\n    m_StopTime: 1\n'
        )
        padding = b'  # padding\n' * 55_000
        path = Path(self.enterContext(TemporaryDirectory())) / 'large.anim'
        for section, expected in (
            (b' []\n', ()),
            (b'\n  - curve: []\n    attribute: state\n', ('m_IntCurves',)),
            (b' [{attribute: state, path: Door}]\n', ('m_IntCurves',)),
        ):
            with self.subTest(section=section):
                path.write_bytes(head + padding + b'  m_IntCurves:' + section + padding)
                preview = inspect_anim_preview(path)
                self.assertFalse(preview.complete)
                self.assertEqual(preview.unsupported_sections, expected)

    def test_v8_integer_curves_only_flag_populated_sections(self):
        path = Path(self.enterContext(TemporaryDirectory())) / 'Door.anim'
        for value, expected in (
            (' []', ()),
            ('\n    [\n    ]', ()),
            ('\n  - curve:\n      m_Curve:\n      - time: 0\n        value: 7\n'
             '    attribute: state\n    path: Door', ('m_IntCurves',)),
            (' [{attribute: state, path: Door}]', ('m_IntCurves',)),
        ):
            with self.subTest(value=value):
                text = f'AnimationClip:\n  serializedVersion: 8\n  m_Name: Door\n  m_IntCurves:{value}\n'
                path.write_text(text, encoding='utf-8')
                self.assertEqual(parse_anim_text(text).unsupported_sections, expected)
                preview = inspect_anim_preview(path)
                self.assertEqual(preview.unsupported_sections, expected)
                self.assertEqual(inspect_anim_header(path), (preview.name, preview.clip_type, preview.sample_rate))

    def test_populated_flow_collections_that_require_block_yaml_are_unsupported(self):
        for section in ('m_Events', 'm_PositionCurves', 'm_RotationCurves', 'm_ScaleCurves',
                        'm_FloatCurves', 'm_EulerCurves'):
            for value in (' [{path: Test}]', '\n  - {path: Test}', '\n  - [Test]'):
                with self.subTest(section=section, value=value):
                    text = f'AnimationClip:\n  serializedVersion: 8\n  {section}:{value}\n'
                    self.assertEqual(parse_anim_text(text).unsupported_sections, (section,))
        for section, value in (
            ('m_AnimationClipSettings', ' {m_LoopTime: 1}'),
            ('m_ClipBindingConstant', ' {genericBindings: [{path: 1}]}'),
            ('m_ClipBindingConstant', '\n    genericBindings: [{path: 1, attribute: 2, typeID: 114}]'),
            ('m_ClipBindingConstant', '\n    genericBindings:\n    - {path: 1, attribute: 2, typeID: 114}'),
        ):
            with self.subTest(section=section, value=value):
                text = f'AnimationClip:\n  serializedVersion: 8\n  {section}:{value}\n'
                self.assertEqual(parse_anim_text(text).unsupported_sections, (section,))

    def test_next_line_flow_sections_are_reported_and_empty_collections_are_ignored(self):
        sections = {
            'm_Events': '[{time: 0, functionName: Notify}]',
            'm_PositionCurves': '[{path: Root}]',
            'm_RotationCurves': '[{path: Root}]',
            'm_ScaleCurves': '[{path: Root}]',
            'm_EulerCurves': '[{path: Root}]',
            'm_FloatCurves': '[{path: Root}]',
            'm_AnimationClipSettings': '{m_LoopTime: 1}',
            'm_ClipBindingConstant': '{genericBindings: [{path: 1}]}',
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'flow.anim'
            for section, populated in sections.items():
                for value in (populated, '[ ]', '{ }', '[\n    ]', '{\n    }'):
                    with self.subTest(section=section, value=value):
                        text = f'AnimationClip:\n  {section}: # next line\n    {value}\n  m_Name: After\n'
                        expected = (section,) if value == populated else ()
                        parsed = parse_anim_text(text)
                        self.assertEqual(parsed.unsupported_sections, expected)
                        self.assertEqual(parsed.name, 'After')
                        path.write_text(text, encoding='utf-8')
                        self.assertEqual(inspect_anim_preview(path).unsupported_sections, expected)

    def test_writer_enforces_signed_file_id_and_hex_guid(self):
        for reference in ('{fileID: 1, guid: a, type: 3}', '{fileID: 1, guid: ' + 'g' * 32 + ', type: 3}',
                          f'{{fileID: {1 << 63}}}', f'{{fileID: {-(1 << 63) - 1}}}'):
            with self.subTest(reference=reference):
                with self.assertRaisesRegex(ValueError, 'Invalid Unity object reference'):
                    write_anim_text(AnimClipIR('Bad reference', events=[
                        AnimEvent(function_name='Notify', object_reference_parameter=reference),
                    ]))
        for file_id in (-(1 << 63), (1 << 63) - 1):
            with self.subTest(file_id=file_id):
                reference = f'{{fileID: {file_id}, guid: {"aB12" * 8}, type: 3}}'
                text = write_anim_text(AnimClipIR('Valid reference', events=[
                    AnimEvent(function_name='Notify', object_reference_parameter=reference),
                ]))
                self.assertEqual(parse_anim_text(text).events[0].object_reference_parameter.to_yaml(), reference)

    def test_flow_curve_and_block_scalar_are_marked_without_literal_event_data(self):
        text = """AnimationClip:
  m_FloatCurves:
  - curve:
      m_Curve: [{time: 0, value: 3}]
    attribute: Visible
    classID: 114
  m_Events:
  - time: 0
    functionName: Notify
    data: |-
      First line
      Second line
"""
        clip = parse_anim_text(text)
        self.assertEqual(clip.unsupported_sections, ('m_FloatCurves', 'm_Events'))
        self.assertEqual(clip.events[0].data, '')
        empty = text.replace('[{time: 0, value: 3}]', '[]').split('  m_Events:')[0]
        self.assertEqual(parse_anim_text(empty).unsupported_sections, ())

    def test_non_default_custom_types_round_trip_including_zero_override(self):
        from dotanim.core.codec.yaml_bindings import binding_hash

        track = FloatTrack('Renderer', 'blendShape.Blink', 137, [Keyframe(0, 50)])
        text = write_anim_text(AnimClipIR('BlendShape', float_tracks=[track]))
        self.assertEqual(parse_anim_text(text).bindings, ())
        for custom_type in (0, 22):
            with self.subTest(custom_type=custom_type):
                parsed = parse_anim_text(text.replace('customType: 20', f'customType: {custom_type}'))
                self.assertEqual(parsed.unsupported_sections, ())
                binding, = parsed.bindings
                self.assertEqual((binding.attribute, binding.custom_type), (binding_hash('Blink'), custom_type))
                self.assertEqual(parse_anim_text(write_anim_text(parsed)).bindings, parsed.bindings)

    def test_v8_binding_metadata_round_trips(self):
        clip = AnimClipIR('V8', float_tracks=[FloatTrack('', 'value', 114, [Keyframe(0, 1)])], yaml_version=8)
        text = write_anim_text(clip).replace('isSerializeReferenceCurve: 0', 'isSerializeReferenceCurve: 1')
        text = text.replace('metaData: 0', 'metaData: 68719476736')
        parsed = parse_anim_text(text)
        self.assertEqual(parsed.unsupported_sections, ())
        binding, = parsed.bindings
        self.assertTrue(binding.is_serialize_reference_curve)
        self.assertEqual(binding.metadata, 68719476736)
        self.assertEqual(parse_anim_text(write_anim_text(parsed)).bindings, parsed.bindings)
        with self.assertRaisesRegex(ValueError, 'cannot preserve'):
            write_anim_text(parsed, yaml_version=7)

    def test_decoded_limits_cover_tracks_keys_and_events(self):
        from dotanim.core.codec import yaml_parser

        track = FloatTrack('', 'value', 114, [Keyframe(0, 1), Keyframe(1, 2)])
        raw = write_anim_text(AnimClipIR('Limits', float_tracks=[track, track], events=[AnimEvent(), AnimEvent()]))
        for field, limit in (('MAX_TRACKS', 1), ('MAX_KEYFRAMES', 1), ('MAX_EVENTS', 1)):
            with self.subTest(field=field), patch.object(yaml_parser, field, limit):
                with self.assertRaisesRegex(ValueError, 'decoded .* limit'):
                    parse_anim_text(raw)
        raw = write_anim_text(AnimClipIR('Vector', transform_tracks=[
            TransformTrack('', position=tuple([Keyframe(0, 1)] for _ in range(3))),
        ]))
        with patch.object(yaml_parser, 'MAX_KEYFRAMES', 2), self.assertRaisesRegex(ValueError, 'decoded keyframes'):
            parse_anim_text(raw)

    def test_deep_preset_json_is_rejected_as_value_error(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'mapping.json'
            path.write_text('{"bone_map":' + '[' * 4000 + '0' + ']' * 4000 + '}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Expected a JSON preset'):
                load_bone_map_preset(path)

    def test_writer_rejects_invalid_vector_width_and_raw_reference(self):
        track = TransformTrack('Hips', position=())
        with self.assertRaisesRegex(ValueError, 'requires 3 components'):
            write_anim_text(AnimClipIR('Bad vector', transform_tracks=[track]))
        bad = '{fileID: 0}\n  m_Name: injected'
        for clip in (
            AnimClipIR('Script', float_tracks=[FloatTrack('', 'value', 114, script=bad)]),
            AnimClipIR('Event', events=[AnimEvent(object_reference_parameter=bad)]),
            AnimClipIR('Settings', settings=ClipSettings(additive_reference_pose_clip=bad)),
            AnimClipIR('Extra field', events=[AnimEvent(object_reference_parameter='{fileID: 0, extra: 9}')]),
        ):
            with self.subTest(name=clip.name), self.assertRaisesRegex(ValueError, 'Invalid Unity object reference'):
                write_anim_text(clip)
