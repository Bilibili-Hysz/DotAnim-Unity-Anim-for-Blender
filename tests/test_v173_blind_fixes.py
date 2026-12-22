# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Overwrite inspection for Unity Transform bindings and YAML fields."""

import unittest

import _core_import  # noqa: F401 - expose the standalone core
from dotanim.core.codec import parse_anim_text, write_anim_text
from dotanim.core.ir import AnimClipIR, FloatTrack, Keyframe, TransformTrack
from dotanim.core.yaml_lexer import Lines, mapping


def scalar(attribute, path="Hip", value=7):
    return FloatTrack(path, attribute, 4, [Keyframe(0, value)])


class OverwriteInspection(unittest.TestCase):
    def assert_blocked(self, clip, section):
        self.assertEqual(clip.unsupported_sections, (section,))
        self.assertEqual(clip.overwrite_blockers, (section,))

    def test_transform_collisions(self):
        position = TransformTrack("Hip", position=tuple([Keyframe(0, v)] for v in (1, 2, 3)))
        for vectors, floats in (
            ([position], [scalar("m_LocalPosition.x")]),
            ([], [scalar("localEulerAnglesRaw.x"), scalar("localEulerAnglesBaked.x", value=9)]),
            ([], [scalar("m_LocalEulerAngles.y"), scalar("localEulerAngles.y")]),
            ([], [scalar("m_LocalRotation.w"), scalar("m_LocalRotation.w")]),
        ):
            with self.subTest(attributes=[track.attribute for track in floats]):
                source = AnimClipIR("Conflict", transform_tracks=vectors, float_tracks=floats)
                self.assert_blocked(parse_anim_text(write_anim_text(source)), "m_FloatCurves")

    def test_distinct_paths_fields_axes_and_empty_tracks(self):
        clip = AnimClipIR(
            "Distinct",
            transform_tracks=[TransformTrack("Hip", position=([Keyframe(0, 1)],) * 3)],
            float_tracks=[
                scalar("m_LocalPosition.x", "Foot"), scalar("m_LocalScale.x"),
                scalar("localEulerAnglesRaw.x"), scalar("localEulerAnglesBaked.y"),
                FloatTrack("Hip", "m_LocalPosition.x", 4, []),
                FloatTrack("Hip", "m_LocalPosition.x", 114, [Keyframe(0, 5)]),
            ],
        )
        self.assertEqual(parse_anim_text(write_anim_text(clip)).overwrite_blockers, ())

    def test_spaced_and_quoted_sections(self):
        for section in ("m_PPtrCurves", "m_CompressedRotationCurves", "m_IntCurves"):
            for key in (f"{section} :", f'"{section}":', f"'{section}' :", f"'{section}':"):
                with self.subTest(key=key):
                    text = f"AnimationClip:\n  {key}\n  - path: Hip\n"
                    self.assert_blocked(parse_anim_text(text), section)
                    self.assertEqual(parse_anim_text(f"AnimationClip:\n  {key} []\n").overwrite_blockers, ())
        self.assertEqual(dict(mapping(Lines(['"a:b" : c']), 0)), {"a:b": "c"})

    def test_multiline_plain_event_preserves_following_fields(self):
        for field in ("data", "functionName"):
            with self.subTest(field=field):
                clip = parse_anim_text(f"""AnimationClip:
  m_Events:
  - time: 0
    {field}: first
      second
      third
    intParameter: 42
  - time: 1
    functionName: End
""")
                self.assert_blocked(clip, "m_Events")
                self.assertEqual(clip.events[0].int_parameter, 42)
                self.assertEqual(clip.events[1].function_name, "End")

    def test_regular_event_and_nested_reference(self):
        clip = parse_anim_text("""AnimationClip:
  m_PPtrCurves: []
  m_Events:
  - time: 0.5
    functionName: Step
    data: "left: foot"
    objectReferenceParameter:
      fileID: 0
""")
        self.assertEqual(clip.overwrite_blockers, ())
        self.assertEqual(clip.events[0].data, "left: foot")
        self.assertEqual(clip.events[0].object_reference_parameter.to_yaml(), "{fileID: 0}")
