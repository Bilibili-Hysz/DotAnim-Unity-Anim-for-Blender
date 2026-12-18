# SPDX-License-Identifier: GPL-3.0-or-later
"""Unity low-quality Humanoid DenseClip selection and interpolation."""

from math import inf, nan
import unittest

import _core_import  # noqa: F401
from dotanim.core.humanoid import is_unity_dense_humanoid_track
from dotanim.core.humanoid.sampling import sample_human_track
from dotanim.core.ir import FloatTrack, Keyframe


def muscle(count=3, rate=30):
    return FloatTrack('', 'Spine Front-Back', 95, [Keyframe(i / rate, i / 20) for i in range(count)])


class DenseHumanoidTracks(unittest.TestCase):
    def test_unity_key_count_boundaries(self):
        for rate in (24, 30):
            for frames, minimum in ((60, 9), (63, 9), (70, 10), (77, 11), (100, 15), (120, 18)):
                with self.subTest(rate=rate, frames=frames):
                    duration = frames / rate
                    self.assertFalse(is_unity_dense_humanoid_track(muscle(minimum - 1, rate), duration, rate))
                    self.assertTrue(is_unity_dense_humanoid_track(muscle(minimum, rate), duration, rate))
                    self.assertTrue(is_unity_dense_humanoid_track(muscle(minimum + 1, rate), duration, rate))

    def test_constant_and_short_tracks(self):
        for count in (0, 1, 3):
            track = muscle(count)
            for key in track.keyframes:
                key.value = 0.25
            self.assertFalse(is_unity_dense_humanoid_track(track, 0.1, 30))

    def test_stepped_and_wrapped_tracks(self):
        for index, tangent in ((0, 'out_slope'), (2, 'in_slope')):
            track = muscle()
            setattr(track.keyframes[index], tangent, inf)
            self.assertFalse(is_unity_dense_humanoid_track(track, 0.5, 30))
        for pre, post in ((1, 2), (2, 3)):
            track = muscle()
            track.pre_infinity, track.post_infinity = pre, post
            self.assertFalse(is_unity_dense_humanoid_track(track, 0.5, 30))

    def test_tick_alignment(self):
        track = muscle()
        track.keyframes[-1].time = 0.33333334
        self.assertTrue(is_unity_dense_humanoid_track(track, 0.5, 30))
        for time in (0.5 / 30, 1.002 / 30, inf, nan):
            track.keyframes[1].time = time
            self.assertFalse(is_unity_dense_humanoid_track(track, 0.5, 30))

    def test_invalid_timing(self):
        for invalid in (0, -1, inf, -inf, nan):
            self.assertFalse(is_unity_dense_humanoid_track(muscle(), invalid, 30))
            self.assertFalse(is_unity_dense_humanoid_track(muscle(), 0.5, invalid))

    def test_subframe_arch(self):
        track = muscle(2)
        track.keyframes[0].out_slope = 60
        track.keyframes[1].in_slope = -60
        self.assertAlmostEqual(sample_human_track(track, 0.5 / 30), 0.525)
        self.assertAlmostEqual(sample_human_track(track, 0.5 / 30, 30), 0.025)
