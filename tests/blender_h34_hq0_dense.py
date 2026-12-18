# SPDX-License-Identifier: GPL-3.0-or-later
"""Mixed DenseClip and StreamedClip playback on a Blender Humanoid rig."""

from itertools import pairwise
from math import dist
from pathlib import Path
import sys
import unittest

import bpy

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blender_dotanim_e2e_test import ClipOperators, setUpModule  # noqa: E402, F401
from dotanim.core.codec import write_anim_file  # noqa: E402
from dotanim.core.humanoid import solve_humanoid_frame_forward  # noqa: E402
from dotanim.core.ir import AnimClipIR, ClipSettings, ClipType, FloatTrack, Keyframe  # noqa: E402
from dotanim.core.math_utils import (  # noqa: E402
    mat4_inv_trs, quat_conjugate, quat_mul, unity_pos_to_blender, unity_quat_to_blender,
)
from dotanim.pipeline.humanoid_calibration import calibrate_rig, transform_position  # noqa: E402
from dotanim.pipeline.humanoid_pipeline import import_humanoid_clip  # noqa: E402
from dotanim.pipeline.options import ExportOptions, ImportOptions  # noqa: E402
from dotanim.pipeline.service import export_anim_file, import_anim_file  # noqa: E402
from dotanim.pipeline.source_fidelity import load_humanoid_source_fidelity  # noqa: E402
from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves  # noqa: E402
from dotanim.platform.rig_inspector import inspect_armature  # noqa: E402
from dotanim.state.rig_profile import set_stored_bone_map  # noqa: E402


MUSCLE = 'Spine Front-Back'
RATE = 30


def mixed_clip(face, high_quality):
    # Ten keys over 70 ticks, with tick 63 rounding one Blender ULP below frame 64.
    muscle = [Keyframe(0, 0, out_slope=60), Keyframe(0.033333335, 0.2, in_slope=-60)]
    muscle.extend(Keyframe(time, 0.2) for time in (0.33333334, 0.5, 1, 1.5, 1.8, 2, 2.0999999, 70 / RATE))
    root = [Keyframe(0, 1, out_slope=30), Keyframe(0.033333335, 1.1, in_slope=-30), Keyframe(70 / RATE, 1.1)]
    shape = [Keyframe(0, 0, out_slope=300), Keyframe(1, 0, in_slope=-300)]
    # Use the exporter's root-first order for a byte-for-byte file comparison.
    tracks = [
        FloatTrack('', 'RootT.y', 95, root),
        FloatTrack('', MUSCLE, 95, muscle),
        FloatTrack(face.name, 'blendShape.Smile', 137, shape),
    ]
    return AnimClipIR(
        f'Mixed_{int(high_quality)}', ClipType.HUMANOID, RATE, float_tracks=tracks,
        use_high_quality_curve=high_quality, settings=ClipSettings(stop_time=70 / RATE),
    )


class MixedPlayback(ClipOperators):
    def setUp(self):
        super().setUp()
        self.face, self.smile = self.make_face()
        set_stored_bone_map(self.arm, {'Hips': 'Hips', 'Spine': 'Spine'})
        self.arm.dotanim_settings.auto_tpose = False
        bpy.context.view_layer.update()

    def check_half_frame(self, action, *, dense):
        calibration, rest = calibrate_rig(inspect_armature(self.arm), self.arm, None, None, False)
        # Opposite slopes add slope / (4 * rate) to the Hermite midpoint.
        muscle = 0.1 if dense else 0.6
        solved = solve_humanoid_frame_forward({MUSCLE: muscle}, (0, 1.3, 0), None, calibration)
        rotation = quat_mul(quat_conjugate(calibration.bones['Spine'].rest_local_q), solved['Spine'][1])
        location = transform_position(mat4_inv_trs(rest['Hips']), solved['Hips'][0])
        self.scene.frame_set(1, subframe=0.5)
        self.assertLess(dist(self.spine.rotation_quaternion, unity_quat_to_blender(rotation)), 3e-5)
        self.assertLess(dist(self.arm.pose.bones['Hips'].location, unity_pos_to_blender(location)), 3e-5)
        self.assertAlmostEqual(self.smile.value, 3 * (0.5 / RATE) * (1 - 0.5 / RATE), places=5)

        curves = list(iter_slot_fcurves(action, active_action_slot(self.arm)))
        self.assertTrue(curves)
        for curve in curves:
            frames = [point.co.x for point in curve.keyframe_points]
            self.assertTrue(all(b - a > 1e-5 for a, b in pairwise(frames)), (curve.data_path, frames))
            if dense:
                self.assertIn(2, frames)
                self.assertIn(64, frames)
            else:
                self.assertNotIn(3, frames)

    def test_exact_source(self):
        for high_quality in (False, True):
            with self.subTest(high_quality=high_quality):
                path = self.directory / f'quality_{int(high_quality)}.anim'
                write_anim_file(mixed_clip(self.face, high_quality), path)
                result = import_anim_file(path, self.arm, scene_fps=24, options=ImportOptions(use_clip_fps=True))
                self.assertEqual(result.clip.use_high_quality_curve, high_quality)
                self.check_half_frame(result.action, dense=not high_quality)
                slot = active_action_slot(self.arm)
                self.assertIsNotNone(load_humanoid_source_fidelity(result.action, slot))
                target = self.directory / f'roundtrip_{int(high_quality)}.anim'
                export_anim_file(result.action, self.arm, target, options=ExportOptions())
                self.assertEqual(target.read_bytes(), path.read_bytes())

    def test_sampled_pose_without_clip_bounds(self):
        clip = mixed_clip(self.face, False)
        clip.settings.stop_time = 0
        action = import_humanoid_clip(clip, self.arm, exact_source=False, auto_tpose=False)
        self.check_half_frame(action, dense=True)


if __name__ == '__main__':
    suite = unittest.TestSuite([
        MixedPlayback('test_exact_source'),
        MixedPlayback('test_sampled_pose_without_clip_bounds'),
    ])
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
