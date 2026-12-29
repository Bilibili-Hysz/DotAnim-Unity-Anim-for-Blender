# SPDX-License-Identifier: GPL-3.0-or-later
"""Live Humanoid heading, manual snapshot and serial helper exports."""

from math import dist, radians

from .helpers import bpy
import blender_dotanim_e2e_test as legacy
from mathutils import Quaternion, Vector
from test_h11_reference_scale import skeleton
from test_h37c_solver_mapping import error_deg
from dotanim.core.humanoid import HUMAN_BONE_PARENTS, IK_GOALS, solve_humanoid_frame_forward
from dotanim.core.math_utils import blender_bone_quat_to_unity, quat_normalize
from dotanim.pipeline.humanoid_calibration import calibrate_rig
from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip
from dotanim.platform.rig_inspector import inspect_armature


def last_rotation(channels):
    x, y, z, w = (keys[-1].value for keys in channels)
    return quat_normalize((w, x, y, z))


class Precision(legacy.ClipFixture):
    def make_rig(self, *, serial=False):
        rest, names, _ = skeleton((0, 0))
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            bones = self.arm.data.edit_bones
            for name, rig in names.items():
                x, y, z = (row[3] for row in rest[rig][:3])
                bone = bones.get(name) or bones.new(name)
                bone.head = (-x, -z, y)
                bone.tail = bone.head + Vector((0, 0, .05))
                bone.roll = 0.
            for name in names:
                if parent := HUMAN_BONE_PARENTS[name]:
                    bones[name].parent = bones[parent]
            for side, sign in (('Left', 1), ('Right', -1)):
                for part in ('UpperArm', 'LowerArm', 'Hand'):
                    bone = bones[side + part]
                    bone.tail = bone.head + Vector((.1 * sign, 0, 0))
                parent = bones[side + 'Hand']
                for part in ('Proximal', 'Intermediate', 'Distal'):
                    bone = bones.new(side + 'Thumb' + part)
                    bone.parent = parent
                    bone.head = parent.head + Vector((.04 * sign, -.03, -.01))
                    bone.tail = bone.head + Vector((.04 * sign, -.03, -.01))
                    parent = bone
            if serial:
                lower = bones['LeftLowerArm']
                helper = bones.new('ForearmTwist')
                helper.parent = lower
                helper.head, helper.tail = lower.head, lower.tail
                bones['LeftHand'].parent = helper
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        bpy.context.view_layer.update()
        self.mapping = {b.name: b.name for b in self.arm.data.bones if b.name != 'ForearmTwist'}

    def calibrate(self):
        return calibrate_rig(inspect_armature(self.arm), self.arm, self.mapping, None, None)[0]

    def clip(self, mode, **options):
        return export_humanoid_clip(self.arm.animation_data.action, self.arm, bone_map=self.mapping,
                                    auto_tpose=None, evaluation_mode=mode, **options)

    def test_heading_and_body_local_goals(self):
        self.make_rig()
        self.assertEqual(bpy.ops.dotanim.freeze_tpose_snapshot(), {'FINISHED'})
        hips = self.arm.pose.bones['Hips']
        for frame, angle in ((1, 0), (3, 30)):
            hips.rotation_quaternion = Quaternion((0, 1, 0), radians(angle))
            hips.keyframe_insert('rotation_quaternion', frame=frame)
        self.scene.frame_set(1)
        for source in ('AUTO_VIRTUAL', 'AUTO_REST', 'MANUAL_SNAPSHOT'):
            self.arm.dotanim_settings.calibration_source = source
            for yaw in (0, 90, -90, 180):
                self.arm.rotation_euler.z = radians(yaw)
                bpy.context.view_layer.update()
                zero = solve_humanoid_frame_forward({}, None, None, self.calibrate())
                if source == 'AUTO_REST' and yaw == 0:
                    neutral = zero
                if source == 'MANUAL_SNAPSHOT':
                    for side in ('Left', 'Right'):
                        thumb = side + 'ThumbProximal'
                        self.assertLess(error_deg(zero[thumb][1], neutral[thumb][1]), .001)
                for mode in ('FCURVE', 'DEPSGRAPH'):
                    with self.subTest(source=source, yaw=yaw, mode=mode):
                        tracks = {t.attribute: t.keyframes for t in self.clip(mode).float_tracks}
                        goals = {}
                        for human in IK_GOALS:
                            for index in (0, -1):
                                pos = tuple(tracks[human + 'T.' + axis][index].value for axis in 'xyz')
                                q = tuple(tracks[human + 'Q.' + axis][index].value for axis in 'wxyz')
                                goals[human, index] = pos, q
                        if yaw == 0 and mode == 'FCURVE':
                            reference = goals
                        for key, (pos, q) in goals.items():
                            self.assertLess(dist(pos, reference[key][0]), 1e-4, key)
                            self.assertLess(error_deg(q, reference[key][1]), 1e-4, key)

    def test_snapshot_sparse_root(self):
        self.make_rig()
        self.arm.pose.bones['LeftUpperArm'].location.y = .03
        bpy.context.view_layer.update()
        self.assertEqual(bpy.ops.dotanim.freeze_tpose_snapshot(), {'FINISHED'})
        fit = self.calibrate()
        bone = fit.bones['LeftUpperArm']
        self.assertAlmostEqual(dist(bone.rest_local_pos, bone.tpose_local_pos), .03, places=6)
        root = tuple(v / fit.human_scale for v in fit.body_rest_pos)
        pose = solve_humanoid_frame_forward({}, root, None, fit, active_bones=set())
        self.assertLess(1000 * dist(pose['Hips'][0], fit.hips_rest_pos_unity), 1e-4)

    def animate_helper(self, roll, swing=0, wrist=0):
        helper = self.arm.pose.bones['ForearmTwist']
        hand = self.arm.pose.bones['LeftHand']
        for frame, factor in ((1, 0), (5, 1)):
            helper.rotation_quaternion = (Quaternion((1, 0, 0), radians(factor * swing))
                                          @ Quaternion((0, 1, 0), radians(factor * roll)))
            helper.keyframe_insert('rotation_quaternion', frame=frame)
            if swing:
                helper.location.x = .02 * factor
                helper.scale = (1 + .1 * factor,) * 3
                helper.keyframe_insert('location', frame=frame)
                helper.keyframe_insert('scale', frame=frame)
            if wrist:
                hand.rotation_quaternion = Quaternion((0, 1, 0), radians(factor * wrist))
                hand.keyframe_insert('rotation_quaternion', frame=frame)
        self.scene.frame_set(1)

    def check_roll(self, clip, expected):
        values = {t.attribute: t.keyframes[-1].value for t in clip.float_tracks}
        self.assertAlmostEqual(abs(values.get('Left Forearm Twist In-Out', 0.)) * 90, expected, delta=.001)

    def test_serial_roll_has_one_owner(self):
        self.make_rig(serial=True)
        self.animate_helper(60)
        for mode in ('AUTO', 'DEPSGRAPH'):
            for fold in (True, False):
                with self.subTest(mode=mode, fold=fold):
                    clip = self.clip(mode, fold_limb_twist=fold)
                    self.check_roll(clip, 60 if fold else 0)
                    if fold:
                        self.assertFalse(clip.transform_tracks)
                    else:
                        helper, = clip.transform_tracks
                        self.assertTrue(helper.path.endswith('/ForearmTwist'))
                        self.assertAlmostEqual(error_deg(last_rotation(helper.rotation)), 60, delta=.001)

    def test_hybrid_keeps_swing_translation_scale_and_wrist_roll(self):
        self.make_rig(serial=True)
        self.animate_helper(60, swing=20, wrist=15)
        for mode in ('AUTO', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                clip = self.clip(mode)
                self.check_roll(clip, 75)
                helper, = clip.transform_tracks
                self.assert_fields(helper, 'rotation', 'position', 'scale')
                expected = blender_bone_quat_to_unity(tuple(Quaternion((1, 0, 0), radians(20))))
                self.assertLess(error_deg(last_rotation(helper.rotation), expected), .001)
                self.assertAlmostEqual(helper.position[0][-1].value, -.02, places=5)
                self.assertAlmostEqual(helper.scale[0][-1].value, 1.1, places=5)

    def test_stationary_serial_helper_allows_parallel_wrist_roll(self):
        self.make_rig(serial=True)
        self.animate_helper(0, wrist=45)
        for mode in ('AUTO', 'DEPSGRAPH'):
            self.check_roll(self.clip(mode), 45)

    def test_driven_serial_helper_preserves_swing(self):
        self.make_rig(serial=True)
        self.key_location(self.arm.pose.bones['Hips'], end=0.)
        helper = self.arm.pose.bones['ForearmTwist']
        helper.rotation_mode = 'XYZ'
        helper.driver_add('rotation_euler', 1).driver.expression = 'radians(15 * (frame - 1))'
        helper.driver_add('rotation_euler', 2).driver.expression = 'radians(5 * (frame - 1))'
        self.scene.frame_set(1)
        clip = self.clip('AUTO')
        self.check_roll(clip, 60)
        track, = clip.transform_tracks
        self.assertAlmostEqual(error_deg(last_rotation(track.rotation)), 20, delta=.001)

    def test_constrained_serial_helper_without_keys(self):
        self.make_rig(serial=True)
        self.key_location(self.arm.pose.bones['Hips'], end=0.)
        target = self.object('Roll')
        for frame, angle in ((1, 0), (5, 60)):
            target.rotation_euler.y = radians(angle)
            target.keyframe_insert('rotation_euler', frame=frame)
        constraint = self.arm.pose.bones['ForearmTwist'].constraints.new('COPY_ROTATION')
        constraint.target = target
        constraint.owner_space = 'LOCAL'
        self.scene.frame_set(1)
        clip = self.clip('AUTO')
        self.check_roll(clip, 60)
        self.assertFalse(clip.transform_tracks)
        raw = self.clip('AUTO', fold_limb_twist=False)
        self.check_roll(raw, 0)
        track, = raw.transform_tracks
        self.assertAlmostEqual(error_deg(last_rotation(track.rotation)), 60, delta=.001)

    def test_keyed_ancestor_of_distal_helper(self):
        self.make_rig(serial=True)
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            bones = self.arm.data.edit_bones
            spacer = bones.new('Spacer')
            spacer.parent = bones['ForearmTwist']
            spacer.head, spacer.tail = spacer.parent.head, spacer.parent.tail
            spacer.roll = radians(40)
            bones['LeftHand'].parent = spacer
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        self.animate_helper(60)
        clip = self.clip('AUTO')
        self.check_roll(clip, 60)
        self.assertFalse(clip.transform_tracks)
