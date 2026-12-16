# SPDX-License-Identifier: GPL-3.0-or-later
from .helpers import bpy
from blender_dotanim_e2e_test import ClipOperators
from dotanim.core.ir import AnimClipIR, ClipSettings, ClipType


class ClipExport(ClipOperators):
    def test_humanoid_authored_limb_defaults_and_clip_settings(self):
        from mathutils import Quaternion, Vector
        from dotanim.core.humanoid import posed_humanoid_world, solve_humanoid_frame_forward
        from dotanim.core.humanoid.sampling import sample_human_track
        from dotanim.pipeline.clip_metadata import store_clip_metadata
        from dotanim.pipeline.humanoid_pipeline import calibrate_rig, export_humanoid_clip, inspect_armature
        from dotanim.platform.action_io import active_action_slot
        from dotanim.platform.clip_properties import SETTINGS, get_clip_property, set_clip_property

        bpy.ops.object.mode_set(mode='EDIT')
        bones = self.arm.data.edit_bones
        chain = ('LeftShoulder', 'LeftUpperArm', 'LeftLowerArm', 'LeftHand')
        parent = 'Spine'
        for index, name in enumerate(chain):
            bone = bones.new(name)
            bone.parent = bones[parent]
            bone.head, bone.tail = (.1 + .25 * index, 0, 1.5), (.35 + .25 * index, 0, 1.5)
            parent = name
        bpy.ops.object.mode_set(mode='OBJECT')
        mapping = {name: name for name in ('Hips', 'Spine', *chain)}
        shoulder, upper, lower, hand = (self.arm.pose.bones[name] for name in chain)
        shoulder.rotation_quaternion = Quaternion((1, 3, 1), .28)
        upper.rotation_quaternion = Quaternion((1, 2, 1), .42)
        lower.rotation_quaternion = Quaternion((1, -2, 3), .91)
        for frame, angle in ((1, -.36), (9, .82)):
            hand.rotation_quaternion = Quaternion((1, 3, 2), angle)
            hand.keyframe_insert('rotation_quaternion', frame=frame)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        slot = active_action_slot(self.arm)
        rig = inspect_armature(self.arm, scene=self.scene)
        calibration, _ = calibrate_rig(rig, self.arm, mapping, None, False, hydrate_profile=False)

        def export(mode):
            return export_humanoid_clip(action, self.arm, bone_map=mapping, evaluation_mode=mode, auto_tpose=False,
                                        include_extra_transforms=False, include_ik_goals=False)

        for mode in ('FCURVE', 'DEPSGRAPH'):
            clip = export(mode)
            settings = clip.settings
            self.assertTrue(settings.loop_blend_orientation and settings.loop_blend_position_y)
            self.assertFalse(settings.loop_blend_position_xz)
            self.assertTrue(settings.keep_original_orientation and settings.keep_original_position_y
                            and settings.keep_original_position_xz)
            self.assertIsNone(get_clip_property(action, slot, SETTINGS))
            for frame in (1, 9):
                self.scene.frame_set(frame)
                values = {track.attribute: sample_human_track(track, (frame - 1) / clip.sample_rate)
                          for track in clip.float_tracks}
                self.assertIn('Left Arm Twist In-Out', values)
                self.assertIn('Left Forearm Twist In-Out', values)
                decoded = solve_humanoid_frame_forward(values, None, None, calibration)
                world = posed_humanoid_world(decoded, calibration)
                for joint in (lower, hand):
                    offset = joint.head - self.arm.pose.bones['Hips'].head
                    position = Vector(world[joint.name][0]) - Vector(world['Hips'][0])
                    self.assertLess((position - Vector((-offset.x, offset.z, -offset.y))).length, 1e-5, mode)
                target = hand.matrix.to_quaternion()
                expected = Quaternion((target.w, target.x, -target.z, target.y))
                self.assertGreater(abs(Quaternion(world[hand.name][1]).dot(expected)), .999999, mode)

        set_clip_property(action, slot, SETTINGS, {'keep_original_position_y': False})
        self.assertFalse(export('FCURVE').settings.keep_original_position_y)
        imported = AnimClipIR('Imported', ClipType.HUMANOID, clip.sample_rate,
                              settings=ClipSettings(loop_blend_position_xz=True, keep_original_position_y=False))
        store_clip_metadata(action, imported, slot=slot)
        for mode in ('FCURVE', 'DEPSGRAPH'):
            settings = export(mode).settings
            self.assertTrue(settings.loop_blend_position_xz)
            self.assertFalse(settings.loop_blend_orientation or settings.loop_blend_position_y)
            self.assertFalse(settings.keep_original_position_xz or settings.keep_original_orientation
                             or settings.keep_original_position_y)
