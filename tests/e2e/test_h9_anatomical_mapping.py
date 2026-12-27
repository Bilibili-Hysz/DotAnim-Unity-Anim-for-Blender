# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline Humanoid calibration with ambiguous roots and helper branches."""

import unittest

from .helpers import bpy, context
import dotanim
from dotanim.pipeline.humanoid_pipeline import calibrate_rig, export_humanoid_clip, inspect_armature


class AnatomicalMapping(unittest.TestCase):
    def test_default_calibration_and_export(self):
        dotanim.register()
        self.addCleanup(dotanim.unregister)
        data = bpy.data.armatures.new('Branches')
        self.addCleanup(bpy.data.armatures.remove, data)
        arm = bpy.data.objects.new('Branches', data)
        context.scene.collection.objects.link(arm)
        self.addCleanup(bpy.data.objects.remove, arm, do_unlink=True)
        context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            def add(name, parent, x, z):
                bone = data.edit_bones.new(name)
                bone.head, bone.tail = (x, 0, z), (x, 0, z + .08)
                if parent:
                    bone.parent = data.edit_bones[parent]

            add('Hips', None, 0, .1)
            add('Pelvis', 'Hips', 0, 1)
            add('Spine01', 'Pelvis', 0, 1.12)
            add('Spine02', 'Spine01', 0, 1.26)
            add('Chest', 'Spine02', 0, 1.4)
            add('Neck', 'Chest', 0, 1.55)
            add('Head', 'Neck', 0, 1.65)
            add('Hair_Front', 'Head', 0, 1.82)
            add('Chin', 'Hair_Front', 0, 1.74)
            for side, sign in (('Left', 1), ('Right', -1)):
                add(side + 'UpperLeg', 'Pelvis', .1 * sign, .94)
                add(side + 'Clavicle_Helper', 'Chest', .02 * sign, 1.44)
                add(side + 'Shoulder', side + 'Clavicle_Helper', .07 * sign, 1.48)
                add(side + 'Deltoid', side + 'Shoulder', .12 * sign, 1.49)
                add(side + 'UpperArm', side + 'Deltoid', .2 * sign, 1.5)
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        context.view_layer.update()
        cal, _ = calibrate_rig(inspect_armature(arm), arm, None, None, None, hydrate_profile=False)
        self.assertEqual(cal.bone_map['Hips'], 'Pelvis')
        self.assertEqual(cal.bone_map['Chest'], 'Spine02')
        self.assertEqual(cal.bone_map['UpperChest'], 'Chest')
        self.assertNotIn('Jaw', cal.bone_map)
        self.assertEqual(cal.bones['LeftShoulder'].parent_human_bone, 'UpperChest')
        self.assertEqual(cal.bones['LeftUpperArm'].parent_human_bone, 'LeftShoulder')
        chest = arm.pose.bones['Chest']
        for frame, angle in ((1, 0), (5, .2)):
            chest.rotation_quaternion = (1, angle, 0, 0)
            chest.keyframe_insert('rotation_quaternion', frame=frame)
        action = arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        clip = export_humanoid_clip(action, arm)
        self.assertTrue(any(track.attribute.startswith('UpperChest ') for track in clip.float_tracks))
