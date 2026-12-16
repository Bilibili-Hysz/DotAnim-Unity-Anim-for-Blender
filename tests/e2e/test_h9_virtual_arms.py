# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise automatic arm fitting through Blender's rig and profile readers."""

import json
from math import atan2, degrees, hypot
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .helpers import bpy, context
from mathutils import Quaternion, Vector
import dotanim
from dotanim.core.humanoid import HumanDescription
from dotanim.pipeline.humanoid_calibration import ARM_STRETCH_KEY, AVATAR_DESCRIPTION_KEY, calibrate_rig
from dotanim.platform.namespace import RIG_PROPERTY
from dotanim.platform.rig_inspector import inspect_armature
from dotanim.state.rig_profile import PROFILE_KEY


def elevation(calibration, joint):
    rotation = Quaternion()
    for name in ('Hips', 'Spine', 'LeftShoulder', 'LeftUpperArm', 'LeftLowerArm', 'LeftHand'):
        bone = calibration.bones[name]
        if name == joint:
            offset = rotation @ Vector(bone.rest_local_pos)
            return degrees(atan2(offset.y, hypot(offset.x, offset.z)))
        rotation = rotation @ Quaternion(bone.tpose_local_q)


class VirtualArms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dotanim.register()
        cls.addClassCleanup(dotanim.unregister)

    def link(self, data):
        obj = bpy.data.objects.new(data.name, data)
        context.scene.collection.objects.link(obj)
        self.addCleanup(bpy.data.objects.remove, obj, do_unlink=True)
        return obj

    def setUp(self):
        data = bpy.data.armatures.new('VirtualArms')
        self.addCleanup(bpy.data.armatures.remove, data)
        self.arm = self.link(data)
        context.view_layer.objects.active = self.arm
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            def add(name, parent, head):
                bone = data.edit_bones.new(name)
                bone.parent = parent
                bone.head = head
                bone.tail = Vector(head) + Vector((0, 0, 0.05))
                return bone

            hips = add('Hips', None, (0, 0, 1))
            spine = add('Spine', hips, (0, 0, 1.1))
            add('Head', spine, (0, 0, 1.7))
            for side, sign in (('Left', 1), ('Right', -1)):
                thigh = add(side + 'UpperLeg', hips, (sign * 0.1, 0, 0.95))
                shin = add(side + 'LowerLeg', thigh, (sign * 0.1, 0, 0.55))
                foot = add(side + 'Foot', shin, (sign * 0.1, 0, 0.12))
                add(side + 'Toes', foot, (sign * 0.1, -0.15, 0.03))
                shoulder = add(side + 'Shoulder', spine, (sign * 0.1, 0, 1.5))
                upper = add(side + 'UpperArm', shoulder, (sign * 0.2, 0, 1.5))
                lower = add(side + 'LowerArm', upper, (sign * 0.4, 0, 1.3))
                add(side + 'Hand', lower, (sign * 0.6, 0, 1.1))
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        mesh = bpy.data.meshes.new('LowAccessory')
        self.addCleanup(bpy.data.meshes.remove, mesh)
        mesh.from_pydata([(0, 0, -0.15)], [], [])
        self.link(mesh).parent = self.arm
        context.view_layer.update()

    def calibrate(self, description=None, *, hydrate=False):
        return calibrate_rig(inspect_armature(self.arm), self.arm, None, description, None, hydrate_profile=hydrate)[0]

    def test_humanoid_fresh_auto_arms_and_mesh_scale(self):
        automatic = self.calibrate()
        self.assertNotIn(RIG_PROPERTY, self.arm)
        self.assertEqual(automatic, self.calibrate(hydrate=True))
        explicit = self.calibrate(HumanDescription())
        for joint in ('LeftLowerArm', 'LeftHand'):
            self.assertAlmostEqual(elevation(automatic, joint), -2.75, places=4)
            self.assertAlmostEqual(elevation(explicit, joint), 0.0, places=4)
        self.assertAlmostEqual(automatic.bones['LeftFoot'].axis_length, 0.12)
        self.assertGreater(automatic.human_scale, automatic.body_rest_pos[1])
        self.assertAlmostEqual(automatic.human_scale, explicit.human_scale)
        for field in ('upper_arm_twist', 'lower_arm_twist', 'upper_leg_twist', 'lower_leg_twist',
                      'arm_stretch', 'leg_stretch'):
            self.assertEqual(getattr(automatic, field), getattr(HumanDescription(), field))

    def test_humanoid_custom_stretch_rest_and_snapshot_keep_previous_aim(self):
        self.arm[ARM_STRETCH_KEY] = 0.25
        custom = self.calibrate()
        self.assertEqual(custom.arm_stretch, 0.25)
        self.assertAlmostEqual(elevation(custom, 'LeftLowerArm'), 0.0, places=4)
        del self.arm[ARM_STRETCH_KEY]
        settings = self.arm.dotanim_settings
        settings.calibration_source = 'AUTO_REST'
        self.assertAlmostEqual(elevation(self.calibrate(), 'LeftLowerArm'), -45.0, places=4)
        settings.calibration_source = 'AUTO_VIRTUAL'
        settings.calibration_source = 'MANUAL_SNAPSHOT'
        self.assertAlmostEqual(elevation(self.calibrate(), 'LeftLowerArm'), 0.0, places=4)

    def test_humanoid_linked_avatar_uses_pending_profile_without_allocating_settings(self):
        self.arm[PROFILE_KEY] = json.dumps({'calibration_source': 'EXTERNAL_AVATAR'})
        self.arm[AVATAR_DESCRIPTION_KEY] = {'limits': {}, 'skeleton': {}, 'upper_arm_twist': 0.25}
        library = Path(self.enterContext(TemporaryDirectory())) / 'arms.blend'
        bpy.data.libraries.write(str(library), {self.arm})
        with bpy.data.libraries.load(str(library), link=True) as (_, requested):
            requested.objects = [self.arm.name]
        linked, = requested.objects
        self.addCleanup(bpy.data.objects.remove, linked, do_unlink=True)
        self.assertFalse(linked.is_editable)
        for hydrate in (False, True):
            fit, _ = calibrate_rig(inspect_armature(linked), linked, None, None, None, hydrate_profile=hydrate)
            self.assertEqual(fit.upper_arm_twist, 0.25)
            self.assertAlmostEqual(elevation(fit, 'LeftLowerArm'), 0.0, places=4)
            self.assertNotIn(RIG_PROPERTY, linked)
