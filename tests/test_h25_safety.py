# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise export through the real codec, slot metadata, snapshot reader and file publisher."""

import base64
import json
import os
import sys
import unittest
import zlib
from hashlib import sha256
from math import inf, nan
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import _core_import  # noqa: F401 - load the standalone package without Blender
from dotanim.core.codec import parse_anim_text, write_anim_file, write_anim_stream, write_anim_text
from dotanim.core.codec.yaml_bindings import make_activation_float_track, transform_clip_bindings
from dotanim.core.ir import AnimClipIR, AnimEvent, FloatTrack, Keyframe, TransformTrack
from dotanim.platform import backup_store, managed_storage
from opaque_fixture import mixed


class Action(dict):
    library = None
    session_uid = 25
    name = 'Original'
    slots = ()

    def update_tag(self):
        pass


def load_service():
    package = ModuleType('dotanim.pipeline')
    package.__path__ = [str(Path(__file__).resolve().parents[1] / 'dotanim' / 'pipeline')]
    stubs = {f'dotanim.{name}': MagicMock() for name in (
        'state', 'platform.rig_inspector', 'pipeline.clip_inspector', 'pipeline.generic_pipeline',
        'pipeline.humanoid_pipeline', 'pipeline.curve_export', 'pipeline.track_codec',
    )}
    stubs['dotanim.pipeline'] = package
    stubs['idprop.types'] = SimpleNamespace(IDPropertyGroup=dict, IDPropertyArray=list)
    blender = MagicMock()
    blender.types.Action = Action
    blender.path.abspath = str
    blender.data.actions = []
    stubs['bpy'] = blender
    with patch.dict(sys.modules, stubs):
        from dotanim.pipeline import clip_metadata, export_planner, service, source_fidelity
        return service, clip_metadata, source_fidelity, export_planner


service, metadata, snapshots, planner = load_service()


class ExportSafetyTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.assets = root / 'Assets'
        self.assets.mkdir()
        self.source = self.assets / 'Original.anim'
        self.copy = self.assets / 'Copy.anim'
        blender = MagicMock()
        blender.utils.extension_path_user.return_value = str(root / 'extension')
        self.enterContext(patch.object(managed_storage, 'bpy', blender))
        self.addCleanup(backup_store.clear_backup_cache)
        self.addCleanup(snapshots.clear_snapshot_validation_cache)
        self.action = Action()
        self.slot = SimpleNamespace(handle=1, target_id_type='OBJECT')
        self.action.slots = [self.slot]
        self.rig = SimpleNamespace(bl_rna=SimpleNamespace(properties={}), animation_data=SimpleNamespace(
            action=self.action, action_slot=self.slot,
        ))
        self.clip = AnimClipIR('Test', float_tracks=[FloatTrack('Face', 'blendShape.Smile', 137, [Keyframe(0, 50)])],
                               events=[AnimEvent(function_name='Ping')])
        self.original = write_anim_text(self.clip).encode()
        self.link(self.original)
        self.options = service.ExportOptions()
        self.enterContext(patch.object(service, 'export_generic_clip', return_value=self.clip))
        for name in ('store_exported_transform_bindings', 'mark_action_synced', 'approve_export_path',
                     'refresh_action_sync_status'):
            self.enterContext(patch.object(service, name))

    def test_preserve_live_paths_and_replace_authored_ones(self):
        paths = {'Hair': 'LegacyRoot/Hair', 'Hand': 'Old/Hand', 'Gone': 'Old/Gone'}
        bones = {name: SimpleNamespace(name=name, path=name) for name in ('Hair', 'Hand')}
        rig = SimpleNamespace(armature_name='Rig', bones=bones, path_to_bone={}, objects={})
        metadata.set_clip_property(self.action, self.slot, metadata.CONFLICTING_BONE_PATHS, json.dumps(paths))
        self.clip.transform_tracks = [TransformTrack('Rig/Hand')]
        with patch.object(metadata, 'bone_export_path', side_effect=lambda rig, bone, prefix: 'Rig/' + bone.path):
            metadata.store_exported_transform_bindings(self.action, self.slot, self.clip, rig, include_armature_prefix=True)
        stored = metadata.get_clip_property(self.action, self.slot, metadata.CONFLICTING_BONE_PATHS)
        self.assertEqual(json.loads(stored), {'Hair': 'LegacyRoot/Hair', 'Hand': 'Rig/Hand'})

    def test_activation_honors_trim_until_extended(self):
        self.clip.settings.stop_time = .5
        self.clip.float_tracks = [make_activation_float_track('Face', [(0, 1), (1, 0)])]
        metadata.store_clip_metadata(self.action, self.clip, slot=self.slot)
        for end, expected in ((1, .5), (2, 2)):
            track = make_activation_float_track('Face', [(0, 1), (end, 0)])
            metadata.append_activation_tracks(self.action, self.slot, self.clip, [track])
            self.assertEqual(self.clip.settings.stop_time, expected)

    def test_downgrade_copy_preserves_link_and_version(self):
        self.clip.float_tracks[0].is_int_curve = True
        metadata.set_clip_yaml_version(self.action, 7, self.slot)
        self.options = service.ExportOptions(yaml_version=6)
        self.export(self.copy)
        self.assertEqual(metadata.get_source_path(self.action, self.slot), self.source)
        self.assertEqual(metadata.read_clip_yaml_version(self.action, self.slot), 7)
        self.assert_blocked(self.export, self.source)

    def test_opaque_binding_conflict_requires_confirmed_new_file(self):
        source = mixed(pptr_only=True)
        clip = parse_anim_text(source)
        metadata.store_clip_metadata(self.action, clip, slot=self.slot)
        self.link(source.encode())
        attribute = 'blendShape.m_Materials.Array.data[0]'

        def edited(*args, **kwargs):
            result = parse_anim_text(source)
            result.float_tracks.append(FloatTrack('Face', attribute, 137, [Keyframe(0, 1)]))
            return result

        with (patch.object(service, 'export_generic_clip', side_effect=edited),
              patch.object(service.bpy.app.translations, 'pgettext_rpt', return_value='Omitted {sections}')):
            with self.assertRaisesRegex(service.ExportBlockedError, 'm_ClipBindingConstant.*m_PPtrCurves'):
                self.export(allow_partial_copy=True)
            with self.assertRaises(service.PartialCopyConfirmationRequired):
                self.export(self.copy)
            self.assertFalse(self.copy.exists())
            result = self.export(self.copy, allow_partial_copy=True)
        self.assertIn('Omitted m_ClipBindingConstant, m_PPtrCurves', result.warnings)
        copy = parse_anim_text(self.copy.read_text(encoding='utf-8'))
        self.assertFalse(copy.overwrite_blockers)
        self.assertIsNone(copy.opaque_sections)
        self.assertIn(attribute, [t.attribute for t in copy.float_tracks])
        self.assertEqual(self.source.read_bytes(), source.encode())
        self.assertEqual(metadata.get_source_path(self.action, self.slot), self.source)

    def test_orphan_binding_does_not_relink(self):
        tracks = [TransformTrack(name, scale=([], [], [])) for name in ('Kept', 'Missing')]
        self.clip.transform_tracks = tracks[:1]
        self.clip.bindings = tuple(transform_clip_bindings(tracks))
        self.assertEqual(planner.verified_clip_bindings(self.clip), self.clip.bindings[:1])
        self.clip.transform_tracks.clear()
        self.assert_blocked(self.export, self.source)
        self.export(self.copy)
        self.assertEqual(metadata.get_source_path(self.action, self.slot), self.source)

    def test_missing_shape_does_not_relink(self):
        with patch.object(planner, '_detached_shape_channels', return_value=['Face / Smile']):
            self.assert_blocked(self.export, self.source)
            self.export(self.copy)
        self.assertEqual(metadata.get_source_path(self.action, self.slot), self.source)

    def test_decoded_level_requires_disconnected_hips_in_plan(self):
        target = MagicMock()
        hips = target.pose.bones['Pelvis'].bone
        calibration = SimpleNamespace(bone_map={'Hips': 'Pelvis'})
        pose = SimpleNamespace(calibration=calibration, names=set(), locations=set(), use_tdof=False,
                               human_transforms=set(), travel_blocker=None)
        inputs = planner.ExportPlanInputs(planner.ClipType.HUMANOID)
        with (patch.object(planner, 'calibrate_rig', return_value=(calibration, None)),
              patch.object(planner, 'read_decoded_root_level', return_value=.25),
              patch.object(planner, 'object_slot_for_export', return_value=self.slot),
              patch.object(planner, 'slot_fcurves', return_value={}),
              patch.object(planner, 'is_active_action', return_value=True),
              patch.object(planner, 'prepare_humanoid_export_pose', return_value=(pose, {}, False, set()))):
            for connected in (True, False):
                hips.use_connect = connected
                inspected = planner._inspect_humanoid(self.action, target, MagicMock(), self.slot, None,
                                                      self.options, inputs, 24, None, [], self.clip)
                self.assertEqual(planner.build_export_plan(inspected).can_overwrite, not connected)

    def test_size_warning_and_streaming_import(self):
        with (patch.object(service, 'configured_max_anim_bytes', return_value=64),
              patch.object(service.bpy.app.translations, 'pgettext_iface', side_effect=lambda text, *_: text)):
            result = self.export(self.copy)
        self.assertTrue(any('Max .anim File Size (MiB)' in message for message in result.warnings))
        with patch.object(service, 'read_anim_bytes', side_effect=AssertionError):
            clip, stamp = service._load_clip(self.copy, max_bytes=None)
        self.assertEqual(stamp, backup_store.capture_sync_stamp(self.copy))
        self.assertEqual(clip.name, 'Test')

    def link(self, data):
        self.source.write_bytes(data)
        metadata.set_source_path(self.action, self.source, self.slot)
        metadata.set_sync_stamp(self.action, backup_store.capture_sync_stamp(self.source), self.slot)

    def export(self, path=None, **kwargs):
        return service.export_anim_file(self.action, self.rig, path or self.source, options=self.options, **kwargs)

    def quick(self, **kwargs):
        return service.quick_reexport_action(self.action, self.rig, options=self.options, **kwargs)

    def assert_blocked(self, operation, path, error=ValueError):
        before = sha256(path.read_bytes()).digest() if path.exists() else None
        stamp = metadata.get_sync_stamp(self.action, self.slot)
        backups = backup_store.list_backups(path)
        with self.assertRaises(error):
            operation()
        self.assertEqual(sha256(path.read_bytes()).digest() if path.exists() else None, before)
        self.assertEqual(backup_store.list_backups(path), backups)
        self.assertEqual(metadata.get_sync_stamp(self.action, self.slot), stamp)
        self.assertFalse(list(self.assets.glob('*.bak')))

    def test_nonfinite_components_and_signed_step_slopes(self):
        key = self.clip.float_tracks[0].keyframes[0]
        key.in_slope, key.out_slope = -inf, inf
        self.assertEqual(parse_anim_text(write_anim_text(self.clip)).float_tracks[0].keyframes[0], key)
        for field in ('value', 'time', 'in_weight', 'out_weight', 'in_slope', 'out_slope'):
            for bad in ((nan,) if field.endswith('slope') else (nan, inf, -inf)):
                with self.subTest(field=field, bad=bad), patch.object(key, field, bad):
                    self.assert_blocked(self.export, self.source)
                    self.assert_blocked(self.quick, self.source)
                    self.assert_blocked(lambda: self.export(self.copy), self.copy)
                    self.assert_blocked(lambda: write_anim_file(self.clip, self.source), self.source)
        self.clip.transform_tracks.append(TransformTrack('Bone', position=(
            [Keyframe(0, 0)], [Keyframe(0, 0)], [Keyframe(0, nan)],
        )))
        self.assert_blocked(self.quick, self.source)
        self.assertEqual(list(self.assets.iterdir()), [self.source])

    def test_changed_bytes_same_stat_missing_and_reviewed_overwrite(self):
        stat = self.source.stat()
        external = self.original.replace(b'Ping', b'Pong')
        self.source.write_bytes(external)
        os.utime(self.source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual(self.source.stat().st_mtime_ns, stat.st_mtime_ns)
        for operation in (self.export, self.quick, lambda: self.export(require_stamp_match=False)):
            self.assert_blocked(operation, self.source, backup_store.ExternalConflictError)
        reviewed = backup_store.capture_sync_stamp(self.source)
        self.source.write_bytes(external.replace(b'Pong', b'Pang'))
        self.assert_blocked(lambda: self.quick(confirmed_stamp=reviewed, reviewed_path=self.source), self.source,
                            backup_store.ExternalConflictError)
        self.assert_blocked(lambda: self.export(expected_stamp=reviewed, allow_overwrite_conflict=True), self.source)
        reviewed = backup_store.capture_sync_stamp(self.source)
        self.assertTrue(self.quick(confirmed_stamp=reviewed, reviewed_path=self.source).backup_saved)
        backup = backup_store.latest_backup(self.source)
        self.assertEqual(backup.sha256, reviewed.sha256)
        self.assertFalse(backup.path.is_relative_to(self.assets))
        self.source.unlink()
        for operation in (self.export, self.quick):
            self.assert_blocked(operation, self.source, backup_store.ExternalConflictError)

    def test_commit_rechecks_existing_and_new_files_after_serialization(self):
        external = self.original.replace(b'Ping', b'Pong')
        for target in (self.source, self.copy):
            def race(*args, **kwargs):
                target.write_bytes(external)
                return write_anim_stream(*args, **kwargs)

            with patch.object(service, 'write_anim_stream', side_effect=race), self.assertRaises(
                backup_store.ExternalConflictError
            ):
                self.export(target)
            self.assertEqual(target.read_bytes(), external)
            self.assertIsNone(backup_store.latest_backup(target))
            self.assertEqual(metadata.get_source_path(self.action, self.slot), self.source)

    def test_restore_requires_verified_current_bytes_and_preserves_backup_on_conflict(self):
        self.clip.events[0].function_name = 'Live'
        self.export()
        current = self.source.read_bytes()
        entry = backup_store.latest_backup(self.source)

        def restore(**kwargs):
            return service.restore_previous_export(self.action, self.slot, backup_id=entry.backup_id, **kwargs)

        stat = self.source.stat()
        external = current.replace(b'Live', b'Edit')
        self.assertNotEqual(current, external)
        self.source.write_bytes(external)
        os.utime(self.source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assert_blocked(restore, self.source, backup_store.ExternalConflictError)
        self.assert_blocked(lambda: restore(reviewed_path=self.source), self.source, backup_store.ExternalConflictError)
        reviewed = backup_store.capture_sync_stamp(self.source)
        self.assert_blocked(lambda: restore(reviewed_stamp=reviewed), self.source, backup_store.ExternalConflictError)
        self.assert_blocked(lambda: restore(reviewed_path=self.copy, reviewed_stamp=reviewed), self.source)
        changed = external.replace(b'Edit', b'Next')
        self.source.write_bytes(changed)
        os.utime(self.source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assert_blocked(lambda: restore(reviewed_path=self.source, reviewed_stamp=reviewed), self.source,
                            backup_store.ExternalConflictError)
        self.assertEqual(entry.path.read_bytes(), self.original)
        reviewed = backup_store.capture_sync_stamp(self.source)
        self.assertEqual(restore(reviewed_path=self.source, reviewed_stamp=reviewed), self.source)
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertEqual(backup_store.latest_backup(self.source).path.read_bytes(), changed)
        self.assertEqual(metadata.get_sync_stamp(self.action, self.slot), backup_store.capture_sync_stamp(self.source))

    def test_restore_missing_target_or_baseline_and_verified_recovery(self):
        self.clip.events[0].function_name = 'Changed'
        self.export()
        current = self.source.read_bytes()
        stamp = metadata.get_sync_stamp(self.action, self.slot)

        def restore(**kwargs):
            return service.restore_previous_export(self.action, self.slot, **kwargs)

        self.source.unlink()
        self.assertEqual(restore(reviewed_path=self.source, reviewed_stamp=None), self.source)
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assert_blocked(lambda: restore(reviewed_path=self.source, reviewed_stamp=None), self.source,
                            backup_store.ExternalConflictError)
        self.source.write_bytes(current)
        metadata.set_sync_stamp(self.action, None, self.slot)
        self.assert_blocked(restore, self.source, backup_store.ExternalConflictError)
        metadata.set_sync_stamp(self.action, stamp, self.slot)
        self.assertEqual(restore(), self.source)
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_truncated_serialized_clip_requires_a_disclosed_separate_copy(self):
        cut = self.original[:self.original.index(b'm_SampleRate:')]
        for data in (cut, cut + b'# m_SampleRate: 30\n', cut + b'm_AnimationClipSettings:\n    m_SampleRate: 30\n'):
            self.link(data)
            parsed = parse_anim_text(data.decode())
            self.assertTrue(parsed.float_tracks)
            self.assertTrue(parsed.missing_sample_rate)
            for operation in (self.export, self.quick, lambda: write_anim_file(self.clip, self.source)):
                self.assert_blocked(operation, self.source)
            self.copy.write_bytes(data)
            self.assert_blocked(lambda: self.export(self.copy), self.copy)
        metadata.store_clip_metadata(self.action, parsed, slot=self.slot, exclude_float_ids=set())
        result = self.export(self.assets / 'Recovered.anim')
        self.assertIn('m_SampleRate', ' '.join(result.warnings))
        self.assertEqual(self.source.read_bytes(), data)
        self.assertEqual(metadata.get_source_path(self.action, self.slot), self.source)
        self.assert_blocked(self.quick, self.source)
        self.assert_blocked(self.export, self.source)
        minimal = parse_anim_text('AnimationClip:\n  m_Legacy: 1\n  m_Name: Old\n')
        self.assertFalse(minimal.missing_sample_rate)
        self.assertEqual(minimal.sample_rate, 60)

    def test_review_does_not_authorize_non_animation_destinations(self):
        for raw in (b'', b'untitled project', b'GameObject:\n  m_Name: Keep\n'):
            self.link(raw)
            stamp = backup_store.capture_sync_stamp(self.source)
            self.assert_blocked(lambda: self.quick(confirmed_stamp=stamp, reviewed_path=self.source), self.source)
            self.assert_blocked(lambda: self.quick(allow_overwrite_conflict=True), self.source)
            self.assert_blocked(lambda: self.export(expected_stamp=stamp), self.source)

    def test_relink_and_missing_baseline_require_fresh_review(self):
        self.copy.write_bytes(self.original)
        reviewed = backup_store.capture_sync_stamp(self.source)
        metadata.set_source_path(self.action, self.copy, self.slot)
        self.assert_blocked(lambda: self.export(self.copy), self.copy, backup_store.ExternalConflictError)
        self.assert_blocked(lambda: self.quick(confirmed_stamp=reviewed, reviewed_path=self.source), self.copy)
        self.assert_blocked(lambda: self.quick(confirmed_stamp=reviewed), self.copy)
        current = backup_store.capture_sync_stamp(self.copy)
        self.assertTrue(self.export(self.copy, expected_stamp=current, allow_overwrite_conflict=True).backup_saved)

        def relink(*args, **kwargs):
            metadata.set_source_path(self.action, self.source, self.slot)
            return write_anim_stream(*args, **kwargs)

        before = backup_store.latest_backup(self.copy)
        with patch.object(service, 'write_anim_stream', side_effect=relink), self.assertRaises(
            backup_store.ExternalConflictError
        ):
            self.quick()
        self.assertEqual(self.copy.read_bytes(), self.original)
        self.assertEqual(backup_store.latest_backup(self.copy), before)

    def test_binding_extensions_are_detected_without_losing_known_custom_types(self):
        text = self.original.decode().replace('customType: 20', 'customType: 91')
        parsed = parse_anim_text(text)
        self.assertEqual(parsed.unsupported_sections, ())
        self.assertIn('customType: 91', write_anim_text(parsed))
        for changed in (text.replace('typeID: 137', 'typeID: 137\n      unknownBindingFlag: 19'),
                        text.replace('pptrCurveMapping: []', 'futureMapping: []')):
            self.assertEqual(parse_anim_text(changed).unsupported_sections, ('m_ClipBindingConstant',))
            self.link(changed.encode())  # Simulate a pre-fix Action with no skipped-section record.
            self.assert_blocked(self.quick, self.source)
            self.assert_blocked(self.export, self.source)

    def test_missing_link_is_reserved_in_batch_and_reviewed_creation_is_exclusive(self):
        self.source.unlink()
        result = service.batch_export_actions([self.action], self.rig, self.assets, options=self.options)
        self.assertEqual(result.exported, (self.assets / 'Original_2.anim',))
        self.assertFalse(self.source.exists())
        self.assert_blocked(lambda: self.quick(allow_overwrite_conflict=True), self.source)
        self.assertEqual(self.quick(confirmed_stamp=None, reviewed_path=self.source).path, self.source)
        self.assert_blocked(lambda: self.quick(confirmed_stamp=None, reviewed_path=self.source), self.source)

    def test_skipped_original_survives_copy_and_batch(self):
        data = self.original.replace(b'pptrCurveMapping: []', b'pptrCurveMapping:\n    - {fileID: 100}')
        self.link(data)
        metadata.set_skipped_sections(self.action, parse_anim_text(data.decode()).unsupported_sections, self.slot)
        for operation in (self.export, self.quick):
            self.assert_blocked(operation, self.source)
        reports = []

        def report(messages):
            reports.append((messages, tuple(self.assets.glob('*.anim'))))

        batch = service.batch_export_actions([self.action], self.rig, self.assets, options=self.options,
                                             report_warnings=report)
        self.assertEqual(reports, [(batch.warnings, (self.source,))])
        self.assertEqual(batch.exported, (self.assets / 'Original_2.anim',))
        self.assertIn('m_ClipBindingConstant', ' '.join(batch.warnings))
        self.assertEqual(self.source.read_bytes(), data)
        result = self.export(self.copy, report_warnings=report)
        self.assertIn('m_ClipBindingConstant', ' '.join(result.warnings))
        self.assertEqual(reports[-1][0], result.warnings)
        self.assertNotIn(self.copy, reports[-1][1])
        self.assertEqual(metadata.get_source_path(self.action, self.slot), self.source)
        self.assert_blocked(self.quick, self.source)
        self.assert_blocked(self.export, self.source)
        self.source.write_bytes(self.original)  # Old metadata may be the only evidence of skipped data.
        self.assert_blocked(self.export, self.source)

    def test_direct_destination_without_link_metadata(self):
        for data in (b'GameObject:\n  m_Name: Important\n', b'plain text',
                     self.original.replace(b'pptrCurveMapping: []', b'pptrCurveMapping: [{fileID: 100}]'),
                     self.original.replace(b'isIntCurve: 0', b'isIntCurve: 0\n      unknownBindingFlag: 19'),
                     self.original.replace(b'm_PPtrCurves: []', b'm_PPtrCurves: [unsupported]')):
            self.copy.write_bytes(data)
            self.assert_blocked(lambda: self.export(self.copy), self.copy)
            self.assert_blocked(lambda: write_anim_file(self.clip, self.copy), self.copy)
        document = self.copy.with_suffix('.txt')
        document.write_bytes(self.original)
        self.assert_blocked(lambda: self.export(document), document)
        self.copy.write_bytes(self.original)
        self.assertTrue(self.export(self.copy).backup_saved)

    def test_invalid_snapshot_is_slot_local_and_only_allows_disclosed_new_copies(self):
        other = SimpleNamespace(handle=2, target_id_type='OBJECT')
        self.action.slots.append(other)
        header = b'{"sha256":"' + b'0' * 64 + b'",'
        expanded = base64.b85encode(zlib.compress(header + b' ' * (16 * 1024**2))).decode()
        for index, encoded in enumerate(('broken', expanded[:len(expanded) // 2], '0' * (5 * 1024**2 + 1), expanded)):
            self.action[snapshots.SOURCE_FIDELITY_KEY] = {'1': encoded}
            self.assertEqual(snapshots.inspect_source_fidelity(self.action, self.slot).state, 'INVALID')
            for operation in (self.export, self.quick):
                self.assert_blocked(operation, self.source)
            result = self.export(self.assets / f'copy{index}.anim')
            self.assertIn('loses exact source data', ' '.join(result.warnings))
            self.assertEqual(metadata.get_source_path(self.action, self.slot), self.source)
            self.assert_blocked(lambda: self.export(result.path), result.path)
        self.rig.animation_data.action_slot = other
        self.export(self.copy)
        self.assertEqual(self.quick().path, self.copy)
        self.assert_blocked(self.export, self.source)
        self.rig.animation_data.action_slot = self.slot
        self.assertTrue(snapshots.clear_source_fidelity(self.action, self.slot))
        self.assertEqual(self.quick().path, self.source)
