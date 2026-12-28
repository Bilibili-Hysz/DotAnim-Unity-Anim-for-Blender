# SPDX-License-Identifier: GPL-3.0-or-later
"""Verify backup isolation, retention and sync stamps without a Blender runtime."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

import _core_import  # noqa: F401 - expose standalone modules before importing dotanim

from dotanim.platform import backup_store as store
from dotanim.platform import managed_storage, presets


class BackupStoreTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.root = directory / 'extension'
        self.backups = self.root / 'backups'
        self.source = directory / 'Unity' / 'Assets' / 'Walk.anim'
        self.source.parent.mkdir(parents=True)
        self.addCleanup(store.clear_backup_cache)

    def save(self, data, limit=1):
        self.source.write_bytes(data)
        return store.commit_file_with_backup(self.source, data, max_backups=limit, root=self.root).backup

    def test_streamed_publish_custom_caps_and_restore(self):
        payload = self.source.with_suffix('.tmp')
        payload.write_bytes(b'new' * 30000)
        self.source.write_bytes(b'original')
        with self.assertRaisesRegex(OSError, 'size limit'):
            store.commit_file_from_path_with_backup(self.source, payload, root=self.root, max_bytes=7)
        self.assertEqual(self.source.read_bytes(), b'original')
        with patch.object(Path, 'read_bytes', side_effect=AssertionError):
            result = store.commit_file_from_path_with_backup(self.source, payload, root=self.root, max_bytes=8)
            self.assertEqual(result.stamp, store.capture_sync_stamp(self.source, max_bytes=None))
            self.assertEqual(result.stamp.sha256, store.file_sha256(payload, max_bytes=None))
            with self.assertRaisesRegex(OSError, 'size limit'):
                store.restore_backup_with_stamp(self.source, root=self.root, max_bytes=8)
            store.restore_backup_with_stamp(self.source, root=self.root, max_bytes=None)
        self.assertEqual(self.source.read_bytes(), b'original')
        self.assertEqual(store.latest_backup(self.source, root=self.root).path.read_bytes(), payload.read_bytes())

    def test_shared_storage_api(self):
        with patch.dict(os.environ, {'DOTANIM_LOCK_ROOT': str(self.root)}):
            self.assertEqual(store.lock_directory(), self.root / 'locks')
            other = self.root / 'other'
            self.assertEqual(store.lock_directory(other), other / 'locks')
            with store.destination_lock(self.source):
                self.assertEqual(len(list(store.lock_directory().iterdir())), 1)
        entry = self.save(b'clip')
        bucket = store.backup_bucket(self.source, self.root)
        self.assertEqual(store.read_backup_entries(bucket, entry.source_path), (entry,))
        self.assertLessEqual((bucket / 'index.json').stat().st_size, store.MAX_INDEX_BYTES)
        self.assertEqual(store.MAX_ENTRIES, 256)
        self.assertEqual(store.export_path(self.source, self.root), Path(store.dos_path(str(self.source.resolve()))))
        with store.temporary_file(bucket) as staged:
            store.copy_bounded(entry.path, staged)
            self.assertEqual(staged.read_bytes(), b'clip')
        self.assertFalse(staged.exists())
        store.clear_backup_cache()
        store.mark_backup_presence(self.source, self.root)
        self.assertTrue(store.has_backup(self.source, root=self.root, cached_only=True))

    def test_retention_deduplication_and_isolation(self):
        self.assertFalse(store.has_backup(self.source, root=self.root))
        self.assertEqual(store.list_backups(self.source, root=self.root), ())
        self.assertFalse(self.root.exists())
        self.assertIsNone(self.save(b'ignored', 0))
        self.assertFalse(self.backups.exists())
        first = self.save(b'first')
        second = self.save(b'second')
        self.assertFalse(first.path.exists())
        self.assertEqual(second, self.save(b'second'))
        self.assertTrue(store.has_backup(self.source, root=self.root))
        entries = [self.save(bytes([i]), 3) for i in range(4)]
        self.assertEqual(store.list_backups(self.source, root=self.root), tuple(reversed(entries[1:])))
        self.assertEqual(set(self.backups.rglob('*.anim')), {e.path for e in entries[1:]})
        self.assertEqual(self.save(bytes([3]), 1), entries[-1])
        self.assertEqual(set(self.backups.rglob('*.anim')), {entries[-1].path})
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])

    def test_obsolete_backup_cleanup_error_keeps_published_commit(self):
        obsolete = self.save(b'prior')
        self.source.write_bytes(b'current')
        store.clear_backup_cache()
        unlink = Path.unlink

        def fail_obsolete(path, **kwargs):
            if path == obsolete.path:
                self.assertEqual(self.source.read_bytes(), b'export')
                self.assertEqual(store.latest_backup(self.source, root=self.root).path.read_bytes(), b'current')
                raise OSError('obsolete backup is busy')
            return unlink(path, **kwargs)

        with patch.object(Path, 'unlink', fail_obsolete):
            result = store.commit_file_with_backup(self.source, b'export', root=self.root)
        self.assertEqual(result.stamp, store.capture_sync_stamp(self.source))
        self.assertEqual(store.list_backups(self.source, root=self.root), (result.backup,))
        self.assertTrue(store.has_backup(self.source, root=self.root, cached_only=True))
        self.assertEqual(obsolete.path.read_bytes(), b'prior')

    def test_restore_verifies_the_bytes_before_replacing(self):
        old = self.save(b'old', 3)
        self.save(b'new', 3)
        self.source.write_bytes(b'changed')
        with patch.object(os, 'replace', wraps=os.replace) as replace:
            self.assertEqual(store.restore_backup_with_stamp(self.source, old.backup_id, root=self.root)[0], old)
        [(temporary, target)] = [call.args for call in replace.call_args_list if call.args[1] == self.source]
        self.assertEqual((temporary.parent, target), (self.source.parent, self.source))
        self.assertEqual(self.source.read_bytes(), b'old')
        displaced = store.latest_backup(self.source, root=self.root)
        self.assertEqual(displaced.path.read_bytes(), b'changed')
        self.assertIn(old, store.list_backups(self.source, root=self.root))
        self.assertEqual(store.restore_backup_with_stamp(self.source, root=self.root)[0], displaced)
        self.assertEqual(self.source.read_bytes(), b'changed')
        recoverable = store.latest_backup(self.source, root=self.root)
        self.assertEqual(recoverable.path.read_bytes(), b'old')
        recoverable.path.write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            store.restore_backup_with_stamp(self.source, recoverable.backup_id, root=self.root)
        self.assertEqual(self.source.read_bytes(), b'changed')
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])

    def test_restore_checks_reviewed_content_under_lock(self):
        prior = self.save(b'prior')
        self.source.write_bytes(b'local')
        stamp = store.capture_sync_stamp(self.source)
        lock = store._destination_lock

        @contextmanager
        def changed_at_lock(destination, root):
            with lock(destination, root):
                self.source.write_bytes(b'other')
                os.utime(self.source, ns=(stamp.mtime_ns, stamp.mtime_ns))
                yield

        with patch.object(store, '_destination_lock', changed_at_lock), self.assertRaises(store.ExternalConflictError):
            store.restore_backup_with_stamp(self.source, root=self.root, expected_stamp=stamp)
        self.assertEqual(self.source.read_bytes(), b'other')
        self.assertEqual(store.list_backups(self.source, root=self.root), (prior,))
        other = self.source.with_name('other.anim')
        other.write_bytes(b'other')
        with self.assertRaises(store.ExternalConflictError):
            store.restore_backup_with_stamp(self.source, root=self.root, expected_stamp=store.capture_sync_stamp(other))
        current = store.capture_sync_stamp(self.source)
        restored, stamp = store.restore_backup_with_stamp(self.source, root=self.root, expected_stamp=current)
        self.assertEqual((restored, stamp), (prior, store.capture_sync_stamp(self.source)))
        self.assertEqual(self.source.read_bytes(), b'prior')
        self.assertEqual(store.latest_backup(self.source, root=self.root).path.read_bytes(), b'other')

    def test_restore_distinguishes_reviewed_absence_from_omitted_stamp(self):
        prior = self.save(b'prior')
        self.source.write_bytes(b'appeared')
        stamp = store.capture_sync_stamp(self.source)
        with self.assertRaises(store.ExternalConflictError):
            store.restore_backup_with_stamp(self.source, root=self.root, expected_stamp=None)
        self.assertEqual(self.source.read_bytes(), b'appeared')
        self.source.unlink()
        with self.assertRaises(store.ExternalConflictError):
            store.restore_backup_with_stamp(self.source, root=self.root, expected_stamp=stamp)
        self.assertFalse(self.source.exists())
        restored, stamp = store.restore_backup_with_stamp(self.source, root=self.root, expected_stamp=None)
        self.assertEqual((restored, stamp), (prior, store.capture_sync_stamp(self.source)))
        self.assertEqual(self.source.read_bytes(), b'prior')
        self.assertEqual(store.list_backups(self.source, root=self.root), (prior,))

    def test_rejects_backup_storage_inside_assets(self):
        self.source.write_bytes(b'clip')
        with self.assertRaises(OSError):
            store.commit_file_with_backup(self.source, b'new', root=self.source.parent / 'backups')
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])

    def test_failed_restore_preserves_source_and_both_backups(self):
        oldest = self.save(b'A', 2)
        newest = self.save(b'B', 2)
        self.source.write_bytes(b'C')
        index = oldest.path.with_name('index.json')
        before = index.read_bytes()
        real_replace = os.replace
        for failed in (self.source, index):
            def replace(src, dest):
                if dest == failed:
                    raise PermissionError('injected restore failure')
                real_replace(src, dest)

            with self.subTest(failed=failed), patch.object(os, 'replace', side_effect=replace), self.assertRaises(PermissionError):
                store.restore_backup_with_stamp(self.source, oldest.backup_id, root=self.root, max_backups=2)
            self.assertEqual(self.source.read_bytes(), b'C')
            self.assertEqual(store.list_backups(self.source, root=self.root), (newest, oldest))
            self.assertEqual((newest.path.read_bytes(), oldest.path.read_bytes()), (b'B', b'A'))
            self.assertEqual(index.read_bytes(), before)
            self.assertEqual(set(index.parent.glob('*.anim')), {newest.path, oldest.path})

    def test_corrupt_index_and_cache_reset(self):
        entry = self.save(b'copy')
        index = entry.path.with_name('index.json')
        index.write_bytes(b'\xff')
        self.assertEqual(store.list_backups(self.source, root=self.root), ())
        index.unlink()
        with patch.object(Path, 'is_file', side_effect=AssertionError('unexpected disk read')):
            self.assertTrue(store.has_backup(self.source, root=self.root, cached_only=True))
        store.clear_backup_cache()
        self.assertFalse(store.has_backup(self.source, root=self.root))

    def test_failed_index_replace_preserves_previous_backup(self):
        first = self.save(b'first')
        replace = os.replace

        def fail_index(source, target):
            if target.name == 'index.json':
                raise PermissionError('index is locked')
            replace(source, target)

        with patch.object(os, 'replace', side_effect=fail_index), self.assertRaises(PermissionError):
            self.save(b'next')
        self.assertEqual(store.latest_backup(self.source, root=self.root), first)
        self.assertEqual(set(self.backups.rglob('*.anim')), {first.path})

    def test_backup_only_publishes_without_replacing_source(self):
        self.source.write_bytes(b'original')
        with store._destination_lock(self.source, self.root), store._staged_backup(self.source, self.root, 1) as entry:
            self.assertEqual(entry.path.read_bytes(), b'original')
            self.assertEqual(store.list_backups(self.source, root=self.root), ())
        self.assertEqual(store.latest_backup(self.source, root=self.root), entry)
        self.assertEqual(self.source.read_bytes(), b'original')

    def test_backup_only_index_failure_cleans_stage_and_preserves_error(self):
        prior = self.save(b'prior')
        self.source.write_bytes(b'current')
        index = prior.path.with_name('index.json')
        before = index.read_bytes()
        failure = PermissionError('index is locked')
        with self.assertRaises(PermissionError) as raised:
            with store._staged_backup(self.source, self.root, 1) as staged:
                self.assertEqual(staged.path.read_bytes(), b'current')
                self.source.write_bytes(b'external')
                self.enterContext(patch.object(os, 'replace', side_effect=failure))
        self.assertIs(raised.exception, failure)
        self.assertEqual(self.source.read_bytes(), b'external')
        self.assertEqual(index.read_bytes(), before)
        self.assertEqual(set(index.parent.iterdir()), {index, prior.path})

    def test_external_conflict_fast_path_and_content_changes(self):
        self.assertIsNone(store.capture_sync_stamp(self.source))
        self.source.write_bytes(b'first')
        stamp = store.capture_sync_stamp(self.source)
        with patch.object(store, 'file_sha256', side_effect=AssertionError('unexpected content read')):
            self.assertEqual(store.check_external_conflict(self.source, None), (True, None))
            self.assertEqual(store.check_external_conflict(self.source, stamp), (False, stamp))
        later = stamp.mtime_ns + 2_000_000_000
        os.utime(self.source, ns=(later, later))
        conflict, refreshed = store.check_external_conflict(self.source, stamp)
        self.assertFalse(conflict)
        self.assertNotEqual(refreshed.mtime_ns, stamp.mtime_ns)
        self.assertEqual(refreshed.sha256, stamp.sha256)
        self.source.write_bytes(b'updated')
        self.assertEqual(store.check_external_conflict(self.source, refreshed),
                         (True, store.capture_sync_stamp(self.source)))
        self.source.unlink()
        self.assertEqual(store.check_external_conflict(self.source, refreshed), (False, None))

    def test_locked_commit_checks_path_and_hash_before_staging(self):
        prior = self.save(b'prior')
        self.source.write_bytes(b'local')
        stamp = store.capture_sync_stamp(self.source)
        other = self.source.with_name('other.anim')
        other.write_bytes(b'local')
        self.assertTrue(store.check_external_conflict(other, stamp)[0])
        self.source.write_bytes(b'other')
        os.utime(self.source, ns=(stamp.mtime_ns, stamp.mtime_ns))
        self.assertFalse(store.check_external_conflict(self.source, stamp)[0])
        self.assertTrue(store.check_external_conflict(self.source, stamp, verify_hash=True)[0])
        for baseline in (stamp, None):
            with self.assertRaises(store.ExternalConflictError):
                store.commit_file_with_backup(self.source, b'export', expected_stamp=baseline,
                                            require_stamp_match=True, root=self.root)
        self.assertEqual(self.source.read_bytes(), b'other')
        self.assertEqual(store.list_backups(self.source, root=self.root), (prior,))
        result = store.commit_file_with_backup(self.source, b'export', require_stamp_match=True,
                                              allow_overwrite_conflict=True, root=self.root)
        self.assertEqual(result.stamp, store.capture_sync_stamp(self.source))
        self.assertEqual(result.backup.path.read_bytes(), b'other')

    def test_locked_commit_accepts_reviewed_absence_and_unchanged_bytes(self):
        created = store.commit_file_with_backup(self.source, b'local', expected_stamp=None,
                                                require_stamp_match=True, root=self.root)
        self.assertIsNone(created.backup)
        later = created.stamp.mtime_ns + 2_000_000_000
        os.utime(self.source, ns=(later, later))
        result = store.commit_file_with_backup(self.source, b'export', expected_stamp=created.stamp,
                                               require_stamp_match=True, root=self.root)
        self.assertEqual(result.backup.path.read_bytes(), b'local')
        self.assertEqual(self.source.read_bytes(), b'export')

    def test_failed_commit_preserves_last_good_backup_and_disk(self):
        prior = self.save(b'last good')
        self.source.write_bytes(b'on disk')
        real_replace = os.replace
        for failed in (self.source, prior.path.parent / 'index.json'):
            def replace(src, dest):
                if dest == failed:
                    raise PermissionError('injected failure')
                real_replace(src, dest)
            with patch.object(os, 'replace', side_effect=replace), self.assertRaises(PermissionError):
                store.commit_file_with_backup(self.source, b'new', root=self.root)
            self.assertEqual(self.source.read_bytes(), b'on disk')
            self.assertEqual(store.list_backups(self.source, root=self.root), (prior,))
            self.assertEqual(set(self.backups.rglob('*.anim')), {prior.path})

    def after_payload_write(self, change):
        write = Path.write_bytes

        def inject(path, data):
            size = write(path, data)
            if data == b'export' and path.parent == self.source.parent and path != self.source:
                change()
            return size

        return patch.object(Path, 'write_bytes', inject)

    def test_rechecks_disk_after_staging_and_writing_payload(self):
        prior = self.save(b'prior')
        for change in ('edit', 'same size', 'replacement', 'removed', 'appeared', 'override', 'disabled'):
            with self.subTest(change=change):
                self.source.unlink(missing_ok=True)
                if change != 'appeared':
                    self.source.write_bytes(b'local')
                stamp = store.capture_sync_stamp(self.source)
                external = {'same size': b'other', 'replacement': b'local'}.get(change, b'external')

                def race():
                    if change == 'removed':
                        self.source.unlink()
                    elif change == 'replacement':
                        other = self.source.with_name('other.anim')
                        other.write_bytes(external)
                        other.replace(self.source)
                    else:
                        self.source.write_bytes(external)
                    if change in ('same size', 'replacement'):
                        os.utime(self.source, ns=(stamp.mtime_ns, stamp.mtime_ns))

                with self.after_payload_write(race), self.assertRaises(store.ExternalConflictError):
                    store.commit_file_with_backup(
                        self.source, b'export', expected_stamp=stamp, require_stamp_match=change != 'disabled',
                        allow_overwrite_conflict=change == 'override', max_backups=int(change != 'disabled'),
                        root=self.root,
                    )
                if change == 'removed':
                    self.assertFalse(self.source.exists())
                else:
                    self.assertEqual(self.source.read_bytes(), external)
                self.assertEqual(store.list_backups(self.source, root=self.root), (prior,))
                self.assertEqual(set(self.backups.rglob('*.anim')), {prior.path})

    def test_rechecks_staged_and_reused_backup_bytes(self):
        for reuse in (False, True):
            with self.subTest(reuse=reuse):
                prior = self.save(b'local' if reuse else b'prior')
                self.source.write_bytes(b'local')
                index = prior.path.with_name('index.json')
                before = index.read_bytes()

                def tamper():
                    staged = prior.path if reuse else next(path for path in self.backups.rglob('*.anim') if path != prior.path)
                    staged.write_bytes(b'other')

                with self.after_payload_write(tamper), self.assertRaises(ValueError):
                    store.commit_file_with_backup(self.source, b'export', root=self.root)
                self.assertEqual(self.source.read_bytes(), b'local')
                self.assertEqual(index.read_bytes(), before)
                self.assertEqual(set(self.backups.rglob('*.anim')), {prior.path})

    def test_corrupt_copy_cannot_supply_its_own_baseline(self):
        self.source.write_bytes(b'local')

        def corrupt_copy(source, staged):
            staged.write_bytes(b'other')

        with patch.object(store, '_copy_bounded', corrupt_copy), self.assertRaises(store.ExternalConflictError):
            store.commit_file_with_backup(self.source, b'export', root=self.root)
        self.assertEqual(self.source.read_bytes(), b'local')
        self.assertFalse(list(self.backups.rglob('*.anim')))
        self.assertFalse(store.has_backup(self.source, root=self.root, cached_only=True))

    def test_new_hardlink_after_staging_cancels_replacement(self):
        self.source.write_bytes(b'local')
        alias = self.source.with_name('alias.anim')
        with self.after_payload_write(lambda: alias.hardlink_to(self.source)), self.assertRaises(store.ExternalConflictError):
            store.commit_file_with_backup(self.source, b'export', root=self.root)
        self.assertTrue(alias.samefile(self.source))
        self.assertEqual(self.source.read_bytes(), b'local')
        self.assertFalse(list(self.backups.rglob('*.anim')))

    def test_failed_publish_keeps_external_change_and_recoverable_original(self):
        prior = self.save(b'prior')
        replace = os.replace
        for change in ('edit', 'replacement', 'removed', 'rollback blocked'):
            with self.subTest(change=change):
                self.source.write_bytes(b'local')
                before = set(self.backups.rglob('*.anim'))

                def fail_index(source, target):
                    if target.name == 'index.json':
                        self.assertEqual(self.source.read_bytes(), b'export')
                        timestamp = self.source.stat().st_mtime_ns
                        if change == 'removed':
                            self.source.unlink()
                        elif change == 'edit':
                            self.source.write_bytes(b'edited')
                        elif change == 'replacement':
                            other = self.source.with_name('other.anim')
                            other.write_bytes(b'export')
                            replace(other, self.source)
                        if change in ('edit', 'replacement'):
                            os.utime(self.source, ns=(timestamp, timestamp))
                        raise PermissionError('index is locked')
                    if change == 'rollback blocked' and target == self.source and source.read_bytes() == b'local':
                        raise PermissionError('rollback is blocked')
                    replace(source, target)

                with patch.object(os, 'replace', side_effect=fail_index), self.assertRaises(OSError):
                    store.commit_file_with_backup(self.source, b'export', root=self.root)
                if change == 'removed':
                    self.assertFalse(self.source.exists())
                else:
                    self.assertEqual(self.source.read_bytes(), b'edited' if change == 'edit' else b'export')
                self.assertEqual(store.list_backups(self.source, root=self.root), (prior,))
                [recovery] = set(self.backups.rglob('*.anim')) - before
                self.assertEqual(recovery.read_bytes(), b'local')

    def test_exports_reject_only_managed_backup_tree(self):
        entry = self.save(b'original')
        nested = entry.path.parent / 'nested'
        nested.mkdir()
        used = set()
        for path in (entry.path, nested / 'New.anim'):
            with self.subTest(path=path), self.assertRaises(OSError):
                store.commit_file_with_backup(path, b'export', root=self.root, max_backups=0)
        with self.assertRaises(OSError):
            store.commit_new_file(nested, 'Batch', used, b'export', root=self.root)
        with patch.object(managed_storage, 'bpy') as blender:
            blender.utils.extension_path_user.return_value = str(self.root)
            with self.assertRaises(OSError):
                store.commit_new_file(nested, 'Batch', used, b'export')
        self.assertEqual(used, set())
        self.assertEqual(list(nested.iterdir()), [])
        self.assertEqual(entry.path.read_bytes(), b'original')
        outside = self.root.parent / 'backups'
        outside.mkdir()
        target, _ = store.commit_new_file(outside, 'Batch', used, b'export', root=self.root)
        store.commit_file_with_backup(target, b'updated', root=self.root)
        self.assertEqual(target.read_bytes(), b'updated')

    def test_direct_blender_import_can_export_new_file_without_extension(self):
        used = set()
        with patch.object(managed_storage, 'bpy') as blender:
            blender.utils.extension_path_user.side_effect = ValueError('The "package" does not name an extension')
            path, result = store.commit_new_file(self.source.parent, 'Walk', used, b'export')
        self.assertEqual(path, self.source)
        self.assertEqual(path.read_bytes(), b'export')
        self.assertEqual(result.stamp, store.capture_sync_stamp(path))
        self.assertEqual(used, {'walk'})

    def test_new_file_propagates_storage_errors(self):
        used = set()
        with patch.object(managed_storage, 'bpy') as blender:
            lookup = blender.utils.extension_path_user
            lookup.side_effect = ValueError('The "package" does not name an extension')
            with patch.object(managed_storage, 'EXTENSION_MODULE', 'bl_ext.repo.dotanim'), self.assertRaises(ValueError):
                store.commit_new_file(self.source.parent, 'Walk', used, b'export')
            lookup.side_effect = ValueError('invalid storage path')
            with self.assertRaisesRegex(ValueError, 'invalid storage path'):
                store.commit_new_file(self.source.parent, 'Walk', used, b'export')
            lookup.side_effect = PermissionError('storage unavailable')
            with self.assertRaises(PermissionError):
                store.commit_new_file(self.source.parent, 'Walk', used, b'export')
            self.root.write_bytes(b'not a directory')
            with self.assertRaisesRegex(OSError, 'Managed storage path is unsafe'):
                store.commit_new_file(self.source.parent, 'Walk', used, b'export', root=self.root)
        self.assertEqual(used, set())
        self.assertEqual(list(self.source.parent.iterdir()), [])

    def test_redirected_directory_cannot_target_backups(self):
        entry = self.save(b'original')
        alias = self.root.parent / 'alias'

        def redirect(directory):
            if os.name == 'nt':
                from _winapi import CreateJunction
                CreateJunction(str(directory), str(alias))
            else:
                alias.symlink_to(directory, target_is_directory=True)

        def retarget():
            alias.rmdir() if os.name == 'nt' else alias.unlink()
            redirect(entry.path.parent)

        redirect(self.source.parent)
        with self.after_payload_write(retarget), self.assertRaises(store.ExternalConflictError):
            store.commit_file_with_backup(alias / self.source.name, b'export', root=self.root)
        with self.assertRaises(OSError):
            store.commit_file_with_backup(alias / entry.path.name, b'export', root=self.root)
        with self.assertRaises(OSError):
            store.commit_new_file(alias, 'Batch', set(), b'export', root=self.root)
        self.assertEqual(entry.path.read_bytes(), b'original')
        self.assertEqual(self.source.read_bytes(), b'original')

    def test_explicit_refresh_and_independent_cache_entries(self):
        self.assertFalse(store.has_backup(self.source, root=self.root))
        prior = self.save(b'one')
        other = self.source.with_name('Other.anim')
        other.write_bytes(b'two')
        store.commit_file_with_backup(other, b'two', root=self.root)
        self.assertTrue(store.has_backup(self.source, root=self.root, cached_only=True))
        store.clear_backup_cache()
        index = prior.path.with_name('index.json')
        raw = index.read_bytes()
        index.unlink()
        self.assertFalse(store.has_backup(self.source, root=self.root))
        index.write_bytes(raw)
        self.assertTrue(store.has_backup(self.source, root=self.root))

    @unittest.skipUnless(os.name == 'nt', 'Windows path aliases')
    def test_extended_alias_and_legacy_bucket(self):
        entry = self.save(b'normal')
        extended = Path(chr(92) * 2 + '?' + chr(92) + str(self.source))
        self.assertEqual(store.canonical_path_str(extended), store.canonical_path_str(self.source))
        self.assertEqual(store.latest_backup(extended, root=self.root), entry)
        legacy = self.backups / sha256(os.path.normcase(str(extended)).encode()).hexdigest()[:16]
        entry.path.parent.rename(legacy)
        self.assertEqual(store.latest_backup(self.source, root=self.root).path.parent, legacy)
        with patch.object(Path, 'resolve', lambda p: p):
            unc = Path('//server/share/Walk.anim')
            self.assertEqual(store.canonical_path_str(Path('//?/UNC/server/share/Walk.anim')), store.canonical_path_str(unc))

    def test_other_package_process_shares_trusted_destination_lock(self):
        self.source.write_bytes(b'original')
        child = """
import sys, types
from pathlib import Path
root = Path('dotanim').resolve()
for name, directory in (('dotanim_studio', root), ('dotanim_studio.platform', root / 'platform')):
    package = types.ModuleType(name)
    package.__path__ = [str(directory)]
    sys.modules[name] = package
from dotanim_studio.platform import backup_store as store
source = Path(sys.argv[1])
stamp = store.capture_sync_stamp(source)
print('ready', flush=True)
try:
    store.commit_file_with_backup(source, b'wrong', require_stamp_match=True, expected_stamp=stamp,
                                  max_backups=0, root=Path(sys.argv[2]))
except store.ExternalConflictError:
    print('conflict')
"""
        with store._destination_lock(self.source, self.root):
            proc = subprocess.Popen([sys.executable, '-c', child, str(self.source), str(self.root)], stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True)
            self.addCleanup(proc.kill)
            self.assertEqual(proc.stdout.readline().strip(), 'ready')
            with self.assertRaises(subprocess.TimeoutExpired):
                proc.wait(timeout=.2)
            self.source.write_bytes(b'changed')
        out, err = proc.communicate(timeout=15)
        self.assertEqual(proc.returncode, 0, err)
        self.assertEqual(out.strip(), 'conflict')
        self.assertEqual(self.source.read_bytes(), b'changed')

    def test_rejects_redirected_managed_directories(self):
        self.root.mkdir()
        outside = self.root.parent / 'outside'
        outside.mkdir()
        self.source.write_bytes(b'clip')
        for name, operation in (
            ('backups', lambda: store.list_backups(self.source, root=self.root)),
            ('presets', lambda: presets.preset_directory(root=self.root)),
            ('locks', lambda: store.commit_file_with_backup(self.source, b'new', root=self.root)),
        ):
            with self.subTest(directory=name):
                link = self.root / name
                if os.name == 'nt':
                    from _winapi import CreateJunction
                    CreateJunction(str(outside), str(link))
                else:
                    link.symlink_to(outside, target_is_directory=True)
                try:
                    with self.assertRaisesRegex(OSError, 'Managed storage path is unsafe'):
                        operation()
                    self.assertEqual(list(outside.iterdir()), [])
                finally:
                    link.rmdir() if os.name == 'nt' else link.unlink()

    def test_ordinary_preset_selection_checks_nested_and_sibling_components(self):
        outside = self.root.parent / 'outside'
        outside.mkdir()
        (outside / 'nested').mkdir()
        (outside / 'nested' / 'load.json').write_text('{}', encoding='utf8')
        directory = presets.preset_directory(root=self.root)
        self.assertEqual(presets.preset_file(directory / 'valid.json', root=self.root), directory / 'valid.json')
        for link in (directory / 'custom', self.root / 'other'):
            with self.subTest(link=link):
                if os.name == 'nt':
                    from _winapi import CreateJunction
                    CreateJunction(str(outside), str(link))
                else:
                    link.symlink_to(outside, target_is_directory=True)
                try:
                    for filename in ('load.json', 'save.json'):
                        with self.assertRaisesRegex(OSError, 'Managed storage path is unsafe'):
                            presets.preset_file(link / 'nested' / filename, root=self.root)
                finally:
                    link.rmdir() if os.name == 'nt' else link.unlink()

    def test_backup_index_byte_row_and_file_limits(self):
        entry = self.save(b'clip')
        index = entry.path.with_name('index.json')
        with index.open('wb') as stream:
            stream.truncate(1024 * 1024 + 1)
        with patch.object(Path, 'open', side_effect=AssertionError('oversized index read')):
            self.assertEqual(store.list_backups(self.source, root=self.root), ())
        rows = [dict(created_ns=entry.created_ns + offset, size=4, sha256=entry.sha256)
                for offset in range(1, 258)]
        for row in rows:
            index.with_name(f"{row['created_ns']}_{entry.sha256[:8]}.anim").write_bytes(b'clip')
        index.write_text(json.dumps(rows), encoding='utf-8')
        found = store.list_backups(self.source, root=self.root)
        self.assertEqual(len(found), 256)
        self.assertEqual(found[0].created_ns, entry.created_ns + 256)
        rows[0]['created_ns'] = 10 ** 100
        rows[1]['created_ns'] = float('inf')
        index.write_text(json.dumps(rows), encoding='utf-8')
        self.assertEqual(len(store.list_backups(self.source, root=self.root)), 254)
        with self.source.open('wb') as stream:
            stream.truncate(256 * 1024 * 1024 + 1)
        with self.assertRaisesRegex(OSError, 'size limit'):
            store.commit_file_with_backup(self.source, b'new', root=self.root)

    def test_backup_index_timestamp_bounds(self):
        entry = self.save(b'clip')
        index = entry.path.with_name('index.json')
        floor = 86_400 * 10**9
        ceiling = 32_503_680_000 * 10**9
        timestamps = (0, floor - 1, floor, ceiling, ceiling + 1, 10**100)
        for timestamp in timestamps:
            index.with_name(f'{timestamp}_{entry.sha256[:8]}.anim').write_bytes(b'clip')
        index.write_text(json.dumps([
            dict(created_ns=timestamp, size=4, sha256=entry.sha256) for timestamp in timestamps
        ]), encoding='utf8')
        self.assertEqual([row.created_ns for row in store.list_backups(self.source, root=self.root)], [ceiling, floor])

    def test_exclusive_fallback_retries_a_race_without_overwriting(self):
        occupied = self.source.with_name('Batch.anim')

        def link(_temporary, target):
            if target == occupied:
                target.write_bytes(b'other writer')
            raise OSError('Hard links unavailable')

        with patch.object(store.os, 'link', side_effect=link):
            target, _ = store.commit_new_file(self.source.parent, 'Batch', set(), b'export')
        self.assertEqual(target.name, 'Batch_2.anim')
        self.assertEqual(occupied.read_bytes(), b'other writer')
        self.assertEqual(target.read_bytes(), b'export')
        self.assertFalse(list(target.parent.glob('.dotanim_*.tmp')))

    @patch.object(store, '_LOCK_TIMEOUT', 0.1)
    def test_lock_times_out_and_can_be_reacquired(self):
        with store._destination_lock(self.source, self.root):
            start = monotonic()
            with self.assertRaisesRegex(TimeoutError, 'Destination file is busy'):
                with store._destination_lock(self.source, self.root):
                    self.fail('Second lock unexpectedly acquired')
            elapsed = monotonic() - start
            self.assertGreaterEqual(elapsed, store._LOCK_TIMEOUT)
            self.assertLess(elapsed, 3)
        with store._destination_lock(self.source, self.root):
            self.assertTrue((self.root / 'locks').is_dir())

    @unittest.skipIf(os.name == 'nt', 'POSIX file modes')
    def test_replacement_preserves_existing_file_mode(self):
        self.source.write_bytes(b'old')
        self.source.chmod(0o640)
        store.commit_file_with_backup(self.source, b'new', root=self.root)
        self.assertEqual(self.source.stat().st_mode & 0o777, 0o640)
        store.restore_backup_with_stamp(self.source, root=self.root)[0]
        self.assertEqual(self.source.stat().st_mode & 0o777, 0o640)
