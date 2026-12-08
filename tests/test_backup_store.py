# SPDX-License-Identifier: GPL-3.0-or-later
"""Verify backup isolation, retention and sync stamps without a Blender runtime."""

from hashlib import sha256
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from _core_import import expose_dotanim

expose_dotanim()

from dotanim.platform import backup_store as store


class BackupStoreTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.root = directory / 'extension' / 'backups'
        self.source = directory / 'Unity' / 'Assets' / 'Walk.anim'
        self.source.parent.mkdir(parents=True)
        self.addCleanup(store.clear_backup_cache)

    def save(self, data, limit=1):
        self.source.write_bytes(data)
        return store.save_rolling_backup(self.source, max_backups=limit, root=self.root)

    def test_retention_deduplication_and_isolation(self):
        self.assertFalse(store.has_backup(self.source, root=self.root))
        self.assertEqual(store.list_backups(self.source, root=self.root), ())
        self.assertFalse(self.root.exists())
        self.assertIsNone(self.save(b'ignored', 0))
        self.assertFalse(self.root.exists())
        first = self.save(b'first')
        second = self.save(b'second')
        self.assertFalse(first.path.exists())
        self.assertEqual(second, self.save(b'second'))
        self.assertTrue(store.has_backup(self.source, root=self.root))
        entries = [self.save(bytes([i]), 3) for i in range(4)]
        self.assertEqual(store.list_backups(self.source, root=self.root), tuple(reversed(entries[1:])))
        self.assertEqual(set(self.root.rglob('*.anim')), {e.path for e in entries[1:]})
        self.assertEqual(self.save(bytes([3]), 1), entries[-1])
        self.assertEqual(set(self.root.rglob('*.anim')), {entries[-1].path})
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])

    def test_restore_verifies_the_bytes_before_replacing(self):
        old = self.save(b'old', 3)
        self.save(b'new', 3)
        self.source.write_bytes(b'changed')
        with patch.object(os, 'replace', wraps=os.replace) as replace:
            self.assertEqual(store.restore_backup(self.source, old.backup_id, root=self.root), old)
        [(temporary, target)] = [call.args for call in replace.call_args_list if call.args[1] == self.source]
        self.assertEqual((temporary.parent, target), (self.source.parent, self.source))
        self.assertEqual(self.source.read_bytes(), b'old')
        displaced = store.latest_backup(self.source, root=self.root)
        self.assertEqual(displaced.path.read_bytes(), b'changed')
        self.assertIn(old, store.list_backups(self.source, root=self.root))
        self.assertEqual(store.restore_backup(self.source, root=self.root), displaced)
        self.assertEqual(self.source.read_bytes(), b'changed')
        recoverable = store.latest_backup(self.source, root=self.root)
        self.assertEqual(recoverable.path.read_bytes(), b'old')
        recoverable.path.write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            store.restore_backup(self.source, recoverable.backup_id, root=self.root)
        self.assertEqual(self.source.read_bytes(), b'changed')
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])

    def test_rejects_backup_storage_inside_assets(self):
        self.source.write_bytes(b'clip')
        with self.assertRaises(OSError):
            store.save_rolling_backup(self.source, root=self.source.parent / 'backups')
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
        self.assertEqual(set(self.root.rglob('*.anim')), {first.path})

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
            self.assertEqual(set(self.root.rglob('*.anim')), {prior.path})

    def test_explicit_refresh_and_independent_cache_entries(self):
        self.assertFalse(store.has_backup(self.source, root=self.root))
        prior = self.save(b'one')
        other = self.source.with_name('Other.anim')
        other.write_bytes(b'two')
        store.save_rolling_backup(other, root=self.root)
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
        legacy = self.root / sha256(os.path.normcase(str(extended)).encode()).hexdigest()[:16]
        entry.path.parent.rename(legacy)
        self.assertEqual(store.latest_backup(self.source, root=self.root).path.parent, legacy)
        with patch.object(Path, 'resolve', lambda p: p):
            unc = Path('//server/share/Walk.anim')
            self.assertEqual(store.canonical_path_str(Path('//?/UNC/server/share/Walk.anim')), store.canonical_path_str(unc))

    def test_other_package_process_shares_default_destination_lock(self):
        self.source.write_bytes(b'original')
        child = """
import sys, types
from pathlib import Path
package = types.ModuleType('dotanim_studio')
package.__path__ = [str(Path('dotanim').resolve())]
sys.modules[package.__name__] = package
from dotanim_studio.platform import backup_store as store
source = Path(sys.argv[1])
stamp = store.capture_sync_stamp(source)
print('ready', flush=True)
try:
    store.commit_file_with_backup(source, b'wrong', require_stamp_match=True, expected_stamp=stamp, max_backups=0)
except store.ExternalConflictError:
    print('conflict')
"""
        with store._destination_lock(self.source, None):
            proc = subprocess.Popen([sys.executable, '-c', child, str(self.source)], stdout=subprocess.PIPE,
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
