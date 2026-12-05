# SPDX-License-Identifier: GPL-3.0-or-later
"""Verify backup isolation, retention and sync stamps without a Blender runtime."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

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
        newest = self.save(b'new', 3)
        self.source.write_bytes(b'changed')
        with patch.object(os, 'replace', wraps=os.replace) as replace:
            self.assertEqual(store.restore_backup(self.source, old.backup_id, root=self.root), old)
        temporary, target = replace.call_args.args
        self.assertEqual((temporary.parent, target), (self.source.parent, self.source))
        self.assertEqual(self.source.read_bytes(), b'old')
        self.assertEqual(store.restore_backup(self.source, root=self.root), newest)
        self.assertEqual(self.source.read_bytes(), b'new')
        newest.path.write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            store.restore_backup(self.source, root=self.root)
        self.assertEqual(self.source.read_bytes(), b'new')
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])

    def test_rejects_backup_storage_inside_assets(self):
        self.source.write_bytes(b'clip')
        with self.assertRaises(OSError):
            store.save_rolling_backup(self.source, root=self.source.parent / 'backups')
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])

    def test_corrupt_index_and_cache_reset(self):
        entry = self.save(b'copy')
        index = entry.path.with_name('index.json')
        index.write_bytes(b'\xff')
        self.assertEqual(store.list_backups(self.source, root=self.root), ())
        index.unlink()
        with patch.object(Path, 'is_file', side_effect=AssertionError('unexpected disk read')):
            self.assertTrue(store.has_backup(self.source, root=self.root))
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
            self.assertEqual(store.check_external_conflict(self.source, None), (False, None))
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
