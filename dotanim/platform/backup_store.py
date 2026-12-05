# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep rolling copies in Blender's extension user directory."""

from contextlib import contextmanager, suppress
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
from time import time_ns

try:
    import bpy
except ModuleNotFoundError:
    bpy = None  # An explicit backup root also works in standalone Python.

if os.name == 'nt':
    import msvcrt
else:
    import fcntl

from .namespace import EXTENSION_MODULE


@dataclass(frozen=True, slots=True)
class BackupEntry:
    backup_id: str
    path: Path
    source_path: str
    created_ns: int
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class SyncStamp:
    source_path: str
    mtime_ns: int
    size: int
    sha256: str


_presence: dict[tuple[Path | None, Path], bool] = {}


def backup_root(*, create: bool = True, root: Path | None = None) -> Path:
    if root is None:
        if bpy is None:
            raise OSError('Could not access the backup folder')
        try:
            directory = bpy.utils.extension_path_user(EXTENSION_MODULE, create=create)
        except ValueError:
            if EXTENSION_MODULE.startswith('bl_ext.'):
                raise
            # Blender also supports running this package directly from a source checkout.
            directory = bpy.utils.extension_path_user(f'bl_ext.user_default.{EXTENSION_MODULE}', create=create)
        if not directory:
            raise OSError('Could not access the backup folder')
        root = Path(directory) / 'backups'
    if create:
        if 'assets' in (part.casefold() for part in root.resolve().parts):
            raise OSError('Backup storage must be outside Unity Assets and the clip folder')
        root.mkdir(parents=True, exist_ok=True)
    return root


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(64 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def capture_sync_stamp(path: Path) -> SyncStamp | None:
    if not path.is_file():
        return None
    stat = path.stat()
    return SyncStamp(os.path.normcase(str(path.resolve())), stat.st_mtime_ns, stat.st_size, file_sha256(path))


def check_external_conflict(path: Path, stamp: SyncStamp | None) -> tuple[bool, SyncStamp | None]:
    if stamp is None or not path.is_file():
        return False, None
    stat = path.stat()
    if stat.st_size == stamp.size and stat.st_mtime_ns == stamp.mtime_ns:
        return False, stamp
    digest = file_sha256(path)
    return digest != stamp.sha256, SyncStamp(stamp.source_path, stat.st_mtime_ns, stat.st_size, digest)


def _bucket(source: Path, root: Path | None, *, create=False) -> Path:
    key = os.path.normcase(str(source.resolve())).encode('utf-8')
    return backup_root(create=create, root=root) / sha256(key).hexdigest()[:16]


@contextmanager
def _locked(bucket):
    # Serialize index changes across Blender processes, including eviction and restore.
    with (bucket / '.lock').open('a+b') as stream:
        stream.seek(0)
        if os.name == 'nt':
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(stream, fcntl.LOCK_EX)
        yield  # Closing the file releases the lock on either platform.


@contextmanager
def _temporary(directory):
    with NamedTemporaryFile(dir=directory, delete=False) as stream:
        path = Path(stream.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def _entries(bucket: Path, source_path: str) -> tuple[BackupEntry, ...]:
    try:
        rows = json.loads((bucket / 'index.json').read_text(encoding='utf-8'))
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError, ValueError, RecursionError):
        return ()
    entries = {}
    for row in rows if isinstance(rows, list) else ():
        if not isinstance(row, dict):
            continue
        created, size, digest = (row.get(key) for key in ('created_ns', 'size', 'sha256'))
        if (type(created) is not int or type(size) is not int or size < 0 or not isinstance(digest, str)
                or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)):
            continue
        identifier = f'{created}_{digest[:8]}'
        path = bucket / f'{identifier}.anim'
        if path.is_file() and not path.is_symlink():
            entries[identifier] = BackupEntry(identifier, path, source_path, created, size, digest)
    return tuple(sorted(entries.values(), key=lambda entry: entry.created_ns, reverse=True))


def list_backups(source: Path, *, root: Path | None = None) -> tuple[BackupEntry, ...]:
    return _entries(_bucket(source, root), str(source.resolve()))


def latest_backup(source: Path, *, root: Path | None = None) -> BackupEntry | None:
    entries = list_backups(source, root=root)
    return entries[0] if entries else None


def has_backup(source: Path | None, *, root: Path | None = None, cached_only: bool = False) -> bool:
    if source is None:
        return False
    key = (root, source)
    if key not in _presence and not cached_only:
        _presence[key] = (_bucket(source, root) / 'index.json').is_file()
    return _presence.get(key, False)


def clear_backup_cache() -> None:
    _presence.clear()


def _remember_backup(source, root):
    clear_backup_cache()
    _presence[root, source] = True
    _presence[root, source.resolve()] = True


def save_rolling_backup(source: Path, *, max_backups: int = 1, root: Path | None = None) -> BackupEntry | None:
    if max_backups <= 0 or not source.is_file():
        return None
    bucket = _bucket(source, root, create=True).resolve()
    if 'assets' in (part.casefold() for part in bucket.parts) or source.resolve().parent in (bucket, bucket.parent):
        raise OSError('Backup storage must be outside Unity Assets and the clip folder')
    bucket.mkdir(exist_ok=True)
    with _locked(bucket), _temporary(bucket) as temporary:
        source_path = str(source.resolve())
        entries = list(_entries(bucket, source_path))
        copyfile(source, temporary)
        digest = file_sha256(temporary)
        added = not entries or digest != entries[0].sha256
        if added:
            created = max(time_ns(), entries[0].created_ns + 1 if entries else 0)
            identifier = f'{created}_{digest[:8]}'
            entry = BackupEntry(identifier, bucket / f'{identifier}.anim', source_path, created,
                                temporary.stat().st_size, digest)
            entries.insert(0, entry)
        if added or file_sha256(entries[0].path) != digest:
            os.replace(temporary, entries[0].path)
        kept = entries[:max_backups]
        if added or len(kept) != len(entries):
            try:
                with _temporary(bucket) as index:
                    rows = [dict(created_ns=e.created_ns, size=e.size, sha256=e.sha256) for e in kept]
                    index.write_text(json.dumps(rows), encoding='utf-8')
                    os.replace(index, bucket / 'index.json')
            except OSError:
                if added:
                    entries[0].path.unlink(missing_ok=True)
                raise
        _remember_backup(source, root)
        for entry in entries[max_backups:]:
            with suppress(FileNotFoundError):
                entry.path.unlink()
        return kept[0]


def restore_backup(source: Path, backup_id: str | None = None, *, root: Path | None = None) -> BackupEntry:
    bucket = _bucket(source, root)
    if not bucket.is_dir():
        raise FileNotFoundError('No matching backup is available')
    with _locked(bucket):
        entries = _entries(bucket, str(source.resolve()))
        entry = next((e for e in entries if backup_id is None or e.backup_id == backup_id), None)
        if entry is None:
            raise FileNotFoundError('No matching backup is available')
        if not source.parent.is_dir():
            raise FileNotFoundError('The clip folder is unavailable')
        with _temporary(source.parent) as temporary:
            copyfile(entry.path, temporary)
            if file_sha256(temporary) != entry.sha256:
                raise ValueError('Backup checksum verification failed')
            os.replace(temporary, source)
    _remember_backup(source, root)
    return entry
