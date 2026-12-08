# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep rolling copies in Blender's extension user directory."""

from contextlib import contextmanager, suppress
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile, gettempdir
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


def _dos_path(name: str) -> str:
    if name[:8].lower() == '\\\\?\\unc\\':
        return '\\\\' + name[8:]
    if name.startswith('\\\\?\\') and name[5:7] == ':\\':
        return name[4:]
    return name


def canonical_path_str(path: Path) -> str:
    return os.path.normcase(_dos_path(str(Path(_dos_path(str(path))).resolve())))


def capture_sync_stamp_from_bytes(path: Path, raw_bytes: bytes, stat: os.stat_result) -> SyncStamp:
    return SyncStamp(canonical_path_str(path), stat.st_mtime_ns, len(raw_bytes), sha256(raw_bytes).hexdigest())


def capture_sync_stamp(path: Path) -> SyncStamp | None:
    if not path.is_file():
        return None
    digest = sha256()
    with path.open('rb') as stream:
        size = 0
        while chunk := stream.read(64 * 1024):
            digest.update(chunk)
            size += len(chunk)
        return SyncStamp(canonical_path_str(path), os.fstat(stream.fileno()).st_mtime_ns, size, digest.hexdigest())


class ExternalConflictError(ValueError):
    """The linked file changed or has no verified baseline."""


def check_external_conflict(path: Path, stamp: SyncStamp | None, *, verify_hash=False) -> tuple[bool, SyncStamp | None]:
    if stamp is not None and canonical_path_str(path) != canonical_path_str(Path(stamp.source_path)):
        return True, None
    if not path.is_file():
        return False, None
    if stamp is None:
        return True, None
    stat = path.stat()
    if not verify_hash and stat.st_size == stamp.size and stat.st_mtime_ns == stamp.mtime_ns:
        return False, stamp
    live = capture_sync_stamp(path)
    return live is None or live.sha256 != stamp.sha256, live


def _bucket(source: Path, root: Path | None, *, create=False) -> Path:
    directory = backup_root(create=create, root=root)
    canonical = canonical_path_str(source)

    def bucket(key):
        return directory / sha256(key.encode('utf-8')).hexdigest()[:16]

    preferred = bucket(canonical)
    if os.name == 'nt' and not preferred.exists():
        extended = ('\\\\?\\unc\\' + canonical[2:] if canonical.startswith('\\\\') else '\\\\?\\' + canonical)
        legacy = bucket(os.path.normcase(extended))
        if legacy.is_dir():
            return legacy
    return preferred


@contextmanager
def _destination_lock(destination, root):
    lock_dir = f'dotanim_dest_locks_{os.getuid()}' if hasattr(os, 'getuid') else 'dotanim_dest_locks'
    directory = backup_root(root=root) / '.locks' if root is not None else Path(gettempdir()) / lock_dir
    directory.mkdir(parents=True, exist_ok=True)
    key = sha256(canonical_path_str(destination).encode('utf-8')).hexdigest()
    with (directory / key).open('a+b') as stream:
        stream.seek(0)
        if os.name == 'nt':
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


@contextmanager
def _temporary(directory, *, prefix=None, suffix=None):
    with NamedTemporaryFile(dir=directory, prefix=prefix, suffix=suffix, delete=False) as stream:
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
    return _entries(_bucket(source, root), canonical_path_str(source))


def latest_backup(source: Path, *, root: Path | None = None) -> BackupEntry | None:
    entries = list_backups(source, root=root)
    return entries[0] if entries else None


def has_backup(
    source: Path | None, *, root: Path | None = None, cached_only: bool = False, use_cache: bool = False,
) -> bool:
    if source is None:
        return False
    key = root, Path(_dos_path(str(source)))
    if not cached_only and (not use_cache or key not in _presence):
        try:
            _presence[key] = bool(list_backups(source, root=root))
        except OSError:
            if not use_cache:
                raise
            _presence[key] = False
    return _presence.get(key, False)


def clear_backup_cache() -> None:
    _presence.clear()


def _backup_bucket(source, root):
    bucket = _bucket(source, root, create=True).resolve()
    if 'assets' in (part.casefold() for part in bucket.parts) or Path(canonical_path_str(source)).parent in (bucket, bucket.parent):
        raise OSError('Backup storage must be outside Unity Assets and the clip folder')
    bucket.mkdir(exist_ok=True)
    return bucket


@contextmanager
def _staged_backup(source, root, limit, *, retain=None, rollback_destination=False):
    """Stage the old file. Publish the index only if the caller's write succeeds."""
    if limit <= 0 or not source.is_file():
        yield None
        return
    bucket = _backup_bucket(source, root)
    source_path = canonical_path_str(source)
    entries = list(_entries(bucket, source_path))
    with _temporary(bucket) as staged:
        copyfile(source, staged)
        digest = file_sha256(staged)
        if entries and entries[0].sha256 == digest and file_sha256(entries[0].path) == digest:
            entry = entries[0]
        else:
            created = max(time_ns(), entries[0].created_ns + 1 if entries else 0)
            identifier = f'{created}_{digest[:8]}'
            entry = BackupEntry(identifier, bucket / f'{identifier}.anim', source_path, created, staged.stat().st_size, digest)
        ordered = [entry, *(e for e in entries if e != entry)]
        kept = ordered[:limit]
        if retain is not None and retain not in kept:
            kept[-1] = retain
        if kept == entries:
            yield entry
        else:
            with _temporary(bucket) as index:
                rows = [dict(created_ns=e.created_ns, size=e.size, sha256=e.sha256) for e in kept]
                index.write_text(json.dumps(rows), encoding='utf-8')
                added = entry not in entries
                if added:
                    os.replace(staged, entry.path)
                preserve_staged = False
                try:
                    yield entry
                    try:
                        os.replace(index, bucket / 'index.json')
                    except OSError:
                        if rollback_destination:
                            # If rollback itself fails, leave the staged original recoverable.
                            preserve_staged = True
                            with _temporary(source.parent) as original:
                                copyfile(entry.path, original)
                                os.replace(original, source)
                            preserve_staged = False
                        raise
                    preserve_staged = True
                finally:
                    if added and not preserve_staged:
                        entry.path.unlink(missing_ok=True)
                for old in entries:
                    if old not in kept:
                        with suppress(FileNotFoundError, PermissionError):
                            old.path.unlink()
    _presence[root, Path(_dos_path(str(source)))] = True
    _presence[root, Path(source_path)] = True


def save_rolling_backup(source: Path, *, max_backups: int = 1, root: Path | None = None) -> BackupEntry | None:
    if max_backups <= 0 or not source.is_file():
        return None
    with _destination_lock(source, root), _staged_backup(source, root, max_backups) as entry:
        return entry


@dataclass(frozen=True, slots=True)
class CommitResult:
    stamp: SyncStamp
    backup: BackupEntry | None


def commit_new_file(target_dir: Path, stem: str, used: set[str], payload: bytes) -> tuple[Path, CommitResult]:
    """Publish a complete new clip under the first available batch filename."""
    if not payload:
        raise ValueError('Expected a nonempty clip payload')
    with _temporary(target_dir, prefix='.dotanim_', suffix='.tmp') as temporary:
        temporary.write_bytes(payload)
        suffix = 1
        while True:
            name = stem if suffix == 1 else f'{stem}_{suffix}'
            suffix += 1
            folded = name.casefold()
            destination = target_dir / f'{name}.anim'
            if folded in used or os.path.lexists(destination):
                continue
            with _destination_lock(destination, None):
                try:
                    os.link(temporary, destination)
                except FileExistsError:
                    continue
                except OSError:
                    if os.path.lexists(destination):
                        continue
                    os.replace(temporary, destination)
                used.add(folded)
                stamp = capture_sync_stamp_from_bytes(destination, payload, destination.stat())
                return destination, CommitResult(stamp, None)


def commit_file_with_backup(
    destination: Path, payload_bytes: bytes, *, expected_stamp: SyncStamp | None = None,
    require_stamp_match: bool = False, allow_overwrite_conflict: bool = False, max_backups: int = 1, root: Path | None = None,
) -> CommitResult:
    """Publish serialized bytes and their rollback copy under one destination lock."""
    destination = Path(_dos_path(str(destination.resolve())))
    with _destination_lock(destination, root):
        if require_stamp_match and not allow_overwrite_conflict and destination.exists() and check_external_conflict(
            destination, expected_stamp, verify_hash=True,
        )[0]:
            raise ExternalConflictError('The linked file has changed or has no verified baseline')
        with (
            _staged_backup(destination, root, max_backups, rollback_destination=True) as backup,
            _temporary(destination.parent) as temporary,
        ):
            temporary.write_bytes(payload_bytes)
            os.replace(temporary, destination)
        stamp = capture_sync_stamp_from_bytes(destination, payload_bytes, destination.stat())
        return CommitResult(stamp, backup)


def restore_backup_with_stamp(
    source: Path, backup_id: str | None = None, *, root: Path | None = None, max_backups: int = 1,
) -> tuple[BackupEntry, SyncStamp]:
    source = Path(_dos_path(str(source.resolve())))
    with _destination_lock(source, root):
        entries = list_backups(source, root=root)
        entry = next((e for e in entries if backup_id is None or e.backup_id == backup_id), None)
        if entry is None:
            raise FileNotFoundError('No matching backup is available')
        if not source.parent.is_dir():
            raise FileNotFoundError('The clip folder is unavailable')
        with _temporary(source.parent) as temporary:
            copyfile(entry.path, temporary)
            if file_sha256(temporary) != entry.sha256:
                raise ValueError('Backup checksum verification failed')
            limit = max(max_backups, 2) if source.is_file() and file_sha256(source) != entry.sha256 else 0
            with _staged_backup(source, root, limit, retain=entry, rollback_destination=True):
                os.replace(temporary, source)
        _presence[root, source] = True
        return entry, SyncStamp(canonical_path_str(source), source.stat().st_mtime_ns, entry.size, entry.sha256)


def restore_backup(source: Path, backup_id: str | None = None, *, root: Path | None = None, max_backups=1) -> BackupEntry:
    return restore_backup_with_stamp(source, backup_id, root=root, max_backups=max_backups)[0]
