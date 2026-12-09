# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep rolling copies in Blender's extension user directory."""

import errno
import json
import os
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from stat import S_IMODE, S_ISREG
from tempfile import NamedTemporaryFile
from time import monotonic, sleep, time_ns

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from .managed_storage import extension_user_root, managed_path

_MAX_INDEX_BYTES = 1024 * 1024
_MAX_ENTRIES = 256
_MAX_FILE_BYTES = 256 * 1024 * 1024
_MIN_TIMESTAMP_NS = 86_400_000_000_000
_MAX_TIMESTAMP_NS = 32503680000_000_000_000
_LOCK_TIMEOUT = 1.5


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


def _storage_root(root, *, create):
    # Keep pre-overwrite .anim copies in extension_path_user to avoid .bak clutter and Unity AssetDatabase reimports.
    trusted = extension_user_root(root, create=False, unavailable="Could not access the backup folder")
    if "assets" in (part.casefold() for part in trusted.resolve().parts):
        raise OSError("Backup storage must be outside Unity Assets and the clip folder")
    return (
        extension_user_root(root, create=True, unavailable="Could not access the backup folder") if create else trusted
    )


def backup_root(*, create: bool = True, root: Path | None = None) -> Path:
    trusted = _storage_root(root, create=create)
    directory = managed_path(trusted, trusted / "backups", directory=True)
    if create:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    return directory


def _bounded_chunks(path):
    info = path.stat()
    if not S_ISREG(info.st_mode):
        raise OSError("Path must be a regular file")
    size = info.st_size
    if size > _MAX_FILE_BYTES:
        raise OSError(f"File exceeds the size limit ({size} > {_MAX_FILE_BYTES} bytes)")
    with path.open("rb") as stream:
        size = 0
        while chunk := stream.read(64 * 1024):
            size += len(chunk)
            if size > _MAX_FILE_BYTES:
                raise OSError(f"File exceeds the size limit ({size} > {_MAX_FILE_BYTES} bytes)")
            yield chunk


def file_sha256(path: Path) -> str:
    digest = sha256()
    for chunk in _bounded_chunks(path):
        digest.update(chunk)
    return digest.hexdigest()


def _copy_bounded(source, target):
    with target.open("wb") as output:
        for chunk in _bounded_chunks(source):
            output.write(chunk)


def _replace_preserving_mode(temporary, destination):
    if os.name != "nt":
        with suppress(OSError):
            os.chmod(temporary, S_IMODE(destination.stat().st_mode))
    os.replace(temporary, destination)


def _dos_path(name: str) -> str:
    if name[:8].lower() == "\\\\?\\unc\\":
        return "\\\\" + name[8:]
    if name.startswith("\\\\?\\") and name[5:7] == ":\\":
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
    size = 0
    stamp = path.stat()
    for chunk in _bounded_chunks(path):
        digest.update(chunk)
        size += len(chunk)
    return SyncStamp(canonical_path_str(path), stamp.st_mtime_ns, size, digest.hexdigest())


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
        return managed_path(directory.parent, directory / sha256(key.encode("utf-8")).hexdigest()[:16], directory=True)

    preferred = bucket(canonical)
    if os.name == "nt" and not preferred.exists():
        extended = "\\\\?\\unc\\" + canonical[2:] if canonical.startswith("\\\\") else "\\\\?\\" + canonical
        legacy = bucket(os.path.normcase(extended))
        if legacy.is_dir():
            return legacy
    return preferred


@contextmanager
def _destination_lock(destination, root):
    trusted = _storage_root(root, create=True)
    directory = managed_path(trusted, trusted / "locks", directory=True)
    directory.mkdir(exist_ok=True, mode=0o700)
    key = sha256(canonical_path_str(destination).encode("utf-8")).hexdigest()
    path = managed_path(trusted, directory / key)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags, 0o600), "r+b") as stream:
        deadline = monotonic() + _LOCK_TIMEOUT
        while True:
            try:
                if os.name == "nt":
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("Destination file is busy; try again shortly") from error
                sleep(min(0.025, remaining))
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
        index = managed_path(bucket.parent.parent, bucket / "index.json")
        if index.stat().st_size > _MAX_INDEX_BYTES:
            return ()
        with index.open("rb") as stream:
            data = stream.read(_MAX_INDEX_BYTES + 1)
        if len(data) > _MAX_INDEX_BYTES:
            return ()
        rows = json.loads(data.decode("utf-8"))
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError, ValueError, RecursionError):
        return ()
    entries = {}
    for row in rows[:_MAX_ENTRIES] if isinstance(rows, list) else ():
        if not isinstance(row, dict):
            continue
        created, size, digest = (row.get(key) for key in ("created_ns", "size", "sha256"))
        if (
            type(created) is not int
            or not _MIN_TIMESTAMP_NS <= created <= _MAX_TIMESTAMP_NS
            or type(size) is not int
            or not 0 <= size <= _MAX_FILE_BYTES
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            continue
        identifier = f"{created}_{digest[:8]}"
        path = managed_path(bucket.parent.parent, bucket / f"{identifier}.anim")
        if path.is_file() and path.stat().st_size <= _MAX_FILE_BYTES:
            entries[identifier] = BackupEntry(identifier, path, source_path, created, size, digest)
    return tuple(sorted(entries.values(), key=lambda entry: entry.created_ns, reverse=True))


def list_backups(source: Path, *, root: Path | None = None) -> tuple[BackupEntry, ...]:
    return _entries(_bucket(source, root), canonical_path_str(source))


def latest_backup(source: Path, *, root: Path | None = None) -> BackupEntry | None:
    entries = list_backups(source, root=root)
    return entries[0] if entries else None


def has_backup(
    source: Path | None,
    *,
    root: Path | None = None,
    cached_only: bool = False,
    use_cache: bool = False,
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
    bucket = _bucket(source, root, create=True)
    if "assets" in (part.casefold() for part in bucket.parts) or Path(canonical_path_str(source)).parent in (
        bucket,
        bucket.parent,
    ):
        raise OSError("Backup storage must be outside Unity Assets and the clip folder")
    bucket.mkdir(exist_ok=True)
    return bucket


def _restore_staged_original(source: Path, entry: BackupEntry) -> None:
    with _temporary(source.parent) as original:
        _copy_bounded(entry.path, original)
        _replace_preserving_mode(original, source)


@contextmanager
def _publish_backup(bucket, source, trusted, index_path, staged, entry, entries, kept, rollback_destination):
    with _temporary(bucket) as index:
        rows = [dict(created_ns=e.created_ns, size=e.size, sha256=e.sha256) for e in kept]
        index.write_text(json.dumps(rows), encoding="utf-8")
        added = entry not in entries
        if added:
            os.replace(staged, entry.path)
        preserve_staged = False
        try:
            yield entry
            try:
                os.replace(index, managed_path(trusted, index_path))
            except OSError:
                if rollback_destination:
                    # If rollback itself fails, leave the staged original recoverable.
                    preserve_staged = True
                    _restore_staged_original(source, entry)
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


@contextmanager
def _staged_backup(source, root, limit, *, retain=None, rollback_destination=False):
    """Stage the old file. Publish the index only if the caller's write succeeds."""
    if limit <= 0 or not source.is_file():
        yield None
        return
    bucket = _backup_bucket(source, root)
    source_path = canonical_path_str(source)
    trusted = bucket.parent.parent
    index_path = managed_path(trusted, bucket / "index.json")
    entries = list(_entries(bucket, source_path))
    with _temporary(bucket) as staged:
        _copy_bounded(source, staged)
        digest = file_sha256(staged)
        if entries and entries[0].sha256 == digest and file_sha256(entries[0].path) == digest:
            entry = entries[0]
        else:
            created = max(time_ns(), entries[0].created_ns + 1 if entries else 0)
            identifier = f"{created}_{digest[:8]}"
            path = managed_path(trusted, bucket / f"{identifier}.anim")
            entry = BackupEntry(identifier, path, source_path, created, staged.stat().st_size, digest)
        ordered = [entry, *(e for e in entries if e != entry)]
        kept = ordered[: min(limit, _MAX_ENTRIES)]
        if retain is not None and retain not in kept:
            kept[-1] = retain
        if kept == entries:
            yield entry
        else:
            with _publish_backup(
                bucket, source, trusted, index_path, staged, entry, entries, kept, rollback_destination
            ):
                yield entry
    _presence[root, Path(_dos_path(str(source)))] = True
    _presence[root, Path(source_path)] = True


@dataclass(frozen=True, slots=True)
class CommitResult:
    stamp: SyncStamp
    backup: BackupEntry | None


def commit_new_file(target_dir: Path, stem: str, used: set[str], payload: bytes) -> tuple[Path, CommitResult]:
    """Publish a complete new clip under the first available batch filename."""
    if not payload:
        raise ValueError("Expected a nonempty clip payload")
    with _temporary(target_dir, prefix=".dotanim_", suffix=".tmp") as temporary:
        temporary.write_bytes(payload)
        suffix = 1
        while True:
            name = stem if suffix == 1 else f"{stem}_{suffix}"
            suffix += 1
            folded = name.casefold()
            destination = target_dir / f"{name}.anim"
            if folded in used or os.path.lexists(destination):
                continue
            try:
                try:
                    os.link(temporary, destination)
                except FileExistsError:
                    raise
                except OSError:
                    _write_exclusive(destination, payload)
            except FileExistsError:
                continue
            used.add(folded)
            stamp = capture_sync_stamp_from_bytes(destination, payload, destination.stat())
            return destination, CommitResult(stamp, None)


def _write_exclusive(destination, payload):
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    descriptor = os.open(destination, flags, 0o666)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
    except OSError:
        destination.unlink(missing_ok=True)
        raise


def commit_file_with_backup(
    destination: Path,
    payload_bytes: bytes,
    *,
    expected_stamp: SyncStamp | None = None,
    require_stamp_match: bool = False,
    allow_overwrite_conflict: bool = False,
    max_backups: int = 1,
    root: Path | None = None,
) -> CommitResult:
    """Publish a complete clip with a recoverable previous version."""
    destination = Path(_dos_path(str(destination.resolve())))
    # A per-destination lock covers rollback staging and atomic replacement from a temp file.
    with _destination_lock(destination, root):
        if (
            require_stamp_match
            and not allow_overwrite_conflict
            and (
                (expected_stamp is not None and not destination.is_file())
                or check_external_conflict(destination, expected_stamp, verify_hash=True)[0]
            )
        ):
            raise ExternalConflictError("The linked file has changed or has no verified baseline")
        with (
            _staged_backup(destination, root, max_backups, rollback_destination=True) as backup,
            _temporary(destination.parent) as temporary,
        ):
            temporary.write_bytes(payload_bytes)
            _replace_preserving_mode(temporary, destination)
        stamp = capture_sync_stamp_from_bytes(destination, payload_bytes, destination.stat())
        return CommitResult(stamp, backup)


def restore_backup_with_stamp(
    source: Path,
    backup_id: str | None = None,
    *,
    root: Path | None = None,
    max_backups: int = 1,
) -> tuple[BackupEntry, SyncStamp]:
    source = Path(_dos_path(str(source.resolve())))
    with _destination_lock(source, root):
        entries = list_backups(source, root=root)
        entry = next((e for e in entries if backup_id is None or e.backup_id == backup_id), None)
        if entry is None:
            raise FileNotFoundError("No matching backup is available")
        if not source.parent.is_dir():
            raise FileNotFoundError("The clip folder is unavailable")
        with _temporary(source.parent) as temporary:
            _copy_bounded(entry.path, temporary)
            if file_sha256(temporary) != entry.sha256:
                raise ValueError("Backup checksum verification failed")
            limit = max(max_backups, 2) if source.is_file() and file_sha256(source) != entry.sha256 else 0
            with _staged_backup(source, root, limit, retain=entry, rollback_destination=True):
                _replace_preserving_mode(temporary, source)
        _presence[root, source] = True
        return entry, SyncStamp(canonical_path_str(source), source.stat().st_mtime_ns, entry.size, entry.sha256)
