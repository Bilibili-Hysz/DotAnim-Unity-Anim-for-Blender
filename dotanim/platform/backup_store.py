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
from types import EllipsisType

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from . import managed_storage
from .managed_storage import extension_user_root, managed_path
from .namespace import EXTENSION_ID, EXTENSION_MODULE

# Limits shared by index readers and publishers.
MAX_INDEX_BYTES = 1024 * 1024
MAX_ENTRIES = 256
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


def configured_max_anim_bytes() -> int:
    """Read the operational limit, including when running without registered preferences."""
    try:
        addon = managed_storage.bpy.context.preferences.addons.get(EXTENSION_MODULE)
        limit = addon.preferences.max_anim_file_mb
    except (AttributeError, KeyError, RuntimeError, ReferenceError):
        limit = None
    return (limit if type(limit) is int and 64 <= limit <= 4096 else 1024) * 1024 * 1024


def _bounded_chunks(path, max_bytes: int | None = _MAX_FILE_BYTES):
    info = path.stat()
    if not S_ISREG(info.st_mode):
        raise OSError("Path must be a regular file")
    size = info.st_size
    if max_bytes is not None and size > max_bytes:
        raise OSError(f"File exceeds the size limit ({size} > {max_bytes} bytes)")
    with path.open("rb") as stream:
        size = 0
        while chunk := stream.read(64 * 1024):
            size += len(chunk)
            if max_bytes is not None and size > max_bytes:
                raise OSError(f"File exceeds the size limit ({size} > {max_bytes} bytes)")
            yield chunk


def file_sha256(path: Path, max_bytes: int | None = _MAX_FILE_BYTES) -> str:
    digest = sha256()
    for chunk in _bounded_chunks(path, max_bytes):
        digest.update(chunk)
    return digest.hexdigest()


def copy_bounded(source: Path, target: Path, max_bytes: int | None = _MAX_FILE_BYTES) -> None:
    """Stream a regular file to a staging path, enforcing the backup size limit."""
    with target.open("wb") as output:
        for chunk in _bounded_chunks(source, max_bytes):
            output.write(chunk)


_copy_bounded = copy_bounded


def _preserve_mode(temporary, destination):
    if os.name != "nt":
        with suppress(OSError):
            os.chmod(temporary, S_IMODE(destination.stat().st_mode))


def dos_path(name: str) -> str:
    """Normalize extended Windows drive and UNC paths for storage and comparison."""
    if name[:8].lower() == "\\\\?\\unc\\":
        return "\\\\" + name[8:]
    if name.startswith("\\\\?\\") and name[5:7] == ":\\":
        return name[4:]
    return name


def canonical_path_str(path: Path) -> str:
    return os.path.normcase(dos_path(str(Path(dos_path(str(path))).resolve())))


def export_path(path: Path, root: Path | None = None, *, new_file=False) -> Path:
    """Resolve a destination and reject exports into managed backup storage."""
    resolved = Path(dos_path(str(path.resolve())))
    standalone = new_file and root is None and managed_storage.EXTENSION_MODULE == EXTENSION_ID
    if standalone and not hasattr(getattr(managed_storage.bpy, "utils", None), "extension_path_user"):
        return resolved
    try:
        directory = backup_root(create=False, root=root)
    except ValueError as error:
        if not standalone or "does not name an extension" not in str(error):
            raise
        return resolved
    if Path(os.path.abspath(path)).is_relative_to(directory) or resolved.is_relative_to(canonical_path_str(directory)):
        raise OSError("Cannot export into managed backup storage")
    return resolved


def capture_sync_stamp_from_bytes(path: Path, raw_bytes: bytes, stat: os.stat_result) -> SyncStamp:
    return SyncStamp(canonical_path_str(path), stat.st_mtime_ns, len(raw_bytes), sha256(raw_bytes).hexdigest())


def capture_sync_stamp(path: Path, max_bytes: int | None = _MAX_FILE_BYTES) -> SyncStamp | None:
    if not path.is_file():
        return None
    digest = sha256()
    size = 0
    stamp = path.stat()
    for chunk in _bounded_chunks(path, max_bytes):
        digest.update(chunk)
        size += len(chunk)
    return SyncStamp(canonical_path_str(path), stamp.st_mtime_ns, size, digest.hexdigest())


class ExternalConflictError(ValueError):
    """The linked file changed or has no verified baseline."""


def check_external_conflict(
    path: Path, stamp: SyncStamp | None, *, verify_hash=False, max_bytes: int | None = _MAX_FILE_BYTES,
) -> tuple[bool, SyncStamp | None]:
    if stamp is not None and canonical_path_str(path) != canonical_path_str(Path(stamp.source_path)):
        return True, None
    if not path.is_file():
        return False, None
    if stamp is None:
        return True, None
    stat = path.stat()
    if not verify_hash and stat.st_size == stamp.size and stat.st_mtime_ns == stamp.mtime_ns:
        return False, stamp
    live = capture_sync_stamp(path, max_bytes)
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


def lock_directory(root: Path | None = None) -> Path:
    """Create the locks folder under the explicit root, DOTANIM_LOCK_ROOT or extension storage."""
    if root is None and (shared := os.environ.get("DOTANIM_LOCK_ROOT")):
        root = Path(shared)
    trusted = _storage_root(root, create=True)
    directory = managed_path(trusted, trusted / "locks", directory=True)
    directory.mkdir(exist_ok=True, mode=0o700)
    return directory


@contextmanager
def destination_lock(destination: Path, root: Path | None = None):
    """Hold the canonical destination's interprocess lock until context exit."""
    directory = lock_directory(root)
    key = sha256(canonical_path_str(destination).encode("utf-8")).hexdigest()
    path = managed_path(directory.parent, directory / key)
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


_destination_lock = destination_lock


@contextmanager
def temporary_file(directory: Path, *, prefix=None, suffix=None):
    """Yield a closed staging file and remove it on exit unless already moved."""
    with NamedTemporaryFile(dir=directory, prefix=prefix, suffix=suffix, delete=False) as stream:
        path = Path(stream.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def read_backup_entries(bucket: Path, source_path: str) -> tuple[BackupEntry, ...]:
    """Read validated entries for a canonical source path from a bounded bucket index."""
    try:
        index = managed_path(bucket.parent.parent, bucket / "index.json")
        if index.stat().st_size > MAX_INDEX_BYTES:
            return ()
        with index.open("rb") as stream:
            data = stream.read(MAX_INDEX_BYTES + 1)
        if len(data) > MAX_INDEX_BYTES:
            return ()
        rows = json.loads(data.decode("utf-8"))
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError, ValueError, RecursionError):
        return ()
    entries = {}
    for row in rows[:MAX_ENTRIES] if isinstance(rows, list) else ():
        if not isinstance(row, dict):
            continue
        created, size, digest = (row.get(key) for key in ("created_ns", "size", "sha256"))
        if (
            type(created) is not int
            or not _MIN_TIMESTAMP_NS <= created <= _MAX_TIMESTAMP_NS
            or type(size) is not int
            or size < 0
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            continue
        identifier = f"{created}_{digest[:8]}"
        path = managed_path(bucket.parent.parent, bucket / f"{identifier}.anim")
        # Keep older entries discoverable when the preference is reduced.
        # Enforce the current byte limit on every content read, including restore.
        if path.is_file() and path.stat().st_size == size:
            entries[identifier] = BackupEntry(identifier, path, source_path, created, size, digest)
    return tuple(sorted(entries.values(), key=lambda entry: entry.created_ns, reverse=True))


def list_backups(source: Path, *, root: Path | None = None) -> tuple[BackupEntry, ...]:
    return read_backup_entries(_bucket(source, root), canonical_path_str(source))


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
    key = root, Path(dos_path(str(source)))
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


def mark_backup_presence(source: Path, root: Path | None = None) -> None:
    """Cache a published backup for both the supplied path and its canonical spelling."""
    _presence[root, Path(dos_path(str(source)))] = True
    _presence[root, Path(canonical_path_str(source))] = True


def backup_bucket(source: Path, root: Path | None = None) -> Path:
    """Create and return the source's managed backup directory outside Unity Assets."""
    bucket = _bucket(source, root, create=True)
    if "assets" in (part.casefold() for part in bucket.parts) or Path(canonical_path_str(source)).parent in (
        bucket,
        bucket.parent,
    ):
        raise OSError("Backup storage must be outside Unity Assets and the clip folder")
    bucket.mkdir(exist_ok=True)
    return bucket


@dataclass(frozen=True, slots=True)
class _FileState:
    identity: tuple[int, ...]
    digest: str


def _file_identity(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ExternalConflictError("Expected a regular file without aliases")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_mode


def _file_state(path, max_bytes) -> _FileState | None:
    identity = _file_identity(path)
    if identity is None:
        return None
    try:
        digest = file_sha256(path, max_bytes)
    except FileNotFoundError as error:
        raise ExternalConflictError("The linked file disappeared") from error
    if identity != _file_identity(path):
        raise ExternalConflictError("The linked file changed during verification")
    return _FileState(identity, digest)


class _Replacement:
    """Verify immediately before rename. Uncooperative writers can still race the final os.replace."""

    def __init__(self, requested, destination, max_bytes):
        self.max_bytes = max_bytes
        self.requested = requested
        self.destination = destination
        self.before = _file_state(destination, max_bytes)

    def require_stamp(self, expected_stamp: SyncStamp | None):
        if expected_stamp is None:
            matches = self.before is None
        else:
            matches = (
                self.before is not None
                and canonical_path_str(self.destination) == canonical_path_str(Path(expected_stamp.source_path))
                and self.before.digest == expected_stamp.sha256
            )
        if not matches:
            raise ExternalConflictError("The linked file has changed or has no verified baseline")

    def _verify(self, expected, max_bytes):
        if (
            _file_state(self.destination, max_bytes) != expected
            or canonical_path_str(self.requested) != os.path.normcase(str(self.destination))
        ):
            raise ExternalConflictError("The linked file changed before replacement")

    def replace(self, temporary, digest, backup, limit):
        _preserve_mode(temporary, self.destination)
        self.written = _FileState(_file_identity(temporary), digest)
        if limit > 0 and self.before is not None:
            if backup is None or backup.sha256 != self.before.digest:
                raise ExternalConflictError("The backup does not match the original file")
            staged = _file_state(managed_path(backup.path.parents[2], backup.path), self.max_bytes)
            if staged is None or staged.digest != backup.sha256:
                raise ExternalConflictError("Backup checksum verification failed")
        self._verify(self.before, self.max_bytes)
        os.replace(temporary, self.destination)

    def rollback(self, entry):
        with temporary_file(self.destination.parent) as original:
            _copy_bounded(entry.path, original, self.max_bytes)
            if file_sha256(original, self.max_bytes) != entry.sha256:
                raise OSError("Backup checksum verification failed during rollback")
            _preserve_mode(original, self.destination)
            try:
                self._verify(self.written, self.written.identity[2])
            except ExternalConflictError as error:
                raise OSError(f"Destination changed. Original retained at {entry.path}") from error
            os.replace(original, self.destination)


@contextmanager
def _publish_backup(bucket, trusted, index_path, staged, entry, entries, kept, rollback):
    with temporary_file(bucket) as index:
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
                if rollback is not None:
                    preserve_staged = True
                    rollback(entry)
                    preserve_staged = False
                raise
            preserve_staged = True
        finally:
            if added and not preserve_staged:
                entry.path.unlink(missing_ok=True)
        for old in entries:
            if old not in kept:
                with suppress(OSError):
                    old.path.unlink()


@contextmanager
def _staged_backup(source, root, limit, *, max_bytes=_MAX_FILE_BYTES, rollback=None, retain=None):
    """Stage the old file. Publish the index only if the caller's write succeeds."""
    if limit <= 0 or not source.is_file():
        yield None
        return
    bucket = backup_bucket(source, root)
    source_path = canonical_path_str(source)
    trusted = bucket.parent.parent
    index_path = managed_path(trusted, bucket / "index.json")
    entries = list(read_backup_entries(bucket, source_path))
    with temporary_file(bucket) as staged:
        if max_bytes == _MAX_FILE_BYTES:
            _copy_bounded(source, staged)
        else:
            _copy_bounded(source, staged, max_bytes)
        digest = file_sha256(staged, max_bytes)
        if entries and entries[0].sha256 == digest and file_sha256(entries[0].path, max_bytes) == digest:
            entry = entries[0]
        else:
            created = max(time_ns(), entries[0].created_ns + 1 if entries else 0)
            identifier = f"{created}_{digest[:8]}"
            path = managed_path(trusted, bucket / f"{identifier}.anim")
            entry = BackupEntry(identifier, path, source_path, created, staged.stat().st_size, digest)
        ordered = [entry, *(e for e in entries if e != entry)]
        kept = ordered[: min(limit, MAX_ENTRIES)]
        if retain is not None and retain not in kept:
            kept[-1] = retain
        if kept == entries:
            yield entry
        else:
            with _publish_backup(bucket, trusted, index_path, staged, entry, entries, kept, rollback):
                yield entry
    mark_backup_presence(source, root)


@dataclass(frozen=True, slots=True)
class CommitResult:
    stamp: SyncStamp
    backup: BackupEntry | None


def _stage_payload(temporary: Path, payload: bytes | Path) -> tuple[int, str]:
    if isinstance(payload, bytes):
        temporary.write_bytes(payload)
        return len(payload), sha256(payload).hexdigest()
    # The limit protects existing files. The caller warns about oversized new output.
    digest = sha256()
    size = 0
    with temporary.open("wb") as stream:
        for chunk in _bounded_chunks(payload, None):
            stream.write(chunk)
            size += len(chunk)
            digest.update(chunk)
    if not size:
        raise ValueError("Expected a nonempty clip payload")
    return size, digest.hexdigest()


def commit_new_file(
    target_dir: Path, stem: str, used: set[str], payload: bytes | Path, *, root: Path | None = None
) -> tuple[Path, CommitResult]:
    """Publish a complete new clip under the first available batch filename."""
    if not payload:
        raise ValueError("Expected a nonempty clip payload")
    export_path(target_dir, root, new_file=True)
    with temporary_file(target_dir, prefix=".dotanim_", suffix=".tmp") as temporary:
        size, digest = _stage_payload(temporary, payload)
        suffix = 1
        while True:
            name = stem if suffix == 1 else f"{stem}_{suffix}"
            suffix += 1
            folded = name.casefold()
            destination = target_dir / f"{name}.anim"
            if folded in used or os.path.lexists(destination):
                continue
            export_path(destination, root, new_file=True)
            try:
                try:
                    os.link(temporary, destination)
                except FileExistsError:
                    raise
                except OSError:
                    _write_exclusive(destination, temporary)
            except FileExistsError:
                continue
            used.add(folded)
            stamp = SyncStamp(canonical_path_str(destination), destination.stat().st_mtime_ns, size, digest)
            return destination, CommitResult(stamp, None)


def _write_exclusive(destination, payload):
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    descriptor = os.open(destination, flags, 0o666)
    try:
        with os.fdopen(descriptor, "wb") as output:
            for chunk in _bounded_chunks(payload, None):
                output.write(chunk)
    except OSError:
        destination.unlink(missing_ok=True)
        raise


def commit_file_with_backup(
    destination: Path,
    payload_bytes: bytes | Path,
    *,
    expected_stamp: SyncStamp | None = None,
    require_stamp_match: bool = False,
    allow_overwrite_conflict: bool = False,
    max_backups: int = 1,
    root: Path | None = None,
    max_bytes: int | None = _MAX_FILE_BYTES,
) -> CommitResult:
    """Publish a complete clip with a recoverable previous version."""
    requested = destination
    destination = export_path(requested, root)
    # A per-destination lock covers rollback staging and atomic replacement from a temp file.
    with _destination_lock(destination, root):
        replacement = _Replacement(requested, destination, max_bytes)
        if require_stamp_match and not allow_overwrite_conflict:
            replacement.require_stamp(expected_stamp)
        limit = max_backups if replacement.before is not None else 0
        with (
            _staged_backup(destination, root, limit, max_bytes=max_bytes, rollback=replacement.rollback) as backup,
            temporary_file(destination.parent) as temporary,
        ):
            size, digest = _stage_payload(temporary, payload_bytes)
            replacement.replace(temporary, digest, backup, limit)
        stamp = SyncStamp(canonical_path_str(destination), destination.stat().st_mtime_ns, size, digest)
        return CommitResult(stamp, backup)


def commit_file_from_path_with_backup(
    destination: Path, source: Path, *, max_bytes: int | None = _MAX_FILE_BYTES, **options,
) -> CommitResult:
    """Publish a serialized file without consuming the caller's staging path."""
    return commit_file_with_backup(destination, source, max_bytes=max_bytes, **options)


def restore_backup_with_stamp(
    source: Path,
    backup_id: str | None = None,
    *,
    root: Path | None = None,
    max_backups: int = 1,
    max_bytes: int | None = _MAX_FILE_BYTES,
    expected_stamp: SyncStamp | None | EllipsisType = ...,
) -> tuple[BackupEntry, SyncStamp]:
    """Restore a backup. Omit expected_stamp to skip review, or pass None to require absence."""
    requested = source
    source = export_path(requested, root)
    with _destination_lock(source, root):
        entries = list_backups(source, root=root)
        entry = next((e for e in entries if backup_id is None or e.backup_id == backup_id), None)
        if entry is None:
            raise FileNotFoundError("No matching backup is available")
        if not source.parent.is_dir():
            raise FileNotFoundError("The clip folder is unavailable")
        replacement = _Replacement(requested, source, max_bytes)
        if expected_stamp is not ...:
            replacement.require_stamp(expected_stamp)
        with temporary_file(source.parent) as temporary:
            _copy_bounded(entry.path, temporary, max_bytes)
            if file_sha256(temporary, max_bytes) != entry.sha256:
                raise ValueError("Backup checksum verification failed")
            changed = replacement.before is not None and replacement.before.digest != entry.sha256
            limit = max(max_backups, 2) if changed else 0
            with _staged_backup(
                source, root, limit, max_bytes=max_bytes, retain=entry, rollback=replacement.rollback,
            ) as backup:
                replacement.replace(temporary, entry.sha256, backup, limit)
        mark_backup_presence(source, root)
        return entry, SyncStamp(canonical_path_str(source), source.stat().st_mtime_ns, entry.size, entry.sha256)
