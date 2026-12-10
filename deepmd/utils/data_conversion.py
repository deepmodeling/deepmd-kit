# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cached dpdata conversion independent of dataset discovery and loaders.

This layer owns conversion manifests and writer locks. Path routing supplies
native-format discovery after conversion, keeping the dependency graph acyclic.
"""

import hashlib
import importlib.metadata
import json
import logging
import os
import re
import shutil
import socket
import tempfile
import threading
import time
import uuid
from collections.abc import (
    Callable,
)
from pathlib import (
    Path,
)
from stat import (
    S_ISDIR,
    S_ISREG,
)
from typing import (
    Any,
)

from filelock import (
    FileLock,
    Timeout,
)

log = logging.getLogger(__name__)

_DPDATA_CACHE_DIR = ".deepmd_dpdata_cache"
_DPDATA_DEFAULT_OUT_FORMAT = "deepmd/lmdb"
_DPDATA_CONVERSION_SCHEMA_VERSION = "4"
# Bound human-readable cache name components so derived paths (including
# 32-hex LMDB generations and dpdata's `.tmp-*` staging directories) always
# fit well within POSIX NAME_MAX (255 bytes) even for 255-byte or UTF-8 stems.
_DPDATA_CACHE_STEM_MAX_BYTES = 48
_DPDATA_CACHE_FMT_MAX_BYTES = 32
_DPDATA_SOURCE_HASH_LIMIT = 1024 * 1024
_CONVERSION_LOCK_HEARTBEAT_SECONDS = 5.0
# Bound guard waits in heartbeat/release so a stalled peer holding the guard
# never hangs the converting process indefinitely during shutdown.
_CONVERSION_LOCK_GUARD_TIMEOUT_SECONDS = 5.0
_CONVERSION_LOCK_RELEASE_TIMEOUT_SECONDS = 10.0
_CONVERSION_LOCK_RETRY_SECONDS = 0.25
# Allow for shared-filesystem attribute caching before diagnosing a stalled
# heartbeat. Remote owner liveness still cannot be inferred from elapsed time.
_CONVERSION_LOCK_STALE_SECONDS = 300.0


def _is_deepmd_data_format(fmt: str) -> bool:
    """Recognize native formats that bypass the external conversion layer."""
    return fmt in {
        "deepmd",
        "deepmd/raw",
        "deepmd/npy",
        "deepmd/comp",
        "deepmd/npy/mixed",
        "deepmd/hdf5",
        "deepmd/hdf5/mixed",
        "deepmd/lmdb",
        "lmdb",
    }


def _is_dpdata_lmdb_format(fmt: str) -> bool:
    """Return whether *fmt* names dpdata's DeePMD-compatible LMDB format."""
    return fmt in {"deepmd/lmdb", "lmdb"}


def _canonical_dpdata_out_format(out_fmt: str | None) -> str:
    """Return the canonical dpdata output format used by conversion caches."""
    if out_fmt is None:
        return _DPDATA_DEFAULT_OUT_FORMAT
    out_fmt = out_fmt.lower()
    return _DPDATA_DEFAULT_OUT_FORMAT if out_fmt == "lmdb" else out_fmt


def conversion_will_write_lmdb(data_config: dict[str, Any]) -> bool:
    """Whether a non-DeePMD input config will be converted to LMDB."""
    data_format = data_config.get("format")
    if data_format is None or _is_deepmd_data_format(data_format.lower()):
        return False
    out_format = data_config.get("out_format", data_config.get("output_format"))
    return _is_dpdata_lmdb_format(_canonical_dpdata_out_format(out_format))


def _looks_like_extxyz(path: Path) -> bool:
    """Probe the XYZ comment line without requiring a valid text input."""
    if not path.is_file():
        return False
    try:
        with path.open(encoding="utf-8") as fp:
            fp.readline()
            comment = fp.readline()
    except (OSError, UnicodeDecodeError):
        return False
    return "Properties=" in comment or "Lattice=" in comment


def _normalize_dpdata_format(fmt: str, source: Path) -> str:
    """Resolve aliases and infer common dpdata formats from the input path."""
    fmt = fmt.lower()
    if fmt == "ase":
        return "ase/structure"
    if fmt != "auto":
        return fmt
    suffix = source.suffix.lower().lstrip(".")
    if suffix == "traj":
        return "ase/traj"
    if suffix == "extxyz" or (suffix == "xyz" and _looks_like_extxyz(source)):
        return "extxyz"
    return suffix or fmt


def _iter_conversion_inputs(path: str, patterns: list[str] | None) -> list[str]:
    """Discover external inputs without feeding our cached outputs back in."""
    if patterns is None:
        return [path]
    root = Path(path)
    if not root.is_dir():
        return [path]
    matches = []
    for pattern in patterns:
        matches.extend(
            str(match)
            for match in root.rglob(pattern)
            if _DPDATA_CACHE_DIR not in match.parts
            and _DPDATA_CACHE_DIR not in match.resolve().parts
        )
    return sorted(set(matches))


def _truncate_utf8(text: str, max_bytes: int) -> str:
    """Truncate *text* to at most *max_bytes* UTF-8 bytes on a char boundary."""
    if max_bytes <= 0:
        return ""
    encoded = text.encode("utf-8", errors="ignore")
    if len(encoded) <= max_bytes:
        return encoded.decode("utf-8")
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _conversion_cache_path(
    source: Path, fmt: str, out_fmt: str, *, labeled: bool = True
) -> Path:
    source_resolved = source.resolve(strict=False)
    try:
        dpdata_version = importlib.metadata.version("dpdata")
    except importlib.metadata.PackageNotFoundError:
        dpdata_version = "unknown"
    digest = hashlib.sha256(
        (
            f"{source_resolved}|{fmt}|{out_fmt}|"
            f"schema={_DPDATA_CONVERSION_SCHEMA_VERSION}|dpdata={dpdata_version}|"
            f"labeled={labeled}"
        ).encode()
    ).hexdigest()[:16]
    # The 16-hex digest hashes the full resolved path, so truncating and
    # sanitizing the readable prefix preserves cache uniqueness while avoiding
    # ENAMETOOLONG and HDF5 '#' path-separator ambiguity.
    raw_stem = (
        (source_resolved.stem or source_resolved.name or "dataset")
        .replace("#", "_")
        .replace("/", "_")
        .replace("\\", "_")
    )
    stem = _truncate_utf8(raw_stem, _DPDATA_CACHE_STEM_MAX_BYTES) or "dataset"
    safe_out_fmt = (
        _truncate_utf8(
            out_fmt.replace("/", "-").replace("\\", "-").replace("#", "-"),
            _DPDATA_CACHE_FMT_MAX_BYTES,
        )
        or "dpdata"
    )
    suffix = ".lmdb" if _is_dpdata_lmdb_format(out_fmt) else ""
    return Path.cwd() / _DPDATA_CACHE_DIR / f"{stem}-{safe_out_fmt}-{digest}{suffix}"


def _ensure_private_conversion_cache(cache_dir: Path) -> None:
    """Never trust a shared, foreign-owned or symlinked conversion cache.

    The manifest authenticates freshness, not provenance. Protect the whole
    directory before reading any output or manifest, including memoized paths.
    Reject legacy shared permissions rather than trusting their old contents.
    """
    cache_dir.mkdir(mode=0o700, exist_ok=True)
    metadata = cache_dir.lstat()
    if not S_ISDIR(metadata.st_mode) or (
        os.name == "posix"
        and (metadata.st_uid != os.geteuid() or metadata.st_mode & 0o077)
    ):
        raise PermissionError(
            f"Unsafe dpdata cache {cache_dir}: use a private directory owned by "
            "the current user (mode 0700); remove an untrusted existing cache."
        )


def _source_signature(source: Path, output: Path) -> str:
    """Fingerprint source metadata, including restored files and tree changes.

    Compare nanosecond timestamps and sizes for equality, never ordering.
    ctime also detects a same-size rewrite whose mtime was preserved on Unix.
    Hash small files as well, including on Windows where ctime is creation time,
    without rereading large trajectory files on every routing call. Scan on
    each call: a time-based memo can hide edits to directory children.
    Exclude our cache subtree so publication cannot invalidate its own input.
    """
    digest = hashlib.sha256()
    cache_dir = output.parent.resolve()

    def add_file(path: Path, name: str) -> None:
        try:
            stat = path.stat()
        except FileNotFoundError:
            if not path.is_symlink():
                # A disappearing regular file is an incomplete source scan.
                raise
            # Broken links may be unrelated to the files dpdata reads. Track
            # the link itself, but keep following valid links so target edits
            # still invalidate the converted dataset.
            stat = path.lstat()
            digest.update(
                json.dumps(
                    [
                        "dangling_symlink",
                        name,
                        str(path.readlink()),
                        stat.st_mode,
                        stat.st_size,
                        stat.st_mtime_ns,
                        stat.st_ctime_ns,
                    ]
                ).encode()
            )
            return
        digest.update(
            json.dumps(
                [name, stat.st_mode, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
            ).encode()
        )
        # Pipes, sockets and devices may appear beside genuine inputs. Their
        # metadata is tracked, but opening them can block or have side effects.
        if S_ISREG(stat.st_mode) and stat.st_size <= _DPDATA_SOURCE_HASH_LIMIT:
            with path.open("rb") as fp:
                # Bound the read even if a concurrent writer grows the input.
                digest.update(
                    hashlib.sha256(fp.read(_DPDATA_SOURCE_HASH_LIMIT + 1)).digest()
                )

    if source.is_file():
        add_file(source, source.name)
    elif source.is_dir():

        def raise_walk_error(error: OSError) -> None:
            # An incomplete scan must never validate an old conversion.
            raise error

        visited: set[Path] = set()
        for root, dirs, files in os.walk(
            source, onerror=raise_walk_error, followlinks=True
        ):
            directory = Path(root)
            stat = directory.stat()
            identity = (stat.st_dev, stat.st_ino)
            relative_root = directory.relative_to(source)
            # Resolve aliases and symlink back edges without conflating
            # distinct directories on filesystems that reuse inode numbers.
            resolved = directory.resolve()
            digest.update(
                json.dumps(
                    [
                        str(relative_root),
                        identity,
                        str(directory.readlink()) if directory.is_symlink() else None,
                    ]
                ).encode()
            )
            if resolved in visited:
                dirs[:] = []
                continue
            visited.add(resolved)
            dirs[:] = sorted(
                name for name in dirs if (directory / name).resolve() != cache_dir
            )
            digest.update(json.dumps([str(relative_root), dirs]).encode())
            for name in sorted(files):
                add_file(directory / name, str(relative_root / name))
    else:
        raise FileNotFoundError(f"dpdata input does not exist: {source}")
    return digest.hexdigest()


def _conversion_manifest_path(output: Path) -> Path:
    """Return the sidecar recording the source used for a published output."""
    return output.with_name(output.name + ".source.json")


def _lmdb_generation_path(output: Path, generation: str) -> Path:
    """Materialize an immutable LMDB path from the cache key and generation."""
    return output.with_name(f"{output.stem}-{generation}.lmdb")


def _current_conversion(source: Path, output: Path) -> Path | None:
    """Return a complete conversion with exactly matching source metadata."""
    try:
        manifest = json.loads(_conversion_manifest_path(output).read_text())
        if not isinstance(manifest, dict):
            return None
        if output.suffix == ".lmdb":
            generation = manifest.get("generation")
            if not isinstance(generation, str) or not re.fullmatch(
                r"[0-9a-f]{32}", generation
            ):
                return None
            published = _lmdb_generation_path(output, generation)
            if not (published / "data.mdb").is_file():
                return None
        else:
            published = output
            if not published.exists():
                return None
        if manifest.get("source_signature") == _source_signature(source, output):
            return published
    except (OSError, ValueError):
        # Missing, damaged, or legacy manifests require a fresh conversion.
        pass
    return None


def _write_conversion_manifest(
    output: Path, signature: str, *, generation: str | None = None
) -> None:
    """Atomically mark a successfully published conversion as reusable."""
    manifest = {"source_signature": signature}
    if generation is not None:
        manifest["generation"] = generation
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=output.parent, prefix=f".{output.name}.", delete=False
        ) as fp:
            temporary = Path(fp.name)
            json.dump(manifest, fp)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(temporary, _conversion_manifest_path(output))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


# Lock tokens retired by this process after a guard timeout in release().
# Enables immediate same-process recovery without waiting for deferred cleanup,
# while cross-process waiters are unblocked by the deferred cleanup thread.
_RETIRED_LOCK_TOKENS: set[str] = set()
_RETIRED_LOCK_TOKENS_LOCK = threading.Lock()


def _mark_retired_token(token: str) -> None:
    with _RETIRED_LOCK_TOKENS_LOCK:
        _RETIRED_LOCK_TOKENS.add(token)


def _discard_retired_token(token: Any) -> None:
    if isinstance(token, str):
        with _RETIRED_LOCK_TOKENS_LOCK:
            _RETIRED_LOCK_TOKENS.discard(token)


def _is_retired_local_lock(payload: dict[str, Any]) -> bool:
    """Whether *payload* names a lock token already retired by this process."""
    if payload.get("hostname") != socket.gethostname():
        return False
    try:
        pid = int(payload["pid"])
    except (KeyError, TypeError, ValueError):
        return False
    if pid != os.getpid():
        return False
    token = payload.get("token")
    if not isinstance(token, str):
        return False
    with _RETIRED_LOCK_TOKENS_LOCK:
        return token in _RETIRED_LOCK_TOKENS


def _read_proc_stat(pid: int) -> tuple[str, str] | None:
    """Return Linux ``(state, start_time)`` from ``/proc/<pid>/stat``."""
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    if ")" not in stat_text:
        return None
    fields_after_name = stat_text.rsplit(")", 1)[1].split()
    if len(fields_after_name) <= 19:
        return None
    return fields_after_name[0], fields_after_name[19]


def _process_start_time(pid: int) -> str | None:
    """Return Linux's stable process start token, if available."""
    proc = _read_proc_stat(pid)
    return proc[1] if proc is not None else None


def _process_is_zombie(pid: int) -> bool:
    """Return whether Linux reports *pid* as an exited zombie or dead task."""
    proc = _read_proc_stat(pid)
    return proc is not None and proc[0] in {"Z", "X", "x"}


def _same_lock_file(lock_path: Path, expected: os.stat_result) -> bool:
    """Whether *lock_path* still names the inode originally acquired/read."""
    try:
        current = lock_path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return False
    return (current.st_dev, current.st_ino) == (expected.st_dev, expected.st_ino)


def _check_lock_ownership(
    lock_path: Path, expected: os.stat_result, token: str
) -> bool | None:
    """Return lock ownership state: True (owned), False (absent/replaced), or None.

    Checking both the stat identity and per-acquisition token protects
    successors even on filesystems that reuse or report constant/zero inodes.
    Returning ``None`` on transient ``OSError`` or unreadable/malformed
    payloads distinguishes inconclusive reads from a confirmed missing or
    replaced lock so callers retry instead of unlinking an unverified file or
    falsely marking release complete.
    """
    try:
        current = lock_path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return False
    except OSError:
        return None
    if (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino):
        return False
    try:
        payload = json.loads(lock_path.read_text())
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload.get("token") == token


def _conversion_lock_guard(lock_path: Path, *, timeout: float = -1) -> FileLock:
    """Serialize all changes to the owner file with an OS-managed lock.

    Filelock owns the guard's inode lifecycle; callers must never unlink it.
    The OS releases the guard if a process crashes, so owner-file recovery
    runs exclusively without implementing another stale-lock protocol.
    """
    return FileLock(str(lock_path) + ".guard", timeout=timeout)


class _ConversionLock:
    """Owned conversion lock with serialized creation, recovery and release."""

    def __init__(self, lock_path: Path) -> None:
        self.path = lock_path
        self._token = uuid.uuid4().hex
        self._stop = threading.Event()
        self._released = threading.Event()
        self._cleanup_lock = threading.Lock()
        self._deferred_thread: threading.Thread | None = None
        with _conversion_lock_guard(lock_path), lock_path.open("x") as lock_file:
            try:
                self._stat = os.fstat(lock_file.fileno())
                payload = {
                    "hostname": socket.gethostname(),
                    "pid": os.getpid(),
                    "process_start": _process_start_time(os.getpid()),
                    "created": time.time(),
                    "token": self._token,
                }
                # Publish a complete owner before a waiter can inspect it.
                json.dump(payload, lock_file)
                lock_file.flush()
                os.fsync(lock_file.fileno())
                self._thread = threading.Thread(
                    target=self._heartbeat,
                    name="deepmd-dpdata-conversion-lock",
                    daemon=True,
                )
                self._thread.start()
            except BaseException:
                lock_file.close()
                # Creation and cleanup share the guard, so no successor can
                # have acquired this pathname even if initialization failed.
                self.path.unlink(missing_ok=True)
                raise

    def _unlink_owned_under_guard(self) -> bool:
        """Remove our lock file if still owned; caller must hold the guard.

        Returns ``True`` only when release is definitively complete (our lock
        was unlinked or confirmed absent/replaced). Returns ``False`` on an
        inconclusive ownership read or transient unlink error so the caller
        keeps the retired token active and retries without touching another
        owner's lock.

        All filesystem I/O stays outside ``self._cleanup_lock`` so a stalled
        ownership check or unlink cannot block ``release()``'s timeout handler
        from retiring the token and scheduling deferred cleanup within its
        bounded timeout.
        """
        if self._released.is_set():
            return True
        owned = _check_lock_ownership(self.path, self._stat, self._token)
        if owned is None:
            return False
        if owned:
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                log.warning(
                    "Failed to unlink dpdata conversion lock %s; will retry",
                    self.path,
                    exc_info=True,
                )
                return False
        with self._cleanup_lock:
            _discard_retired_token(self._token)
            self._released.set()
        return True

    def _schedule_deferred_release(self, message: str) -> None:
        """Retire this lock token and ensure a deferred cleanup thread runs."""
        with self._cleanup_lock:
            if self._released.is_set():
                return
            _mark_retired_token(self._token)
            if self._deferred_thread is None or not self._deferred_thread.is_alive():
                self._deferred_thread = threading.Thread(
                    target=self._deferred_release,
                    name="deepmd-dpdata-conversion-lock-release",
                    daemon=True,
                )
                self._deferred_thread.start()
        log.warning(message, self.path)

    def _heartbeat(self) -> None:
        while not self._stop.wait(_CONVERSION_LOCK_HEARTBEAT_SECONDS):
            try:
                with _conversion_lock_guard(
                    self.path, timeout=_CONVERSION_LOCK_GUARD_TIMEOUT_SECONDS
                ):
                    if self._stop.is_set():
                        self._unlink_owned_under_guard()
                        return
                    owned = _check_lock_ownership(self.path, self._stat, self._token)
                    if owned is False:
                        return
                    if owned is None:
                        log.warning(
                            "Could not verify ownership of conversion lock %s "
                            "during heartbeat; will retry on next heartbeat",
                            self.path,
                        )
                        continue
                    # Windows does not support follow_symlinks=False on os.utime;
                    # _check_lock_ownership already verified under the guard
                    # that this path still names our regular lock inode and
                    # owner token.
                    if os.utime in os.supports_follow_symlinks:
                        os.utime(self.path, None, follow_symlinks=False)
                    else:
                        os.utime(self.path, None)
                    # If release() ran while os.utime was blocked, unlink
                    # immediately while we still hold the guard.
                    if self._stop.is_set():
                        self._unlink_owned_under_guard()
                        return
            except Timeout:
                if self._stop.is_set():
                    return
                log.warning(
                    "Timed out acquiring conversion lock guard during heartbeat "
                    "for %s; will retry on next heartbeat",
                    self.path,
                )
            except OSError:
                if self._stop.is_set():
                    return
                log.warning(
                    "Failed to update conversion lock heartbeat for %s; "
                    "will retry on next heartbeat",
                    self.path,
                    exc_info=True,
                )

    def _deferred_release(self) -> None:
        """Retry until a stalled guard or transient I/O error clears and unlink."""
        logged_error = False
        while not self._released.is_set():
            if _check_lock_ownership(self.path, self._stat, self._token) is False:
                with self._cleanup_lock:
                    _discard_retired_token(self._token)
                    self._released.set()
                return
            try:
                with _conversion_lock_guard(
                    self.path, timeout=_CONVERSION_LOCK_GUARD_TIMEOUT_SECONDS
                ):
                    if self._unlink_owned_under_guard():
                        return
            except Timeout:
                continue
            except OSError:
                if not logged_error:
                    log.warning(
                        "Transient error during deferred release of dpdata "
                        "conversion lock %s; will retry",
                        self.path,
                        exc_info=True,
                    )
                    logged_error = True
                self._released.wait(_CONVERSION_LOCK_RETRY_SECONDS)
                continue
            if not logged_error:
                log.warning(
                    "Could not yet verify or unlink dpdata conversion lock %s "
                    "during deferred release; will retry",
                    self.path,
                )
                logged_error = True
            self._released.wait(_CONVERSION_LOCK_RETRY_SECONDS)

    def release(self) -> None:
        """Stop heartbeating and remove only the lock inode/token we own.

        If the guard lock is transiently stalled or ownership verification /
        unlinking hits a transient filesystem error beyond the release timeout,
        mark this lock token retired for immediate same-process recovery and
        schedule a daemon cleanup thread to retry once the stall or error
        clears so waiting processes never wedge indefinitely.
        """
        self._stop.set()
        if self._released.is_set():
            return
        deadline = time.monotonic() + _CONVERSION_LOCK_RELEASE_TIMEOUT_SECONDS
        self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if self._thread.is_alive():
            log.warning(
                "Timed out waiting for dpdata conversion lock heartbeat thread "
                "to stop for %s",
                self.path,
            )
        if self._released.is_set():
            return
        while not self._released.is_set():
            remaining = max(0.0, deadline - time.monotonic())
            try:
                with _conversion_lock_guard(self.path, timeout=remaining):
                    if self._unlink_owned_under_guard():
                        return
            except Timeout:
                self._schedule_deferred_release(
                    "Timed out acquiring conversion lock guard while releasing "
                    "%s; scheduled deferred cleanup once guard clears"
                )
                return
            except OSError:
                log.warning(
                    "Transient error acquiring conversion lock guard while "
                    "releasing %s; will retry",
                    self.path,
                    exc_info=True,
                )
            retry_wait = min(
                _CONVERSION_LOCK_RETRY_SECONDS,
                max(0.0, deadline - time.monotonic()),
            )
            if retry_wait <= 0.0:
                self._schedule_deferred_release(
                    "Could not verify or unlink dpdata conversion lock %s "
                    "before release timeout; scheduled deferred cleanup"
                )
                return
            self._released.wait(retry_wait)


def _lock_owner_is_alive(payload: dict[str, Any]) -> bool | None:
    """Return verified local owner liveness, or None if it cannot be verified."""
    if payload.get("hostname") != socket.gethostname():
        return None
    try:
        pid = int(payload["pid"])
    except (KeyError, TypeError, ValueError):
        return None
    if pid <= 0:
        return None
    # Signal zero is a liveness probe only on POSIX. On Windows, os.kill
    # interprets it as CTRL_C_EVENT and can terminate the lock owner.
    if os.name != "posix":
        return None
    # Unreaped Linux zombies keep their /proc/<pid>/stat start time and respond
    # to os.kill(pid, 0), so check task state before trusting the start token.
    if _process_is_zombie(pid):
        return False
    expected_start = payload.get("process_start")
    current_start = _process_start_time(pid)
    if expected_start is not None and current_start is not None:
        return str(expected_start) == current_start
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # EPERM means a process holds this PID, which without a start token
        # still cannot be verified as the original writer.
        return None
    # A process with the same PID may be unrelated. Without a start token,
    # wait on the heartbeat lease instead of assuming the owner is alive.
    return None


def _recover_stale_conversion_lock(lock_path: Path) -> bool:
    """Recover dead local owners, retired local locks and abandoned lock files.

    A heartbeat may look stale because of filesystem caching or clock skew.
    If a writer is identified but we cannot safely check whether it is alive,
    report the stalled lock for verification rather than evicting the writer.
    """
    # Hold the same guard as creation/release across both the inode check
    # and unlink. Another recovering waiter cannot publish a live successor
    # into the check-to-unlink window.
    with _conversion_lock_guard(lock_path):
        try:
            lock_stat = lock_path.stat(follow_symlinks=False)
        except FileNotFoundError:
            return True
        except OSError:
            return False
        try:
            payload = json.loads(lock_path.read_text())
        except (OSError, ValueError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}

        if _is_retired_local_lock(payload):
            if not _same_lock_file(lock_path, lock_stat):
                return False
            log.warning("Recovering retired dpdata conversion lock %s", lock_path)
            lock_path.unlink(missing_ok=True)
            _discard_retired_token(payload.get("token"))
            return True

        owner_alive = _lock_owner_is_alive(payload)
        lease_expired = (
            time.time() - lock_stat.st_mtime > _CONVERSION_LOCK_STALE_SECONDS
        )
        hostname = payload.get("hostname")
        if owner_alive is None and lease_expired and hostname:
            locality = "local" if hostname == socket.gethostname() else "remote"
            raise RuntimeError(
                f"Cannot verify the {locality} owner of stalled dpdata conversion "
                f"lock {lock_path} on {hostname}. Check that the owner has stopped "
                "before removing the lock and retrying."
            )
        stale = owner_alive is False or (owner_alive is None and lease_expired)
        if not stale or not _same_lock_file(lock_path, lock_stat):
            return False
        log.warning("Recovering stale dpdata conversion lock %s", lock_path)
        lock_path.unlink(missing_ok=True)
        return True


def _wait_for_conversion(source: Path, output: Path, lock_path: Path) -> Path | None:
    """Wait without rescanning the source tree while a valid writer owns it."""
    while lock_path.exists():
        if _recover_stale_conversion_lock(lock_path):
            continue
        time.sleep(1.0)
    # Freshness is checked once after publication, not once per waiter-second.
    return _current_conversion(source, output)


def _remove_path(path: Path) -> None:
    # Check links before directories: Path.is_dir follows a directory symlink,
    # while cache cleanup must never recurse into a target outside the cache.
    if path.is_symlink():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _publish_conversion_output(tmp_output: Path, output: Path) -> None:
    """Publish a staged conversion without discarding a valid old cache."""
    if not output.exists() or output.is_symlink() or not output.is_dir():
        os.replace(tmp_output, output)
        backup = output.with_name(f".{output.name}.backup")
        _remove_path(backup)
        return

    # POSIX cannot replace a non-empty directory directly. Preserve the old
    # cache under a sibling name and restore it if the second rename fails.
    backup = output.with_name(f".{output.name}.backup")
    _remove_path(backup)
    os.replace(output, backup)
    try:
        os.replace(tmp_output, output)
    except Exception:
        os.replace(backup, output)
        raise
    else:
        _remove_path(backup)


def _dpdata_format_supports_multi_systems(
    dpdata_mod: Any, fmt: str, *, source: Path | None = None
) -> bool | None:
    """Return whether *fmt* implements dpdata's MultiSystems reader, if known.

    Returns ``None`` when the format registry is unavailable (for example,
    minimal test doubles) or *fmt* is not directly registered (such as
    ``"auto"`` on extensionless filenames like ``OUTCAR``). Directory-only
    MultiSystems formats return ``False`` when *source* is a regular file.
    """
    format_mod = getattr(dpdata_mod, "format", None)
    format_base = getattr(format_mod, "Format", None)
    get_formats = getattr(format_base, "get_formats", None)
    if format_base is None or not callable(get_formats):
        return None
    fmt_cls = get_formats().get(fmt.lower())
    if fmt_cls is None:
        return None
    multi_modes = getattr(format_base, "MultiModes", None)
    not_implemented_mode = getattr(multi_modes, "NotImplemented", 0)
    directory_mode = getattr(multi_modes, "Directory", None)
    has_custom_multi = fmt_cls.from_multi_systems is not format_base.from_multi_systems
    multi_mode = getattr(fmt_cls, "MultiMode", not_implemented_mode)
    if (
        source is not None
        and source.is_file()
        and not has_custom_multi
        and directory_mode is not None
        and multi_mode == directory_mode
    ):
        return False
    return has_custom_multi or multi_mode != not_implemented_mode


def _write_dpdata_conversion(
    source: Path, fmt: str, out_fmt: str, output: Path, *, labeled: bool = True
) -> None:
    """Load *source* with dpdata and publish it in a DeePMD format.

    dpdata 1.1.0 stages and validates ``deepmd/lmdb`` before publishing it.
    Every LMDB generation has a new path, so this never needs overwrite.

    Loading is labeled unless explicitly disabled by the user. A failed
    labeled read must never silently discard labels and cache unsupervised
    data, even when an unlabeled reader would accept the same input. Likewise,
    a per-frame failure in a MultiSystems-capable reader must never fall back
    to the single-system reader, which may return only the first frame.
    """
    try:
        import dpdata
    except ImportError as exc:
        raise ImportError(
            "dpdata is required when training_data.format or "
            "validation_data.format is specified. Install dpdata to enable "
            "automatic dataset conversion."
        ) from exc

    supports_multi = _dpdata_format_supports_multi_systems(dpdata, fmt, source=source)
    if supports_multi is False:
        # Format only implements the single-system reader (or only scans
        # directories for MultiSystems); load directly so parse errors are
        # reported verbatim while keeping the label contract.
        system_class = dpdata.LabeledSystem if labeled else dpdata.System
        multi_systems = dpdata.MultiSystems(system_class(str(source), fmt=fmt))
    else:
        multi_systems = dpdata.MultiSystems()
        try:
            multi_systems.load_systems_from_file(str(source), fmt=fmt, labeled=labeled)
        except NotImplementedError as load_error:
            if supports_multi is True:
                # Never retry a MultiSystems-capable format with a single-system
                # reader, which may read only the first frame and silently drop
                # later frames after a per-frame NotImplementedError.
                raise
            # When the format registry is unavailable or fmt is unresolved
            # (e.g. "auto" on an extensionless file like OUTCAR), fall back
            # only on NotImplementedError while preserving the label contract.
            system_class = dpdata.LabeledSystem if labeled else dpdata.System
            try:
                system = system_class(str(source), fmt=fmt)
            except Exception:
                raise load_error from None
            multi_systems = dpdata.MultiSystems(system)
        else:
            if len(multi_systems) == 0 and source.is_file():
                # Formats such as vasp/outcar in dpdata>=1.1.0 implement
                # from_multi_systems(directory) via os.walk, which yields zero
                # systems without raising when passed a regular file. Retry via
                # the single-system reader only when no parse error occurred,
                # preserving the label contract.
                system_class = dpdata.LabeledSystem if labeled else dpdata.System
                multi_systems = dpdata.MultiSystems(system_class(str(source), fmt=fmt))
    if len(multi_systems) == 0 or (
        hasattr(multi_systems, "get_nframes") and multi_systems.get_nframes() == 0
    ):
        raise RuntimeError(f"No frames were loaded by dpdata from {source}")

    if _is_dpdata_lmdb_format(out_fmt):
        multi_systems.to(out_fmt, str(output))
        return

    tmp_output = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    _remove_path(tmp_output)
    try:
        multi_systems.to(out_fmt, str(tmp_output))
        _publish_conversion_output(tmp_output, output)
    except Exception:
        _remove_path(tmp_output)
        raise


def _convert_system_by_dpdata(
    source_path: str,
    fmt: str,
    out_fmt: str | None,
    *,
    expand_systems: Callable[[str], list[str]],
    labeled: bool = True,
) -> list[str]:
    """Convert one source while keeping native discovery outside this module.

    The caller supplies discovery for HDF5/NPY outputs so conversion does not
    import loaders or their path-routing module, including during startup.
    """
    source = Path(source_path)
    fmt = _normalize_dpdata_format(fmt, source)
    out_fmt = _canonical_dpdata_out_format(out_fmt)
    output = _conversion_cache_path(source, fmt, out_fmt, labeled=labeled)
    _ensure_private_conversion_cache(output.parent)
    published = _current_conversion(source, output)
    is_lmdb = _is_dpdata_lmdb_format(out_fmt)

    lock_path = output.with_name(output.name + ".lock")
    # Reuse only this pre-lock check. Waiting, acquiring the lock and writing
    # each require fresh scans because the source can change between phases.
    while published is None:
        try:
            conversion_lock = _ConversionLock(lock_path)
        except FileExistsError:
            published = _wait_for_conversion(source, output, lock_path)
            continue
        try:
            published = _current_conversion(source, output)
            if published is not None:
                break
            signature = _source_signature(source, output)
            generation = uuid.uuid4().hex if is_lmdb else None
            if generation is not None:
                # Existing LMDB readers and their workers reopen by path.
                # Never replace a path another reader may still be using.
                target = _lmdb_generation_path(output, generation)
            else:
                target = output
                # A replaced dataset must not inherit an older manifest.
                _conversion_manifest_path(output).unlink(missing_ok=True)
            log.info(
                "Converting %s from dpdata format %s to %s at %s",
                source,
                fmt,
                out_fmt,
                target,
            )
            try:
                _write_dpdata_conversion(source, fmt, out_fmt, target, labeled=labeled)
                if signature != _source_signature(source, output):
                    raise RuntimeError(
                        f"dpdata input changed during conversion: {source}. "
                        "Retry with an unchanged input dataset."
                    )
                _write_conversion_manifest(output, signature, generation=generation)
            except Exception:
                if generation is not None:
                    _remove_path(target)
                raise
            published = target
        finally:
            conversion_lock.release()

    if is_lmdb:
        converted_systems = [str(published)]
    else:
        # The manifest may describe a publication by another process, whose
        # system membership can differ from what a previous call discovered.
        converted_systems = expand_systems(str(published))
    if not converted_systems:
        raise RuntimeError(
            f"No DeePMD systems were found in converted file {published}"
        )
    return converted_systems
