# SPDX-License-Identifier: LGPL-3.0-or-later
"""Competing processes must not reclaim a live conversion writer's lock."""

import json
import multiprocessing
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import pytest

from deepmd.utils import (
    data_conversion,
)


def _paused_recovery(path, checked, resume):
    """Pause at the vulnerable boundary after the real inode comparison."""
    same_lock_file = data_conversion._same_lock_file

    def pause_after_check(lock_path, expected):
        same = same_lock_file(lock_path, expected)
        checked.set()
        assert resume.wait(20), "parent did not resume stale-lock recovery"
        return same

    with patch.object(data_conversion, "_same_lock_file", pause_after_check):
        assert data_conversion._recover_stale_conversion_lock(Path(path))


def _successor(path, attempting, acquired, release):
    """Recover the dead owner and hold a real successor lock until released."""
    path = Path(path)
    attempting.set()
    assert data_conversion._recover_stale_conversion_lock(path)
    lock = data_conversion._ConversionLock(path)
    try:
        acquired.set()
        assert release.wait(20), "parent did not release successor"
    finally:
        lock.release()


def _hold_guard_process(path, acquired, release):
    """Hold the conversion guard lock in a separate process until released."""
    with data_conversion._conversion_lock_guard(Path(path)):
        acquired.set()
        assert release.wait(20), "parent did not release external guard"


def _waiter_after_deferred_release(source_path, output_path, lock_path, done):
    """Wait for the retired lock to disappear and then acquire a fresh lock."""
    source = Path(source_path)
    output = Path(output_path)
    lock = Path(lock_path)
    published = data_conversion._wait_for_conversion(source, output, lock)
    assert published is None
    new_lock = data_conversion._ConversionLock(lock)
    try:
        assert lock.exists()
    finally:
        new_lock.release()
    done.set()


@pytest.mark.timeout(40)
def test_timed_out_release_recovers_for_cross_process_waiter(tmp_path):
    """A timed-out release cleans up once the guard clears, unblocking waiters."""
    source = tmp_path / "input.xyz"
    source.write_text("1\n\nH 0 0 0\n")
    output = tmp_path / "output.lmdb"
    lock_path = tmp_path / "conversion.lock"
    ctx = multiprocessing.get_context("spawn")
    guard_acquired, release_guard, waiter_done = [ctx.Event() for _ in range(3)]
    holder = ctx.Process(
        target=_hold_guard_process,
        args=(str(lock_path), guard_acquired, release_guard),
    )
    waiter = ctx.Process(
        target=_waiter_after_deferred_release,
        args=(str(source), str(output), str(lock_path), waiter_done),
    )
    processes = []
    try:
        with (
            patch.object(data_conversion, "_CONVERSION_LOCK_HEARTBEAT_SECONDS", 0.02),
            patch.object(
                data_conversion, "_CONVERSION_LOCK_GUARD_TIMEOUT_SECONDS", 0.05
            ),
            patch.object(
                data_conversion, "_CONVERSION_LOCK_RELEASE_TIMEOUT_SECONDS", 0.1
            ),
        ):
            lock = data_conversion._ConversionLock(lock_path)
            holder.start()
            processes.append(holder)
            assert guard_acquired.wait(15)

            # release() returns promptly despite the held guard and schedules
            # deferred cleanup instead of stranding the lock permanently.
            lock.release()
            assert lock_path.exists()

            # Start a separate-process waiter while the original owner PID is
            # still alive and without manually unlinking lock_path.
            waiter.start()
            processes.append(waiter)
            release_guard.set()
            holder.join(10)
            assert holder.exitcode == 0

            assert waiter_done.wait(15), "waiter did not complete after guard cleared"
            waiter.join(10)
            assert waiter.exitcode == 0
            if lock._deferred_thread is not None:
                lock._deferred_thread.join(timeout=5)
            assert not lock_path.exists()
            with data_conversion._RETIRED_LOCK_TOKENS_LOCK:
                assert lock._token not in data_conversion._RETIRED_LOCK_TOKENS
    finally:
        release_guard.set()
        for process in processes:
            process.join(5)
            if process.is_alive():
                process.terminate()
                process.join(5)


@pytest.mark.timeout(40)
def test_deferred_release_retries_transient_read_and_unlink_errors_for_waiter(
    tmp_path,
):
    """Transient read/unlink errors during deferred release retry and unblock waiters."""
    source = tmp_path / "input.xyz"
    source.write_text("1\n\nH 0 0 0\n")
    output = tmp_path / "output.lmdb"
    lock_path = tmp_path / "conversion.lock"
    ctx = multiprocessing.get_context("spawn")
    guard_acquired, release_guard, waiter_done = [ctx.Event() for _ in range(3)]
    holder = ctx.Process(
        target=_hold_guard_process,
        args=(str(lock_path), guard_acquired, release_guard),
    )
    waiter = ctx.Process(
        target=_waiter_after_deferred_release,
        args=(str(source), str(output), str(lock_path), waiter_done),
    )
    processes = []
    read_failed = False
    unlink_failed = False
    retired_kept_after_read_err = False
    retired_kept_after_unlink_err = False
    original_read_text = Path.read_text
    original_unlink = Path.unlink
    original_unlink_owned = data_conversion._ConversionLock._unlink_owned_under_guard
    in_guarded_unlink = False

    def flaky_read_text(self, *args, **kwargs):
        nonlocal read_failed
        if self == lock_path and in_guarded_unlink and not read_failed:
            read_failed = True
            raise OSError("transient NFS read error")
        return original_read_text(self, *args, **kwargs)

    def flaky_unlink(self, *args, **kwargs):
        nonlocal unlink_failed
        if self == lock_path and in_guarded_unlink and not unlink_failed:
            unlink_failed = True
            raise OSError("transient NFS unlink error")
        return original_unlink(self, *args, **kwargs)

    def tracked_unlink_owned(self):
        nonlocal in_guarded_unlink
        nonlocal retired_kept_after_read_err, retired_kept_after_unlink_err
        had_read_err = read_failed
        had_unlink_err = unlink_failed
        in_guarded_unlink = True
        try:
            done = original_unlink_owned(self)
        finally:
            in_guarded_unlink = False
        if not had_read_err and read_failed:
            with data_conversion._RETIRED_LOCK_TOKENS_LOCK:
                retired_kept_after_read_err = (
                    not done
                    and not self._released.is_set()
                    and self._token in data_conversion._RETIRED_LOCK_TOKENS
                )
        if not had_unlink_err and unlink_failed:
            with data_conversion._RETIRED_LOCK_TOKENS_LOCK:
                retired_kept_after_unlink_err = (
                    not done
                    and not self._released.is_set()
                    and self._token in data_conversion._RETIRED_LOCK_TOKENS
                )
        return done

    try:
        with (
            patch.object(data_conversion, "_CONVERSION_LOCK_HEARTBEAT_SECONDS", 0.02),
            patch.object(
                data_conversion, "_CONVERSION_LOCK_GUARD_TIMEOUT_SECONDS", 0.05
            ),
            patch.object(
                data_conversion, "_CONVERSION_LOCK_RELEASE_TIMEOUT_SECONDS", 0.1
            ),
            patch.object(data_conversion, "_CONVERSION_LOCK_RETRY_SECONDS", 0.01),
            patch.object(Path, "read_text", flaky_read_text),
            patch.object(Path, "unlink", flaky_unlink),
            patch.object(
                data_conversion._ConversionLock,
                "_unlink_owned_under_guard",
                tracked_unlink_owned,
            ),
        ):
            lock = data_conversion._ConversionLock(lock_path)
            holder.start()
            processes.append(holder)
            assert guard_acquired.wait(15)

            lock.release()
            assert lock_path.exists()

            waiter.start()
            processes.append(waiter)
            release_guard.set()
            holder.join(10)
            assert holder.exitcode == 0

            assert waiter_done.wait(15), "waiter stranded after transient release error"
            waiter.join(10)
            assert waiter.exitcode == 0
            if lock._deferred_thread is not None:
                lock._deferred_thread.join(timeout=5)
            assert read_failed
            assert unlink_failed
            assert retired_kept_after_read_err
            assert retired_kept_after_unlink_err
            assert not lock_path.exists()
            with data_conversion._RETIRED_LOCK_TOKENS_LOCK:
                assert lock._token not in data_conversion._RETIRED_LOCK_TOKENS
    finally:
        release_guard.set()
        for process in processes:
            process.join(5)
            if process.is_alive():
                process.terminate()
                process.join(5)


@pytest.mark.timeout(40)
def test_competing_recovery_cannot_unlink_live_successor(tmp_path):
    """A successor cannot enter the inode-check/unlink critical section."""
    path = tmp_path / "conversion.lock"
    path.write_text(
        json.dumps(
            {
                "hostname": data_conversion.socket.gethostname(),
                "pid": 2147483647,
                "process_start": "missing",
            }
        )
    )
    ctx = multiprocessing.get_context("spawn")
    checked, resume, attempting, acquired, release = [ctx.Event() for _ in range(5)]
    first = ctx.Process(target=_paused_recovery, args=(str(path), checked, resume))
    second = ctx.Process(
        target=_successor, args=(str(path), attempting, acquired, release)
    )
    processes = []
    try:
        first.start()
        processes.append(first)
        assert checked.wait(15)
        second.start()
        processes.append(second)
        assert attempting.wait(15)
        # The old protocol allowed B to acquire while A was paused, after
        # which A deleted B's live owner file. The guard forbids that schedule.
        assert not acquired.wait(0.5)
        resume.set()
        first.join(10)
        assert first.exitcode == 0
        assert acquired.wait(10)
        owner = json.loads(path.read_text())
        assert owner["pid"] == second.pid
        # Without a process start token, the fresh heartbeat protects the
        # successor even though its identity cannot be verified.
        assert data_conversion._lock_owner_is_alive(owner) is not False
        assert not data_conversion._recover_stale_conversion_lock(path)
        with pytest.raises(FileExistsError):
            data_conversion._ConversionLock(path)
        assert json.loads(path.read_text()) == owner
        release.set()
        second.join(10)
        assert second.exitcode == 0
        assert not path.exists()
    finally:
        resume.set()
        release.set()
        for process in processes:
            process.join(5)
            if process.is_alive():
                process.terminate()
                process.join(5)
