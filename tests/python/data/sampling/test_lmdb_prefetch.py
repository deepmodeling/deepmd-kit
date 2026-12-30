# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB prefetch order, cursor restoration and decoder pool lifetime."""

import os
import signal
import subprocess
import sys
import textwrap
from collections.abc import (
    Iterator,
)
from concurrent.futures import (
    Future,
)
from concurrent.futures.process import (
    BrokenProcessPool,
)
from contextlib import (
    closing,
)
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)
from unittest import (
    mock,
)

import lmdb
import msgpack
import numpy as np
import pytest

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.lmdb import (
    prefetch,
    workers,
)
from deepmd.data.lmdb.prefetch import (
    LmdbBatchIterator,
)
from deepmd.data.lmdb.reader import (
    LmdbDataReader,
)
from deepmd.data.lmdb.sampling import (
    LmdbBatchSampler,
)

from ....cases.data.lmdb import (
    _create_lmdb,
)


@pytest.fixture
def reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[LmdbDataReader]:
    monkeypatch.setattr(prefetch, "_DECODER_LIVENESS_INTERVAL", 0.01)
    path = _create_lmdb(str(tmp_path / "pool"), nframes=12)
    with closing(LmdbDataReader(path, ["O", "H"], batch_size=4)) as data:
        yield data


def test_batch_iterator_advances_epoch_before_prefetch(reader: LmdbDataReader) -> None:
    """The prefetched successor uses the next epoch's sampler state."""
    sampler = LmdbBatchSampler(reader, shuffle=True, seed=7)
    expected = LmdbBatchSampler(reader, shuffle=True, seed=7)
    expected.set_epoch(1)
    with closing(LmdbBatchIterator(reader, sampler, num_workers=2)) as iterator:
        first = [next(iterator)["fid"] for _ in range(len(sampler))]
        second = [next(iterator)["fid"] for _ in range(len(sampler))]
        assert iterator.started
        assert first != second
        assert second == [reader.original_keys(indices) for indices in expected]


def test_restore_scalar_sampler_groups(tmp_path: Path) -> None:
    """A v1 mid-pass cursor retains its original label-group order."""
    path = _create_lmdb(str(tmp_path / "mixed.lmdb"), nframes=8)
    with lmdb.open(path) as environment, environment.begin(write=True) as txn:
        for index in range(1, 8, 2):
            key = format(index, "012d").encode()
            frame = msgpack.unpackb(txn.get(key), raw=False)
            if index % 4 == 1:
                frame["atomic_dipole"] = frame["forces"]
            del frame["forces"]
            txn.put(key, msgpack.packb(frame, use_bin_type=True))

    with closing(LmdbDataReader(path, ["O", "H"], batch_size=2)) as reader:
        reader.add_data_requirement(
            [
                DataRequirementItem("force", 3, atomic=True),
                DataRequirementItem("atomic_dipole", 3, atomic=True),
            ]
        )
        sampler = LmdbBatchSampler(reader, shuffle=False)
        with closing(LmdbBatchIterator(reader, sampler, num_workers=0)) as batches:
            state = batches.state_dict()
            assert next(batches)["fid"] == [0, 1]
            config = {
                **state["config"],
                "availability_keys": ["atomic_dipole", "force"],
            }
            batches.load_state_dict(
                {**state, "version": 1, "batch_index": 1, "config": config}
            )
            batch = next(batches)
            assert batch["fid"] == [1, 3]
            np.testing.assert_array_equal(batch["find_atom_dipole"], [1, 0])
            saved = batches.state_dict()
            assert next(batches)["fid"] == [4, 6]
            batches.load_state_dict(saved)
            assert next(batches)["fid"] == [4, 6]
            assert next(batches)["fid"] == [5, 7]
            assert next(batches)["fid"] == [0, 2]
            batches.load_state_dict(state)
            assert next(batches)["fid"] == [0, 1]


def _lost_decoder() -> mock.Mock:
    processes = {1: SimpleNamespace(exitcode=-1), 2: mock.Mock(exitcode=None)}
    return mock.Mock(_processes=processes, _result_queue=None)


def _assert_same_batch(batch: dict, expected: dict) -> None:
    assert batch.keys() == expected.keys()
    for key, value in expected.items():
        np.testing.assert_array_equal(batch[key], value, err_msg=key)


@pytest.mark.parametrize("failure", ["submit", "stalled"])
def test_lost_decoder_is_retired_for_all_iterators(
    reader: LmdbDataReader, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    """The first failure redirects both iterators to synchronous decoding."""
    pool = _lost_decoder()
    # A decoder killed mid-result may leave unresolved futures even though
    # the pool still accepts submissions.
    if failure == "submit":
        pool.submit.side_effect = BrokenProcessPool
    else:
        pool.submit.side_effect = lambda *_: Future()
    entry = prefetch._LmdbPoolEntry(executor=pool, users=0)
    plan = [[0, 1, 2, 3], [4, 5, 6, 7]]
    with (
        mock.patch.object(workers, "_LMDB_POOLS", {2: entry}),
        closing(LmdbBatchIterator(reader, plan, num_workers=2)) as first,
        closing(LmdbBatchIterator(reader, plan, num_workers=2)) as second,
    ):
        expected = reader.decode_batch(plan[0])
        _assert_same_batch(next(first), expected)
        assert "decoder process exited" in caplog.text
        assert not entry.healthy
        submissions = pool.submit.call_count
        assert submissions > 0
        _assert_same_batch(next(first), reader.decode_batch(plan[1]))
        _assert_same_batch(next(second), expected)
        assert pool.submit.call_count == submissions
        assert entry.users == 2
    assert entry.users == 0
    pool._processes[2].kill.assert_called_once_with()
    pool.shutdown.assert_called_once_with(wait=False, cancel_futures=True)


@pytest.mark.parametrize("action", ["close", "restore"])
def test_discarding_a_stalled_prefetch(
    reader: LmdbDataReader, action: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Retire an in-flight decoder when closing or restoring the reader."""
    sampler = LmdbBatchSampler(reader, seed=7)
    entry = prefetch._LmdbPoolEntry(executor=_lost_decoder(), users=1)
    with (
        mock.patch.object(workers, "_LMDB_POOLS", {}),
        closing(LmdbBatchIterator(reader, sampler, num_workers=2)) as iterator,
    ):
        state = iterator.state_dict()
        iterator._pool = entry
        running = Future()
        assert running.set_running_or_notify_cancel()
        iterator._pending = prefetch._PendingBatch([0, 1], [running])
        if action == "close":
            iterator.close()
        else:
            iterator.load_state_dict(state)
            assert iterator.state_dict() == state
        assert "decoder process exited" in caplog.text
        assert not entry.healthy
        assert iterator._pending is None


@pytest.mark.skipif(
    not hasattr(signal, "SIGKILL"), reason="SIGKILL is not available on this platform"
)
def test_killing_a_real_decoder_does_not_stop_the_run(
    reader: LmdbDataReader, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the private pool receives a signal. The next batch still arrives."""
    monkeypatch.setattr(workers, "_LMDB_POOLS", {})
    plan = [[0, 1, 2, 3], [4, 5, 6, 7]]
    with closing(LmdbBatchIterator(reader, plan, num_workers=2)) as iterator:
        next(iterator)
        process = next(iter(iterator._pool.executor._processes.values()))
        assert process.is_alive()
        os.kill(process.pid, signal.SIGKILL)
        process.join(timeout=5)
        # The pending batch may already have arrived when the worker exits.
        # Consuming its successor requires a fresh submission or local decode.
        for indices in (plan[1], plan[0]):
            _assert_same_batch(next(iterator), reader.decode_batch(indices))
        assert not iterator._pool.healthy


@pytest.mark.skipif(
    os.name != "posix" or sys.implementation.name != "cpython",
    reason="requires CPython's POSIX process-pool pipe",
)
def test_a_run_that_lost_its_pool_still_exits(tmp_path: Path) -> None:
    """Losing a decoder must not leave the interpreter unable to exit.

    A pool reading the partial result of a decoder killed mid-write is
    joined by the interpreter on the way out, so a run could complete its
    training and then hang forever instead of terminating.
    """
    # Spawned decoders re-import the main module, so the scenario has to
    # live in a file rather than be passed on the command line.
    script = tmp_path / "lose_the_pool.py"
    script.write_text(
        textwrap.dedent("""
        import os
        import struct

        from deepmd.data.lmdb.workers import (
            _acquire_lmdb_executor,
            _release_lmdb_executor,
        )


        def idle():
            return os.getpid()


        if __name__ == "__main__":
            entry = _acquire_lmdb_executor(2)
            entry.executor.submit(idle).result()
            # A frame header promising more bytes than ever arrive, which
            # is what a decoder killed mid-write leaves behind.
            os.write(
                entry.executor._result_queue._writer.fileno(),
                struct.pack("!i", 4096) + b"partial",
            )
            entry.healthy = False
            _release_lmdb_executor(2)
        """)
    )
    completed = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
