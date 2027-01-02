# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import unittest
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
from unittest.mock import (
    patch,
)

import numpy as np
import pytest

from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.train.sampling.delivery.batch import (
    next_training_batch,
)
from deepmd.train.sampling.lmdb import (
    prefetch,
    workers,
)
from deepmd.train.sampling.lmdb.plan import (
    LmdbBatchSampler,
    LmdbDataReader,
)
from deepmd.train.sampling.lmdb.prefetch import (
    LmdbBatchIterator,
)
from deepmd.train.sampling.lmdb.stream import (
    LmdbDataSystem,
)
from tests.cases.sources.lmdb import (
    _create_lmdb,
    training_array,
    training_frame,
    write_mixed_lmdb,
    write_training_lmdb,
)


@pytest.fixture
def reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[LmdbDataReader]:
    monkeypatch.setattr(prefetch, "_DECODER_LIVENESS_INTERVAL", 0.01)
    path = _create_lmdb(str(tmp_path / "pool"), nframes=12)
    with closing(LmdbDataReader(path, ["O", "H"], batch_size=4)) as data:
        yield data


def _lost_decoder() -> mock.Mock:
    processes = {1: SimpleNamespace(exitcode=-1), 2: mock.Mock(exitcode=None)}
    return mock.Mock(_processes=processes, _result_queue=None)


def _assert_same_batch(batch: dict, expected: dict) -> None:
    assert batch.keys() == expected.keys()
    for key, value in expected.items():
        np.testing.assert_array_equal(batch[key], value, err_msg=key)


@pytest.mark.cpu_ci
def test_batch_iterator_advances_epoch_before_prefetch(reader: LmdbDataReader) -> None:
    """The prefetched successor uses the next epoch's sampler state."""
    sampler = LmdbBatchSampler(reader, shuffle=True, seed=7)
    expected = LmdbBatchSampler(reader, shuffle=True, seed=7)
    expected.set_epoch(1)
    with closing(LmdbBatchIterator(reader, sampler, num_workers=2)) as iterator:
        first = [next(iterator)["fid"] for _ in range(len(sampler))]
        with (
            mock.patch.object(reader, "decode_batch", side_effect=AssertionError),
            mock.patch.object(iterator, "_offer", side_effect=AssertionError),
        ):
            assert iterator.peek() is not None
        second = [next(iterator)["fid"] for _ in range(len(sampler))]
        assert first != second
        assert second == [reader.original_keys(indices) for indices in expected]


@pytest.mark.cpu_ci
def test_decoder_reopens_replaced_source(
    reader: LmdbDataReader, tmp_path: Path
) -> None:
    """A shared pool survives replacement of a second database at the same path."""
    source = tmp_path / "source"
    # Both snapshots must reach the same worker, even on a busy host.
    with (
        workers._create_lmdb_executor(1) as pool,
        mock.patch.object(
            workers, "_create_lmdb_executor", return_value=pool
        ) as create,
        closing(LmdbBatchIterator(reader, LmdbBatchSampler(reader), 2)) as shared,
    ):
        next(shared)
        for size in (6, 9):
            _create_lmdb(str(source), nframes=8, natoms=size)
            with (
                closing(LmdbDataReader(str(source), ["O", "H"], batch_size=4)) as data,
                closing(LmdbBatchIterator(data, LmdbBatchSampler(data), 2)) as batches,
                mock.patch.object(data, "decode_batch", side_effect=AssertionError),
            ):
                for _ in range(2):
                    assert next(batches)["coord"].shape == (4, size, 3)
            if size == 6:
                source.rename(tmp_path / "previous")
        create.assert_called_once_with(2)


@pytest.mark.cpu_ci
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
    plan = LmdbBatchSampler(reader, shuffle=False)
    with (
        mock.patch.object(workers, "_LMDB_POOLS", {2: entry}),
        closing(LmdbBatchIterator(reader, plan, num_workers=2)) as first,
        closing(LmdbBatchIterator(reader, plan, num_workers=2)) as second,
    ):
        expected = reader.decode_batch([0, 1, 2, 3])
        _assert_same_batch(next(first), expected)
        assert "decoder process exited" in caplog.text
        assert not entry.healthy
        submissions = pool.submit.call_count
        assert submissions > 0
        _assert_same_batch(next(first), reader.decode_batch([4, 5, 6, 7]))
        _assert_same_batch(next(second), expected)
        assert pool.submit.call_count == submissions
        assert entry.users == 2
    assert entry.users == 0
    pool._processes[2].kill.assert_called_once_with()
    pool.shutdown.assert_called_once_with(wait=False, cancel_futures=True)


@pytest.mark.cpu_ci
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
        iterator._futures = [running]
        if action == "close":
            iterator.close()
        else:
            iterator.load_state_dict(state)
            assert iterator.state_dict() == state
        assert "decoder process exited" in caplog.text
        assert not entry.healthy
        assert iterator._futures is None


@pytest.mark.cpu_ci
@pytest.mark.skipif(
    not hasattr(signal, "SIGKILL"), reason="SIGKILL is not available on this platform"
)
def test_killing_a_real_decoder_does_not_stop_the_run(
    reader: LmdbDataReader, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the private pool receives a signal. The next batch still arrives."""
    monkeypatch.setattr(workers, "_LMDB_POOLS", {})
    plan = LmdbBatchSampler(reader, shuffle=False)
    with closing(LmdbBatchIterator(reader, plan, num_workers=2)) as iterator:
        next(iterator)
        process = next(iter(iterator._pool.executor._processes.values()))
        assert process.is_alive()
        os.kill(process.pid, signal.SIGKILL)
        process.join(timeout=5)
        # The pending batch may already have arrived when the worker exits.
        # Consuming its successor requires a fresh submission or local decode.
        for indices in ([4, 5, 6, 7], [8, 9, 10, 11]):
            _assert_same_batch(next(iterator), reader.decode_batch(indices))
        assert not iterator._pool.healthy


@pytest.mark.cpu_ci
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

        from deepmd.train.sampling.lmdb.workers import (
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


@pytest.mark.cpu_ci
def test_lmdb_num_workers_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "12")
    assert workers.get_lmdb_num_workers() == 12


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    ("name", "configured", "reason"),
    [
        ("DP_LMDB_NUM_WORKERS", "many", "must be a non-negative integer"),
        ("DP_LMDB_NUM_WORKERS", "-1", "must be non-negative"),
        ("LOCAL_WORLD_SIZE", "many", "positive integer"),
        ("LOCAL_WORLD_SIZE", "0", "must be positive"),
    ],
)
def test_lmdb_num_workers_rejects_invalid_settings(
    monkeypatch: pytest.MonkeyPatch, name: str, configured: str, reason: str
) -> None:
    monkeypatch.delenv("DP_LMDB_NUM_WORKERS", raising=False)
    monkeypatch.setenv(name, configured)
    with pytest.raises(ValueError, match=reason):
        workers.get_lmdb_num_workers()


@pytest.mark.cpu_ci
def test_lmdb_num_workers_falls_back_without_affinity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DP_LMDB_NUM_WORKERS", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delattr(workers.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(workers.os, "cpu_count", lambda: 12)
    assert workers.get_lmdb_num_workers() == 12


@pytest.mark.cpu_ci
def test_lmdb_num_workers_partitions_node_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DP_LMDB_NUM_WORKERS", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setattr(
        workers.os,
        "sched_getaffinity",
        lambda _pid: set(range(80)),
        raising=False,
    )
    assert workers.get_lmdb_num_workers() == 16


@pytest.mark.cpu_ci
class TestLmdbTrainingData(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = self.enterContext(tempfile.TemporaryDirectory())
        self.lmdb_path = os.path.join(self.tmpdir, "test.lmdb")

    def test_parallel_prefetch_matches_serial_order(self) -> None:
        """Worker processes preserve sampler order and values across epochs."""
        write_training_lmdb(self.lmdb_path, nframes=8, natoms=256)
        readers = []
        for worker_count in (0, 2):
            reader = LmdbDataSystem(
                self.lmdb_path,
                ["O", "H"],
                batch_size=2,
                seed=7,
                num_workers=worker_count,
            )
            self.addCleanup(reader.close)
            readers.append(reader)
        serial, parallel = readers
        for _ in range(6):
            expected = serial.get_batch()
            actual = parallel.get_batch()
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in expected.items():
                np.testing.assert_array_equal(actual[key], value, err_msg=key)
            for key in ("natoms", "real_natoms_vec"):
                self.assertEqual(actual[key].dtype, np.int64)
                np.testing.assert_array_equal(actual[key][:, 0], 256)
            self.assertFalse(
                np.shares_memory(actual["natoms"], actual["real_natoms_vec"])
            )
            pending = parallel._batch_iterator._futures
            self.assertIsNotNone(pending)
            self.assertLessEqual(len(pending), 2)
        with self.assertRaisesRegex(RuntimeError, "before reading"):
            parallel.add_data_requirements([DataRequirementItem("late_label", 1)])

    def test_ragged_filter_uses_the_consumed_pass_length(self) -> None:
        """Prefetching a shorter pass cannot hide the last acceptable frame."""
        sizes = [6] * 4 + [9] * 4 + [12] * 2
        frames = []
        for index, natoms in enumerate(sizes):
            frame = training_frame(natoms, index)
            coord = np.zeros((natoms, 3))
            if index == 3:
                coord[:, 0] = np.arange(natoms)
            frame["coords"] = training_array(coord)
            frame["cells"] = training_array(20.0 * np.eye(3))
            frames.append(frame)
        write_mixed_lmdb(self.lmdb_path, sizes, frames)
        for worker_count in (0, 2):
            with self.subTest(num_workers=worker_count):
                data = LmdbDataSystem(
                    self.lmdb_path,
                    ["O", "H"],
                    "mix:24",
                    seed=1,
                    num_workers=worker_count,
                )
                self.addCleanup(data.close)
                data.use_ragged_batches(True)
                data.add_data_requirements(
                    [
                        DataRequirementItem(
                            "pair_margin", 1, default=0.5, source_policy="derived"
                        )
                    ]
                )
                # The two shuffles pack five and four batches. Frame 3 is
                # the only valid frame and comes last in the first pass.
                self.assertEqual(data.get_batch_pass_length(), 5)
                with patch.object(data, "get_batch", wraps=data.get_batch) as read:
                    batch = next_training_batch(data, filter_enabled=True)
                self.assertEqual(read.call_count, 5)
                self.assertIsInstance(batch["pair_margin"], np.ndarray)
                self.assertEqual(batch["pair_margin"].size, 1)
                self.assertGreaterEqual(batch["pair_margin"].item(), 1.0)
                np.testing.assert_array_equal(batch["coord"][:, 0], np.arange(6))
                self.assertEqual(data.get_batch_pass_length(), 5)
                data.get_batch()
                self.assertEqual(data.get_batch_pass_length(), 4)
