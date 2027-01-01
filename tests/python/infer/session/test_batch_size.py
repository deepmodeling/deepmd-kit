# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import unittest
from typing import (
    Any,
)
from unittest.mock import (
    patch,
)

import array_api_strict as xp
import pytest
import torch

from deepmd.execution.runtime.batching import (
    AutoBatchSize,
    OutOfMemoryError,
)
from deepmd.tensors.device import (
    default_device,
)


class CustomizedAutoBatchSizeGPU(AutoBatchSize):
    def is_gpu_available(self) -> bool:
        return True

    def is_oom_error(self, error: Exception) -> bool:
        return isinstance(error, OutOfMemoryError)


@patch.dict(os.environ, {"DP_INFER_BATCH_SIZE": "0"})
class TestAutoBatchSize(unittest.TestCase):
    def oom(self, batch_size: int, start_index: int) -> tuple[int, Any]:
        if batch_size >= 512:
            raise OutOfMemoryError
        return batch_size, xp.zeros((batch_size, 2))

    def test_execute_oom_gpu(self) -> None:
        auto = CustomizedAutoBatchSizeGPU(256, 2.0)
        for expected in (128, 256, 0, 256, 256):
            nframes, result = auto.execute(self.oom, 1, 2)
            self.assertEqual(nframes, expected)
            if expected:
                self.assertEqual(result.shape, (expected, 2))
            else:
                self.assertIsNone(result)

    def test_cpu_and_explicit_limits(self) -> None:
        with patch.dict(os.environ, {"DP_INFER_BATCH_SIZE": "256"}):
            manual = CustomizedAutoBatchSizeGPU(999)
        cpu = AutoBatchSize(256, device=torch.device("cpu"))
        for auto in (cpu, manual):
            with self.subTest(controller=type(auto).__name__):
                for _ in range(5):
                    nframes, result = auto.execute(self.oom, 1, 2)
                    self.assertEqual(nframes, 128)
                    self.assertEqual(result.shape, (128, 2))

    def test_execute_all(self) -> None:
        frames = xp.reshape(xp.arange(22), (11, 2, 1))
        actual = AutoBatchSize(8).execute_all(xp.asarray, 11, 2, frames)
        assert actual.shape == frames.shape
        assert xp.all(actual == frames)

    def test_backoff_uses_the_attempted_frames(self) -> None:
        for natoms in (0, 2):
            with self.subTest(natoms=natoms):
                attempts = []
                data = xp.reshape(xp.arange(128), (64, 2))

                def evaluate(batch: Any) -> Any:
                    self.assertGreater(batch.shape[0], 0)
                    attempts.append(batch.shape[0])
                    if batch.shape[0] > 8:
                        raise OutOfMemoryError
                    return batch

                auto = CustomizedAutoBatchSizeGPU(1024)
                result = auto.execute_all(evaluate, 64, natoms, data)
                self.assertEqual(attempts[:4], [64, 32, 16, 8])
                self.assertEqual(result.shape, data.shape)
                assert xp.all(result == data)

    def test_single_remaining_frame_oom_is_fatal(self) -> None:
        attempts = []

        def evaluate(batch: Any) -> Any:
            attempts.append(batch.shape[0])
            raise OutOfMemoryError

        auto = CustomizedAutoBatchSizeGPU(1024)
        with self.assertRaises(OutOfMemoryError):
            auto.execute_all(evaluate, 1, 2, xp.zeros((1, 2)))
        self.assertEqual(attempts, [1])


@pytest.mark.parametrize("oom", [False, True])
def test_execute_all_dict(oom: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", "0")
    frames = xp.reshape(xp.arange(11 * 24), (11, 2, 1, 3, 4))
    attempts = []

    def predict(batch: Any) -> dict[str, Any]:
        attempts.append((int(batch[0, 0, 0, 0, 0]), batch.shape[0]))
        if oom and len(attempts) == 1:
            raise OutOfMemoryError
        return {"double": batch * 2, "offset": batch + 1}

    actual = CustomizedAutoBatchSizeGPU(8).execute_all(predict, 11, 2, frames)
    if oom:
        # Retry the same frames after reducing the batch size.
        assert attempts[:2] == [(0, 4), (0, 2)]
    else:
        assert attempts == [(0, 4), (96, 7)]
    assert actual.keys() == {"double", "offset"}
    for key, expected in (("double", frames * 2), ("offset", frames + 1)):
        assert actual[key].shape == expected.shape
        assert xp.all(actual[key] == expected)


class TestLargeFrameBatchGrowth(unittest.TestCase):
    @patch.dict(os.environ, {"DP_INFER_BATCH_SIZE": "0"})
    def test_large_frames_grow_from_successful_work(self) -> None:
        auto = CustomizedAutoBatchSizeGPU(1024)
        attempts = []

        def evaluate(nframes: int, start: int) -> tuple[int, None]:
            attempts.append(nframes)
            return nframes, None

        for natoms in (10000, 10000, 10000, 1):
            auto.execute(evaluate, 0, natoms)
        self.assertEqual(attempts, [1, 2, 4, 80000])

    def test_large_frames_do_not_expand_explicit_or_cpu_limits(self) -> None:
        for cls, device, limit in (
            (AutoBatchSize, "cpu", "0"),
            (CustomizedAutoBatchSizeGPU, "cuda", "1024"),
        ):
            with (
                self.subTest(cls=cls, limit=limit),
                patch.dict(os.environ, {"DP_INFER_BATCH_SIZE": limit}),
            ):
                auto = cls(1024, device=torch.device(device))
                for _ in range(3):
                    nframes, _ = auto.execute(lambda n, start: (n, None), 0, 10000)
                    self.assertEqual(nframes, 1)
                nframes, _ = auto.execute(lambda n, start: (n, None), 0, 1)
                self.assertEqual(nframes, 1024)

    @patch.dict(os.environ, {"DP_INFER_BATCH_SIZE": "0"})
    def test_partial_tail_does_not_shrink_learned_budget(self) -> None:
        auto = CustomizedAutoBatchSizeGPU(1024)
        for natoms in (100, 101, 200):
            nframes, _ = auto.execute(
                lambda n, start: (n, None), 0, natoms, max_nframes=2
            )
            self.assertEqual(nframes, 2)
        nframes, _ = auto.execute(lambda n, start: (n, None), 0, 1)
        self.assertEqual(nframes, 1024)


@patch.dict(os.environ, {"DP_INFER_BATCH_SIZE": "0"})
class TestBatchRecovery(unittest.TestCase):
    def setUp(self) -> None:
        self.capacity = 2
        self.attempts: list[tuple[int, int]] = []

    def evaluate(self, nframes: int, start: int) -> tuple[int, None]:
        self.attempts.append((nframes, start))
        if nframes > self.capacity:
            raise OutOfMemoryError
        return nframes, None

    def test_backoff_reuses_only_successful_work(self) -> None:
        for history in ((7,), (12, 7), (7, 12)):
            with self.subTest(history=history):
                auto = CustomizedAutoBatchSizeGPU(16)
                self.attempts.clear()
                self.capacity = 12
                for nframes in history:
                    auto.execute(self.evaluate, 0, 1, max_nframes=nframes)
                self.capacity = 7
                self.assertEqual(
                    auto.execute(self.evaluate, 0, 1, max_nframes=10), (0, None)
                )
                auto.execute(self.evaluate, 0, 1)
                self.assertEqual([n for n, _ in self.attempts], [*history, 10, 7])

    def test_capacity_drop_skips_invalidated_history(self) -> None:
        auto = CustomizedAutoBatchSizeGPU(256)
        self.capacity = 255
        for frames in range(1, 256):
            auto.execute(self.evaluate, 0, 1, max_nframes=frames)
        self.capacity = 8
        self.attempts.clear()
        for _ in range(7):
            if auto.execute(self.evaluate, 0, 1)[0]:
                break
        self.assertEqual([n for n, _ in self.attempts], [256, 255, 127, 63, 31, 15, 7])

    def test_frame_rounding_does_not_bypass_backoff(self) -> None:
        # Halving 10133 frames of 59 atoms leaves room for 5066 frames.
        # Doubling that work falls one frame short of the failed batch.
        auto = CustomizedAutoBatchSizeGPU(597856)
        self.capacity = 5066
        for _ in range(3):
            auto.execute(self.evaluate, 0, 59)
        self.assertEqual([n for n, _ in self.attempts], [10133, 5066, 5066])

    def test_failed_probes_back_off_until_capacity_recovers(self) -> None:
        auto = CustomizedAutoBatchSizeGPU(400)
        for interval in (2, 4, 8, 16, 32):
            self.assertEqual(auto.execute(self.evaluate, 0, 100), (0, None))
            self.assertEqual(self.attempts[-1], (4, 0))
            # Short inputs neither advance the interval nor confirm a probe.
            for natoms in (50, 51):
                self.assertEqual(
                    auto.execute(self.evaluate, 0, natoms, max_nframes=1), (1, None)
                )
            for _ in range(interval):
                self.assertEqual(auto.execute(self.evaluate, 0, 100), (2, None))
            self.assertEqual(
                auto.execute(self.evaluate, 0, 100, max_nframes=1), (1, None)
            )

        self.capacity = 16
        for expected in (4, 8, 16):
            self.assertEqual(auto.execute(self.evaluate, 0, 100), (expected, None))

    def test_alternating_capacity_does_not_reset_backoff(self) -> None:
        auto = CustomizedAutoBatchSizeGPU(2)
        auto.execute(self.evaluate, 0, 1)
        auto.execute(self.evaluate, 0, 1)
        for interval in (2, 4, 8):
            for _ in range(interval):
                self.assertEqual(auto.execute(self.evaluate, 0, 1), (2, None))
            self.capacity = 4
            self.assertEqual(auto.execute(self.evaluate, 0, 1), (4, None))
            self.capacity = 2
            for _ in range(2):
                self.assertEqual(auto.execute(self.evaluate, 0, 1), (0, None))
            self.assertEqual(self.attempts[-2:], [(8, 0), (4, 0)])


def test_growth_tracks_the_inference_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CUDA-capable host still runs bounded CPU batches."""
    assert AutoBatchSize().is_gpu_available() == (default_device().type == "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        "deepmd.execution.runtime.batching.default_device", lambda: torch.device("cpu")
    )
    assert not AutoBatchSize().is_gpu_available()
    assert AutoBatchSize(device=torch.device("cuda")).is_gpu_available()


def test_batch_backoff_stops_at_the_callers_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an allocation failure in the current batch warrants a retry."""
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", "8")
    batches = AutoBatchSize(device=torch.device("cpu"))

    def evaluate(frames: int, start: int) -> tuple[int, int]:
        if frames > 2:
            raise RuntimeError("forward failed") from torch.OutOfMemoryError()
        return frames, start

    assert batches.execute(evaluate, 5, 2) == (0, None)
    assert batches.execute(evaluate, 5, 2) == (2, 5)
    failure = RuntimeError("forward failed")

    def unrelated(frames: int, start: int) -> tuple[int, int]:
        raise failure

    try:
        raise torch.OutOfMemoryError
    except torch.OutOfMemoryError:
        with pytest.raises(RuntimeError) as caught:
            batches.execute(unrelated, 7, 2)
    assert caught.value is failure
    assert batches.current_batch_size == 4
