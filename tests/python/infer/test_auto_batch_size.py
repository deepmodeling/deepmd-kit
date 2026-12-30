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

from deepmd.execution.runtime.budget import (
    AutoBatchSize,
    RetrySignal,
)
from deepmd.utils.errors import (
    OutOfMemoryError,
)


class CustomizedAutoBatchSizeCPU(AutoBatchSize):
    def is_gpu_available(self) -> bool:
        return False

    def is_oom_error(self, e: Exception) -> bool:
        return isinstance(e, OutOfMemoryError)


class CustomizedAutoBatchSizeGPU(AutoBatchSize):
    def is_gpu_available(self) -> bool:
        return True

    def is_oom_error(self, e: Exception) -> bool:
        return isinstance(e, OutOfMemoryError)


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

    def test_retry_preserves_the_failure_and_reduces_capacity(self) -> None:
        error = OutOfMemoryError("oom")

        def exhaust(frames: int, start: int) -> tuple[int, None]:
            raise error

        auto = CustomizedAutoBatchSizeGPU(256)
        auto.set_oom_retry_mode(True)
        with self.assertRaises(RetrySignal) as failure:
            auto.execute(exhaust, 0, 1)
        self.assertIs(failure.exception.__cause__, error)
        self.assertEqual(auto.current_batch_size, 128)
        auto.set_oom_retry_mode(False)
        self.assertEqual(auto.execute(exhaust, 0, 1), (0, None))
        self.assertEqual(auto.current_batch_size, 64)

    def test_cpu_and_explicit_limits(self) -> None:
        with patch.dict(os.environ, {"DP_INFER_BATCH_SIZE": "256"}):
            manual = CustomizedAutoBatchSizeGPU(999)
        for auto in (CustomizedAutoBatchSizeCPU(256), manual):
            with self.subTest(controller=type(auto).__name__):
                for _ in range(5):
                    nframes, result = auto.execute(self.oom, 1, 2)
                    self.assertEqual(nframes, 128)
                    self.assertEqual(result.shape, (128, 2))

    def test_execute_all(self) -> None:
        dd1 = xp.zeros((10000, 2, 1))
        auto_batch_size = CustomizedAutoBatchSizeGPU(256, 2.0)
        dd2 = auto_batch_size.execute_all(xp.asarray, 10000, 2, dd1)
        assert xp.all(dd1 == dd2)

    def test_execute_all_dict(self) -> None:
        dd0 = xp.zeros((10000, 2, 1, 3, 4))
        dd1 = xp.ones((10000, 2, 1, 3, 4))
        auto_batch_size = CustomizedAutoBatchSizeGPU(256, 2.0)

        def func(dd1):
            return {
                "foo": xp.zeros_like(dd1),
                "bar": xp.ones_like(dd1),
            }

        dd2 = auto_batch_size.execute_all(func, 10000, 2, dd1)
        assert xp.all(dd0 == dd2["foo"])
        assert xp.all(dd1 == dd2["bar"])

    def test_execute_all_dict_oom(self) -> None:
        # to reproduce #4036 when commenting "if n_batch == 0: continue"
        dd0 = xp.zeros((10, 2, 1, 3, 4))
        dd1 = xp.ones((10, 2, 1, 3, 4))
        auto_batch_size = CustomizedAutoBatchSizeGPU(4, 2.0)

        def func(dd1):
            if dd1.shape[0] >= 2:
                raise OutOfMemoryError
            return {
                "foo": xp.zeros_like(dd1),
                "bar": xp.ones_like(dd1),
            }

        dd2 = auto_batch_size.execute_all(func, 10, 2, dd1)
        assert xp.all(dd0 == dd2["foo"])
        assert xp.all(dd1 == dd2["bar"])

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
        for cls, limit in (
            (CustomizedAutoBatchSizeCPU, "0"),
            (CustomizedAutoBatchSizeGPU, "1024"),
        ):
            with (
                self.subTest(cls=cls, limit=limit),
                patch.dict(os.environ, {"DP_INFER_BATCH_SIZE": limit}),
            ):
                auto = cls(1024)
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

    def test_retry_mode_defers_probes_until_the_whole_pass_succeeds(self) -> None:
        auto = CustomizedAutoBatchSizeGPU(2)
        data = xp.reshape(xp.arange(41), (41, 1))

        def evaluate(batch: Any) -> Any:
            self.evaluate(batch.shape[0], int(batch[0, 0]))
            return batch

        def run_pass() -> Any:
            auto.set_oom_retry_mode(True)
            try:
                return auto.execute_all(evaluate, data.shape[0], 1, data)
            finally:
                auto.set_oom_retry_mode(False)

        for capacity, failed_pass in (
            (2, [(2, 0), (4, 2)]),
            (2, [(4, 0)]),
            (8, [(4, 0), (8, 4), (16, 12)]),
        ):
            self.capacity = capacity
            with self.assertRaises(RetrySignal):
                run_pass()
            self.assertEqual(self.attempts, failed_pass)
            self.attempts.clear()
            result = run_pass()
            self.assertEqual(self.attempts[0], (capacity, 0))
            self.assertEqual(self.attempts[-1], (1, 40))
            self.assertEqual(result.shape, data.shape)
            assert xp.all(result == data)
            self.attempts.clear()

    def test_failed_concatenation_does_not_schedule_a_probe(self) -> None:
        auto = CustomizedAutoBatchSizeGPU(4)
        auto.execute(self.evaluate, 0, 1)
        auto.set_oom_retry_mode(True)
        with self.assertRaisesRegex(RuntimeError, "Unexpected result type"):
            auto.execute_all(lambda batch: object(), 41, 1, xp.ones((41, 2)))
        auto.execute_all(lambda batch: batch, 1, 1, xp.ones((1, 2)))
        self.assertEqual(auto.execute(self.evaluate, 0, 1), (2, None))


def test_growth_tracks_the_inference_device(monkeypatch: Any) -> None:
    """A CUDA-capable host still runs bounded CPU batches."""
    import torch

    from deepmd.execution.runtime import (
        env,
    )
    from deepmd.execution.runtime.batch_size import AutoBatchSize as TorchBatchSize

    assert TorchBatchSize().is_gpu_available() == (env.DEVICE.type == "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    assert not TorchBatchSize().is_gpu_available()
    assert TorchBatchSize(device=torch.device("cuda")).is_gpu_available()
