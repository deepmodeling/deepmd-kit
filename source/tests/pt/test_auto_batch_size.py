# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import unittest
from contextlib import (
    ExitStack,
)
from unittest import (
    mock,
)

import numpy as np
import torch

from deepmd.infer.batch_size import (
    RetrySignal,
)
from deepmd.pt_expt.infer.auto_batch_size import (
    AutoBatchSize,
)
from deepmd.utils.errors import (
    OutOfMemoryError,
)


class TestCudaAdaptiveBatching(unittest.TestCase):
    def setUp(self) -> None:
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(os.environ, {"DP_INFER_BATCH_SIZE": "0"}))
        stack.enter_context(
            mock.patch("deepmd.pt_expt.runtime.env.DEVICE", torch.device("cuda:0"))
        )
        # A successful hot path must not inspect or mutate allocator state.
        for name in (
            "memory_stats_as_nested_dict",
            "memory_snapshot",
            "mem_get_info",
            "reset_peak_memory_stats",
            "set_per_process_memory_fraction",
        ):
            stack.enter_context(
                mock.patch.object(
                    torch.cuda, name, side_effect=AssertionError(f"unexpected {name}")
                )
            )
        self.empty_cache = stack.enter_context(mock.patch("torch.cuda.empty_cache"))

    def test_short_systems_reuse_atom_budget_without_calibration(self) -> None:
        auto = AutoBatchSize(1024)
        data = np.arange(16).reshape(8, 2)
        attempts = []

        def evaluate(batch: np.ndarray) -> np.ndarray:
            attempts.append(len(batch))
            return batch.copy()

        for natoms in (100, 101, 100, 101):
            result = auto.execute_all(evaluate, len(data), natoms, data)
            np.testing.assert_array_equal(result, data)
        self.assertEqual(attempts, [8, 8, 8, 8])
        self.empty_cache.assert_not_called()

    def test_fixed_workspace_does_not_trap_batch_at_one_frame(self) -> None:
        auto = AutoBatchSize(100)
        data = np.arange(128).reshape(64, 2)
        attempts = []

        def evaluate(batch: np.ndarray) -> np.ndarray:
            attempts.append(len(batch))
            # Six frames fit; one-frame extrapolation would admit only one.
            if 600 + 50 * len(batch) > 900:
                raise torch.cuda.OutOfMemoryError()
            return batch.copy()

        for _ in range(2):
            result = auto.execute_all(evaluate, len(data), 100, data)
            np.testing.assert_array_equal(result, data)
        self.assertEqual(attempts[:5], [1, 2, 4, 8, 4])
        self.assertGreater(attempts.count(4), attempts.count(8))
        self.assertEqual(self.empty_cache.call_count, attempts.count(8))

    def test_workspace_limits_growth_only_for_the_observed_batch(self) -> None:
        auto = AutoBatchSize(2)
        data = np.arange(12).reshape(-1, 1)
        attempts = []

        def evaluate(batch: np.ndarray) -> np.ndarray:
            start = int(batch[0, 0])
            attempts.append((start, len(batch)))
            if start == 0:
                auto.observe_workspace(0.8)
            if start < 4:
                auto.observe_workspace(0.1)
            if start == 4 and len(batch) > 2:
                auto.observe_workspace(0.8)
                raise torch.cuda.OutOfMemoryError()
            return batch

        result = auto.execute_all(evaluate, len(data), 1, data)
        np.testing.assert_array_equal(result, data)
        self.assertEqual(attempts, [(0, 2), (2, 2), (4, 4), (4, 2), (6, 2), (8, 4)])
        self.empty_cache.assert_called_once()

    def test_workspace_estimate_uses_the_next_whole_frame_count(self) -> None:
        # A budget of 1024 to 2048 atoms would triple a 600-atom batch.
        auto = AutoBatchSize(1024)

        def evaluate(frames: int, start: int) -> tuple[int, None]:
            auto.observe_workspace(0.30)
            return frames, None

        auto.execute(evaluate, 0, 600)
        self.assertEqual(auto.execute(evaluate, 0, 600)[0], 1)
        auto.execute(evaluate, 0, 512)
        self.assertEqual(auto.execute(evaluate, 0, 512)[0], 4)
        self.empty_cache.assert_not_called()

    def test_changed_memory_pressure_backs_off_and_reuses_the_bound(self) -> None:
        auto = AutoBatchSize(8)
        data = np.arange(128).reshape(64, 2)
        capacity = 8
        attempts = []

        def evaluate(batch: np.ndarray) -> np.ndarray:
            attempts.append(len(batch))
            if len(batch) > capacity:
                raise torch.cuda.OutOfMemoryError()
            return batch.copy()

        result = auto.execute_all(evaluate, len(data), 2, data)
        np.testing.assert_array_equal(result, data)
        capacity = 2
        attempts.clear()
        for _ in range(2):
            result = auto.execute_all(evaluate, len(data), 2, data)
            np.testing.assert_array_equal(result, data)
        first_success = attempts.index(2)
        self.assertGreaterEqual(attempts[0], 8)
        self.assertEqual(attempts[first_success - 1], 4)
        self.assertLessEqual(max(attempts[first_success:]), 4)
        self.assertGreater(attempts.count(2), attempts.count(4))

    def test_explicit_limit_keeps_oom_recovery_and_retry_mode(self) -> None:
        with mock.patch.dict(os.environ, {"DP_INFER_BATCH_SIZE": "8"}):
            auto = AutoBatchSize()
        auto.set_oom_retry_mode(True)
        data = np.arange(16).reshape(8, 2)
        attempts = []

        def evaluate(batch: np.ndarray) -> np.ndarray:
            attempts.append(len(batch))
            if len(batch) > 2:
                raise torch.cuda.OutOfMemoryError()
            return batch.copy()

        # A short preceding system must not become a permanent one-frame cap.
        auto.execute_all(evaluate, 1, 2, data[:1])
        attempts.clear()
        with self.assertRaises(RetrySignal):
            auto.execute_all(evaluate, len(data), 2, data)
        result = auto.execute_all(evaluate, len(data), 2, data)
        np.testing.assert_array_equal(result, data)
        self.assertEqual(attempts, [4, 2, 2, 2, 2])
        self.empty_cache.assert_called_once()

    def test_single_frame_oom_preserves_the_cause(self) -> None:
        oom = torch.cuda.OutOfMemoryError()
        with self.assertRaises(OutOfMemoryError) as caught:
            AutoBatchSize().execute_all(
                mock.Mock(side_effect=oom), 1, 2, np.ones((1, 2))
            )
        self.assertIs(caught.exception.__cause__, oom)
        self.empty_cache.assert_called_once()

    def test_cuda_allocation_failures_clear_the_cache_once(self) -> None:
        auto = AutoBatchSize()
        wrapped = RuntimeError(
            "run_func_(...) API call failed at model_container_runner.cpp"
        )
        wrapped.__cause__ = torch.cuda.OutOfMemoryError()
        contextual = RuntimeError("inference failed")
        contextual.__context__ = torch.cuda.OutOfMemoryError()
        empty = RuntimeError()
        empty.__cause__ = RuntimeError("CUDA driver error: out of memory")
        for error in (
            RuntimeError("CUDA out of memory. Tried to allocate 16.00 MiB."),
            RuntimeError(
                "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling "
                "cublasCreate(handle)"
            ),
            RuntimeError("cusolver error: CUSOLVER_STATUS_ALLOC_FAILED"),
            contextual,
            empty,
            wrapped,
        ):
            with self.subTest(error=error):
                self.empty_cache.reset_mock()
                self.assertTrue(auto.is_oom_error(error))
                self.empty_cache.assert_called_once()

    def test_unrelated_errors_propagate_without_retry(self) -> None:
        data = np.ones((8, 2))
        invalid = ValueError("invalid condition")
        invalid.__context__ = torch.cuda.OutOfMemoryError()
        for error in (
            invalid,
            RuntimeError("invalid model input"),
            RuntimeError(
                "run_func_(...) API call failed at model_container_runner.cpp"
            ),
            RuntimeError("cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR"),
        ):
            with self.subTest(error=error):
                self.empty_cache.reset_mock()
                evaluate = mock.Mock(side_effect=error)
                with self.assertRaises(type(error)) as caught:
                    AutoBatchSize().execute_all(evaluate, len(data), 2, data)
                self.assertIs(caught.exception, error)
                evaluate.assert_called_once()
                self.empty_cache.assert_not_called()

    def test_caller_oom_does_not_mask_batch_error(self) -> None:
        data = np.ones((4, 2))
        invalid = RuntimeError("invalid layout")
        attempts = []

        def evaluate(batch: np.ndarray) -> np.ndarray:
            attempts.append(len(batch))
            if len(batch) > 1:
                raise invalid
            return batch

        try:
            raise torch.cuda.OutOfMemoryError()
        except torch.cuda.OutOfMemoryError as outer:
            with self.assertRaises(RuntimeError) as caught:
                AutoBatchSize().execute_all(evaluate, len(data), 2, data)
            self.assertIs(caught.exception, invalid)
            self.assertIs(invalid.__context__, outer)
        self.assertEqual(attempts, [4])
        self.empty_cache.assert_not_called()


class TestAutoBatchSize(unittest.TestCase):
    def test_execute_all(self) -> None:
        dd0 = np.zeros((10000, 2, 1, 3, 4))
        dd1 = np.ones((10000, 2, 1, 3, 4))
        auto_batch_size = AutoBatchSize(256, 2.0)

        def func(dd1):
            return np.zeros_like(dd1), np.ones_like(dd1)

        dd2 = auto_batch_size.execute_all(func, 10000, 2, dd1)
        np.testing.assert_equal(dd0, dd2[0])
        np.testing.assert_equal(dd1, dd2[1])

    def test_execute_all_dict(self) -> None:
        dd0 = np.zeros((10000, 2, 1, 3, 4))
        dd1 = np.ones((10000, 2, 1, 3, 4))
        auto_batch_size = AutoBatchSize(256, 2.0)

        def func(dd1):
            return {
                "foo": np.zeros_like(dd1),
                "bar": np.ones_like(dd1),
            }

        dd2 = auto_batch_size.execute_all(func, 10000, 2, dd1)
        np.testing.assert_equal(dd0, dd2["foo"])
        np.testing.assert_equal(dd1, dd2["bar"])
