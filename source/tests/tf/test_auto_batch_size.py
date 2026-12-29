# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import unittest
from unittest.mock import (
    patch,
)

import numpy as np

from deepmd.tf.env import (
    tf,
)
from deepmd.tf.utils.batch_size import (
    AutoBatchSize,
)
from deepmd.tf.utils.errors import (
    OutOfMemoryError,
)


class TestAutoBatchSize(unittest.TestCase):
    def test_gpu_detection(self) -> None:
        with (
            patch.object(
                tf.config.experimental, "get_visible_devices", return_value=[]
            ),
            patch.object(tf.test, "is_gpu_available", return_value=False) as available,
        ):
            batch = AutoBatchSize()
            self.assertFalse(batch.is_gpu_available())
            available.return_value = True
            self.assertTrue(batch.is_gpu_available())

    @patch.dict(os.environ, {"DP_INFER_BATCH_SIZE": "256"})
    def test_execute_all(self) -> None:
        batch = AutoBatchSize(999, 2.0)
        self.assertTrue(batch.is_oom_error(OutOfMemoryError()))
        attempts = []

        def evaluate(data: np.ndarray) -> np.ndarray:
            attempts.append(len(data))
            if len(data) > 64:
                raise tf.errors.ResourceExhaustedError(None, None, "batch too large")
            return data

        data = np.arange(258).reshape(129, 2, 1)
        result = batch.execute_all(evaluate, len(data), 2, data)
        self.assertEqual(attempts, [128, 64, 64, 1])
        np.testing.assert_array_equal(result, data)
