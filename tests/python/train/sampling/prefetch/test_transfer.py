# SPDX-License-Identifier: LGPL-3.0-or-later
"""Consuming deferred and failed device staging requests."""

import gc
import unittest
import weakref
from contextlib import (
    nullcontext,
)
from typing import (
    Any,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import torch

from deepmd.train.sampling.delivery import prefetch as batches
from deepmd.train.sampling.delivery.batch import (
    Batch,
    Prefetchable,
)
from deepmd.train.sampling.delivery.prefetch import (
    BatchPrefetch,
)


class TestBatchPrefetch(unittest.TestCase):
    def test_prefetch_releases_failed_graph_before_retransfer(self) -> None:
        """Speculative allocations must be gone when the main thread retries."""
        data = Mock(spec=Prefetchable)
        coords = np.array([[[0.1, 0.2, 0.3]], [[1.0, 2.0, 3.0]]])
        data.peek_batch.side_effect = ({"coord": coord.copy()} for coord in coords)
        validate = Mock()
        transfers = []
        allocated: list[weakref.ReferenceType[torch.Tensor]] = []

        def fail_graph(batch: Batch, evaluate: Mock) -> None:
            allocated.append(weakref.ref(batch.inputs["coord"]))
            raise torch.cuda.OutOfMemoryError("graph allocation failed")

        def transfer(raw: dict[str, Any], *, asynchronous: bool = False) -> Batch:
            transfers.append(asynchronous)
            if not asynchronous:
                self.assertEqual(len(allocated), 1)
                self.assertIsNone(allocated[0]())
            return Batch({"coord": torch.from_numpy(raw["coord"])}, {})

        with (
            patch.object(torch.cuda, "Stream"),
            patch.object(torch.cuda, "Event"),
            patch.object(torch.cuda, "current_stream"),
            patch.object(torch.cuda, "device", return_value=nullcontext()),
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(batches._BatchPlanner, "can_stage", side_effect=[True, False]),
            patch.object(Batch, "geometry", fail_graph),
            patch.object(batches, "to_device", transfer),
        ):
            evaluate = Mock(model=torch.nn.Identity())
            prefetch = BatchPrefetch(data, evaluate, validate_batch=validate)
            self.addCleanup(prefetch.close)
            if gc.isenabled():
                gc.disable()
                self.addCleanup(gc.enable)
            for coord in coords:
                prefetch.submit()
                batch = prefetch.take()
                self.assertIsNotNone(batch)
                torch.testing.assert_close(
                    batch.inputs["coord"], torch.from_numpy(coord)
                )
                self.assertNotIn("prepared_batch", batch.inputs)
        self.assertEqual(validate.call_count, 2)
        self.assertEqual(data.get_batch.call_count, 2)
        self.assertEqual(transfers, [True, False, False])
