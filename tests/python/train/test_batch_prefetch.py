# SPDX-License-Identifier: LGPL-3.0-or-later
"""Retrying device staging after a speculative graph allocation fails."""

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

from deepmd.data.batch import (
    Prefetchable,
)
from deepmd.train import (
    batches,
)
from deepmd.train.batches import (
    Batch,
    BatchPrefetch,
)


class TestBatchPrefetch(unittest.TestCase):
    def test_prefetch_releases_failed_graph_before_retransfer(self) -> None:
        """Speculative allocations must be gone when the main thread retries."""
        data = Mock(spec=Prefetchable)
        coord = np.array([[0.1, 0.2, 0.3]])
        data.peek_batch.return_value = {"coord": coord.copy()}
        transfers = []
        allocated: list[weakref.ReferenceType[torch.Tensor]] = []

        def fail_graph(batch: Batch, model: torch.nn.Module) -> None:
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
            patch.object(Batch, "geometry", fail_graph),
            patch.object(batches, "to_device", transfer),
        ):
            prefetch = BatchPrefetch(data, torch.nn.Identity())
            self.addCleanup(prefetch.close)
            if gc.isenabled():
                gc.disable()
                self.addCleanup(gc.enable)
            prefetch.submit()
            batch = prefetch.take()
            self.assertIsNotNone(batch)
        data.get_batch.assert_called_once_with()
        self.assertEqual(transfers, [True, False])
        torch.testing.assert_close(batch.inputs["coord"], torch.from_numpy(coord))
        self.assertNotIn("prepared_batch", batch.inputs)
