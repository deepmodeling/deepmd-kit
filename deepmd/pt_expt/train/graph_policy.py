# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device policy for optional whole-step graph replay."""

from collections.abc import (
    Callable,
    Iterator,
)
from contextlib import (
    contextmanager,
)
from datetime import (
    timedelta,
)
from functools import (
    partial,
)
from typing import (
    Any,
    Protocol,
)

import torch.distributed as dist

from deepmd.pt_expt.model.batch_graph import (
    BatchGraph,
)
from deepmd.pt_expt.train.batches import (
    Batch,
)


class GraphPolicy(Protocol):
    """Keep device capture details out of the generic training loop."""

    def precompile(self, batch: Batch, rate: float) -> None:
        """Warm the local computation before the first gradient reduction."""
        ...

    def step(
        self,
        batch: Batch,
        geometry: BatchGraph | None,
        rate: float,
        *,
        prefetch: Callable[[], None] | None = None,
    ) -> tuple:
        """Replay an eligible batch or run the unpadded step."""
        ...

    def close(self) -> None:
        """Release captured resources before distributed shutdown."""
        ...


@contextmanager
def prepare_graph_policy(
    trainer: Any, enabled: bool
) -> Iterator[Callable[[dict], GraphPolicy] | None]:
    """Create DDP on the capture stream, then bind the completed wrapper."""
    if enabled:
        from deepmd.pt_expt.train.cuda_graph import (
            CudaGraphStep,
            graph_stream,
            training_stream,
        )

        stream = graph_stream(trainer)
        if stream is not None:
            with training_stream(stream):
                yield partial(CudaGraphStep, trainer, stream)
            return
    yield None


def wait_for_compilation(
    world_size: int, *, timeout: timedelta = timedelta(hours=1)
) -> None:
    """Allow a long local compile without waiting forever for a failed rank."""
    store = dist.distributed_c10d._get_default_store()
    key = "deepmd/precompile_ready"
    ready = int(store.add(key, 1))
    # The last arrival may join the next round before its peers wake up.
    round_id, position = divmod(ready - 1, world_size)
    done = f"{key}/{round_id}"
    if position == world_size - 1:
        # All ranks have left the previous wait. Bound store usage even
        # when large batches execute without capture for the whole run.
        if round_id:
            store.delete_key(f"{key}/{round_id - 1}")
        store.set(done, "1")
    else:
        store.wait([done], timeout)
