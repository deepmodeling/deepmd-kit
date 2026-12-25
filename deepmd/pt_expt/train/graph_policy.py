# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device policy for optional whole-step graph replay."""

from collections.abc import (
    Callable,
)
from typing import (
    Any,
    Protocol,
)


class GraphPolicy(Protocol):
    """Keep device capture details out of the generic training loop."""

    def distribute(self, distribute: Callable[[], None]) -> None:
        """Construct distributed wrappers on the policy's execution stream."""
        ...

    def finalize(self) -> bool:
        """Bind the policy after model compilation; return whether it is active."""
        ...

    def precompile(self, inputs: dict, labels: dict, rate: float) -> None:
        """Warm the local computation before the first gradient reduction."""
        ...

    def step(
        self,
        inputs: dict,
        labels: dict,
        rate: float,
        eager: Callable[[], tuple],
    ) -> tuple:
        """Replay an eligible batch or run the supplied ordinary training step."""
        ...

    def close(self) -> None:
        """Release captured resources before distributed shutdown."""
        ...


def make_graph_policy(trainer: Any, enabled: bool) -> GraphPolicy | None:
    """Select a device policy without importing it on the default path."""
    if not enabled:
        return None
    from deepmd.pt_expt.train.cuda_graph import (
        CudaGraphPolicy,
    )

    return CudaGraphPolicy.create(trainer)
