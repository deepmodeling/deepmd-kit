# SPDX-License-Identifier: LGPL-3.0-or-later
import torch

from deepmd.execution.exchange.local import (
    BorderPlan,
)


def self_exchange(owners: torch.Tensor, nlocal: int, nswap: int = 1) -> BorderPlan:
    """Split the same ghost rows over one or more self exchanges."""
    rows = []
    first = nlocal
    for group in owners.tensor_split(nswap):
        count = group.numel()
        rows.append((0, 0, count, count, first))
        first += count
    return BorderPlan(
        owners,
        torch.tensor(rows, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int64),
    )
