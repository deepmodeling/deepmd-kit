# SPDX-License-Identifier: LGPL-3.0-or-later
"""Feature gathering for RepFlow on short aligned CUDA rows."""

import torch


def gather_features(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather rows from a two-dimensional feature matrix."""
    # On large CUDA gathers of short aligned rows, indexing the transposed
    # view parallelizes over indices as well as channels. The reverse
    # scatter has a higher fixed cost for small inputs and wide rows.
    if (
        values.is_cuda
        and isinstance(indices.shape[0], int)
        and indices.shape[0] >= 262144
        and values.shape[1] <= 32
        and values.shape[1] * values.element_size() % 16 == 0
        and values.is_contiguous()
    ):
        return values.mT.index_select(1, indices).mT
    return values.index_select(0, indices)
