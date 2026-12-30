# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compressed embeddings retain shape and precision during export tracing."""

import torch
from torch._subclasses.fake_tensor import (
    FakeTensorMode,
)

from deepmd.execution.kernels.tabulation import (
    tabulate_points,
)


def test_fake_tabulation_preserves_embedding_shape() -> None:
    """Each input scalar produces one vector of quintic spline values."""
    with FakeTensorMode():
        table = torch.empty((6, 12), dtype=torch.float64)
        info = torch.tensor([0.0, 1.0, 2.0, 0.25, 0.5], dtype=torch.float64)
        values = torch.empty((3, 1), dtype=torch.float64)
        result = tabulate_points(
            torch.nn.ParameterList([table]), torch.nn.ParameterList([info]), values
        )
        assert result.shape == (3, 2)
        assert result.dtype == values.dtype
        assert result.device == values.device
