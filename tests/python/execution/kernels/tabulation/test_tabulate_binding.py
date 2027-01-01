# SPDX-License-Identifier: LGPL-3.0-or-later
"""The tabulation entry point preserves symbolic shapes and current grid bounds."""

import pytest
import torch
from torch._subclasses.fake_tensor import (
    FakeTensorMode,
)

from deepmd.dpmodel.nn.state.module import (
    BufferList,
)
from deepmd.execution.kernels.graph.tabulation import (
    tabulate_points,
)
from deepmd.execution.kernels.matching.registration import (
    has_op,
)
from deepmd.tensors.device import (
    default_device,
)

pytestmark = pytest.mark.usefixtures("kernel_device")


def test_fake_tabulation_preserves_embedding_shape() -> None:
    """Each input scalar produces one vector of quintic spline values."""
    with FakeTensorMode():
        table = torch.empty((6, 12), dtype=torch.float64)
        info = torch.tensor([0.0, 1.0, 2.0, 0.25, 0.5], dtype=torch.float64)
        values = torch.empty((3, 1), dtype=torch.float64)
        result = tabulate_points(BufferList([table]), BufferList([info]), values)
        assert result.shape == (3, 2)
        assert result.dtype == values.dtype
        assert result.device == values.device


@pytest.mark.cuda_ci
@pytest.mark.skipif(
    default_device().type != "cuda" or not has_op("tabulate_points", default_device()),
    reason="Requires native GPU tabulation",
)
def test_grid_updates_after_inference() -> None:
    """An in-place grid shift and a storage replacement change the active spline."""
    x = torch.tensor(
        [0.75], device=default_device(), dtype=torch.float64, requires_grad=True
    )
    # The two unit intervals have distinct values and slopes.
    coefficients = x.new_tensor(
        [[1.0, 2.0, 0.0, 0.0, 0.0, 0.0], [3.0, -1.0, 0.0, 0.0, 0.0, 0.0]]
    )
    tables = BufferList([coefficients]).eval()
    info = x.new_tensor([0.0, 2.0, 2.0, 1.0, 1.0])
    grid = BufferList([info.clone()]).eval()
    with torch.inference_mode():
        expected = tabulate_points(tables, grid, x)
        torch.testing.assert_close(expected, x.new_tensor([[2.5]]))

    def check(value: float, slope: float) -> None:
        result = tabulate_points(tables, grid, x)
        torch.testing.assert_close(result, x.new_tensor([[value]]))
        (gradient,) = torch.autograd.grad(result.sum(), x)
        torch.testing.assert_close(gradient, x.new_tensor([slope]))

    check(2.5, 2.0)
    with torch.no_grad():
        grid[0][:3].sub_(1.0)
    check(2.25, -1.0)
    # Module transfers can replace storage without bumping the version.
    bounds = torch.stack((info, grid[0].detach()))
    grid[0].data = bounds[0]
    check(2.5, 2.0)
    # Two views can share a storage and version but have different bounds.
    grid[0].data = bounds[1]
    check(2.25, -1.0)
