# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4C device requirements, operator observations and numerical comparisons."""

from collections.abc import (
    Callable,
    Iterator,
)
from contextlib import (
    contextmanager,
)
from typing import (
    Any,
)
from unittest.mock import (
    patch,
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.kernels.device.nv.readout.dpa4c import (
    op_available,
)
from deepmd.execution.kernels.dpa4c.availability import (
    cuda_shape_available,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
    is_nvidia,
)

_CPU = pytest.mark.skipif(
    backend_device_type() != "cpu" or not op_available(),
    reason="the CPU backend and the compiled DPA4C CPU operator are required",
)

_GPU = pytest.mark.skipif(
    not is_nvidia(backend_device_type()) or not op_available(),
    reason="CUDA and the compiled DPA4C operator are required",
)

_CPU_MARKS = (pytest.mark.native_cpu_ci, _CPU)

_GPU_MARKS = (pytest.mark.cuda_ci, _GPU)


def _require_cuda_shape(descriptor: DescrptDPA4C) -> None:
    """Skip tests whose descriptor shape is omitted when DEEPMD_ENABLE_DPA4_ALL_SHAPES=OFF."""
    if not cuda_shape_available(descriptor):
        pytest.skip("requires a build with DEEPMD_ENABLE_DPA4_ALL_SHAPES=ON")


def _contact_zones(
    descriptor: DescrptDPA4C,
    graph: NeighborGraph,
    atype: torch.Tensor,
) -> tuple[int, int, int]:
    """Count the valid edges frozen, in transition and beyond the data edge.

    Returns
    -------
    tuple[int, int, int]
        The number of valid edges at or below ``a e``, between ``a e`` and
        ``e``, and at or beyond ``e``, for the data edge ``e`` of each pair.
    """
    source, destination = graph.edge_index[0], graph.edge_index[1]
    distance = graph.edge_vec.norm(dim=-1)
    edge = descriptor.contact_clamp.edges.to(distance.dtype)[
        atype[destination], atype[source]
    ]
    valid = graph.edge_mask
    frozen = (distance <= descriptor.contact_clamp.inner * edge) & valid
    plain = (distance >= edge) & valid
    transition = valid & ~frozen & ~plain
    return int(frozen.sum()), int(transition.sum()), int(plain.sum())


@contextmanager
def _compressed_call() -> Iterator[None]:
    """Verify dispatch directly, even if the portable result agrees bit for bit."""
    operator = torch.ops.deepmd.dpa4c_graph_compress
    with patch.object(torch.ops.deepmd, "dpa4c_graph_compress", wraps=operator) as call:
        yield
    call.assert_called_once()
    assert call.call_args.args[0].is_cuda


def _assert_close_at_scale(
    actual: torch.Tensor, expected: torch.Tensor, atol: float, rtol: float
) -> None:
    """Assert that ``actual`` matches ``expected`` at tolerances stated for unit scale.

    The rounding of an fp32 sum follows the magnitude of its terms, not that of
    its result, and the terms of a component that cancels to a small value can
    be as large as the largest components of the output. The absolute
    tolerance ``atol`` is therefore stated for an output whose largest
    magnitude is one, and scales with the largest magnitude of ``expected``
    beyond it.
    """
    scale = max(expected.abs().max().item(), 1.0) if expected.numel() else 1.0
    torch.testing.assert_close(actual, expected, atol=atol * scale, rtol=rtol)


def _cuda_kernel_names(call: Callable[[], Any]) -> list[str]:
    """Return all names in a CUDA trace, preserving duplicate launches."""
    from torch.profiler import (
        ProfilerActivity,
        profile,
    )

    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        call()
        torch.cuda.synchronize()
    names = [
        event.name
        for event in trace.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    assert names, "the profiler recorded no CUDA kernel"
    return names
