# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select compressed DPA4C operators for graph evaluation."""

from __future__ import (
    annotations,
)

from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
        DescrptDPA4C,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )


def bind_descriptor(descriptor: DescrptDPA4C) -> Callable:
    """Select the graph operator without changing the shared descriptor."""
    from deepmd.execution.kernels.dpa4c.descriptor import (
        dpa4c_graph_compress,
    )
    from deepmd.execution.runtime.precision import (
        _autocast_dtype,
    )

    def evaluate(layer: DescrptDPA4C, *args: Any, **kwargs: Any) -> Any:
        return layer.call_graph(
            *args,
            **kwargs,
            compressed_graph=dpa4c_graph_compress,
            edge_dtype=_autocast_dtype(layer.training),
        )

    return evaluate


def resolve_fused_energy_force(
    descriptor: DescrptDPA4C,
    fitting: Any,
    graph: NeighborGraph,
    pair_potential: Any | None = None,
) -> Callable[..., tuple[torch.Tensor, ...]] | None:
    """Bind the compressed operator before preparing atomic masks and biases.

    The operator needs both CSR views, a supported fitting layout and,
    when bridged, a float32 pair table. Returning ``None`` leaves the
    entire graph to autograd.
    """
    if (
        descriptor.training
        or not descriptor.compress
        or bool(descriptor.exclude_types)
        or (
            pair_potential is not None
            and (
                pair_potential.precision != "float32"
                or pair_potential.pair_table.dtype != torch.float32
            )
        )
        or graph.destination_order is None
        or graph.destination_row_ptr is None
        or graph.source_order is None
        or graph.source_row_ptr is None
    ):
        return None
    from deepmd.execution.kernels.dpa4c.availability import (
        ef_op_available,
    )
    from deepmd.execution.kernels.dpa4c.descriptor import (
        descriptor_supported,
        single_reduction,
    )
    from deepmd.execution.kernels.dpa4c.readout import (
        dpa4c_graph_compress_energy_force,
    )
    from deepmd.execution.kernels.readout.fitting import (
        FittingLayout,
        fitting_layout,
    )

    if (
        not ef_op_available(descriptor.spin is not None)
        or not single_reduction(descriptor)
        or not descriptor_supported(descriptor)
        or not isinstance(layout := fitting_layout(fitting, gated=False), FittingLayout)
    ):
        return None
    return partial(dpa4c_graph_compress_energy_force, descriptor, layout.pack())
