# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact fitting route keys and per-device measurements."""

from __future__ import (
    annotations,
)

import dataclasses
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.execution.runtime.cache import (
    BoundedCache,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.execution.kernels.matching.compact import (
        CanonicalRoute,
    )
    from deepmd.execution.kernels.readout.fitting import (
        FittingLayout,
    )

#: Untiled operators reuse the final interval beyond the largest measured run.
MAX_RUN_NODES = 131_072
#: Upper bound on the number of atom types in synthetic systems.
SYNTHETIC_TYPES = 3


@dataclasses.dataclass(frozen=True)
class _Workload:
    """Measurement shared by the fitting networks of a compact route.

    A block preparation function identifies the surrounding operator and
    acts only on the benchmark copy. An independent head uses ``None``.
    """

    device: torch.device
    fingerprint: tuple[int, ...]
    largest: int
    prepare_block: Callable[[Any], Callable[..., Any]] | None
    types: int
    cutoff: float
    spin: bool
    pair: bool


_ROUTE_TABLES: BoundedCache[tuple[_Workload, tuple], tuple[int, ...]] = BoundedCache()
# Tracing reads the fingerprint recorded by the tuner without querying CUDA.
_FINGERPRINTS: dict[int, tuple[int, ...]] = {}


def network_key(fitting: Any) -> tuple | None:
    """Return the key of a fitting network in the route tables.

    Parameters
    ----------
    fitting : Any
        The fitting network: an energy fitting or the charge network
        of a long-range module.

    Returns
    -------
    tuple or None
        Input width, hidden widths, identity residuals and activation code, or
        ``None`` for a network the fused operator cannot evaluate.
    """
    from deepmd.execution.kernels.readout.fitting import (
        fitting_layout,
    )

    layout = fitting_layout(fitting)
    return None if isinstance(layout, str) else _layout_key(layout)


def _layout_key(layout: FittingLayout) -> tuple:
    from deepmd.execution.kernels.readout.fitting import (
        hidden_width,
    )

    return (
        int(layout.hidden[0].w.shape[0]),
        tuple(hidden_width(layer.w, layout.activation) for layer in layout.hidden),
        tuple(int(layer.resnet) for layer in layout.hidden),
        layout.activation,
    )


def _fingerprint(device: torch.device) -> tuple[int, ...]:
    """Return the fingerprint that a table measured on ``device`` carries."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _FINGERPRINTS:
        _FINGERPRINTS[index] = tuple(
            int(v) for v in torch.ops.deepmd.graph_fitting_route_fingerprint(index)
        )
    return _FINGERPRINTS[index]


def _workload(
    route: CanonicalRoute, *, fingerprint: tuple[int, ...] | None = None
) -> _Workload:
    """Resolve the engine's run bound and benchmark for the selected device.

    The engine supplies a maximum run size and a block preparation function.
    DPA4C measures the head inside its first compact block. An engine returning
    ``None`` for the function measures the head alone on synthetic descriptor
    rows. Direct calls to the native routed operator can also force a choice.

    The cache distinguishes the synthetic compositions, neighborhood and
    operators in the timed block. Tracing reads the cached fingerprint
    without querying CUDA.
    """
    from deepmd.execution.kernels.readout.fitting import (
        node_tile,
    )

    assert route.parts is not None and route.engine is not None
    assert route.device is not None
    if fingerprint is None:
        fingerprint = _fingerprint(route.device)
    learned, pair = route.parts
    descriptor = learned.descriptor
    largest, prepare_block = route.engine.fitting_workload(
        descriptor, node_tile(), MAX_RUN_NODES
    )
    block = prepare_block is not None
    return _Workload(
        route.device,
        fingerprint,
        largest,
        prepare_block,
        types=min(SYNTHETIC_TYPES, int(descriptor.get_ntypes())),
        cutoff=float(descriptor.get_rcut()) if block else 0.0,
        spin=block and getattr(descriptor, "spin", None) is not None,
        pair=block and pair is not None,
    )


def fitting_routes(route: CanonicalRoute) -> list[list[int]]:
    """Return measured tables in the compact operator's network order.

    An empty table leaves the corresponding network to the operator's
    routing rules. Tracing reads only measurements for the selected device,
    workload and run bound.
    """
    networks = route.fitting_networks
    if not networks:
        return []
    assert route.device is not None
    fingerprint = _FINGERPRINTS.get(route.device.index)
    if not _ROUTE_TABLES or fingerprint is None:
        return [[] for _ in networks]
    workload = _workload(route, fingerprint=fingerprint)
    return [
        list(_ROUTE_TABLES.get((workload, network_key(network)), ()))
        for network in networks
    ]
