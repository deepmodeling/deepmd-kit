# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4C descriptors, readouts, compression tables and derivative seeds."""

import math
from collections.abc import (
    Sequence,
)
from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.compression.profile import (
    descriptor_profile,
)
from deepmd.dpmodel.descriptor.dpa4c.compression.tables import (
    build_compression_artifacts,
    contact_edges_input,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)

# Raw dispatcher calls require the graph's tracing and autograd registrations.
from deepmd.execution.kernels.dpa4c import descriptor as graph_descriptor  # noqa: F401
from deepmd.execution.kernels.dpa4c.tables import (
    OperatorTables,
    compressed_operator_arguments,
)
from tests.python.execution.kernels.dpa4c.fixtures.observations import (
    _require_cuda_shape,
)

_WIDE_TYPE_MAP = ["O", "H", "C", "N", "B", "F", "Ne", "He", "Ar"]

_TYPE_MAP = _WIDE_TYPE_MAP[:2]

_CLAMP = {"contact_clamp": 0.6}

_EDGE_BASE = 2.0

_EDGE_STEP = 0.4

_MIXING_GAIN = 2000.0


def _strengthen_mode_mixing(descriptor: DescrptDPA4C) -> None:
    """Amplify mode mixing so that swapping source types or radial modes exceeds tolerance."""
    film = descriptor.pair_film
    mixing = slice(2 * film.channels, (2 + film.radial_modes) * film.channels)
    with torch.no_grad():
        film.network.layers[-1].w[:, mixing] *= _MIXING_GAIN


def _set_contact_edges(descriptor: DescrptDPA4C) -> None:
    """Assign one of three symmetric contact distances to each type pair."""
    edges = descriptor.contact_clamp.edges
    ntypes = edges.shape[0] - 1
    with torch.no_grad():
        for center in range(ntypes):
            for neighbor in range(ntypes):
                edges[center, neighbor] = (
                    _EDGE_BASE + _EDGE_STEP * ((center + neighbor) % 3) / 2
                )


def _build_descriptor(
    channels: int,
    lmax: int = 2,
    radial_modes: int = 0,
    rcut: float | list[float] = 3.0,
    type_map: Sequence[str] = tuple(_TYPE_MAP),
    *,
    spin_mode: str | None = None,
    device: str = "cuda",
    **settings: Any,
) -> DescrptDPA4C:
    """Use a non-unit moment to expose missing magnetic chain factors.

    The first type carries the optional spin branch. The gate starts at zero
    in a fresh descriptor, so the magnetic checks explicitly open it.
    """
    descriptor = (
        DescrptDPA4C(
            rcut=rcut,
            ntypes=len(type_map),
            channels=channels,
            lmax=lmax,
            n_radial=8,
            radial_modes=radial_modes,
            precision="float32",
            seed=17,
            type_map=list(type_map),
            use_spin=(
                [True] + [False] * (len(type_map) - 1)
                if spin_mode is not None
                else None
            ),
            spin_mode=spin_mode or "orbit",
            **settings,
        )
        .to(device)
        .eval()
    )
    if descriptor.contact_clamp is not None:
        _set_contact_edges(descriptor)
    if spin_mode is not None:
        descriptor.spin.set_spin_reference(np.array([1.7] + [1.0] * len(type_map)))
        with torch.no_grad():
            descriptor.spin.spin_gate.fill_(1.0)
    _strengthen_mode_mixing(descriptor)
    if device == "cuda":
        _require_cuda_shape(descriptor)
    return descriptor


def _energy_fitting(
    descriptor: DescrptDPA4C,
    width: int = 32,
    depth: int = 2,
    *,
    resnet_dt: bool = False,
    seed: int = 29,
) -> Any:
    """Build the fp32 SiLU network for fused energy and route tests."""
    from deepmd.dpmodel.fitting.heads.energy import (
        EnergyFittingNet,
    )

    return (
        EnergyFittingNet(
            ntypes=descriptor.get_ntypes(),
            dim_descrpt=descriptor.get_dim_out(),
            neuron=[width] * depth,
            resnet_dt=resnet_dt,
            activation_function="silu",
            precision="float32",
            mixed_types=True,
            seed=seed,
        )
        .to(descriptor.stddev.device)
        .eval()
    )


def _fused_arguments(
    monkeypatch: pytest.MonkeyPatch,
    descriptor: DescrptDPA4C,
    fitting: Any,
    graph: Any,
    atype: torch.Tensor,
    atom_bias: torch.Tensor,
    spin: torch.Tensor | None = None,
    pair_table: torch.Tensor | None = None,
    border: Any = None,
) -> list[Any]:
    """Return the arguments with which the fused wrapper calls the operator.

    Recording the operator arguments allows both devices to evaluate the
    same inputs. A multi-block descriptor reads the border plan of the halo
    rows from ``border``.
    """
    from deepmd.execution.kernels.dpa4c import (
        readout,
    )

    calls = []
    with monkeypatch.context() as patch:
        patch.setattr(
            torch.ops.deepmd,
            "dpa4c_canonical_compress_energy_force",
            lambda *arguments: calls.append(list(arguments)),
        )
        readout.dpa4c_canonical_compress_energy_force(
            descriptor,
            fitting,
            graph,
            atype,
            atom_bias,
            spin,
            pair_table,
            border=border,
        )
    (arguments,) = calls
    return arguments


def _arguments(
    descriptor: DescrptDPA4C,
    graph: NeighborGraph,
    atype: torch.Tensor,
    artifacts: dict[str, torch.Tensor] | None = None,
    *,
    spin: torch.Tensor | None = None,
) -> tuple:
    """Pack the graph with independent artifacts or the active snapshot."""
    if artifacts is None and descriptor.compress:
        tables = compressed_operator_arguments(descriptor, spin)
        scalars = descriptor._compression_scalars
    else:
        if artifacts is None:
            stride = 0.002 if graph.edge_vec.is_cuda else 0.01
            artifacts = build_compression_artifacts(descriptor, stride=stride)
        tables = OperatorTables(
            compress_data=artifacts["data"],
            compress_basis_table=artifacts["basis_table"],
            compress_basis_matrix=artifacts["basis_matrix"],
            compress_pair_film=artifacts["pair_film"],
            compress_pair_mixing=artifacts["pair_mixing"],
            compress_type_embedding=artifacts["type_embedding"],
            compress_readout_matrices=artifacts["readout_matrices"],
            compress_coupling_meta=artifacts["coupling_meta"],
            compress_coupling_entry=artifacts["coupling_entry"],
            compress_coupling_value=artifacts["coupling_value"],
            compress_output_mean=artifacts["output_mean"],
            compress_output_inv_std=artifacts["output_inv_std"],
            spin=artifacts["spin_type"].new_empty(0) if spin is None else spin,
            compress_spin_pair=artifacts["spin_pair"],
            compress_spin_type=artifacts["spin_type"],
            compress_contact_edges=contact_edges_input(descriptor),
        )
        scalars = (
            *(float(value) for value in artifacts["info"]),
            0.0 if descriptor.contact_clamp is None else descriptor.contact_clamp.inner,
        )
    return (
        graph.edge_index,
        graph.edge_mask,
        graph.destination_order,
        graph.destination_row_ptr,
        atype,
        *tables,
        bool(graph.destination_sorted),
        int(descriptor.lmax),
        *scalars,
    )


def _graph_slots() -> dict[str, int]:
    """Map the generic operator schema after the leading edge vectors."""
    operator = torch.ops.deepmd.dpa4c_graph_compress.default
    return {arg.name: i for i, arg in enumerate(operator._schema.arguments[1:])}


def _moments(nodes: int, device: torch.device, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(
        nodes, 3, dtype=torch.float32, device=device, generator=generator
    )


def _descriptor_backward(
    cotangent: torch.Tensor,
    state: torch.Tensor,
    edge_vec: torch.Tensor,
    *arguments: Any,
) -> tuple[torch.Tensor, ...]:
    """Differentiate the descriptor alone, without an analytical pair potential."""
    no_pair = edge_vec.new_empty(0)
    return torch.ops.deepmd.dpa4c_graph_compress_backward(
        cotangent, state, edge_vec, *arguments, no_pair, no_pair
    )[:3]


def _cotangent(output: torch.Tensor) -> torch.Tensor:
    """Project every channel with a nonuniform weight."""
    return torch.linspace(
        -0.7, 1.3, output.numel(), dtype=output.dtype, device=output.device
    ).reshape_as(output)


def _restrict_scalar_rank(descriptor: DescrptDPA4C, rank: int) -> None:
    """Confine the scalar-only radial channels to a span of ``rank`` functions.

    The radial map is the bias-free output layer applied to a shared hidden
    state, so replacing the output columns from ``C1`` on by combinations of
    ``rank`` of them confines those channels to the span of ``rank`` functions
    at every distance.
    """
    first = descriptor_profile(descriptor.channels, descriptor.lmax).degree_channels[1]
    weight = descriptor.radial_embedding.layers[-1].w
    generator = torch.Generator(device=weight.device).manual_seed(31)
    mixing = torch.randn(
        rank,
        descriptor.channels - first,
        generator=generator,
        device=weight.device,
        dtype=weight.dtype,
    ) / math.sqrt(rank)
    with torch.no_grad():
        weight[:, first:] = weight[:, first : first + rank] @ mixing
