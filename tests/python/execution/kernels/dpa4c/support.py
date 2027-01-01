# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reusable DPA4C descriptor, graph and CUDA tracing fixtures."""

import copy
import dataclasses
import functools
import math
from collections.abc import (
    Callable,
    Iterator,
    Sequence,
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

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.dpmodel.descriptor.dpa4c_nn.profile import (
    descriptor_profile,
)
from deepmd.dpmodel.descriptor.dpa4c_nn.tables import (
    OperatorTables,
    build_compression_artifacts,
    compressed_operator_arguments,
    contact_edges_input,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    attach_edge_csr,
)
from deepmd.execution.kernels.dpa4c.availability import (
    cuda_shape_available,
)
from deepmd.execution.kernels.dpa4c.graph_compress import (
    op_available,
)
from deepmd.execution.neighbor.graph_builder import (
    build_neighbor_graph_for_method,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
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


def _build_graph(
    descriptor: DescrptDPA4C,
    canonical: bool,
    node_count: int = 24,
    side: float = 5.0,
    frames: int = 1,
    types: Sequence[int] = (0, 1),
) -> tuple[NeighborGraph, torch.Tensor]:
    """Return a graph of ``frames`` random clusters of ``node_count`` atoms.

    The atoms of each frame are uniform in a cube of ``side`` Å, and atom ``i``
    carries type ``types[i % len(types)]``.
    """
    template = _graph_template(
        descriptor.rcut,
        canonical,
        node_count,
        side,
        frames,
        tuple(types),
        descriptor.stddev.device,
    )
    # Every caller owns its tensors: gradient leaves, masks, CSR buffers and
    # atom types may be changed without contaminating another parameter case.
    return copy.deepcopy(template)


@functools.lru_cache(maxsize=1)
def _graph_template(
    rcut: float,
    canonical: bool,
    node_count: int,
    side: float,
    frames: int,
    types: tuple[int, ...],
    device: torch.device,
) -> tuple[NeighborGraph, torch.Tensor]:
    """Build the last geometry once, independent of descriptor channels.

    Large slotted/tiling cases repeatedly use the same geometry across channel,
    degree and compression variants. The cell list uses spatial bins
    on large clusters to avoid a quadratic distance matrix. Keep only one
    template so the CUDA matrix cannot accumulate GPU graphs.
    """
    generator = torch.Generator(device=device).manual_seed(23)
    coordinate = torch.rand(
        frames,
        node_count,
        3,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    coordinate = coordinate * side
    pattern = torch.as_tensor(list(types), device=device)
    atype = pattern[torch.arange(node_count, device=device) % len(types)].repeat(
        frames, 1
    )
    graph = _cluster_graph(
        coordinate.cpu(), atype.cpu(), rcut, device=device, canonical=canonical
    )
    return graph, atype.flatten()


def _cluster_graph(
    coordinate: torch.Tensor,
    atype: torch.Tensor,
    rcut: float,
    *,
    device: torch.device,
    canonical: bool,
    box: torch.Tensor | None = None,
) -> NeighborGraph:
    """Enumerate small samples directly and bin large clusters on the host."""
    method = "dense" if atype.shape[1] <= 256 else "cell"
    edges = build_neighbor_graph_for_method(method, coordinate, atype, box, rcut, None)
    graph = NeighborGraph(
        n_node=edges.n_node.to(device),
        edge_index=edges.edge_index.to(device),
        edge_vec=edges.edge_vec.to(device),
        edge_mask=edges.edge_mask.to(device),
    )
    if not canonical or method == "cell":
        # Reverse the payload to exercise indirection. For a canonical cluster,
        # sort by source before the stable destination sort to recover the
        # within-row order of dense enumeration.
        order = (
            graph.edge_index[0].argsort(stable=True)
            if canonical
            else torch.arange(len(graph.edge_vec) - 1, -1, -1, device=device)
        )
        graph.edge_index = graph.edge_index[:, order]
        graph.edge_vec = graph.edge_vec[order]
        graph.edge_mask = graph.edge_mask[order]
    return attach_edge_csr(graph, atype.numel(), canonicalize=canonical)


def _energy_fitting(
    descriptor: DescrptDPA4C,
    width: int = 32,
    depth: int = 2,
    *,
    resnet_dt: bool = False,
    seed: int = 29,
) -> Any:
    """Build the fp32 SiLU network for fused energy and route tests."""
    from deepmd.dpmodel.fitting.ener_fitting import (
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


@pytest.fixture(scope="module", autouse=True)
def release_graph_template() -> Iterator[None]:
    """Release the cached GPU graph when the module finishes."""
    yield
    _graph_template.cache_clear()


def _canonical_cluster(
    descriptor: DescrptDPA4C,
    node_count: int = 40,
    side: float = 5.0,
    *,
    frames: int = 1,
    types: Sequence[int] = (0, 1),
    halo: int = 0,
) -> tuple[NeighborGraph, Any, torch.Tensor]:
    """Return the neighbor graph, the compact canonical graph and the types of a cluster."""
    from deepmd.execution.neighbor.canonical_graph import (
        canonical_graph_from_neighbor_graph,
    )

    neighbor_graph, atype = _build_graph(
        descriptor,
        canonical=True,
        node_count=node_count,
        side=side,
        frames=frames,
        types=types,
    )
    graph = canonical_graph_from_neighbor_graph(
        dataclasses.replace(neighbor_graph, n_local=neighbor_graph.n_node - halo)
    )
    return neighbor_graph, graph, atype


def _device_filling_nodes() -> int:
    """Fill two 24-row blocks per multiprocessor plus a partial block.

    This is the largest co-scheduling threshold across all scan families.
    """
    return 2 * 24 * torch.cuda.get_device_properties("cuda").multi_processor_count + 17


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
            table=artifacts["data"],
            basis_table=artifacts["basis_table"],
            basis_matrix=artifacts["basis_matrix"],
            pair_film=artifacts["pair_film"],
            pair_mixing=artifacts["pair_mixing"],
            type_embedding=artifacts["type_embedding"],
            readout_matrices=artifacts["readout_matrices"],
            coupling_meta=artifacts["coupling_meta"],
            coupling_entry=artifacts["coupling_entry"],
            coupling_value=artifacts["coupling_value"],
            output_mean=artifacts["output_mean"],
            output_inv_std=artifacts["output_inv_std"],
            spin=artifacts["spin_type"].new_empty(0) if spin is None else spin,
            spin_pair=artifacts["spin_pair"],
            spin_type=artifacts["spin_type"],
            contact_edges=contact_edges_input(descriptor),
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


def _cotangent(output: torch.Tensor) -> torch.Tensor:
    """Project every channel with a nonuniform weight."""
    return torch.linspace(
        -0.7, 1.3, output.numel(), dtype=output.dtype, device=output.device
    ).reshape_as(output)


def _empty_graph(device: str, nodes: int = 0) -> tuple[NeighborGraph, torch.Tensor]:
    """An empty edge axis may accompany an empty or a nonempty node axis."""
    counts = torch.tensor([nodes], dtype=torch.int64, device=device)
    order = counts.new_empty(0)
    rows = counts.new_zeros(nodes + 1)
    graph = NeighborGraph(
        n_node=counts,
        n_local=counts,
        edge_index=order.view(2, 0),
        edge_vec=torch.empty(0, 3, dtype=torch.float32, device=device),
        edge_mask=order.bool(),
        destination_order=order,
        destination_row_ptr=rows,
        source_order=order,
        source_row_ptr=rows,
    )
    return graph, torch.arange(nodes, device=device) % 2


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
