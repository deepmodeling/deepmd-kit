# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reference comparisons for fused canonical energy, forces and virials."""

import dataclasses
from collections.abc import (
    Sequence,
)
from typing import (
    Any,
)

import pytest
import torch

from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)

from .support import (
    _assert_close_at_scale,
    _canonical_cluster,
    _energy_fitting,
    _fused_arguments,
)


def _padded_storage(graph: Any, slots: int) -> Any:
    """Return ``graph`` with ``slots`` guard slots past its edge storage.

    The guard slots hold zero bond vectors and the identity entries of the
    source order, and belong to no row of either CSR, as the guard slots of a
    storage that a candidate count sizes do.
    """
    storage = graph.source.shape[0]
    order = torch.arange(
        storage, storage + slots, dtype=torch.int64, device=graph.source.device
    )
    return dataclasses.replace(
        graph,
        source=torch.cat([graph.source, graph.source.new_zeros(slots)]),
        edge_vec=torch.cat([graph.edge_vec, graph.edge_vec.new_zeros(slots, 3)]),
        source_order=torch.cat(
            [graph.source_order, order.to(graph.source_order.dtype)]
        ),
    )


def _to_cpu(value: Any) -> Any:
    """Return a tensor, or a list of tensors, on the CPU, and anything else unchanged."""
    if isinstance(value, torch.Tensor):
        return value.cpu()
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    return value


def _check_canonical_against_reference(
    descriptor: DescrptDPA4C,
    bridged: bool,
    monkeypatch: pytest.MonkeyPatch,
    *,
    node_count: int = 40,
    side: float = 5.0,
    halo: int = 0,
    placeholders: bool = False,
    frames: int = 1,
    types: Sequence[int] | None = None,
    compare_direct: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Compare the fused CUDA operator with its CPU reference.

    The graph holds ``frames`` frames, the last ``halo`` nodes of each left
    unowned, and ``placeholders`` replaces the source CSR by the two-entry
    placeholders of a caller that declines the per-atom virial. The atoms of a
    system of several types cycle through ``types``. A bridged descriptor takes
    the pair potential of its own type map, and is compared without it as
    well: the tolerance follows the largest magnitude of every output, and the
    pair potential of the short bonds of the random cluster dominates the
    forces. A spin-conditioned descriptor receives random moments, and its
    single-type system consists of type 0, which carries the spin branch.
    When ``compare_direct`` is set, both low-rank and direct CUDA scans
    must match the same CPU reference, which reads only the direct table.
    Return the learned outputs without the analytical pair potential.
    """
    if types is None:
        types = (1,) if descriptor.spin is None else (0,)
    _, graph, atype = _canonical_cluster(
        descriptor, node_count, side, frames=frames, types=types, halo=halo
    )
    if placeholders:
        graph = dataclasses.replace(
            graph,
            source_row_ptr=graph.source_row_ptr.new_zeros(2),
            source_order=graph.source_order.new_zeros(2),
        )
    return _check_fused(
        descriptor,
        _energy_fitting(descriptor),
        graph,
        atype,
        bridged,
        monkeypatch,
        compare_direct=compare_direct,
    )


def _check_fused(
    descriptor: DescrptDPA4C,
    fitting: Any,
    graph: Any,
    atype: torch.Tensor,
    bridged: bool,
    monkeypatch: pytest.MonkeyPatch,
    *,
    compare_direct: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Compare the same operator inputs on both devices and return the learned term."""
    from deepmd.dpmodel.atomic_model.inner_potential import (
        InnerPotential,
    )

    spin = None
    if descriptor.spin is not None:
        generator = torch.Generator(device="cuda").manual_seed(13)
        spin = torch.randn(
            atype.shape[0], 3, dtype=torch.float32, device="cuda", generator=generator
        )
    pair_table = (
        torch.as_tensor(
            InnerPotential(descriptor.get_type_map(), precision="float32").pair_table,
            device="cuda",
        )
        if bridged
        else None
    )
    operator = torch.ops.deepmd.dpa4c_canonical_compress_energy_force
    for table in (pair_table, None) if bridged else (None,):
        arguments = _fused_arguments(
            monkeypatch,
            descriptor,
            fitting,
            graph,
            atype,
            fitting.bias_atom_e[:, 0],
            spin,
            table,
        )
        reference = operator(*_to_cpu(arguments))
        kernel = operator(*arguments)
        variants = [kernel]
        if compare_direct:
            names = [arg.name for arg in operator.default._schema.arguments]
            for name in ("basis_table", "basis_matrix"):
                slot = names.index(name)
                assert arguments[slot].numel()
                arguments[slot] = arguments[slot].new_empty(0)
            direct = operator(*arguments)
            variants.append(direct)
            if table is pair_table:
                assert not torch.equal(kernel[2], direct[2])
        for variant in variants:
            for actual, expected in zip(variant, reference, strict=True):
                _assert_close_at_scale(actual.cpu(), expected, atol=2e-5, rtol=2e-5)
    return kernel


def _energy_derivatives(
    graph: Any, edge_vec: torch.Tensor, atom_energy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble autograd forces and both virials from the unfused fitting."""
    from deepmd.execution.kernels.graph.edge_force_virial import (
        edge_force_virial,
    )

    (edge_gradient,) = torch.autograd.grad(atom_energy.sum(), edge_vec)
    force, atom_virial, virial, _ = edge_force_virial(
        edge_gradient,
        edge_vec.detach(),
        graph.edge_index,
        graph.edge_mask,
        graph.destination_order,
        graph.destination_row_ptr,
        graph.source_order,
        graph.source_row_ptr,
        graph.n_node,
        edge_vec.new_empty(0),
        atom_energy.shape[0],
        True,
    )
    return force, virial, atom_virial
