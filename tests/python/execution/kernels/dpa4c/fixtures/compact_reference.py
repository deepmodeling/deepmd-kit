# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reference comparisons for fused canonical energy, forces and virials."""

from collections.abc import (
    Sequence,
)
from typing import (
    Any,
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from tests.python.execution.kernels.dpa4c.fixtures.graphs import (
    _canonical_cluster,
)
from tests.python.execution.kernels.dpa4c.fixtures.observations import (
    _assert_close_at_scale,
)
from tests.python.execution.kernels.dpa4c.fixtures.operands import (
    _energy_fitting,
    _fused_arguments,
    _moments,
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
        graph = graph.without_source_csr()
    return _check_fused(
        descriptor,
        _energy_fitting(descriptor),
        graph,
        atype,
        bridged,
        monkeypatch,
        compare_direct=compare_direct,
    )


def _check_radial_response(
    descriptor: DescrptDPA4C,
    arguments: list[Any],
    direct: list[Any],
    baselines: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Scale the same scalar-only channels through each scan's own operand."""
    operator = torch.ops.deepmd.dpa4c_canonical_compress_energy_force
    names = [arg.name for arg in operator.default._schema.arguments]
    basis = names.index("basis_matrix")
    radial = names.index("table")
    low_rank = arguments.copy()
    low_rank[basis] = 0.5 * arguments[basis]
    # Each row stores four leading coefficients per channel, then two trailing.
    width = descriptor.channels + descriptor.radial_modes
    first = descriptor.channels - low_rank[basis].shape[1]
    changed = direct.copy()
    table = direct[radial].clone()
    table[:, 4 * first : 4 * descriptor.channels] *= 0.5
    table[:, 4 * width + 2 * first : 4 * width + 2 * descriptor.channels] *= 0.5
    changed[radial] = table
    expected = operator(*_to_cpu(changed))
    for inputs, baseline in zip((low_rank, changed), baselines, strict=True):
        values = operator(*inputs)
        assert not torch.allclose(values[1], baseline)
        # Perturbing just the active operand exposes a pullback that silently
        # reads the other table, even when both certified tables agree.
        for actual, reference in zip(values[1:5], expected[1:5], strict=True):
            _assert_close_at_scale(actual.cpu(), reference, atol=2e-5, rtol=2e-5)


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
    from deepmd.dpmodel.composition.terms.inner_potential import (
        InnerPotential,
    )

    spin = None
    if descriptor.spin is not None:
        spin = _moments(len(atype), atype.device, seed=13)
    pair_table = (
        torch.as_tensor(
            InnerPotential(descriptor.get_type_map(), precision="float32").pair_table,
            device="cuda",
        )
        if bridged
        else None
    )
    operator = torch.ops.deepmd.dpa4c_canonical_compress_energy_force
    counts = graph.n_node.tolist()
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
        assert kernel[4].is_contiguous()
        variants = [kernel]
        if compare_direct:
            dense = arguments.copy()
            names = [arg.name for arg in operator.default._schema.arguments]
            for name in ("basis_table", "basis_matrix"):
                slot = names.index(name)
                assert arguments[slot].numel()
                dense[slot] = arguments[slot].new_empty(0)
            direct = operator(*dense)
            variants.append(direct)
            if table is None:
                _check_radial_response(
                    descriptor, arguments, dense, (kernel[1], direct[1])
                )
        for variant in variants:
            for index, (actual, expected) in enumerate(
                zip(variant, reference, strict=True)
            ):
                # Frame totals and node rows have distinct leading axes.
                rows = [1] * len(counts) if index in (0, 3) else counts
                if index == 5 and descriptor.spin is None:
                    torch.testing.assert_close(actual.cpu(), expected)
                    continue
                for got, ref in zip(
                    actual.cpu().split(rows), expected.split(rows), strict=True
                ):
                    _assert_close_at_scale(got, ref, atol=2e-5, rtol=2e-5)
    return kernel


def _energy_derivatives(
    graph: Any, edge_vec: torch.Tensor, atom_energy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble autograd forces and both virials from the unfused fitting."""
    from deepmd.execution.kernels.graph.force_virial import (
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
