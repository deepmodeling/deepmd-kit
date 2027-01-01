# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full-ownership graphs and per-frame charge conditions for DPA4C."""

import torch

from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
)
from deepmd.execution.neighbor.canonical_graph import (
    CanonicalGraph,
    canonical_graph_from_neighbor_graph,
)
from deepmd.execution.programs.graph import (
    GraphInputs,
)


def compact_sample(model: torch.nn.Module) -> tuple[GraphInputs, CanonicalGraph]:
    """Bind the same destination-major, fully owned frame to both graph layouts."""
    nodes = 24
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(31)
    coord = 5.0 * torch.rand(
        1, nodes, 3, dtype=torch.float32, device=device, generator=generator
    )
    atype = torch.arange(nodes, device=device).reshape(1, -1) % 2
    graph = build_neighbor_graph(
        coord, atype, None, model.get_rcut(), canonicalize=True, with_csr=True
    )
    graph.n_local = graph.n_node.clone()
    return GraphInputs(graph, atype.reshape(-1)), canonical_graph_from_neighbor_graph(
        graph
    )


def activate_charge_projection(model: torch.nn.Module) -> None:
    """Expose frame conditions through the zero-initialized output projection."""
    descriptor = model.get_descriptor()
    assert descriptor.supports_charge_spin()
    weight = descriptor.charge_spin_embedding.network.layers[-1].w
    generator = torch.Generator(device=weight.device).manual_seed(5)
    with torch.no_grad():
        weight.normal_(std=0.5, generator=generator)


def charge_states(reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Change the second frame alone."""
    neutral = reference.new_tensor([[0.0, 1.0], [0.0, 1.0]])
    mixed = neutral.clone()
    mixed[1] = reference.new_tensor([2.0, 3.0])
    return neutral, mixed


def assert_graph_outputs(
    actual: dict[str, torch.Tensor],
    reference: dict[str, torch.Tensor],
    *,
    compact: bool = False,
    atomic: bool = False,
    atol: float = 8e-6,
    rtol: float = 1e-4,
) -> None:
    """Compare exported tensors with the autograd lower in the deployment layout."""
    for key, reference_key in (
        ("atom_energy", "energy"),
        ("energy", "energy_redu"),
        ("force", "energy_derv_r"),
        ("atom_virial", "energy_derv_c"),
        ("virial", "energy_derv_c_redu"),
    ):
        if not atomic and key.startswith("atom_"):
            continue
        expected = reference[reference_key]
        if key in ("force", "atom_virial", "virial"):
            expected = expected.squeeze(-2)
        if compact:
            if key != "atom_virial":
                expected = expected.double()
            if key in ("atom_virial", "virial"):
                expected = expected.unflatten(-1, (3, 3))
        torch.testing.assert_close(actual[key], expected, atol=atol, rtol=rtol)
