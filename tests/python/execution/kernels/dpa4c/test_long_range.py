# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fused charge readout, message passing and halo forces."""

from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.execution.kernels.dpa4c import canonical as dpa4c_canonical
from deepmd.execution.programs.contract import (
    ReadoutMode,
    resolve_canonical_lower,
)
from deepmd.execution.runtime import (
    env,
)

from ....support.long_range import (
    _fused_config,
    _perturbed_model,
    _tensor,
)
from .long_range import (
    REQUIRES_CANONICAL,
    _canonical_inputs,
)

# The hidden widths select per-layer or fused kernels for both networks.
FUSED_LAYOUTS = {
    "per_layer": {"width": 32, "charge": (16, 16, 16), "frames": 2},
    "fused": {"width": 96, "charge": (64, 64), "frames": 1},
}


def _assert_outputs(
    actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]
) -> None:
    """FP32 accumulation orders differ for tiled and halo reductions."""
    for key, value in actual.items():
        reference = expected[key].detach().to(torch.float64).reshape(value.shape)
        error = (value.detach().to(torch.float64) - reference).abs().max()
        scale = reference.abs().max()
        assert error <= 1e-5 * scale + 1e-6, (key, error.item(), scale.item())


def _check_fitting_layout(
    model: torch.nn.Module, nodes: int, tile: int, layout: str
) -> None:
    """Both fitting networks must take the expected route for full and tail tiles."""
    from deepmd.execution.kernels.fitting.graph import (
        fitting_operator_arguments,
    )

    runs = {nodes} if tile == 0 else {tile, nodes % tile or tile}
    networks = (
        model.atomic_model.fitting_net,
        model.atomic_model.long_range.charge_net,
    )
    weights = [fitting_operator_arguments(network).weights for network in networks]
    routes = [
        int(torch.ops.deepmd.graph_fitting_route_rule(ws, n))
        for ws in weights
        for n in runs
    ]
    if layout == "fused" and -1 in routes:
        pytest.skip("the fitting rules take the per-layer kernels on this device")
    assert all((route == -1) == (layout == "per_layer") for route in routes), routes


@REQUIRES_CANONICAL
@pytest.mark.parametrize(
    ("kernel", "tile", "layout"),
    [
        ("les", 0, "per_layer"),
        ("sog", 16, "per_layer"),
        ("les", 16, "fused"),
        ("sog", 0, "fused"),
    ],
)
def test_further_blocks_with_long_range_read_halo_rows(
    monkeypatch: pytest.MonkeyPatch, kernel: str, tile: int, layout: str
) -> None:
    """Fold periodic halo forces and virials onto the owners of their coordinates.

    Halo rows carry no edges or charges. A self swap refreshes them before
    the second block, so their folded predictions must match an owned-only
    graph with edges to the corresponding periodic images.
    """
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
        attach_edge_csr,
    )
    from deepmd.execution.neighbor.canonical_graph import (
        BorderPlan,
        canonical_graph_from_neighbor_graph,
    )

    shape = FUSED_LAYOUTS[layout]
    model = _perturbed_model(
        _fused_config(
            kernel,
            periodic=True,
            width=shape["width"],
            charge=shape["charge"],
            blocks=2,
        )
    )
    model.atomic_model.long_range.use_mesh_evaluation()
    model.atomic_model.enable_compression(0.5)
    owned, side = 40, 8.0
    _check_fitting_layout(model, owned, tile, layout)
    rng = np.random.default_rng(11)
    local = rng.uniform(0.0, side, (owned, 3))
    atype = rng.integers(0, 2, owned)
    cell = np.eye(3) * side
    atype_t, graph, coord_t, box_t = _canonical_inputs(
        model, local[None], atype[None], cell[None]
    )

    def evaluate(
        graph: Any,
        atype_t: torch.Tensor,
        coord_t: torch.Tensor,
        **border: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return model.forward_lower_canonical_graph(
            atype_t,
            graph.n_node,
            graph.n_local,
            graph.source,
            graph.edge_vec,
            graph.destination_row_ptr,
            graph.source_row_ptr,
            graph.source_order,
            do_atomic_virial=True,
            coord=coord_t,
            box=box_t,
            **border,
        )

    monkeypatch.setenv("DP_NODE_TILE", "0")
    expected = evaluate(graph, atype_t, coord_t)
    monkeypatch.setenv("DP_NODE_TILE", str(tile))

    # The node set: the owned atoms, then their images within the cutoff of
    # the first block of an owned atom, as halo rows.
    rcut = model.get_rcut()
    points = _tensor(local)
    shifts = torch.cartesian_prod(*[torch.tensor([-1.0, 0.0, 1.0])] * 3)
    shifts = side * shifts[shifts.abs().sum(-1) > 0].to(points)
    images = (points[None] + shifts[:, None]).reshape(-1, 3)
    near = (
        torch.cdist(images, points, compute_mode="donot_use_mm_for_euclid_dist")
        .amin(-1)
        .lt(rcut)
    )
    points = torch.cat((points, images[near]))
    local_index = torch.arange(owned, device=env.DEVICE)
    owner = torch.cat((local_index, local_index.repeat(shifts.shape[0])[near]))
    distance = torch.cdist(
        points[:owned], points, compute_mode="donot_use_mm_for_euclid_dist"
    )
    destination, source = torch.nonzero(
        (distance < rcut) & (distance > 1e-8), as_tuple=True
    )
    node_count = points.shape[0]
    halo_graph = canonical_graph_from_neighbor_graph(
        attach_edge_csr(
            NeighborGraph(
                n_node=torch.tensor([node_count], device=env.DEVICE),
                edge_index=torch.stack((source, destination)),
                edge_vec=(points[source] - points[destination]).to(torch.float32),
                edge_mask=torch.ones(
                    source.shape[0], dtype=torch.bool, device=env.DEVICE
                ),
                n_local=torch.tensor([owned], device=env.DEVICE),
            ),
            node_count,
            canonicalize=True,
        )
    )
    halo = node_count - owned
    plan = BorderPlan(
        send_nodes=owner[owned:].to(torch.int32).contiguous(),
        swaps=torch.tensor([[0, 0, halo, halo, owned]], dtype=torch.int32),
        communicator=torch.zeros(1, dtype=torch.int64),
    )
    actual = evaluate(
        halo_graph,
        atype_t[owner],
        points,
        communicator=plan.communicator,
        halo_send=plan.send_nodes,
        halo_swaps=plan.swaps,
    )
    folded = {
        "energy": actual["energy"],
        "virial": actual["virial"],
        "atom_energy": actual["atom_energy"][:owned],
        "force": actual["force"]
        .new_zeros(owned, 3)
        .index_add_(0, owner, actual["force"]),
        "atom_virial": actual["atom_virial"]
        .new_zeros(owned, 3, 3)
        .index_add_(0, owner, actual["atom_virial"].reshape(-1, 3, 3)),
    }
    _assert_outputs(folded, expected)


@REQUIRES_CANONICAL
@pytest.mark.parametrize(
    ("kernel", "periodic", "layout", "tile"),
    [
        ("les", False, "per_layer", 0),
        ("les", True, "per_layer", 16),
        ("sog", False, "per_layer", 16),
        ("sog", True, "per_layer", 0),
        ("les", False, "fused", 16),
        ("sog", True, "fused", 0),
    ],
)
def test_fused_operator_matches_composition(
    monkeypatch: pytest.MonkeyPatch,
    kernel: str,
    periodic: bool,
    layout: str,
    tile: int,
) -> None:
    """Compare the fused scalar-charge operator with its explicit composition.

    Different widths select per-layer and fused networks. Tiled batches
    include a partial tile and the final frame has padded atoms.
    """
    shape = FUSED_LAYOUTS[layout]
    monkeypatch.setenv("DP_NODE_TILE", str(tile))
    model = _perturbed_model(
        _fused_config(kernel, periodic, width=shape["width"], charge=shape["charge"])
    )
    if periodic:
        model.atomic_model.long_range.use_mesh_evaluation()
    model.atomic_model.enable_compression(0.5)
    assert resolve_canonical_lower(model).readout is ReadoutMode.FUSED
    frames = shape["frames"]
    rng = np.random.default_rng(3)
    box = np.array([[[12.0, 0.0, 0.0], [0.8, 11.0, 0.0], [-0.5, 0.6, 13.0]]] * frames)
    coord = (
        rng.uniform(0.0, 1.0, (frames, 30, 3)) @ box[0]
        if periodic
        else (rng.uniform(0.0, 7.0, (frames, 30, 3)) + 100.0)
    )
    atype = rng.integers(0, 2, (frames, 30))
    atype[-1, 24:] = -1
    atype_t, graph, coord_t, box_t = _canonical_inputs(
        model, coord, atype, box if periodic else None
    )
    _check_fitting_layout(model, atype_t.shape[0], tile, layout)

    def evaluate(do_atomic_virial: bool) -> dict[str, torch.Tensor]:
        return model.forward_lower_canonical_graph(
            atype_t,
            graph.n_node,
            graph.n_local,
            graph.source,
            graph.edge_vec,
            graph.destination_row_ptr,
            graph.source_row_ptr,
            graph.source_order,
            do_atomic_virial=do_atomic_virial,
            coord=coord_t,
            box=box_t,
        )

    for do_atomic_virial in (True, False):
        fused = evaluate(do_atomic_virial)
        with monkeypatch.context() as patch:
            patch.setattr(dpa4c_canonical, "long_range_op_available", lambda: False)
            assert resolve_canonical_lower(model).readout is ReadoutMode.COMPOSED
            composed = evaluate(do_atomic_virial)
        assert set(fused) == set(composed)
        _assert_outputs(fused, composed)
