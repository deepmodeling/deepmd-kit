# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fused charge readout, message passing and halo forces."""

from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.execution.binding.compact import (
    evaluate_canonical,
)
from deepmd.execution.kernels.dpa4c import canonical as dpa4c_canonical
from deepmd.execution.kernels.matching.compact import (
    ReadoutMode,
    resolve_canonical_lower,
)
from tests.cases.compositions.long_range import (
    _fused_config,
    _perturbed_model,
)
from tests.python.execution.graph_inputs.periodic import (
    compact_graph,
    periodic_images,
)
from tests.python.execution.kernels.dpa4c.fixtures.graphs import (  # noqa: F401
    release_graph_template,
)
from tests.python.execution.kernels.dpa4c.readout.long_range import (
    REQUIRES_CANONICAL,
    _canonical_inputs,
)

pytestmark = [
    pytest.mark.usefixtures("kernel_device"),
    pytest.mark.cuda_ci,
    REQUIRES_CANONICAL,
]

# The hidden widths select per-layer or fused kernels for both networks.
FUSED_LAYOUTS = {
    "per_layer": {"width": 32, "charge": (16, 16, 16), "frames": 2},
    "fused": {"width": 96, "charge": (64, 64), "frames": 1},
}


def _assert_outputs(
    actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]
) -> None:
    """FP32 accumulation orders differ for tiled and halo reductions."""
    assert actual.keys() == expected.keys()
    frames = len(expected["energy"])
    for key, value in actual.items():
        assert value.shape == expected[key].shape, key
        reference = expected[key].double().reshape(frames, -1)
        error = (value.double().reshape(frames, -1) - reference).abs().amax(dim=1)
        scale = reference.abs().amax(dim=1)
        assert (error <= 1e-5 * scale + 1e-6).all(), (key, error, scale)


def _evaluate(
    model: torch.nn.Module,
    graph: Any,
    atype_t: torch.Tensor,
    coord_t: torch.Tensor,
    box_t: torch.Tensor | None,
    do_atomic_virial: bool = True,
    **border: torch.Tensor,
) -> dict[str, torch.Tensor]:
    return evaluate_canonical(
        model,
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
        **border,
    )


def _check_fitting_layout(
    model: torch.nn.Module, nodes: int, tile: int, layout: str
) -> None:
    """Both fitting networks must take the expected route for full and tail tiles."""
    from deepmd.execution.kernels.readout.fitting import (
        fitting_operator_arguments,
    )
    from tools.kernels.fitting_routes import (
        PER_LAYER,
    )

    runs = {nodes} if tile == 0 else {tile, nodes % tile or tile}
    networks = (
        model.atomic_model.fitting_net,
        model.atomic_model.long_range.charge_net,
    )
    arguments = [fitting_operator_arguments(network) for network in networks]
    routes = [
        int(torch.ops.deepmd.graph_fitting_route_rule(net.weights, n, net.activation))
        for net in arguments
        for n in runs
    ]
    if layout == "fused" and PER_LAYER in routes:
        pytest.skip("the fitting rules take the per-layer kernels on this device")
    assert all((route == PER_LAYER) == (layout == "per_layer") for route in routes), (
        routes
    )


def test_composed_readouts_in_inference_mode() -> None:
    """Both the local residual network and the charge head need feature gradients."""
    config = _fused_config("les", periodic=False)
    config["fitting_net"]["resnet_dt"] = True
    config["long_range"]["channels"] = 2
    model = _perturbed_model(config)
    model.atomic_model.enable_compression(0.5)
    route = resolve_canonical_lower(model)
    assert route.fitting is route.readout is ReadoutMode.COMPOSED

    def evaluate() -> dict[str, torch.Tensor]:
        atype, graph, coord, box = _canonical_inputs(
            model,
            np.array([[[0.0, 0.0, 0.0], [1.0, 0.2, 0.3]]]),
            np.array([[0, 1]]),
            None,
        )
        return _evaluate(model, graph, atype, coord, box)

    expected = evaluate()
    assert expected["force"].abs().max() > 0
    with torch.no_grad():
        _assert_outputs(evaluate(), expected)
    with torch.inference_mode():
        _assert_outputs(evaluate(), expected)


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
    shape = FUSED_LAYOUTS[layout]
    model = _perturbed_model(
        _fused_config(
            kernel,
            periodic=True,
            width=shape["width"],
            charge=shape["charge"],
            dual_block=True,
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

    monkeypatch.setenv("DP_NODE_TILE", "0")
    expected = _evaluate(model, graph, atype_t, coord_t, box_t)
    monkeypatch.setenv("DP_NODE_TILE", str(tile))

    points, owner, plan = periodic_images(coord_t, side, model.get_rcut())
    halo_graph = compact_graph(points, owned, model.get_rcut())
    actual = _evaluate(
        model,
        halo_graph,
        atype_t[owner],
        points,
        box_t,
        communicator=plan.communicator,
        halo_send=plan.send_nodes,
        halo_swaps=plan.swaps,
    )
    assert not actual["mask"][owned:].any()
    assert not actual["atom_energy"][owned:].any()
    folded = {
        "mask": actual["mask"][:owned],
        "energy": actual["energy"],
        "virial": actual["virial"],
        "atom_energy": actual["atom_energy"][:owned],
        "force": actual["force"]
        .new_zeros(owned, 3)
        .index_add_(0, owner, actual["force"]),
        "atom_virial": actual["atom_virial"]
        .new_zeros(owned, 3, 3)
        .index_add_(0, owner, actual["atom_virial"]),
    }
    _assert_outputs(folded, expected)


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
    config = _fused_config(
        kernel, periodic, width=shape["width"], charge=shape["charge"]
    )
    if periodic:
        config["long_range"]["k_grid_mode"] = "ragged"
    model = _perturbed_model(config)
    model.atomic_model.enable_compression(0.5)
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

    inputs = (model, graph, atype_t, coord_t, box_t)
    if periodic:
        with pytest.raises(ValueError, match="Explicit reciprocal sums"):
            _evaluate(*inputs)
        model.atomic_model.long_range.use_mesh_evaluation()
    assert resolve_canonical_lower(model).readout is ReadoutMode.FUSED
    for do_atomic_virial in (True, False):
        fused = _evaluate(*inputs, do_atomic_virial)
        with monkeypatch.context() as patch:
            patch.setattr(dpa4c_canonical, "long_range_op_available", lambda: False)
            assert resolve_canonical_lower(model).readout is ReadoutMode.COMPOSED
            composed = _evaluate(*inputs, do_atomic_virial)
        assert ("atom_virial" in fused) == do_atomic_virial
        _assert_outputs(fused, composed)
