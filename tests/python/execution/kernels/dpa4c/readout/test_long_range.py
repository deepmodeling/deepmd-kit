# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fused charge readout, message passing and halo forces."""

import numpy as np
import pytest
import torch

from deepmd import (
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel.neighbor.topology.geometry import (
    build_topologies,
)
from deepmd.execution.binding.vacuum import (
    fused_atom_bias,
)
from deepmd.execution.exchange.local import (
    BorderPlan,
)
from deepmd.execution.geometry.compact import (
    CanonicalGraph,
    neighbor_graph_from_canonical,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
)
from deepmd.execution.kernels.dpa4c.readout import (
    dpa4c_canonical_compress_long_range_energy_force,
)
from deepmd.execution.kernels.matching.registration import (
    torch_operators_only,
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
        if key == "mask":
            assert value.dtype in (torch.bool, torch.int32)
            assert torch.equal(value, expected[key])
            continue
        assert torch.isfinite(value).all() and torch.isfinite(expected[key]).all(), key
        reference = expected[key].double().reshape(frames, -1)
        error = (value.double().reshape(frames, -1) - reference).abs().amax(dim=1)
        scale = reference.abs().amax(dim=1)
        assert (error <= 1e-5 * scale + 1e-6).all(), (key, error, scale)


def _fused(
    model: torch.nn.Module,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    coord: torch.Tensor,
    box: torch.Tensor | None,
    border: BorderPlan | None = None,
) -> dict[str, torch.Tensor]:
    atomic = model.atomic_model
    values = dpa4c_canonical_compress_long_range_energy_force(
        atomic.descriptor,
        atomic.fitting_net,
        atomic.long_range,
        graph,
        atype,
        coord,
        None if border is None else border.communicator,
        box,
        fused_atom_bias(atomic, atomic),
        border=border,
    )
    names = ("energy", "atom_energy", "force", "virial", "atom_virial", "mask")
    return dict(zip(names, values, strict=True))


def _reference(
    model: torch.nn.Module,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    coord: torch.Tensor,
    box: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Differentiate the charge network and the interaction on their physical graph."""
    atomic = model.atomic_model
    inputs = GraphInputs(neighbor_graph_from_canonical(graph, atype.numel()), atype)
    topologies = build_topologies(
        atomic.required_topologies(),
        coord,
        graph.n_node,
        None if box is None else box.to(coord.device),
        atype=atype,
        topology_params=atomic.topology_params(),
    )
    with torch_operators_only():
        outputs = inputs.evaluate(model, topologies, do_atomic_virial=True)
    for name in ("virial", "atom_virial"):
        outputs[name] = outputs[name].reshape(-1, 3, 3)
    return outputs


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


def test_composed_readouts_in_inference_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both the local residual network and the charge head need feature gradients."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    config = _fused_config("les", periodic=False)
    config["fitting_net"]["resnet_dt"] = True
    config["long_range"]["channels"] = 2
    model = _perturbed_model(config)
    model.atomic_model.enable_compression(0.5)
    target = execution.Target(next(model.parameters()).device)
    request = execution.Request(
        ("energy", "atom_energy", "force", "virial", "atom_virial")
    )
    bound = execution.bind(model, request, target)
    assert bound.kernel is None
    assert {"dpa4c_graph_compress", "dpa4c_graph_compress_backward"} <= set(
        bound.operators
    )
    atype, graph, coord, box = _canonical_inputs(
        model,
        np.array([[[0.0, 0.0, 0.0], [1.0, 0.2, 0.3]]]),
        np.array([[0, 1]]),
        None,
    )
    reference = _reference(model, graph, atype, coord, box)
    expected = {
        "energy": reference["energy"].squeeze(-1),
        "atom_energy": reference["atom_energy"].squeeze(-1)[None],
        "force": reference["force"][None],
        "virial": reference["virial"],
        "atom_virial": reference["atom_virial"][None],
        "mask": reference["mask"].bool()[None],
    }

    def evaluate() -> dict[str, torch.Tensor]:
        result = bound(AtomicFrames(coord[None].clone(), atype[None].clone()))
        return {**result, "mask": result.valid("atom_energy")}

    _assert_outputs(evaluate(), expected)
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
    expected = _fused(model, graph, atype_t, coord_t, box_t)
    _assert_outputs(expected, _reference(model, graph, atype_t, coord_t, box_t))
    monkeypatch.setenv("DP_NODE_TILE", str(tile))

    points, owner, plan = periodic_images(coord_t, side, model.get_rcut())
    halo_graph = compact_graph(points, owned, model.get_rcut())
    actual = _fused(
        model,
        halo_graph,
        atype_t[owner],
        points,
        box_t,
        border=plan,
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
    monkeypatch.setenv("DP_CUDA_INFER", "2")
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
            _fused(*inputs)
        model.atomic_model.long_range.use_mesh_evaluation()
    target = execution.Target(atype_t.device)
    bound = execution.bind(model, execution.Request(("energy", "force")), target)
    assert bound.kernel is not None and bound.kernel.charge is not None
    expected = _reference(*inputs)
    _assert_outputs(_fused(*inputs), expected)
    declined = _fused(model, graph.without_source_csr(), atype_t, coord_t, box_t)
    assert not declined.pop("atom_virial").any()
    expected.pop("atom_virial")
    _assert_outputs(declined, expected)
