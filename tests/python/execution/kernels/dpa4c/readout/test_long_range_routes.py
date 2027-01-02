# SPDX-License-Identifier: LGPL-3.0-or-later
"""Kernel selection and bitwise parity of the energy and charge networks."""

import os

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.execution.kernels.matching.compact import (
    ModelParts,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.compositions.long_range import (
    _compressible_config,
    _perturbed_model,
)
from tests.python.execution.kernels.dpa4c.fixtures.graphs import (  # noqa: F401
    release_graph_template,
)
from tests.python.execution.kernels.dpa4c.fixtures.observations import (
    _cuda_kernel_names,
)
from tests.python.execution.kernels.dpa4c.readout.long_range import (
    REQUIRES_CANONICAL,
    _canonical_inputs,
)
from tests.python.execution.kernels.probes.process import (
    run_in_process,
)

pytestmark = [
    pytest.mark.usefixtures("kernel_device"),
    pytest.mark.cuda_ci,
    REQUIRES_CANONICAL,
]

#: Bit widths of the template parameters of a fused fitting shape in its route
#: key (FusedShape::key of graph_fitting.cu), from the lowest bit up.
_SHAPE_KEY_FIELDS = (9, 6, 6, 6, 6, 6, 6, 6, 7, 4)


def _fused_shape_name(key: int) -> str:
    """Return the template arguments of the fused shape of a route key, as a trace names them."""
    values = []
    for bits in _SHAPE_KEY_FIELDS:
        values.append(key & ((1 << bits) - 1))
        key >>= bits
    return "FusedShape<" + ", ".join(str(v) for v in values) + ">"


def _network_routes(regime: str) -> dict:
    """Trace the two fitting networks and compare all six outputs bitwise.

    The energy and charge networks have distinct widths, 96 and 64, so
    each launch can be attributed to its network. Untiled calls exercise
    every route of either network independently. Tiled calls mix per-layer
    and fused charge kernels between the full tile and the tail.
    """
    from deepmd.execution.binding.vacuum import (
        fused_atom_bias,
    )
    from deepmd.execution.kernels.dpa4c.readout import (
        dpa4c_canonical_compress_long_range_energy_force,
    )
    from deepmd.execution.kernels.readout.fitting import (
        FittingArguments,
        fitting_layout,
        fitting_operator_arguments,
    )
    from tools.kernels import (
        fitting_routes,
    )
    from tools.kernels.fitting_routes import (
        PER_LAYER,
        ROUTE_TABLE_MAGIC,
    )

    os.environ["DP_NODE_TILE"] = "0"
    model = _perturbed_model(_compressible_config("les", width=96, charge=(64, 64)))
    model.atomic_model.enable_compression(0.5)
    device = model.get_descriptor().compress_data.device.index
    multiprocessors = torch.cuda.get_device_properties(
        default_device()
    ).multi_processor_count
    nodes = 30 if regime == "latency" else int(32 * multiprocessors * 1.5)
    rng = np.random.default_rng(3)
    # A cluster of about one atom per 20 cubic angstroms.
    side = (20.0 * nodes) ** (1.0 / 3.0)
    coord = rng.uniform(0.0, side, (1, nodes, 3)) + 100.0
    atype = rng.integers(0, 2, (1, nodes))
    atype_t, graph, coord_t, _ = _canonical_inputs(model, coord, atype, None)
    learned, _ = model.atomic_model.fused_decomposition()
    atom_bias = fused_atom_bias(model.atomic_model, learned)
    fingerprint = [
        int(v) for v in torch.ops.deepmd.graph_fitting_route_fingerprint(device)
    ]

    def evaluate(routes: list[int], charge_routes: list[int]) -> tuple:
        return dpa4c_canonical_compress_long_range_energy_force(
            learned.descriptor,
            learned.fitting_net,
            learned.long_range,
            graph,
            atype_t,
            coord_t,
            None,
            None,
            atom_bias,
            fitting_routes=routes,
            charge_fitting_routes=charge_routes,
        )

    charge_net = learned.long_range.charge_net
    energy = fitting_operator_arguments(learned.fitting_net)
    charge = fitting_operator_arguments(charge_net)

    def choices(network: FittingArguments, size: int = nodes) -> list[int]:
        fused = torch.ops.deepmd.graph_fitting_route_choices(
            device, network.weights, size, network.activation
        )
        return [PER_LAYER, *(int(key) for key in fused)]

    def kernels(names: list[str]) -> list[str]:
        return sorted(
            {name for name in names if "fused_network_kernel" in name}
            | {"per-layer" for name in names if "layer_forward_kernel" in name}
        )

    def layer_launches(names: list[str]) -> int:
        return sum("layer_forward_kernel" in name for name in names)

    results = {}
    with torch.no_grad():
        rules = evaluate([], [])
        tables = [
            ("energy", c, [ROUTE_TABLE_MAGIC, *fingerprint, 1, c], [])
            for c in choices(energy)
        ]
        charge_choices = choices(charge)
        tables += [
            ("charge", c, [], [ROUTE_TABLE_MAGIC, *fingerprint, 1, c])
            for c in charge_choices
        ]
        rule = int(
            torch.ops.deepmd.graph_fitting_route_rule(
                charge.weights, nodes, charge.activation
            )
        )
        measured = next((c for c in charge_choices if c != rule), None)
        if measured is not None:
            parts = ModelParts.resolve(model.atomic_model)
            assert parts is not None
            device_id = torch.device("cuda", device)
            workload = fitting_routes._workload(parts, device_id)
            energy_key = fitting_routes._layout_key(fitting_layout(learned.fitting_net))
            charge_key = fitting_routes._layout_key(fitting_layout(charge_net))
            table = (ROUTE_TABLE_MAGIC, *fingerprint, 1, measured)
            cache = {(workload, energy_key): (), (workload, charge_key): table}
            energy_routes, charge_routes = fitting_routes.tune_fitting_routes(
                model, device_id, cache
            )
            assert not energy_routes and charge_routes == list(table)
            tables.append(("charge", measured, energy_routes, charge_routes))
        for network, choice, routes, charge_routes in tables:
            routed = evaluate(routes, charge_routes)
            equal = all(
                torch.equal(expected, actual)
                for expected, actual in zip(rules, routed, strict=True)
            )
            names = _cuda_kernel_names(lambda: evaluate(routes, charge_routes))
            launched = kernels(names)
            results[f"{network} {choice}"] = {"equal": equal, "kernels": launched}
        rules_kernels = kernels(_cuda_kernel_names(lambda: evaluate([], [])))
        # Distinct run counts distinguish an override for each full tile
        # from an override for the single short tail.
        tile = nodes // 3 + 1
        tail = nodes - 2 * tile
        os.environ["DP_NODE_TILE"] = str(tile)
        tiled_rules = evaluate([], [])
        fused_tail, fused_full = choices(charge, tail)[1:2], choices(charge, tile)[1:2]
        mixed = {}
        fused_layers = None

        def two_runs(tail_route: int, full_route: int) -> list[int]:
            return [ROUTE_TABLE_MAGIC, *fingerprint, 2, tail, tail_route, full_route]

        if fused_tail and fused_full:
            # The per-layer kernels of the energy fitting alone.
            table = two_runs(*fused_tail, *fused_full)
            names = _cuda_kernel_names(lambda: evaluate([], table))
            fused_layers = layer_launches(names)
            pairs = [(PER_LAYER, *fused_full), (*fused_tail, PER_LAYER)]
            for tail_route, full_route in pairs:
                table = two_runs(tail_route, full_route)
                routed = evaluate([], table)
                equal = all(
                    torch.equal(expected, actual)
                    for expected, actual in zip(tiled_rules, routed, strict=True)
                )
                names = _cuda_kernel_names(lambda: evaluate([], table))
                mixed[f"{tail_route} {full_route}"] = {
                    "equal": equal,
                    "kernels": kernels(names),
                    "layers": layer_launches(names),
                }
    return {
        "rules": rules_kernels,
        "routes": results,
        "mixed": mixed,
        "fused_layers": fused_layers,
    }


@pytest.fixture(scope="module", params=["latency", "throughput"])
def route_report(request: pytest.FixtureRequest) -> dict:
    """Collect CUPTI events in a fresh process for each run size."""
    return run_in_process(_network_routes, request.param)


def _shapes(kernels: list[str], width: int) -> list[str]:
    return [k for k in kernels if f"FusedShape<{width}," in k]


def test_every_network_route_returns_the_bits_of_the_rules(route_report: dict) -> None:
    """Each route preserves the rule result without affecting the other network."""
    from tools.kernels.fitting_routes import (
        PER_LAYER,
    )

    rules, results = route_report["rules"], route_report["routes"]
    for label, result in results.items():
        network, choice = label.split()[0], int(label.split()[1])
        assert result["equal"], label
        width, other = (96, 64) if network == "energy" else (64, 96)
        own = _shapes(result["kernels"], width)
        if choice == PER_LAYER:
            assert not own and "per-layer" in result["kernels"], (label, result)
        else:
            shape = _fused_shape_name(choice)
            assert own and all(shape in k for k in own), (label, result)
        assert _shapes(result["kernels"], other) == _shapes(rules, other), (
            label,
            result,
            rules,
        )


def test_charge_routes_can_differ_between_tiles_and_tail(route_report: dict) -> None:
    """The two full tiles and the short tail can take different routes."""
    from tools.kernels.fitting_routes import (
        PER_LAYER,
    )

    if not route_report["mixed"]:
        pytest.skip("The device has no fused charge route for both full and tail runs")
    for label, result in route_report["mixed"].items():
        assert result["equal"], label
        assert _shapes(result["kernels"], 64), (label, result)
        # The charge network has two layers. A per-layer override on the
        # full tiles adds four projections, and one on the tail adds two.
        tail_route, _ = map(int, label.split())
        extra = 2 if tail_route == PER_LAYER else 4
        assert result["layers"] == route_report["fused_layers"] + extra, (
            label,
            route_report,
        )


@pytest.mark.parametrize(
    ("charge_width", "charge_supported"), [(64, True), (96, True), (64, False)]
)
def test_the_route_tuner_measures_the_charge_network(
    monkeypatch: pytest.MonkeyPatch, charge_width: int, charge_supported: bool
) -> None:
    """Tune each supported network key once and leave unsupported heads on rules."""
    from deepmd.execution.kernels.readout.fitting import (
        FittingArguments,
        fitting_layout,
    )
    from tools.kernels import (
        fitting_routes,
    )

    config = _compressible_config("les", width=96, charge=(charge_width, charge_width))
    config["long_range"]["charge_net"].update(
        activation_function="silu", resnet_dt=False
    )
    model = build(config).to(default_device()).eval()
    model.atomic_model.enable_compression(0.5)
    learned, _ = model.atomic_model.fused_decomposition()
    energy_key = fitting_routes._layout_key(fitting_layout(learned.fitting_net))
    charge_key = fitting_routes._layout_key(
        fitting_layout(learned.long_range.charge_net)
    )
    assert (energy_key == charge_key) == (charge_width == 96)

    measured = []

    def choices(
        device: int, weights: list[torch.Tensor], nodes: int, activation: int
    ) -> list[int]:
        # The full tile may be the only supported run size.
        supported = weights[0].shape[1] == 96 or charge_supported
        return [1] if supported and nodes == 512 else []

    def measure(
        bench: object, network: FittingArguments, largest: int
    ) -> tuple[list[int], list[int]]:
        measured.append(int(network.weights[0].shape[1]))
        return [], [fitting_routes.RULES]

    tables: dict = {}
    monkeypatch.setattr(fitting_routes, "_measure", measure)
    monkeypatch.setattr(torch.ops.deepmd, "graph_fitting_route_choices", choices)
    monkeypatch.setenv("DP_NODE_TILE", "512")
    parts = ModelParts.resolve(model.atomic_model)
    assert parts is not None
    device = default_device()
    energy, charge = fitting_routes.tune_fitting_routes(model, device, tables)
    workload = fitting_routes._workload(parts, device)
    assert workload.largest == 512
    expected = {energy_key: 96}
    if charge_supported:
        expected[charge_key] = charge_width
    assert set(tables) == {(workload, key) for key in expected}
    assert sorted(measured) == sorted(expected.values())
    assert energy and bool(charge) == charge_supported
    monkeypatch.setenv("DP_NODE_TILE", "1024")
    assert fitting_routes.tune_fitting_routes(model, device, tables) == [[], []]


def test_charge_failure_discards_only_the_current_measurements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failure on the second head cannot publish the first head's table."""
    from unittest.mock import (
        Mock,
    )

    from tools.kernels import (
        fitting_routes,
    )

    model = _perturbed_model(_compressible_config("les", width=96, charge=(64, 64)))
    model.atomic_model.enable_compression(0.5)
    parts = ModelParts.resolve(model.atomic_model)
    assert parts is not None
    device = default_device()
    monkeypatch.setenv("DP_NODE_TILE", "512")
    workload = fitting_routes._workload(parts, device)
    table = fitting_routes._encode_table(
        workload.fingerprint, [], [fitting_routes.RULES]
    )
    previous = {(workload, ()): table}
    tables = previous.copy()
    tune = Mock(side_effect=[table, RuntimeError("charge benchmark unavailable")])
    monkeypatch.setattr(fitting_routes, "_tune_network", tune)
    assert fitting_routes.tune_fitting_routes(model, device, tables) == [[], []]
    assert tune.call_count == 2
    assert tables == previous
