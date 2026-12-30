# SPDX-License-Identifier: LGPL-3.0-or-later
"""Kernel selection and bitwise parity of the energy and charge networks."""

import os

import numpy as np
import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.programs.contract import (
    resolve_canonical_lower,
)
from deepmd.execution.runtime import (
    env,
)

from ....support.long_range import (
    _compressible_config,
    _perturbed_model,
)
from .long_range import (
    REQUIRES_CANONICAL,
    _canonical_inputs,
)
from .support import (
    _cuda_kernel_names,
    _run_in_process,
)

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
    from deepmd.execution.bindings.vacuum import (
        fused_atom_bias,
    )
    from deepmd.execution.kernels.dpa4c.canonical_long_range import (
        dpa4c_canonical_compress_long_range_energy_force,
    )
    from deepmd.execution.kernels.fitting.gpu.nv import (
        fitting_routes,
    )
    from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
        PER_LAYER,
        ROUTE_TABLE_MAGIC,
    )
    from deepmd.execution.kernels.fitting.graph import (
        fitting_operator_arguments,
    )

    model = _perturbed_model(_compressible_config("les", width=96, charge=(64, 64)))
    model.atomic_model.enable_compression(0.5)
    route = resolve_canonical_lower(model, device=env.DEVICE)
    device = route.device.index
    multiprocessors = torch.cuda.get_device_properties(env.DEVICE).multi_processor_count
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

    def choices(width: int, size: int = nodes) -> list[int]:
        fused = torch.ops.deepmd.graph_fitting_route_choices(device, width, size)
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
            for c in choices(96)
        ]
        tables += [
            ("charge", c, [], [ROUTE_TABLE_MAGIC, *fingerprint, 1, c])
            for c in choices(64)
        ]
        charge_net = learned.long_range.charge_net
        rule = int(
            torch.ops.deepmd.graph_fitting_route_rule(
                fitting_operator_arguments(charge_net).weights, nodes
            )
        )
        measured = next(c for c in choices(64) if c != rule)
        workload = fitting_routes._workload(route)
        key = (workload, fitting_routes.network_key(charge_net))
        table = (ROUTE_TABLE_MAGIC, *fingerprint, 1, measured)
        fitting_routes._ROUTE_TABLES[key] = table
        energy_routes, charge_routes = fitting_routes.fitting_routes(route)
        assert not energy_routes and charge_routes == list(table)
        tables.append(("charge-measured", measured, energy_routes, charge_routes))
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
        # One full run and a shorter tail, of which one takes the per-layer
        # kernels of the charge network and the other a fused shape, against
        # both on fused shapes.
        tile = nodes // 2 + 1
        tail = nodes - tile
        os.environ["DP_NODE_TILE"] = str(tile)
        tiled_rules = evaluate([], [])
        fused_tail, fused_full = choices(64, tail)[1:2], choices(64, tile)[1:2]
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
        del os.environ["DP_NODE_TILE"]
    return {
        "rules": rules_kernels,
        "routes": results,
        "mixed": mixed,
        "fused_layers": fused_layers,
    }


@REQUIRES_CANONICAL
@pytest.mark.parametrize("regime", ["latency", "throughput"])  # run size regime
def test_every_network_route_returns_the_bits_of_the_rules(
    regime: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each route preserves the bits of the rule selected for the same tile size.

    Run CUPTI in a fresh process to avoid losing events late in a suite.
    The two regimes use fewer and more 32-node panels than multiprocessors.
    """
    from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
        PER_LAYER,
    )

    monkeypatch.setenv("DP_NODE_TILE", "0")
    report = _run_in_process(_network_routes, regime)
    rules, results = report["rules"], report["routes"]
    fused = [label for label in results if int(label.split()[1]) != PER_LAYER]
    assert any(label.startswith("charge") for label in fused), (
        "no fused shape of the charge network runs on this device"
    )

    def shapes(kernels: list[str], width: int) -> list[str]:
        return [k for k in kernels if f"FusedShape<{width}," in k]

    for label, result in results.items():
        network, choice = label.split()[0], int(label.split()[1])
        assert result["equal"], label
        width, other = (96, 64) if network == "energy" else (64, 96)
        own = shapes(result["kernels"], width)
        if choice == PER_LAYER:
            assert not own and "per-layer" in result["kernels"], (label, result)
        else:
            shape = _fused_shape_name(choice)
            assert own and all(shape in k for k in own), (label, result)
        assert shapes(result["kernels"], other) == shapes(rules, other), (
            label,
            result,
            rules,
        )
    assert report["mixed"], "no fused shape of the charge network serves both runs"
    for label, result in report["mixed"].items():
        assert result["equal"], label
        assert shapes(result["kernels"], 64), (label, result)
        # The run of the per-layer kernels of the charge network adds layer
        # launches to those of the energy fitting.
        assert result["layers"] > report["fused_layers"], (label, result, report)


@REQUIRES_CANONICAL
@pytest.mark.parametrize("charge_width", [64, 96])  # charge network width
def test_the_route_tuner_measures_the_charge_network(
    monkeypatch: pytest.MonkeyPatch, charge_width: int
) -> None:
    """The route tuner measures the charge network of a fused module apart.

    The tuner records a table for the energy fitting and one for the charge
    network, each under its own network key, which the energy model passes to
    the fused long-range operator; a charge network of the shape of the
    energy fitting shares its key and its table, measured once. The
    measurement itself is replaced by a stand-in that records which network
    it times.
    """
    from deepmd.execution.kernels.fitting.gpu.nv import (
        fitting_routes,
    )
    from deepmd.execution.kernels.fitting.graph import (
        FittingArguments,
        fitting_operator_arguments,
    )

    config = _compressible_config("les", width=96, charge=(charge_width, charge_width))
    config["long_range"]["charge_net"].update(
        activation_function="silu", resnet_dt=False
    )
    model = get_model(config).to(env.DEVICE).eval()
    model.atomic_model.enable_compression(0.5)
    learned, _ = model.atomic_model.fused_decomposition()
    energy_key = fitting_routes.network_key(learned.fitting_net)
    charge_key = fitting_routes.network_key(learned.long_range.charge_net)
    assert energy_key is not None and charge_key is not None
    assert (energy_key == charge_key) == (charge_width == 96)

    measured = []

    def measure(
        bench: object, network: FittingArguments, largest: int
    ) -> tuple[list[int], list[int]]:
        measured.append(int(network.weights[0].shape[1]))
        return [], [fitting_routes.RULES]

    tables: dict = {}
    monkeypatch.setattr(fitting_routes, "_ROUTE_TABLES", tables)
    monkeypatch.setattr(fitting_routes, "_measure", measure)
    monkeypatch.setenv("DP_NODE_TILE", "512")
    route = resolve_canonical_lower(model, device=env.DEVICE)
    fitting_routes.tune_fitting_routes(model, 0, env.DEVICE, route=route)
    workload = fitting_routes._workload(route)
    assert workload.largest == 512
    assert set(tables) == {(workload, energy_key), (workload, charge_key)}
    assert sorted(measured) == sorted({96, charge_width})
    assert all(fitting_routes.fitting_routes(route))
    monkeypatch.setenv("DP_NODE_TILE", "1024")
    assert fitting_routes.fitting_routes(route) == [[], []]
    for network in (learned.fitting_net, learned.long_range.charge_net):
        widths = [int(w.shape[1]) for w in fitting_operator_arguments(network).weights]
        assert widths[0] in measured
