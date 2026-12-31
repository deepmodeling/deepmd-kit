# SPDX-License-Identifier: LGPL-3.0-or-later
"""Selection, recording and replay of compact energy fitting routes."""

import logging
import math
import os
import pathlib
import types
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)
from unittest.mock import (
    Mock,
    patch,
)

import pytest
import torch

from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)
from deepmd.execution.kernels.dpa4c.canonical import (
    dpa4c_canonical_compress_energy_force,
)
from deepmd.execution.kernels.dpa4c.tables import (
    build_compression_artifacts,
)
from deepmd.execution.kernels.fitting.gpu.nv import (
    fitting_routes,
)
from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
    PER_LAYER,
    ROUTE_TABLE_MAGIC,
    RULES,
)
from deepmd.execution.kernels.fitting.graph import (
    fitting_operator_arguments,
)
from deepmd.execution.programs.contract import (
    resolve_canonical_lower,
)

from .dpa4c.support import release_graph_template  # noqa: F401
from .dpa4c.support import (
    _GPU,
    _build_descriptor,
    _canonical_cluster,
    _cuda_kernel_names,
    _energy_fitting,
    _require_cuda_shape,
)
from .process import (
    run_in_process,
)

pytestmark = _GPU


def _route_case(node_count: int) -> tuple[DescrptDPA4C, Any, torch.Tensor]:
    """Return a compressed descriptor and the canonical graph of ``node_count`` atoms."""
    descriptor = _build_descriptor(8, 2, 0)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    _, graph, atype = _canonical_cluster(
        descriptor, node_count=node_count, side=5.0 * (node_count / 40) ** (1.0 / 3.0)
    )
    return descriptor, graph, atype


def _single_route(choice: int) -> list[int]:
    """Return the fitting-route table that names ``choice`` for every run size."""
    fingerprint = torch.ops.deepmd.graph_fitting_route_fingerprint(
        torch.cuda.current_device()
    )
    return [ROUTE_TABLE_MAGIC, *fingerprint, 1, choice]


def _fitting_kernels(call: Callable[[], Any], *, frozen: bool = False) -> list[str]:
    """Return the kinds of the fitting kernels that ``call`` launches, sorted.

    A trace that records no CUDA kernel at all fails the check rather than
    reading as a route without fitting kernels.
    """
    names = _cuda_kernel_names(call)
    if frozen:
        assert not any("transpose_weights_kernel" in name for name in names)
    kinds = set()
    for name in names:
        if "fused_network_kernel" in name:
            kinds.add("fused")
        elif "layer_forward_kernel" in name:
            kinds.add("per-layer")
    return sorted(kinds)


def _assert_same_outputs(
    actual: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    route: int | tuple[int, int],
) -> None:
    names = (
        "energy",
        "atom_energy",
        "force",
        "virial",
        "atom_virial",
        "force_mag",
        "mask",
    )
    for name, result, reference in zip(names, actual, expected, strict=True):
        assert torch.equal(result, reference), (route, name)


#: Run sizes of the route cases, in multiprocessors of the device: a run of
#: fewer 32-node panels than multiprocessors and one of more.
_ROUTE_RUNS = {"latency": 0.5, "throughput": 3.5}


@pytest.mark.parametrize(
    ("width", "run"),
    [
        (64, "latency"),
        (96, "latency"),
        (96, "throughput"),
        (192, "throughput"),
        (256, "latency"),
        (384, "throughput"),
    ],
)
def test_every_fitting_route_returns_the_bits_of_the_rules(
    width: int, run: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every eligible route must preserve all seven outputs bit for bit."""
    monkeypatch.setenv("DP_NODE_TILE", "0")
    multiprocessors = torch.cuda.get_device_properties("cuda").multi_processor_count
    node_count = int(32 * multiprocessors * _ROUTE_RUNS[run])
    descriptor, graph, atype = _route_case(node_count)
    fitting = _energy_fitting(descriptor, width, 3, seed=31)
    bias = fitting.bias_atom_e[:, 0]
    rules = dpa4c_canonical_compress_energy_force(
        descriptor, fitting, graph, atype, bias, fitting_routes=[]
    )
    weights = fitting_operator_arguments(fitting).weights
    choices = [
        PER_LAYER,
        *torch.ops.deepmd.graph_fitting_route_choices(
            torch.cuda.current_device(), weights, node_count
        ),
    ]
    for choice in choices:
        table = _single_route(choice)
        resolved = torch.ops.deepmd.graph_fitting_route_resolve(
            weights, node_count, table
        )
        assert resolved == choice
        routed = dpa4c_canonical_compress_energy_force(
            descriptor,
            fitting,
            graph,
            atype,
            bias,
            fitting_routes=table,
        )
        _assert_same_outputs(routed, rules, choice)


def _tiled_routes() -> None:
    """Resolve full tiles and their tail independently and preserve every output."""
    device = torch.cuda.current_device()
    multiprocessors = torch.cuda.get_device_properties(device).multi_processor_count
    width = 96
    tile, tail = int(32 * multiprocessors * _ROUTE_RUNS["throughput"]), 100
    descriptor, graph, atype = _route_case(2 * tile + tail)
    fitting = _energy_fitting(descriptor, width, 3, seed=31)
    bias = fitting.bias_atom_e[:, 0]
    network = fitting_operator_arguments(fitting)
    weights = network.weights
    fingerprint = torch.ops.deepmd.graph_fitting_route_fingerprint(device)

    def run(table: list[int]) -> tuple[torch.Tensor, ...]:
        return dpa4c_canonical_compress_energy_force(
            descriptor, fitting, graph, atype, bias, fitting_routes=table
        )

    def standalone(table: list[int]) -> torch.Tensor:
        x = weights[0].new_zeros((len(atype), weights[0].shape[0]))
        return torch.ops.deepmd.graph_fitting_energy_gradient.routed(
            x,
            atype,
            weights,
            network.biases,
            network.residuals,
            network.head_weight,
            network.head_bias,
            bias,
            network.activation,
            bias.new_ones(len(atype), dtype=torch.float64),
            tile,
            x.new_empty(0),
            table,
        )

    os.environ["DP_NODE_TILE"] = "0"
    reference = run([])
    os.environ["DP_NODE_TILE"] = str(tile)
    combinations = [(PER_LAYER, RULES), (RULES, PER_LAYER), (PER_LAYER, PER_LAYER)]
    tail_shapes = torch.ops.deepmd.graph_fitting_route_choices(device, weights, tail)
    full_shapes = torch.ops.deepmd.graph_fitting_route_choices(device, weights, tile)
    if tail_shapes and full_shapes:
        combinations.extend(
            [
                (tail_shapes[-1], full_shapes[0]),
                (PER_LAYER, full_shapes[0]),
                (tail_shapes[-1], PER_LAYER),
            ]
        )
    for tail_route, full_route in combinations:
        table = [ROUTE_TABLE_MAGIC, *fingerprint, 2, tail, tail_route, full_route]
        for size, route in ((tail, tail_route), (tile, full_route)):
            if route != RULES:
                resolved = torch.ops.deepmd.graph_fitting_route_resolve(
                    weights, size, table
                )
                assert resolved == route, (size, route)
        _assert_same_outputs(run(table), reference, (tail_route, full_route))
        # Two full tiles and one tail distinguish the two override directions.
        if RULES in (tail_route, full_route) or (tail_route > 0) == (full_route > 0):
            continue
        per_layer = 1 if tail_route == PER_LAYER else 2
        for call in (run, standalone):
            names = _cuda_kernel_names(lambda call=call, table=table: call(table))
            fused = sum("fused_network_kernel" in name for name in names)
            layers = sum("layer_forward_kernel" in name for name in names)
            assert (fused, layers) == (3 - per_layer, len(weights) * per_layer)


def test_tiled_call_routes_full_runs_and_tail() -> None:
    """Check launch counts in a separate process with an independent profiler."""
    run_in_process(_tiled_routes)


def _route_tables() -> dict[str, list[int]]:
    """Return the tables of the routing cases, by name."""
    per_layer = _single_route(PER_LAYER)
    foreign = list(per_layer)
    foreign[2] += 1  # the multiprocessor count of the fingerprint
    return {
        "empty": [],
        "rules": _single_route(RULES),
        "per-layer": per_layer,
        "foreign": foreign,
        "malformed": per_layer[:-1],
        "unknown shape": _single_route(0x7FFF_FFFF_FFFF),
    }


def _traced_routes() -> dict[str, dict[str, Any]]:
    """Record both the selected route and the kernels it launches on one graph."""
    nodes = 32 * torch.cuda.get_device_properties("cuda").multi_processor_count * 4
    descriptor, graph, atype = _route_case(nodes)
    fitting = _energy_fitting(descriptor, 192, 3, seed=31)
    weights = list(fitting_operator_arguments(fitting).weights)
    bias = fitting.bias_atom_e[:, 0]
    results = {}
    for name, table in _route_tables().items():
        results[name] = {
            "route": torch.ops.deepmd.graph_fitting_route_resolve(
                weights, nodes, table
            ),
            "kernels": _fitting_kernels(
                lambda table=table: dpa4c_canonical_compress_energy_force(
                    descriptor, fitting, graph, atype, bias, fitting_routes=table
                )
            ),
        }
    return results


def test_route_table_selection_and_fallback() -> None:
    """The default route for four waves of width-192 panels uses a fused kernel.

    Only an applicable per-layer override should change the selected route.
    """
    default = {"route": RULES, "kernels": ["fused"]}
    assert run_in_process(_traced_routes) == {
        "empty": default,
        "rules": default,
        "per-layer": {"route": PER_LAYER, "kernels": ["per-layer"]},
        "foreign": default,
        "malformed": default,
        "unknown shape": default,
    }


def _route_model(
    compressed: bool = True,
    *,
    n_blocks: int = 1,
    resnet_dt: bool = False,
    channels: int = 8,
    neuron: tuple[int, ...] = (192, 192, 192),
) -> Any:
    """Return a DPA4C energy model for route measurement and export."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    model = (
        get_model(
            {
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "dpa4c",
                    "rcut": 4.0 if n_blocks == 1 else [4.0, 3.0],
                    "n_blocks": n_blocks,
                    "channels": channels,
                    "lmax": 2,
                    "n_radial": 8,
                    "precision": "float32",
                    "seed": 3,
                },
                "fitting_net": {
                    "type": "ener",
                    "neuron": list(neuron),
                    "activation_function": "silu",
                    "precision": "float32",
                    "resnet_dt": resnet_dt,
                    "seed": 3,
                },
            }
        )
        .to("cpu")
        .eval()
    )
    if compressed:
        model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    return model


def _frozen_route_kernels(directory: str) -> dict[str, Any]:
    """Freeze the routing model under two held tables; return what each archive does.

    The tuner skips a network whose table it holds, so a table set beforehand
    stands for a measured one. Each archive is frozen to ``directory`` and run
    through AOTInductor, as a deployment runs it. Returns, for the table that
    names the per-layer kernels and for no table, the table argument of the
    fused operator in the exported program and the fitting kernels that the
    archive launches.
    """
    from torch._inductor import (
        aoti_load_package,
    )

    from deepmd.execution.neighbor.canonical_graph import (
        canonical_index_bytes,
    )
    from deepmd.export import (
        package,
    )
    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    os.environ["DP_CUDA_INFER"] = "2"
    model = _route_model()
    device = torch.device("cuda", torch.cuda.current_device())
    route = resolve_canonical_lower(model, device=device)
    workload = fitting_routes._workload(route)
    key = fitting_routes.network_key(route.fitting_networks[0])
    multiprocessors = torch.cuda.get_device_properties(device).multi_processor_count
    node_count = 32 * multiprocessors * 4
    graph = fitting_routes._bulk_graph(4.0, node_count, device)
    atype = torch.arange(node_count, device=device) % 2
    inputs = (
        atype,
        graph.n_node,
        graph.n_local,
        canonical_index_bytes(graph.source),
        graph.edge_vec,
        graph.destination_row_ptr,
        graph.source_row_ptr,
        graph.source_order,
    )
    results = {}
    for name, table in (
        ("per-layer", _single_route(PER_LAYER)),
        ("rules", []),
    ):
        fitting_routes._ROUTE_TABLES[(workload, key)] = tuple(table)
        archive = os.path.join(directory, f"{name}.pt2")
        # Inspect the very program compiled for deployment.
        with patch.object(
            package, "compile_lower_package", wraps=package.compile_lower_package
        ) as compile_calls:
            deserialize_to_file(
                archive,
                {"model": model.serialize()},
                do_atomic_virial=True,
                lower_kind="dpa_canonical",
                with_comm=False,
            )
        compile_calls.assert_called_once()
        program = compile_calls.call_args.args[0]
        # The table is the ``fitting_routes`` argument of the schema; a call
        # that leaves it to its default of no table records none.
        schema = torch.ops.deepmd.dpa4c_canonical_compress_energy_force.default._schema
        position = [argument.name for argument in schema.arguments].index(
            "fitting_routes"
        )
        literals = [
            node.args[position]
            if len(node.args) > position
            else node.kwargs.get("fitting_routes")
            for node in program.graph_module.graph.nodes
            if "dpa4c_canonical_compress_energy_force" in str(node.target)
        ]
        runner = aoti_load_package(archive)
        results[name] = {
            "literals": [None if v is None else [int(x) for x in v] for v in literals],
            "kernels": _fitting_kernels(
                lambda runner=runner: runner(*inputs), frozen=True
            ),
        }
    return results


def test_the_measured_routes_reach_the_frozen_program(tmp_path: pathlib.Path) -> None:
    """AOTInductor must run the route recorded in the exported graph."""
    results = run_in_process(_frozen_route_kernels, str(tmp_path))
    assert results == {
        "per-layer": {
            "literals": [_single_route(PER_LAYER)],
            "kernels": ["per-layer"],
        },
        "rules": {"literals": [None], "kernels": ["fused"]},
    }


def test_canonical_freeze_autotune_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed benchmark preserves the default routes without hiding an unsupported fitting."""
    from deepmd.dpmodel.serialization import (
        CANONICAL_LOWER_KIND,
    )
    from deepmd.execution.runtime import (
        env,
    )

    from ...export.export_helpers import (
        trace_model,
    )

    monkeypatch.setattr(env, "DEVICE", torch.device("cuda"))
    monkeypatch.setattr(fitting_routes, "_ROUTE_TABLES", {})
    tune = Mock(side_effect=RuntimeError("fitting benchmark unavailable"))
    monkeypatch.setattr(fitting_routes, "_tune_network", tune)
    model = _route_model()
    _require_cuda_shape(model.get_descriptor())
    with caplog.at_level(
        logging.WARNING, logger="deepmd.execution.kernels.launch.autotune"
    ):
        traced = trace_model(
            {"model": model.serialize()}, lower_kind=CANONICAL_LOWER_KIND, aoti=True
        )
    tune.assert_called_once()
    assert "graph_fitting_routes" in caplog.text
    assert not fitting_routes._ROUTE_TABLES
    assert traced.metadata["canonical_evaluator"] == "dpa4c"

    unsupported = _route_model(n_blocks=2, resnet_dt=True)
    with pytest.raises(ValueError, match="compact canonical operators"):
        trace_model(
            {"model": unsupported.serialize()},
            lower_kind=CANONICAL_LOWER_KIND,
            aoti=True,
        )
    tune.assert_called_once()


def test_the_route_tuner_leaves_other_models_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip network tuning for models and lowerings without fused fitting."""
    from deepmd.execution.kernels.launch.autotune import (
        run_autotune,
    )

    tables: dict = {}
    monkeypatch.setattr(fitting_routes, "_ROUTE_TABLES", tables)
    device = torch.device("cuda", torch.cuda.current_device())
    for layers in ((64, 96), (64,) * 9):
        model = _route_model(neuron=layers)
        route = resolve_canonical_lower(model, device=device)
        assert route.fitting_networks
        fitting_routes.tune_fitting_routes(model, 0, device, route=route)
        assert not tables
    tune = Mock()
    monkeypatch.setattr(fitting_routes, "_tune_network", tune)
    for model in (_route_model(compressed=False), torch.nn.Linear(2, 2)):
        fitting_routes.tune_fitting_routes(
            model, 0, device, route=resolve_canonical_lower(model, device=device)
        )
        tune.assert_not_called()
    model = _route_model()
    run_autotune(model, device, "graph")
    tune.assert_not_called()
    assert tables == {}
    route = resolve_canonical_lower(model, device=device)
    assert fitting_routes.fitting_routes(route) == [[]]


def test_a_measured_table_names_only_its_departures_from_the_rules() -> None:
    """Keep only measured departures from the rule for the current device.

    The synthetic winner switches inside a band. Probe both sides of every
    band boundary and of the switch found by bisection.
    """
    fitting = _energy_fitting(_build_descriptor(8), 192, 3, seed=31)
    network = fitting_operator_arguments(fitting)
    ws = network.weights
    device = torch.device("cuda", torch.cuda.current_device())
    largest, block = fitting_routes.MAX_RUN_NODES, fitting_routes.BLOCK
    bands = [
        int(bound)
        for bound in torch.ops.deepmd.graph_fitting_route_bands(
            device.index, int(ws[0].shape[1]), int(ws[0].shape[0]), largest
        )
    ]
    multiprocessors = torch.cuda.get_device_properties(device).multi_processor_count
    band = next(
        index
        for index in range(1, len(bands) - 1)
        if bands[index - 1] >= 32 * multiprocessors
        and bands[index] - bands[index - 1] >= 4 * block
    )
    start = block * (math.ceil((bands[band - 1] + 1) / block) + 1)
    end = bands[band + 1]

    def winner(node_count: int, rule: int, choices: list[int]) -> int:
        return PER_LAYER if start < node_count <= end else rule

    bounds, choices = fitting_routes._measure(
        types.SimpleNamespace(device=device, winner=winner), network, largest
    )
    probes = {1, *(size + d for size in (*bands, start, end) for d in (0, 1))}
    expected_choices = []
    for node_count in sorted(size for size in probes if size <= largest):
        rule = int(torch.ops.deepmd.graph_fitting_route_rule(ws, node_count))
        fastest = winner(node_count, rule, [])
        recorded = next(
            choice
            for bound, choice in zip([*bounds, largest], choices, strict=True)
            if node_count <= bound
        )
        expected = RULES if fastest == rule else fastest
        if not expected_choices or expected_choices[-1] != expected:
            expected_choices.append(expected)
        assert recorded == expected, node_count
    # A device that already routes every run per layer has no departure.
    assert choices == expected_choices


def test_the_route_tuner_times_the_first_block_of_several(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capture the first block for tuning without dropping blocks from the model."""
    from deepmd.execution.programs.contract import (
        CanonicalStatus,
    )

    model = _route_model(n_blocks=2, channels=32, neuron=(64, 64))
    device = torch.device("cuda", torch.cuda.current_device())
    route = resolve_canonical_lower(model, device=device)
    assert route.status is CanonicalStatus.SELECTED
    (fitting,) = route.fitting_networks
    monkeypatch.setenv("DP_NODE_TILE", "512")
    workload = fitting_routes._workload(route)
    bench = fitting_routes._BlockBench(
        route, workload, fitting, fitting.bias_atom_e[:, 0]
    )
    assert not bench.descriptor.has_message_passing()
    assert model.get_descriptor().has_message_passing()
    graphs = bench._capture(bench._inputs(512), [RULES], 0)
    assert list(graphs) == [RULES]


def test_the_route_tuner_measures_a_table_that_changes_no_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A measured route table must preserve every output of the rule-based launch.

    The routing model is measured over the run sizes of a node tile of 16,384.
    The table carries the fingerprint of the device and increasing bounds
    below the tile, and names on every interval the rules or a route that the
    operator takes there. On a bulk system at the upper end of every interval,
    the operator gives the outputs of the rules bit for bit under it.
    """
    tables: dict = {}
    monkeypatch.setattr(fitting_routes, "_ROUTE_TABLES", tables)
    # The numerical check needs a real table and CUDA captures. Device clock
    # stabilization is only material to the choice of the fastest route.
    monkeypatch.setattr(fitting_routes, "LEAD_IN_MS", 2.0)
    monkeypatch.setattr(fitting_routes, "LEAD_IN_CHUNK_MS", 1.0)
    monkeypatch.setattr(fitting_routes, "TRAIN_MS", 1.0)
    monkeypatch.setenv("DP_NODE_TILE", "16384")
    device = torch.device("cuda", torch.cuda.current_device())
    model = _route_model()
    route = resolve_canonical_lower(model, device=device)
    fitting_routes.tune_fitting_routes(model, 0, device, route=route)
    learned = model.atomic_model.fused_decomposition()[0]
    fitting = learned.fitting_net.to(device).eval()
    weights = list(fitting_operator_arguments(fitting).weights)
    if not any(
        torch.ops.deepmd.graph_fitting_route_choices(device.index, weights, nodes)
        for nodes in (1, 16384)
    ):
        assert not tables
        assert all(
            torch.ops.deepmd.graph_fitting_route_rule(weights, nodes) == PER_LAYER
            for nodes in (1, 16384)
        )
        return
    (table,) = fitting_routes.fitting_routes(route)
    assert list(tables.values()) == [tuple(table)]
    fingerprint = list(fitting_routes._fingerprint(device))
    header = 1 + len(fingerprint)
    assert table[:header] == [ROUTE_TABLE_MAGIC, *fingerprint]
    intervals = table[header]
    bounds = table[header + 1 : header + intervals]
    choices = table[header + intervals :]
    assert len(choices) == intervals
    assert bounds == sorted(set(bounds)) and all(0 < b < 16384 for b in bounds)
    descriptor = learned.descriptor.to(device).eval()
    bias = fitting.bias_atom_e[:, 0]
    for node_count, choice in zip([*bounds, 16384], choices, strict=True):
        if choice != RULES:
            resolved = torch.ops.deepmd.graph_fitting_route_resolve(
                weights, node_count, table
            )
            assert resolved == choice, node_count
        graph = fitting_routes._bulk_graph(4.0, node_count, device)
        atype = torch.arange(node_count, device=device) % 2
        rules = dpa4c_canonical_compress_energy_force(
            descriptor, fitting, graph, atype, bias, fitting_routes=[]
        )
        routed = dpa4c_canonical_compress_energy_force(
            descriptor, fitting, graph, atype, bias, fitting_routes=table
        )
        _assert_same_outputs(routed, rules, (node_count, choice))
