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

import pytest
import torch

from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)
from deepmd.execution.kernels.dpa4c.graph_compress import (
    build_compression_artifacts,
)
from deepmd.execution.kernels.fitting.gpu.nv import (
    fitting_routes,
)
from deepmd.execution.programs.contract import (
    resolve_canonical_lower,
)

from .dpa4c import release_graph_template  # noqa: F401
from .dpa4c import (
    _GPU,
    _build_descriptor,
    _canonical_cluster,
    _require_cuda_shape,
    _run_in_process,
)

pytestmark = pytest.mark.usefixtures("release_graph_template")


def _route_fitting(descriptor: DescrptDPA4C, width: int) -> Any:
    """Return a three-layer fp32 SiLU energy fitting of hidden width ``width``."""
    from deepmd.execution.heads.ener_fitting import (
        EnergyFittingNet,
    )

    return (
        EnergyFittingNet(
            ntypes=descriptor.get_ntypes(),
            dim_descrpt=descriptor.get_dim_out(),
            neuron=[width] * 3,
            resnet_dt=False,
            activation_function="silu",
            precision="float32",
            mixed_types=True,
            seed=31,
        )
        .cuda()
        .eval()
    )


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
    from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
        ROUTE_TABLE_MAGIC,
    )

    fingerprint = torch.ops.deepmd.graph_fitting_route_fingerprint(
        torch.cuda.current_device()
    )
    return [ROUTE_TABLE_MAGIC, *fingerprint, 1, choice]


def _fitting_kernels(call: Callable[[], Any], *, frozen: bool = False) -> list[str]:
    """Return the kinds of the fitting kernels that ``call`` launches, sorted.

    A trace that records no CUDA kernel at all fails the check rather than
    reading as a route without fitting kernels.
    """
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
    if frozen:
        assert not any("transpose_weights_kernel" in name for name in names)
    kinds = set()
    for name in names:
        if "fused_network_kernel" in name:
            kinds.add("fused")
        elif "layer_forward_kernel" in name:
            kinds.add("per-layer")
    return sorted(kinds)


#: Run sizes of the route cases, in multiprocessors of the device: a run of
#: fewer 32-node panels than multiprocessors and one of more.
_ROUTE_RUNS = {"latency": 0.5, "throughput": 3.5}


@_GPU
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
    width: int, run: str
) -> None:
    """Every route of the fitting network gives the outputs of the rules bit for bit.

    A route table that names the per-layer kernels or a fused shape the device
    runs for the run size routes the network there, and every route evaluates
    the same contractions in the same order, so all seven outputs of the
    operator equal those of the rules, which an empty table takes.
    """
    from deepmd.execution.kernels.dpa4c.canonical import (
        dpa4c_canonical_compress_energy_force,
    )
    from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
        PER_LAYER,
    )

    multiprocessors = torch.cuda.get_device_properties("cuda").multi_processor_count
    node_count = int(32 * multiprocessors * _ROUTE_RUNS[run])
    descriptor, graph, atype = _route_case(node_count)
    fitting = _route_fitting(descriptor, width)
    bias = fitting.bias_atom_e[:, 0]
    rules = dpa4c_canonical_compress_energy_force(
        descriptor, fitting, graph, atype, bias, fitting_routes=[]
    )
    choices = [
        PER_LAYER,
        *torch.ops.deepmd.graph_fitting_route_choices(
            torch.cuda.current_device(), width, node_count
        ),
    ]
    for choice in choices:
        routed = dpa4c_canonical_compress_energy_force(
            descriptor,
            fitting,
            graph,
            atype,
            bias,
            fitting_routes=_single_route(choice),
        )
        for name, expected, actual in zip(
            (
                "energy",
                "atom_energy",
                "force",
                "virial",
                "atom_virial",
                "force_mag",
                "mask",
            ),
            rules,
            routed,
            strict=True,
        ):
            assert torch.equal(expected, actual), (choice, name)


@_GPU
def test_tiled_call_routes_full_runs_and_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    """The full runs and the tail of a tiled call take their routes apart.

    The operator routes every run of a tiled call by the run's own size, so a
    table that splits the run sizes at 1,000 nodes sends full runs of 3.5
    waves of panels and a tail of 100 nodes to the per-layer kernels, the
    rules or a fused shape in each combination, and the per-layer buffers
    serve whichever runs take those kernels. Every combination gives the
    outputs of the untiled call under the rules bit for bit.
    """
    from deepmd.execution.kernels.dpa4c.canonical import (
        dpa4c_canonical_compress_energy_force,
    )
    from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
        PER_LAYER,
        ROUTE_TABLE_MAGIC,
        RULES,
    )
    from deepmd.execution.kernels.fitting.graph import (
        fitting_operator_arguments,
    )

    device = torch.cuda.current_device()
    multiprocessors = torch.cuda.get_device_properties(device).multi_processor_count
    width = 96
    tile, tail = int(32 * multiprocessors * _ROUTE_RUNS["throughput"]), 100
    descriptor, graph, atype = _route_case(2 * tile + tail)
    fitting = _route_fitting(descriptor, width)
    bias = fitting.bias_atom_e[:, 0]
    weights = list(fitting_operator_arguments(fitting).weights)
    fingerprint = torch.ops.deepmd.graph_fitting_route_fingerprint(device)

    def run(table: list[int]) -> tuple[torch.Tensor, ...]:
        return dpa4c_canonical_compress_energy_force(
            descriptor, fitting, graph, atype, bias, fitting_routes=table
        )

    monkeypatch.setenv("DP_NODE_TILE", "0")
    reference = run([])
    monkeypatch.setenv("DP_NODE_TILE", str(tile))
    combinations = [(PER_LAYER, RULES), (RULES, PER_LAYER), (PER_LAYER, PER_LAYER)]
    tail_shapes = torch.ops.deepmd.graph_fitting_route_choices(device, width, tail)
    full_shapes = torch.ops.deepmd.graph_fitting_route_choices(device, width, tile)
    if tail_shapes and full_shapes:
        combinations.append((tail_shapes[-1], full_shapes[0]))
    for tail_route, full_route in combinations:
        table = [ROUTE_TABLE_MAGIC, *fingerprint, 2, 1000, tail_route, full_route]
        for size, route in ((tail, tail_route), (tile, full_route)):
            if route != RULES:
                resolved = torch.ops.deepmd.graph_fitting_route_resolve(
                    weights, size, table
                )
                assert resolved == route, (size, route)
        for actual, expected in zip(run(table), reference, strict=True):
            assert torch.equal(actual, expected), (tail_route, full_route)


def _routing_case() -> tuple[DescrptDPA4C, Any, Any, torch.Tensor]:
    """Return the network of width 192 and a run of four waves of its panels."""
    multiprocessors = torch.cuda.get_device_properties("cuda").multi_processor_count
    descriptor, graph, atype = _route_case(32 * multiprocessors * 4)
    return descriptor, _route_fitting(descriptor, 192), graph, atype


def _route_tables() -> dict[str, list[int]]:
    """Return the tables of the routing cases, by name."""
    from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
        PER_LAYER,
        RULES,
    )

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


def _traced_routes() -> dict[str, list[str]]:
    """Return the fitting kernels that each routing table launches, by name."""
    from deepmd.execution.kernels.dpa4c.canonical import (
        dpa4c_canonical_compress_energy_force,
    )

    descriptor, fitting, graph, atype = _routing_case()
    bias = fitting.bias_atom_e[:, 0]
    return {
        name: _fitting_kernels(
            lambda table=table: dpa4c_canonical_compress_energy_force(
                descriptor, fitting, graph, atype, bias, fitting_routes=table
            )
        )
        for name, table in _route_tables().items()
    }


@_GPU
def test_a_fitting_route_table_routes_the_network() -> None:
    """The table decides the route; an unusable table leaves it to the rules.

    At a width of 192 the rules route a run of a few waves of panels to the
    fused kernel. A table that names the per-layer kernels routes it there; a
    table that names the rules, one measured on a device of another
    fingerprint, a malformed one and one that names a shape not compiled for
    the width leave the run to the rules.
    The routes resolve through the query of the operator, and the kernels they
    launch, which a profiler trace in a process of its own shows, follow them.
    """
    from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
        PER_LAYER,
    )
    from deepmd.execution.kernels.fitting.graph import (
        fitting_operator_arguments,
    )

    _descriptor, fitting, graph, _atype = _routing_case()
    weights = list(fitting_operator_arguments(fitting).weights)
    nodes = graph.destination_row_ptr.numel() - 1
    resolved = {
        name: torch.ops.deepmd.graph_fitting_route_resolve(weights, nodes, table)
        for name, table in _route_tables().items()
    }
    assert resolved == {
        "empty": 0,
        "rules": 0,
        "per-layer": PER_LAYER,
        "foreign": 0,
        "malformed": 0,
        "unknown shape": 0,
    }
    traced = _run_in_process(_traced_routes)
    assert traced == {
        "empty": ["fused"],
        "rules": ["fused"],
        "per-layer": ["per-layer"],
        "foreign": ["fused"],
        "malformed": ["fused"],
        "unknown shape": ["fused"],
    }


def _route_model(
    compressed: bool = True, *, n_blocks: int = 1, resnet_dt: bool = False
) -> Any:
    """Return a DPA4C energy model whose fitting has a hidden width of 192."""
    from deepmd.model import (
        get_model,
    )

    model = (
        get_model(
            {
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "dpa4c",
                    "rcut": 4.0,
                    "n_blocks": n_blocks,
                    "channels": 8,
                    "lmax": 2,
                    "n_radial": 8,
                    "precision": "float32",
                    "seed": 3,
                },
                "fitting_net": {
                    "type": "ener",
                    "neuron": [192, 192, 192],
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
    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    from ..export.export_helpers import (
        trace_model,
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
        ("per-layer", _single_route(fitting_routes.PER_LAYER)),
        ("rules", []),
    ):
        fitting_routes._ROUTE_TABLES[(workload, key)] = tuple(table)
        lower = trace_model(
            {"model": model.serialize()},
            lower_kind="dpa_canonical",
            do_atomic_virial=True,
        )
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
            for node in lower.program.graph_module.graph.nodes
            if "dpa4c_canonical_compress_energy_force" in str(node.target)
        ]
        archive = os.path.join(directory, f"{name}.pt2")
        deserialize_to_file(
            archive,
            {"model": model.serialize()},
            do_atomic_virial=True,
            lower_kind="dpa_canonical",
            with_comm=False,
        )
        runner = aoti_load_package(archive)
        results[name] = {
            "literals": [None if v is None else [int(x) for x in v] for v in literals],
            "kernels": _fitting_kernels(
                lambda runner=runner: runner(*inputs), frozen=True
            ),
        }
    return results


@_GPU
def test_the_measured_routes_reach_the_frozen_program(tmp_path: pathlib.Path) -> None:
    """The table held for a network routes the frozen archive of the model.

    The export of the compact canonical lower takes the held table as an
    argument of the fused operator, or no table where none is held, and the
    frozen archive, run through AOTInductor, routes the network as the table
    names: through the per-layer kernels under a table that names them, and
    through the fused kernel, which the rules choose for the run, without a
    table. The archives run in a process of their own, whose profiler trace
    shows the kernels.
    """
    from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
        PER_LAYER,
    )

    results = _run_in_process(_frozen_route_kernels, str(tmp_path))
    assert results == {
        "per-layer": {
            "literals": [_single_route(PER_LAYER)],
            "kernels": ["per-layer"],
        },
        "rules": {"literals": [None], "kernels": ["fused"]},
    }


@_GPU
def test_canonical_freeze_autotune_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed benchmark preserves the default routes without hiding an unsupported fitting."""
    from unittest.mock import (
        Mock,
    )

    from deepmd.dpmodel.serialization import (
        CANONICAL_LOWER_KIND,
    )
    from deepmd.execution.runtime import (
        env,
    )

    from ..export.export_helpers import (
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


@_GPU
def test_the_route_tuner_leaves_other_models_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tuner measures nothing for a model off the fused DPA4C operator.

    Nor does a freeze of a model that takes the operator measure anything for
    a lower that does not call it.
    """
    from deepmd.execution.kernels.launch.autotune import (
        run_autotune,
    )

    tables: dict = {}
    monkeypatch.setattr(fitting_routes, "_ROUTE_TABLES", tables)
    device = torch.device("cuda", torch.cuda.current_device())
    for model in (_route_model(compressed=False), torch.nn.Linear(2, 2)):
        fitting_routes.tune_fitting_routes(
            model, 0, device, route=resolve_canonical_lower(model, device=device)
        )
    model = _route_model()
    run_autotune(model, device, "graph")
    assert tables == {}
    route = resolve_canonical_lower(model, device=device)
    assert fitting_routes.fitting_routes(route) == [[]]


@_GPU
def test_a_measured_table_names_only_its_departures_from_the_rules() -> None:
    """A measured table leaves the rules every run size that they route as measured.

    The measurement runs on the bands of the device with a stand-in for the
    timing, under which the per-layer kernels win from a run size inside one
    band of throughput runs to the end of the next band, and the route of the
    rules wins at every other run size, the per-layer kernels of the smallest
    runs among them. The table holds the rules wherever that winner is the
    route that graph_fitting_route_rule gives, and the per-layer kernels over
    the departure, whose start inside its band the measurement bisects for.
    The rules and the stand-in change their route only at the probed sizes,
    the bounds of the bands and of the departure.
    """
    from deepmd.execution.kernels.fitting.graph import (
        fitting_operator_arguments,
    )

    fitting = _route_fitting(_build_descriptor(8, 2, 0), 192)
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
        return fitting_routes.PER_LAYER if start < node_count <= end else rule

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
        expected = fitting_routes.RULES if fastest == rule else fastest
        if not expected_choices or expected_choices[-1] != expected:
            expected_choices.append(expected)
        assert recorded == expected, node_count
    # A device that already routes every run per layer has no departure.
    assert choices == expected_choices


def _route_stand_in(
    alternating: dict[int, float | tuple[float, ...]],
    trains: dict[str, dict[int, tuple]],
    type_count: int = 3,
) -> tuple[Any, list[int], list[tuple[str, int]]]:
    """Return a route bench whose timings are those of the given stand-ins.

    ``alternating`` holds the replay time of every route in the alternating
    replays of a sample, one time for every capture or one per capture after
    the untimed round. ``trains`` holds the times of the trains of one route
    at a time, one per capture, for each composition: every node of one type
    (``"one type"``) and the node types of the sample (``"sample"``), drawn
    among ``type_count`` types. The two lists returned with the bench record
    the routes of the alternating replays, the untimed round included, and the
    compositions and routes of the trains, in the order in which the bench
    times them.
    """
    replayed: list[int] = []
    trained: list[tuple[str, int]] = []
    calls = 0

    def replay(graphs: dict, replays: int, times: dict[int, list[float]]) -> None:
        nonlocal calls
        # The first call of a sample is its untimed round, which takes the
        # times of the first capture; call k > 0 times capture k - 1.
        capture = max(calls - 1, 0)
        calls += 1
        for choice in graphs:
            replayed.append(choice)
            value = alternating[choice]
            ms = value[capture] if isinstance(value, tuple) else value
            times[choice].extend([ms] * replays)

    def capture(inputs: tuple, choices: list[int], rotation: int) -> dict:
        nodes = "sample" if bool(inputs[1].any()) else "one type"
        return {choice: (nodes, choice) for choice in choices}

    def train_ms(graph: tuple[str, int]) -> float:
        trained.append(graph)
        nodes, choice = graph
        return remaining[nodes][choice].pop(0)

    remaining = {
        nodes: {choice: list(times) for choice, times in routes.items()}
        for nodes, routes in trains.items()
    }
    bench = object.__new__(fitting_routes._BlockBench)
    bench.samples = bench.checked = bench.overturned = bench.replays = 0
    bench.types = type_count
    bench.one_type = torch.zeros(64, dtype=torch.long)
    bench._inputs = lambda node_count: (None, torch.arange(64) % type_count, None)
    bench._capture = capture
    bench._replay_ms = lambda graph: 5.0
    bench._replay = replay
    bench._train_ms = train_ms
    return bench, replayed, trained


def _alternating_ms(*gains: float) -> tuple[float, ...]:
    """Return per-capture replay times whose gains over 1 ms are ``gains``, in percent."""
    return tuple(1.0 / (1.0 + gain / 100.0) for gain in gains)


def _train_order(nodes: str, rule: int, route: int) -> list[tuple[str, int]]:
    """Return the trains of the two captures of one composition, in their order."""
    return [(nodes, choice) for choice in (rule, route, route, rule)]


@pytest.mark.parametrize(
    ("alternating_ms", "one_type_ms", "sample_ms", "per_layer_wins", "compositions"),
    [
        (1.05, (0.95, 0.95), (0.95, 0.95), False, 0),
        (0.95, (1.00, 1.04), (0.95, 0.95), False, 1),
        (0.97, (0.95, 0.95), (1.02, 1.02), False, 2),
        (0.97, (0.98, 1.03), (1.00, 1.00), True, 2),
    ],
    ids=[
        "slower-alternating",
        "median-beyond-the-tie",
        "slower-sample",
        "median-within-the-tie",
    ],
)
def test_candidate_must_hold_for_both_compositions(
    alternating_ms: float,
    one_type_ms: tuple,
    sample_ms: tuple,
    per_layer_wins: bool,
    compositions: int,
) -> None:
    """Reject a route if its median loss exceeds the tie on either composition."""
    rule, per_layer = 7, fitting_routes.PER_LAYER
    bench, replayed, trained = _route_stand_in(
        {per_layer: alternating_ms, rule: 1.0},
        {
            "one type": {per_layer: one_type_ms, rule: (1.0, 1.0)},
            "sample": {per_layer: sample_ms, rule: (1.0, 1.0)},
        },
    )
    expected = per_layer if per_layer_wins else rule
    assert bench.winner(4096, rule, [per_layer, rule]) == expected
    assert bench.samples == 1
    # The untimed round and the captures of the sample, two routes each.
    captures = 1 if alternating_ms > 1.0 else 3
    assert len(replayed) == 2 * (1 + captures)
    checked = int(compositions > 0)
    assert (bench.checked, bench.overturned) == (checked, checked - per_layer_wins)
    order = _train_order("one type", rule, per_layer) + _train_order(
        "sample", rule, per_layer
    )
    assert trained == order[: 4 * compositions]


@pytest.mark.parametrize(
    ("gains", "other", "expected", "captures"),
    [
        pytest.param((2, 2, 10, 2, 2, 10, 2), None, "rules", 3, id="high-variance"),
        pytest.param(
            (2.5, 2.5, -6, 2.5, 2.5, -6, 2.5), (2,) * 7, "shape", 7, id="stable-rival"
        ),
        pytest.param(
            (2.2, 2.2, -6, 0, 0, 0, 0),
            (1.9, 2, 2.1, 0, 0, 0, 0),
            "rules",
            7,
            id="unsettled-rival",
        ),
        pytest.param((6,) * 7, (-6,) * 7, "per-layer", 3, id="settled"),
        pytest.param(
            (6, 5, 0, 6, 5, 0, 5), (4,) * 7, "per-layer", 3, id="gain-before-margin"
        ),
    ],
)
def test_candidates_must_exceed_their_own_variation(
    gains: tuple[float, ...],
    other: tuple[float, ...] | None,
    expected: str,
    captures: int,
) -> None:
    """Reject noisy gains, wait for unsettled rivals and rank by median gain."""
    rule, shape, per_layer = 7, 5, fitting_routes.PER_LAYER
    alternating: dict[int, float | tuple[float, ...]] = {rule: 1.0}
    if other is not None:
        alternating[shape] = _alternating_ms(*other)
    alternating[per_layer] = _alternating_ms(*gains)
    level = dict.fromkeys(alternating, (1.0, 1.0))
    bench, replayed, trained = _route_stand_in(
        alternating, {"one type": level, "sample": level}
    )
    winner = {"rules": rule, "per-layer": per_layer, "shape": shape}[expected]
    assert bench.winner(4096, rule, list(alternating)) == winner
    assert len(replayed) == len(alternating) * (1 + captures)
    assert bench.checked == int(winner != rule)
    if winner != rule:
        assert trained == _train_order("one type", rule, winner) + _train_order(
            "sample", rule, winner
        )


@pytest.mark.parametrize(
    ("one_type_ms", "expected"),
    [((1.03, 1.02), None), ((1.03, 1.03, 0.99), 2)],
    ids=["none-holds", "third-holds"],
)
def test_candidates_are_tried_in_gain_order(
    one_type_ms: tuple[float, ...], expected: int | None
) -> None:
    """The candidates of a sample are checked on trains in the order of their gains."""
    rule = 7
    candidates = [fitting_routes.PER_LAYER, 5, 6][: len(one_type_ms)]
    alternating = {choice: 0.95 + 0.01 * i for i, choice in enumerate(candidates)}
    one_type = dict(zip(candidates, ((ms, ms) for ms in one_type_ms), strict=True))
    bench, _, trained = _route_stand_in(
        {**alternating, rule: 1.0},
        {
            "one type": {**one_type, rule: (1.0,) * (2 * len(candidates))},
            "sample": {**dict.fromkeys(candidates, (0.97, 0.97)), rule: (1.0, 1.0)},
        },
    )
    winner = rule if expected is None else candidates[expected]
    assert bench.winner(4096, rule, [*reversed(candidates), rule]) == winner
    assert (bench.checked, bench.overturned) == (1, 1)
    tried = candidates if expected is None else candidates[: expected + 1]
    order = [train for c in tried for train in _train_order("one type", rule, c)]
    if expected is not None:
        order += _train_order("sample", rule, winner)
    assert trained == order


@pytest.mark.parametrize(
    ("rule_ms", "rule_train_ms", "per_layer_wins", "compositions"),
    [(1.125, 1.0, False, 0), (1.25, 0.875, True, 2)],
    ids=["gain-at-its-bound", "train-gain-at-the-tie"],
)
def test_strict_gain_bound_and_inclusive_train_tie(
    monkeypatch: pytest.MonkeyPatch,
    rule_ms: float,
    rule_train_ms: float,
    per_layer_wins: bool,
    compositions: int,
) -> None:
    """Require a strict gain for admission and allow a tied loss in replays."""
    monkeypatch.setattr(fitting_routes, "TIE", 0.125)
    rule, per_layer = 7, fitting_routes.PER_LAYER
    level = {per_layer: (1.0, 1.0), rule: (rule_train_ms, rule_train_ms)}
    bench, _, trained = _route_stand_in(
        {per_layer: 1.0, rule: rule_ms}, {"one type": level, "sample": level}
    )
    expected = per_layer if per_layer_wins else rule
    assert bench.winner(4096, rule, [per_layer, rule]) == expected
    assert len(trained) == 4 * compositions


def test_equal_margin_requires_another_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every rival must clear the stage margin to finish early."""
    monkeypatch.setattr(fitting_routes, "TIE", 0.125)
    monkeypatch.setattr(fitting_routes, "STAGE_MARGINS", (0.25, 0.125))
    rule, per_layer = 7, fitting_routes.PER_LAYER
    level = {per_layer: (1.0, 1.0), rule: (1.0, 1.0)}
    bench, replayed, _ = _route_stand_in(
        {per_layer: 1.0, rule: 1.25}, {"one type": level, "sample": level}
    )
    assert bench.winner(4096, rule, [per_layer, rule]) == per_layer
    # The untimed round and the captures of the three stages, two routes each.
    assert len(replayed) == 2 * (1 + sum(fitting_routes.STAGE_CAPTURES))


@pytest.mark.parametrize(("span_ms", "replays"), [(24.0, 12), (0.5, 9)])
def test_train_excludes_lead_in_and_times_a_median(
    monkeypatch: pytest.MonkeyPatch, span_ms: float, replays: int
) -> None:
    """A 2 ms warmup replay sets the train size. Only timed replays enter the median."""
    monkeypatch.setattr(fitting_routes, "LEAD_IN_MS", 20.0)
    monkeypatch.setattr(fitting_routes, "LEAD_IN_CHUNK_MS", 5.0)
    monkeypatch.setattr(fitting_routes, "TRAIN_MS", span_ms)
    elapsed = 0.0
    calls = 0

    class Event:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing

        def record(self) -> None:
            self.time = elapsed

        def synchronize(self) -> None:
            pass

        def elapsed_time(self, end: "Event") -> float:
            return end.time - self.time

    def replay() -> None:
        nonlocal calls, elapsed
        calls += 1
        # One probe and three chunks of three replays reach 20 ms.
        # A single outlier separates the median from the arithmetic mean.
        if calls <= 10:
            elapsed += 2.0
        else:
            elapsed += 30.0 if calls == 11 else 7.0

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    bench = object.__new__(fitting_routes._RouteBench)
    bench.device, bench.replays = torch.device("cuda"), 0
    assert bench._train_ms(types.SimpleNamespace(replay=replay)) == 7.0
    assert calls == bench.replays == 10 + replays


def test_one_element_is_timed_once() -> None:
    """The uniform and sampled compositions coincide for a single element."""
    rule, per_layer = 7, fitting_routes.PER_LAYER
    level = {per_layer: (0.95, 0.95), rule: (1.0, 1.0)}
    bench, _, trained = _route_stand_in(
        {per_layer: 0.95, rule: 1.0}, {"one type": level}, type_count=1
    )
    assert bench.winner(4096, rule, [per_layer, rule]) == per_layer
    assert (bench.checked, bench.overturned) == (1, 0)
    assert trained == _train_order("one type", rule, per_layer)


@pytest.mark.parametrize(
    ("one_type_ms", "sample_ms", "second_wins"),
    [
        ((1.012, 0.995), (1.0, 1.0), True),
        ((0.995, 0.995), (1.03, 1.03), True),
        ((1.02, 1.02), (0.95, 0.95), False),
        ((1.0, 1.0), (1.0, 1.0), False),
    ],
    ids=["within-range", "mean", "mean-against", "tie"],
)
def test_bisection_uses_mean_gain_across_compositions(
    one_type_ms: tuple, sample_ms: tuple, second_wins: bool
) -> None:
    """Bisection between two alternatives uses only consecutive replays."""
    rule, shape, per_layer = 7, 5, fitting_routes.PER_LAYER
    bench, replayed, trained = _route_stand_in(
        {per_layer: 0.95, shape: 1.0},
        {
            "one type": {per_layer: one_type_ms, shape: (1.0, 1.0)},
            "sample": {per_layer: sample_ms, shape: (1.0, 1.0)},
        },
    )
    expected = shape if second_wins else per_layer
    assert bench.winner(4096, rule, [per_layer, shape]) == expected
    assert (bench.samples, bench.checked, bench.overturned) == (1, 1, 0)
    assert replayed == []
    assert trained == _train_order("one type", per_layer, shape) + _train_order(
        "sample", per_layer, shape
    )


@_GPU
def test_the_route_tuner_times_the_first_block_of_several(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tuner times the routes of a model of two blocks on the operator of its first block.

    The routes of a network change no further message-passing block, so the
    bench evaluates a copy of the descriptor without its further blocks, whose
    operator it captures, and the descriptor of the model keeps its blocks.
    """
    from deepmd.execution.programs.contract import (
        CanonicalStatus,
        resolve_canonical_lower,
    )
    from deepmd.model import (
        get_model,
    )

    model = (
        get_model(
            {
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "dpa4c",
                    "rcut": [4.0, 3.0],
                    "n_blocks": 2,
                    "channels": 32,
                    "lmax": 2,
                    "n_radial": 8,
                    "precision": "float32",
                    "seed": 3,
                },
                "fitting_net": {
                    "type": "ener",
                    "neuron": [64, 64],
                    "activation_function": "silu",
                    "precision": "float32",
                    "resnet_dt": False,
                    "seed": 3,
                },
            }
        )
        .to("cpu")
        .eval()
    )
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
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
    graphs = bench._capture(bench._inputs(512), [fitting_routes.RULES], 0)
    assert list(graphs) == [fitting_routes.RULES]


@_GPU
def test_the_route_tuner_measures_a_table_that_changes_no_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tuner holds a table of the device under which no output changes.

    The routing model is measured over the run sizes of a node tile of 16,384.
    The table carries the fingerprint of the device and increasing bounds
    below the tile, and names on every interval the rules or a route that the
    operator takes there. On a bulk system at the upper end of every interval,
    the operator gives the outputs of the rules bit for bit under it.
    """
    from deepmd.execution.kernels.dpa4c.canonical import (
        dpa4c_canonical_compress_energy_force,
    )
    from deepmd.execution.kernels.fitting.graph import (
        fitting_operator_arguments,
    )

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
        torch.ops.deepmd.graph_fitting_route_choices(
            device.index, weights[0].shape[1], nodes
        )
        for nodes in (1, 16384)
    ):
        assert not tables
        assert all(
            torch.ops.deepmd.graph_fitting_route_rule(weights, nodes)
            == fitting_routes.PER_LAYER
            for nodes in (1, 16384)
        )
        return
    (table,) = fitting_routes.fitting_routes(route)
    assert list(tables.values()) == [tuple(table)]
    fingerprint = list(fitting_routes._fingerprint(device))
    header = 1 + len(fingerprint)
    assert table[:header] == [fitting_routes.ROUTE_TABLE_MAGIC, *fingerprint]
    intervals = table[header]
    bounds = table[header + 1 : header + intervals]
    choices = table[header + intervals :]
    assert len(choices) == intervals
    assert bounds == sorted(set(bounds)) and all(0 < b < 16384 for b in bounds)
    descriptor = learned.descriptor.to(device).eval()
    bias = fitting.bias_atom_e[:, 0]
    for node_count, choice in zip([*bounds, 16384], choices, strict=True):
        if choice != fitting_routes.RULES:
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
        for expected, actual in zip(rules, routed, strict=True):
            assert torch.equal(expected, actual), node_count
