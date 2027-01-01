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
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.compression.tables import (
    build_compression_artifacts,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.execution.binding.compact import (
    evaluate_canonical,
    trace_canonical_graph,
)
from deepmd.execution.kernels.device.nv.readout import routes as route_tables
from deepmd.execution.kernels.dpa4c.readout import (
    dpa4c_canonical_compress_energy_force,
)
from deepmd.execution.kernels.matching.compact import (
    resolve_canonical_lower,
)
from deepmd.execution.kernels.readout.fitting import (
    SWIGLU,
    FittingArguments,
    fitting_operator_arguments,
)
from tests.python.execution.kernels.dpa4c.fixtures.graphs import (  # noqa: F401
    _canonical_cluster,
    release_graph_template,
)
from tests.python.execution.kernels.dpa4c.fixtures.observations import (
    _GPU,
    _cuda_kernel_names,
    _require_cuda_shape,
)
from tests.python.execution.kernels.dpa4c.fixtures.operands import (
    _build_descriptor,
    _energy_fitting,
)
from tests.python.execution.kernels.probes.process import (
    run_in_process,
)
from tools.kernels import (
    fitting_routes,
)
from tools.kernels.fitting_routes import (
    PER_LAYER,
    ROUTE_TABLE_MAGIC,
    RULES,
)

pytestmark = [
    pytest.mark.usefixtures("kernel_device"),
    pytest.mark.cuda_ci,
    _GPU,
]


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
    network = fitting_operator_arguments(fitting)
    choices = [
        PER_LAYER,
        *torch.ops.deepmd.graph_fitting_route_choices(
            torch.cuda.current_device(), network.weights, node_count, network.activation
        ),
    ]
    for choice in choices:
        table = _single_route(choice)
        resolved = torch.ops.deepmd.graph_fitting_route_resolve(
            network.weights, node_count, table, network.activation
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


def _swiglu_routes() -> None:
    """Check the tiled launch and the panel required by unaligned descriptors."""
    generator = torch.Generator(device="cuda").manual_seed(109)

    def random(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator, device="cuda") * 0.1

    nodes, width = 65, 64
    types = torch.arange(nodes, device="cuda") % 2
    seed = torch.linspace(-1, 1, nodes, device="cuda", dtype=torch.float64)
    bias = seed[:2]
    head = random(width)
    biases = [random(2 * width) for _ in range(2)]
    for inputs, offset, route in (
        (144, 0, 4),
        (144, 0, 32),
        (143, 0, 32),
        (144, 1, 32),
    ):
        x = random(nodes * inputs + offset)[offset:].view(nodes, inputs)
        ws = [random(size, 2 * width) for size in (inputs, width)]
        layers = (ws, biases, [0, 0], head)
        args = (types, *layers, head.new_empty(0), bias, SWIGLU)
        energy, saved = torch.ops.deepmd.graph_fitting(x, *args)
        dx = torch.ops.deepmd.graph_fitting_backward(seed, saved, *layers, SWIGLU)
        table = _single_route(route)

        def evaluate() -> None:
            joint = torch.ops.deepmd.graph_fitting_energy_gradient.routed(
                x, *args, seed, nodes, head.new_empty(0), table
            )
            torch.testing.assert_close(joint, energy, atol=0, rtol=0)
            torch.testing.assert_close(x, dx, atol=0, rtol=0)

        names = _cuda_kernel_names(evaluate)
        tiled = route == 32 and inputs % 4 == 0 and offset == 0
        assert any("swiglu_projection" in name for name in names) == tiled
        assert any("swiglu_network" in name for name in names) != tiled


def _tiled_routes() -> None:
    """Resolve full tiles and their tail independently and preserve every output."""
    _swiglu_routes()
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

    packed = fitting_operator_arguments(fitting, prepack=True)

    def frozen(table: list[int]) -> tuple[torch.Tensor, ...]:
        return dpa4c_canonical_compress_energy_force(
            descriptor, packed, graph, atype, bias, fitting_routes=table
        )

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
    tail_shapes = torch.ops.deepmd.graph_fitting_route_choices(
        device, weights, tail, network.activation
    )
    full_shapes = torch.ops.deepmd.graph_fitting_route_choices(
        device, weights, tile, network.activation
    )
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
                    weights, size, table, network.activation
                )
                assert resolved == route, (size, route)
        _assert_same_outputs(run(table), reference, (tail_route, full_route))
        # Two full tiles and one tail distinguish the two override directions.
        if RULES in (tail_route, full_route) or (tail_route > 0) == (full_route > 0):
            continue
        per_layer = 1 if tail_route == PER_LAYER else 2
        _assert_same_outputs(frozen(table), reference, (tail_route, full_route))
        for call in (run, standalone, frozen):
            names = _cuda_kernel_names(lambda call=call, table=table: call(table))
            if call is frozen:
                assert not any("transpose_weights_kernel" in name for name in names)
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


def _default_kernels(network: FittingArguments, nodes: int) -> list[str]:
    route = torch.ops.deepmd.graph_fitting_route_rule(
        network.weights, nodes, network.activation
    )
    return ["per-layer" if route == PER_LAYER else "fused"]


def _traced_routes() -> None:
    """Check table resolution and actual launches on the same complete graph."""
    os.environ["DP_NODE_TILE"] = "0"
    nodes = 32 * torch.cuda.get_device_properties("cuda").multi_processor_count * 4
    descriptor, graph, atype = _route_case(nodes)
    fitting = _energy_fitting(descriptor, 192, 3, seed=31)
    network = fitting_operator_arguments(fitting)
    bias = fitting.bias_atom_e[:, 0]
    default = _default_kernels(network, nodes)
    for name, table in _route_tables().items():
        route = torch.ops.deepmd.graph_fitting_route_resolve(
            network.weights, nodes, table, network.activation
        )
        kernels = _fitting_kernels(
            lambda table=table: dpa4c_canonical_compress_energy_force(
                descriptor, fitting, graph, atype, bias, fitting_routes=table
            )
        )
        expected = ["per-layer"] if name == "per-layer" else default
        assert route == (PER_LAYER if expected == ["per-layer"] else RULES), name
        assert kernels == expected, name


def test_route_table_selection_and_fallback() -> None:
    """Only applicable overrides may change the selected fitting kernel."""
    run_in_process(_traced_routes)


def _route_model(
    compressed: bool = True,
    *,
    n_blocks: int = 1,
    resnet_dt: bool = False,
    channels: int = 8,
    radial_modes: int = 0,
    neuron: tuple[int, ...] = (192, 192, 192),
) -> Any:
    """Return a DPA4C energy model for route measurement and export."""
    from deepmd.dpmodel import (
        build,
    )

    model = (
        build(
            {
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "dpa4c",
                    "rcut": 4.0 if n_blocks == 1 else [4.0, 3.0],
                    "n_blocks": n_blocks,
                    "channels": channels,
                    "lmax": 2,
                    "n_radial": 8,
                    "radial_modes": radial_modes,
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


def _compiled_route_kernels(directory: str) -> None:
    """Check the exported table, deployment kernels and all live model outputs."""
    from torch._inductor import (
        aoti_compile_and_package,
        aoti_load_package,
    )

    from deepmd.execution.geometry.compact import (
        canonical_graph_from_rows,
        canonical_index_bytes,
    )
    from deepmd.execution.geometry.layout import (
        CanonicalInputs,
    )

    os.environ["DP_CUDA_INFER"] = "2"
    os.environ["DP_NODE_TILE"] = "0"
    model = _route_model()
    device = torch.device("cuda", torch.cuda.current_device())
    route = resolve_canonical_lower(model, device=device)
    workload = route_tables._workload(route)
    key = route_tables.network_key(route.fitting_networks[0])
    multiprocessors = torch.cuda.get_device_properties(device).multi_processor_count
    node_count = 32 * multiprocessors * 4
    bulk = fitting_routes._bulk_graph(model.get_rcut(), node_count, device)
    # Atomic virials need the source reduction omitted during tuning.
    graph = canonical_graph_from_rows(
        bulk.source,
        bulk.edge_vec,
        bulk.destination_row_ptr,
        bulk.n_node,
        with_source_csr=True,
    )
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
    model.to(device)
    reference = evaluate_canonical(model, *inputs, do_atomic_virial=True)
    assert reference["atom_virial"].any()
    torch.testing.assert_close(
        reference["atom_virial"].double().sum(0),
        reference["virial"][0],
        atol=1e-5,
        rtol=1e-5,
    )
    default = _default_kernels(
        fitting_operator_arguments(route.fitting_networks[0]), node_count
    )
    named = dict(CanonicalInputs(*inputs).named_tensors())
    for name, table in (
        ("per-layer", _single_route(PER_LAYER)),
        ("rules", []),
    ):
        route_tables._ROUTE_TABLES[(workload, key)] = tuple(table)
        archive = os.path.join(directory, f"{name}.pt2")
        traced = trace_canonical_graph(
            model,
            named,
            route=route.prepare_weights(snapshot=True),
            do_atomic_virial=True,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )
        program = torch.export.export(traced, inputs, strict=False)
        aoti_compile_and_package(program, package_path=archive)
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
        assert literals == [table or None], name
        kernels = _fitting_kernels(lambda runner=runner: runner(*inputs), frozen=True)
        assert kernels == (["per-layer"] if table else default), name
        torch.testing.assert_close(runner(*inputs), reference, rtol=0, atol=0)


def test_the_measured_routes_reach_the_compiled_program(tmp_path: pathlib.Path) -> None:
    """AOTInductor must reproduce the model under each recorded route."""
    run_in_process(_compiled_route_kernels, str(tmp_path))


def test_frozen_frame_projections(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Frozen energy and charge projections keep their own backward weights."""
    from deepmd import (
        deploy,
        execution,
    )
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.execution.kernels.dpa4c.frames import (
        FrameEnergy,
    )
    from deepmd.execution.kernels.matching.registration import (
        torch_operators_only,
    )
    from tests.cases.compositions.long_range import (
        _fused_config,
        _perturbed_model,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    model = _perturbed_model(
        _fused_config("les", periodic=False, width=96, charge=(64, 64))
    ).to(device)
    _require_cuda_shape(model.get_descriptor())
    request = execution.Request(("energy", "force", "virial", "atom_virial"))
    target = execution.Target(device)
    artifact = deploy.freeze(
        model,
        tmp_path / "projections.pt2",
        entries=((request, target),),
        compression="required",
    )
    assert all(entry.operator == "dpa4c_frames" for entry in artifact.info.entries)
    frozen = deploy.load(artifact.path, request=request, target=target)
    frames = AtomicFrames(
        torch.tensor(
            [[[0, 0, 0], [1.25, 0, 0], [0, 1, 0]]], dtype=torch.float64, device=device
        ),
        torch.tensor([[0, 1, 0]], device=device),
    )
    with torch_operators_only():
        expected = execution.bind(model, request, target)(frames)
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    source = execution.bind(model, request, target)
    assert isinstance(source.kernel, FrameEnergy)
    live = source(frames)
    actual = frozen(frames)
    for name in request.outputs:
        torch.testing.assert_close(actual[name], expected[name], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(live[name], expected[name], rtol=1e-5, atol=1e-5)
    energy = fitting_operator_arguments(model.get_fitting_net())
    charge = fitting_operator_arguments(model.atomic_model.long_range.charge_net)
    routes = set(_default_kernels(energy, 3) + _default_kernels(charge, 3))
    assert _fitting_kernels(lambda: frozen(frames), frozen=True) == sorted(routes)
    with torch.no_grad():
        energy.weights[0].zero_()
    assert not torch.equal(source(frames)["force"], live["force"])
    torch.testing.assert_close(frozen(frames)["force"], actual["force"], rtol=0, atol=0)

    state = source.kernel.constants()
    inputs = [frames.positions, frames.atom_types]
    torch.ops.deepmd.dpa4c_frames(inputs, state, request.outputs)
    invalid_projection = state[18].clone()
    invalid_projection[1] = torch.iinfo(torch.int64).max
    for malformed in (
        (*state[:18], invalid_projection, *state[19:]),
        state[:-1],
        (*state, state[-1]),
        (*state[:17], state[18], *state[18:]),
    ):
        with pytest.raises(RuntimeError, match="Invalid CUDA DPA4C"):
            torch.ops.deepmd.dpa4c_frames(inputs, malformed, request.outputs)


def test_canonical_autotune_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed benchmark preserves the default routes without hiding an unsupported fitting."""
    from deepmd.execution.kernels.matching.compact import (
        CanonicalStatus,
    )
    from tools.kernels.sweep import (
        run_autotune,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setattr(route_tables, "_ROUTE_TABLES", {})
    tune = Mock(side_effect=RuntimeError("fitting benchmark unavailable"))
    monkeypatch.setattr(fitting_routes, "_tune_network", tune)
    model = _route_model(n_blocks=2, channels=32)
    _require_cuda_shape(model.get_descriptor())
    with caplog.at_level(logging.WARNING, logger="tools.kernels.sweep"):
        route = resolve_canonical_lower(model, device=device)
        run_autotune(model, device, route)
    tune.assert_called_once()
    assert "graph_fitting_routes" in caplog.text
    assert not route_tables._ROUTE_TABLES
    assert route.evaluator == "dpa4c"

    unsupported = _route_model(n_blocks=2, channels=32, resnet_dt=True)
    rejected = resolve_canonical_lower(unsupported, device=device)
    assert rejected.status is CanonicalStatus.REJECTED
    assert "resnet_dt" in rejected.reason
    tune.assert_called_once()


def test_the_route_tuner_leaves_other_models_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip network tuning for models and lowerings without fused fitting."""
    from tools.kernels.sweep import (
        run_autotune,
    )

    tables: dict = {}
    monkeypatch.setattr(route_tables, "_ROUTE_TABLES", tables)
    device = torch.device("cuda", torch.cuda.current_device())
    for layers in ((64, 96), (64,) * 9):
        model = _route_model(neuron=layers)
        route = resolve_canonical_lower(model, device=device)
        assert route.fitting_networks
        fitting_routes.tune_fitting_routes(model, route)
        assert not tables
    tune = Mock()
    monkeypatch.setattr(fitting_routes, "_tune_network", tune)
    for model in (_route_model(compressed=False), torch.nn.Linear(2, 2)):
        fitting_routes.tune_fitting_routes(
            model, resolve_canonical_lower(model, device=device)
        )
        tune.assert_not_called()
    model = _route_model()
    run_autotune(model, device, "graph")
    tune.assert_not_called()
    assert tables == {}
    route = resolve_canonical_lower(model, device=device)
    assert route_tables.fitting_routes(route) == [[]]


@pytest.mark.parametrize("width", [96, 192])
def test_a_measured_table_names_only_its_departures_from_the_rules(width: int) -> None:
    """Keep only measured departures from the rule for the current device.

    The synthetic winner switches inside a band. Probe both sides of every
    band boundary and of the switch found by bisection.
    """
    fitting = _energy_fitting(_build_descriptor(8), width, 3, seed=31)
    network = fitting_operator_arguments(fitting)
    ws = network.weights
    device = torch.device("cuda", torch.cuda.current_device())
    largest, block = route_tables.MAX_RUN_NODES, fitting_routes.BLOCK
    bands = [
        int(bound)
        for bound in torch.ops.deepmd.graph_fitting_route_bands(
            device.index,
            int(ws[0].shape[1]),
            int(ws[0].shape[0]),
            largest,
            network.activation,
        )
    ]
    low = 1
    rule_for = torch.ops.deepmd.graph_fitting_route_rule
    for high in bands:
        assert rule_for(ws, low, network.activation) == rule_for(
            ws, high, network.activation
        )
        low = high + 1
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
        rule = int(
            torch.ops.deepmd.graph_fitting_route_rule(
                ws, node_count, network.activation
            )
        )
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
    from deepmd.execution.kernels.matching.compact import (
        CanonicalStatus,
    )

    model = _route_model(n_blocks=2, channels=32, neuron=(64, 64))
    device = torch.device("cuda", torch.cuda.current_device())
    route = resolve_canonical_lower(model, device=device)
    assert route.status is CanonicalStatus.SELECTED
    (fitting,) = route.fitting_networks
    monkeypatch.setenv("DP_NODE_TILE", "512")
    workload = route_tables._workload(route)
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
    monkeypatch.setattr(route_tables, "_ROUTE_TABLES", tables)
    # The numerical check needs a real table and CUDA captures. Device clock
    # stabilization is only material to the choice of the fastest route.
    monkeypatch.setattr(fitting_routes, "LEAD_IN_MS", 2.0)
    monkeypatch.setattr(fitting_routes, "LEAD_IN_CHUNK_MS", 1.0)
    monkeypatch.setattr(fitting_routes, "TRAIN_MS", 1.0)
    monkeypatch.setenv("DP_NODE_TILE", "16384")
    device = torch.device("cuda", torch.cuda.current_device())
    model = _route_model()
    route = resolve_canonical_lower(model, device=device)
    fitting_routes.tune_fitting_routes(model, route)
    learned = model.atomic_model.fused_decomposition()[0]
    fitting = learned.fitting_net.to(device).eval()
    network = fitting_operator_arguments(fitting)
    if not any(
        torch.ops.deepmd.graph_fitting_route_choices(
            device.index, network.weights, nodes, network.activation
        )
        for nodes in (1, 16384)
    ):
        assert not tables
        assert all(
            torch.ops.deepmd.graph_fitting_route_rule(
                network.weights, nodes, network.activation
            )
            == PER_LAYER
            for nodes in (1, 16384)
        )
        return
    (table,) = route_tables.fitting_routes(route)
    assert list(tables.values()) == [tuple(table)]
    # The fitting widths agree but the surrounding radial scans differ.
    other = resolve_canonical_lower(_route_model(radial_modes=8), device=device)
    assert route_tables.fitting_routes(other) == [[]]
    fingerprint = list(route_tables._fingerprint(device))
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
                network.weights, node_count, table, network.activation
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
