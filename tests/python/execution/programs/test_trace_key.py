# SPDX-License-Identifier: LGPL-3.0-or-later
"""Static operations that distinguish traces of shared weights."""

from unittest.mock import (
    Mock,
    patch,
)

import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.descriptors import (
    DescrptSeR,
)
from deepmd.execution.heads import (
    InvarFitting,
)
from deepmd.execution.layers.network import (
    NativeLayer,
)
from deepmd.execution.programs.executor import (
    compile_tasks,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)
from deepmd.execution.programs.tracing import (
    model_structure_key,
)
from deepmd.execution.programs.training import (
    bind_training,
)

from ....cases.models.dpa4 import (
    dpa4_model_config,
)
from ....cases.models.vacuum_reference import (
    CONFIG,
)
from ....cases.training.config import (
    se_a_water_model,
)
from ...support.dpa4_parity import (
    perturb_parameters,
)


def _share_weights(model: EnergyModel, base: EnergyModel) -> None:
    model.get_descriptor().share_params(base.get_descriptor(), 0, resume=True)
    model.get_fitting_net().share_params(base.get_fitting_net(), 0, resume=True)


def test_trace_key_distinguishes_descriptor_operations() -> None:
    """Shared weights can enter distinct environment or activation formulas."""
    base = get_model(se_a_water_model())
    key = model_structure_key(base)
    for protection in (0.0, 0.25):
        config = se_a_water_model()
        config["descriptor"]["env_protection"] = protection
        model = get_model(config)
        _share_weights(model, base)
        assert (model_structure_key(model) == key) == (protection == 0.0)

    for component in (base.get_descriptor(), base.get_fitting_net()):
        layer = next(m for m in component.modules() if isinstance(m, NativeLayer))
        previous = layer.activation_function
        layer.activation_function = "silu"
        assert model_structure_key(base) != key
        layer.activation_function = previous


def test_trace_key_preserves_hybrid_parameter_positions() -> None:
    """The third block can repeat either of the first two parameter sets."""
    config = se_a_water_model()
    config["descriptor"] = {"type": "hybrid", "list": [config["descriptor"]] * 3}
    model = get_model(config)
    first, second, last = model.get_descriptor().iter_leaf_descriptors()
    last.share_params(first, 0, resume=True)
    key = model_structure_key(model)
    last.share_params(second, 0, resume=True)
    assert model_structure_key(model) != key


def test_trace_key_distinguishes_magnetic_types() -> None:
    """Native-spin branches with different magnetic types bake different masks."""
    models = []
    for element in ("O", "O", "H"):
        config = dpa4_model_config()
        config["spin"] = {"scheme": "native", "use_spin": [element]}
        model = get_model(config)
        if models:
            _share_weights(model, models[0])
        models.append(model)
    first, same, other = map(model_structure_key, models)
    assert first == same
    assert first != other


def test_shared_dpa4_weights_retain_their_equation_version() -> None:
    """DPA4 1.0 and later radial envelopes can use identical parameters."""
    base = get_model(dpa4_model_config())
    legacy = get_model(dpa4_model_config())
    _share_weights(legacy, base)
    assert model_structure_key(base) == model_structure_key(legacy)
    legacy.get_descriptor().version = 1.0
    assert model_structure_key(base) != model_structure_key(legacy)


def test_shared_parameters_with_distinct_readout_derivatives() -> None:
    """Each extension retains its own equation and intentional gradient stops."""

    class Readout(InvarFitting):
        def call_graph(
            self, *args: object, **kwargs: object
        ) -> dict[str, torch.Tensor]:
            result = super().call_graph(*args, **kwargs)
            energy = result["energy"]
            if self.scale == 1:
                factor = energy.detach()
            else:
                with torch.no_grad():
                    factor = energy * self.scale
            result["energy"] = energy * (self.offset + factor)
            return result

    def branch(scale: int) -> EnergyModel:
        descriptor = DescrptSeR(
            3.0, 0.5, [2], ntypes=1, neuron=[4, 8], precision="float64", seed=123
        )
        fitting = Readout(
            "energy",
            1,
            descriptor.get_dim_out(),
            1,
            neuron=[4],
            mixed_types=descriptor.mixed_types(),
            precision="float64",
            seed=124,
        )
        fitting.scale = scale
        fitting.register_buffer("offset", torch.tensor(1.0))
        return EnergyModel(descriptor, fitting, type_map=["H"]).cpu().train()

    tasks = {"a": branch(1), "b": branch(2)}
    _share_weights(tasks["b"], tasks["a"])
    parameters = tuple(p for p in tasks["a"].parameters() if p.requires_grad)
    device = torch.device("cpu")
    request = frozenset({"energy", "force"})
    plans = {
        key: bind_training(model, device, request=request)
        for key, model in tasks.items()
    }
    # Execute both differentiated graphs directly to isolate their values
    # and gradients from hardware code generation.
    compiler = Mock(side_effect=lambda graph, **kwargs: graph)
    executors = compile_tasks(tasks, plans, compile_eval=False, compiler=compiler)
    coord = torch.tensor([[[0, 0, 0], [1, 0, 0], [0.5, 1, 0.1]]], dtype=torch.float64)

    def gradients(output: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        loss = output["energy"].square().sum() + output["force"].square().sum()
        return torch.autograd.grad(
            loss, tuple(p for p in parameters if p.requires_grad)
        )

    cases = (("a", 1, False), ("b", 1, False), ("a", 2, False), ("a", 1, True))
    for key, count, trainable in cases:
        model = tasks[key]
        parameters[0].requires_grad_(trainable)
        model.get_fitting_net().offset = torch.tensor(float(count))
        positions = coord.repeat(count, 1, 1)
        types = torch.zeros((count, 3), dtype=torch.int64)
        expected = forward_graph(model, positions, types, request=request)
        actual = forward_graph(
            model, positions, types, request=request, executor=executors[key]
        )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(gradients(actual), gradients(expected))
    # Changing frame count or replacing an offset reuses the existing
    # program. Unfreezing the first weight requires a different pullback.
    assert compiler.call_count == 6


def test_shared_trace_reads_reference_conditions() -> None:
    """Shared weights retain the spin and charge of each task's vacuum atoms."""

    def branch(moment: float = 1.0, multiplicity: int = 3) -> EnergyModel:
        state = {
            "value": -3.0,
            "spin": moment,
            "charge": 0,
            "multiplicity": multiplicity,
        }
        return (
            get_model(
                {
                    **CONFIG,
                    "fitting_net": {**CONFIG["fitting_net"], "vacuum_ref": True},
                    "preset_out_bias": {"energy": {"O": state, "H": 0.5}},
                }
            )
            .cpu()
            .train()
        )

    tasks = {"a": branch(), "b": branch(3.0), "c": branch(1.0, 1)}
    first = tasks["a"]
    perturb_parameters(first, seed=312)
    for key in ("b", "c"):
        _share_weights(tasks[key], first)

    device = torch.device("cpu")
    compiler = Mock(side_effect=lambda graph, **kwargs: graph)
    executors = compile_tasks(
        tasks,
        {key: bind_training(model, device) for key, model in tasks.items()},
        compile_eval=False,
        compiler=compiler,
    )
    coord = torch.tensor([[[0, 0, 0], [1, 0, 0.2], [0, 1, 0.5]]], dtype=torch.float64)
    atype = torch.tensor([[0, 1, 0]])
    spin = coord * 0.3 + 0.1
    parameters = tuple(p for p in first.parameters() if p.requires_grad)

    def gradients(result: dict[str, torch.Tensor]) -> tuple[torch.Tensor | None, ...]:
        loss = sum(result[k].square().sum() for k in ("energy", "force", "virial"))
        return torch.autograd.grad(loss, parameters, allow_unused=True)

    baseline = None
    for key in ("a", "b", "c", "a"):
        model = tasks[key]
        expected = forward_graph(model, coord, atype, spin=spin)
        actual = forward_graph(model, coord, atype, spin=spin, executor=executors[key])
        if baseline is None:
            baseline = expected["energy"].detach()
        assert torch.allclose(expected["energy"], baseline) == (key == "a")
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(gradients(actual), gradients(expected))
    compiler.assert_called_once()


def _dpa4c_branch(*, use_spin: list[bool] | None = None) -> dict:
    """Compact DPA4C v20261111 branch for composition and routing checks."""
    from deepmd.config.presets import (
        expand_model_preset,
    )

    descriptor: dict = {"rcut": 3.0, "seed": 7}
    if use_spin is not None:
        descriptor["use_spin"] = use_spin
    return expand_model_preset(
        {
            "preset": "dpa4c-nano-v20261111",
            "type_map": ["O", "H"],
            "descriptor": descriptor,
            "fitting_net": {"neuron": [8], "seed": 7},
        }
    )


def test_composite_spin_request_and_training_engine() -> None:
    """Composite spin requests follow atomic capabilities; engines require fusible sums."""
    from types import (
        SimpleNamespace,
    )

    from deepmd.execution.programs.training import (
        CompileScope,
        bind_call,
    )

    spin_branch = _dpa4c_branch(use_spin=[True, False])
    plain_branch = _dpa4c_branch()
    cpu = torch.device("cpu")
    request = frozenset({"energy", "force", "force_mag"})

    single_spin = get_model(spin_branch).cpu().train()
    composite_spin = (
        get_model(
            {
                "type": "linear_ener",
                "type_map": ["O", "H"],
                "models": [plain_branch, spin_branch],
                "weights": "mean",
            }
        )
        .cpu()
        .train()
    )
    composite_plain = (
        get_model(
            {
                "type": "linear_ener",
                "type_map": ["O", "H"],
                "models": [plain_branch, _dpa4c_branch()],
                "weights": "sum",
            }
        )
        .cpu()
        .train()
    )

    assert bind_call(single_spin, cpu, request=request).fields.magnetic is True
    assert bind_call(composite_spin, cpu, request=request).fields.magnetic is True
    assert bind_training(composite_spin, cpu, request=request).center.fields.magnetic
    assert bind_call(composite_plain, cpu, request=request).fields.magnetic is False

    # Public descriptor.training_engine() binds only fusible single-learned models.
    bound_tasks = []
    stub_engine = SimpleNamespace(scope=CompileScope.NONE)

    def make_hook() -> SimpleNamespace:
        def bind(task: object) -> SimpleNamespace:
            bound_tasks.append(task)
            return stub_engine

        return SimpleNamespace(bind_training=bind)

    bridged_sum = get_model({**plain_branch, "bridging_method": "zbl"}).cpu().train()
    scaled_single = (
        get_model(
            {
                "type": "linear_ener",
                "type_map": ["O", "H"],
                "models": [plain_branch],
                "weights": [0.5],
            }
        )
        .cpu()
        .train()
    )
    for model in (single_spin, bridged_sum, scaled_single, composite_plain):
        for module in model.modules():
            if hasattr(module, "descriptor"):
                module.descriptor.training_engine = make_hook

    assert bind_call(single_spin, cpu).engine is stub_engine
    assert bind_call(bridged_sum, cpu).engine is stub_engine
    assert bind_call(scaled_single, cpu).engine is None
    assert bind_call(composite_plain, cpu).engine is None
    assert len(bound_tasks) == 2

    # Hooks on bypassed pair-potential branches disable descriptor training engines.
    handle = bridged_sum.atomic_model.models[1].register_forward_hook(
        lambda _m, _i, out: out
    )
    try:
        assert bind_call(bridged_sum, cpu).engine is None
    finally:
        handle.remove()


def test_compile_scope_and_n_global_routing() -> None:
    """Subregion and eval-only executors keep training fallback eager; engines decide n_global."""
    from dataclasses import (
        replace,
    )

    from deepmd.dpmodel.neighbor.graph import (
        build_neighbor_graph,
    )
    from deepmd.execution.programs.graph import (
        GraphInputs,
        evaluate_graph,
    )
    from deepmd.execution.programs.training import (
        CompileScope,
        TrainingCall,
        TrainingPlan,
    )

    model = get_model(_dpa4c_branch()).cpu().train()
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.1]]], dtype=torch.float64
    )
    atype = torch.tensor([[0, 1, 0]], dtype=torch.int64)
    graph = build_neighbor_graph(coord, atype, None, model.get_rcut())
    batch = GraphInputs(graph, atype.reshape(-1))
    fields = model.atomic_output_def().request(None, "ener")
    cpu = torch.device("cpu")

    events: list[tuple[str, bool]] = []

    class StubEngine:
        def __init__(self, scope: CompileScope, *, accept: bool) -> None:
            self.scope = scope
            self._accept = accept
            self.task = None

        def accepts(
            self,
            inputs: GraphInputs,
            topologies: dict,
            *,
            probes: torch.Tensor | None,
            hessian_layout: tuple[torch.Tensor, int] | None,
        ) -> bool:
            events.append(("accepts", inputs.graph.n_global is not None))
            return self._accept

        def evaluate(
            self,
            inputs: GraphInputs,
            topologies: dict,
            *,
            probes: torch.Tensor | None,
            hessian_layout: tuple[torch.Tensor, int] | None,
            compiler: object,
        ) -> dict[str, torch.Tensor]:
            events.append(("evaluate", compiler is not None))
            return inputs.evaluate(model, topologies, internal=True)

    for scope, compile_eval in (
        (CompileScope.LONG_RANGE, False),
        (CompileScope.NONE, True),
    ):
        engine = StubEngine(scope, accept=False)
        call = TrainingCall(model, cpu, None, fields, engine, False)
        plan = TrainingPlan(model, None, call, None)
        executor = compile_tasks({"t": model}, {"t": plan}, compile_eval=compile_eval)[
            "t"
        ]
        assert executor.scope is scope
        assert (executor.region(CompileScope.LONG_RANGE) is not None) is (
            scope is not CompileScope.NONE
        )
        compiled: list[bool] = []

        def record_compile(
            *args: object,
            _compiled: list[bool] = compiled,
            **kwargs: object,
        ) -> dict[str, torch.Tensor]:
            _compiled.append(model.training)
            return batch.evaluate(model, {})

        with patch.object(executor, "compiled_graph_lower", side_effect=record_compile):
            evaluate_graph(call, batch, {}, executor=executor)
            no_engine = call._replace(
                engine=None, request=frozenset({"energy", "force"})
            )
            evaluate_graph(no_engine, batch, {}, executor=executor)
            assert compiled == []
            model.eval()
            evaluate_graph(no_engine, batch, {}, executor=executor)
            assert compiled == ([False] if compile_eval else [])
            model.train()

    events.clear()
    engine = StubEngine(CompileScope.LONG_RANGE, accept=True)
    call = TrainingCall(model, cpu, None, fields, engine, False)
    plan = TrainingPlan(model, None, call, None)
    executor = compile_tasks({"t": model}, {"t": plan}, compile_eval=False)["t"]
    with_global = GraphInputs(
        replace(graph, n_global=torch.tensor([3], dtype=torch.int64)),
        atype.reshape(-1),
    )
    evaluate_graph(call, with_global, {}, executor=executor)
    assert events == [("accepts", True), ("evaluate", True)]
