# SPDX-License-Identifier: LGPL-3.0-or-later
"""Static operations that distinguish traces of shared weights."""

from typing import (
    Any,
)
from unittest.mock import (
    Mock,
)

import pytest
import torch

from deepmd import (
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.se.se_r import (
    DescrptSeR,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.dpmodel.nn.layers.network import (
    NativeLayer,
)
from deepmd.execution.binding.executor import (
    ModelExecutor,
    share_task_graphs,
)
from deepmd.execution.binding.tracing import (
    model_structure_key,
    needs_joint_trace,
)
from deepmd.execution.geometry.frames import (
    GraphCall,
    GraphInputs,
    evaluate_graph,
    forward_graph,
)
from deepmd.execution.kernels.matching.compact import (
    ModelParts,
)
from deepmd.train.session.ema import (
    ModelEMA,
)
from tests.cases.compositions.vacuum_reference import (
    CONFIG,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.cases.model_inputs.dpa4c import (
    water_model,
)
from tests.cases.model_inputs.parameters import (
    perturb_parameters,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)


def _share_weights(model: EnergyModel, base: EnergyModel) -> None:
    model.get_descriptor().share_params(base.get_descriptor(), 0, resume=True)
    model.get_fitting_net().share_params(base.get_fitting_net(), 0, resume=True)


def test_trace_key_distinguishes_descriptor_operations() -> None:
    """Shared weights can enter distinct environment or activation formulas."""
    base = build(se_a_water_model())
    key = model_structure_key(base)
    for protection in (0.0, 0.25):
        config = se_a_water_model()
        config["descriptor"]["env_protection"] = protection
        model = build(config)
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
    model = build(config)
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
        model = build(config)
        if models:
            _share_weights(model, models[0])
        models.append(model)
    first, same, other = map(model_structure_key, models)
    assert first == same
    assert first != other


def test_shared_dpa4_weights_retain_their_equation_version() -> None:
    """DPA4 1.0 and later radial envelopes can use identical parameters."""
    base = build(dpa4_model_config())
    legacy = build(dpa4_model_config())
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
    request = frozenset({"energy", "force"})
    # Execute both differentiated graphs directly to isolate their values
    # and gradients from hardware code generation.
    compiler = Mock(side_effect=lambda graph, **kwargs: graph)
    executors = {
        key: ModelExecutor(model, compiler=compiler) for key, model in tasks.items()
    }
    share_task_graphs(executors)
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


def test_live_statistics_and_weights_across_task_and_ema_calls() -> None:
    """Recalibration and weight updates must reach existing forward traces."""
    online = build(se_a_water_model()).cpu().train()
    peer = build(se_a_water_model()).cpu().train()
    _share_weights(peer, online)
    ema = ModelEMA(online, decay=0.5)
    averaged = ema.model_for_validation(online)
    compiler = Mock(side_effect=lambda graph, **kwargs: graph)
    executors = {
        key: ModelExecutor(model, compiler=compiler)
        for key, model in (("a", online), ("b", peer), ("ema", averaged))
    }
    share_task_graphs(executors)
    coord = torch.tensor([[[0, 0, 0], [1, 0, 0.2], [0, 1, 0.5]]], dtype=torch.float64)
    atype = torch.tensor([[0, 1, 0]])
    request = frozenset({"energy", "force"})
    layer = next(
        m for m in online.get_fitting_net().modules() if isinstance(m, NativeLayer)
    )

    def check(key: str) -> torch.Tensor:
        executor = executors[key]
        model = executor.model
        with torch.set_grad_enabled(model.training):
            expected = forward_graph(model, coord, atype, request=request)
            actual = forward_graph(
                model, coord, atype, request=request, executor=executor
            )
            torch.testing.assert_close(actual, expected)
            if model.training:
                reference = torch.autograd.grad(
                    expected["force"].square().sum(), layer.w
                )
                assert reference[0].any()
                gradient = torch.autograd.grad(actual["force"].square().sum(), layer.w)
                torch.testing.assert_close(gradient, reference)
        return actual["force"].detach()

    baseline = check("a")
    torch.testing.assert_close(check("ema"), baseline)
    descriptor = online.get_descriptor()
    mean, scale = descriptor.get_stat_mean_and_stddev()
    descriptor.set_stat_mean_and_stddev(mean + 0.1, scale * 1.5)
    calibrated = check("a")
    assert not torch.allclose(calibrated, baseline)
    torch.testing.assert_close(check("ema"), calibrated)
    torch.testing.assert_close(check("b"), baseline)

    descriptor.dstd.mul_(1.25)
    before = check("ema")
    assert not torch.allclose(before, calibrated)
    with torch.no_grad():
        layer.w.mul_(0.5)
    ema.update()
    assert not torch.allclose(check("ema"), check("a"))
    check("b")
    layer.set_weight("w", layer.w.detach() * 0.75)
    check("a")
    assert compiler.call_count == 2


def test_trace_distinguishes_split_statistic_aliases() -> None:
    """Two slots sharing an initial tensor can become independent later."""
    model = build(se_a_water_model()).cpu().train()
    descriptor = model.get_descriptor()
    scale = descriptor.dstd
    descriptor.set_stat_mean_and_stddev(scale, scale)
    executor = ModelExecutor(model, compiler=lambda graph, **kwargs: graph)
    coord = torch.tensor([[[0, 0, 0], [1, 0, 0.2], [0, 1, 0.5]]], dtype=torch.float64)
    atype = torch.tensor([[0, 1, 0]])
    forward_graph(model, coord, atype, executor=executor)
    descriptor.set_stat_mean_and_stddev(scale, scale * 2)
    expected = forward_graph(model, coord, atype)
    torch.testing.assert_close(
        forward_graph(model, coord, atype, executor=executor), expected
    )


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
            build(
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

    compiler = Mock(side_effect=lambda graph, **kwargs: graph)
    executors = {
        key: ModelExecutor(model, compiler=compiler) for key, model in tasks.items()
    }
    other = Mock(side_effect=lambda graph, **kwargs: graph)
    executors["other"] = ModelExecutor(first, compiler=other)
    share_task_graphs(executors)
    coord = torch.tensor([[[0, 0, 0], [1, 0, 0.2], [0, 1, 0.5]]], dtype=torch.float64)
    atype = torch.tensor([[0, 1, 0]])
    spin = coord * 0.3 + 0.1
    parameters = tuple(p for p in first.parameters() if p.requires_grad)

    def gradients(result: dict[str, torch.Tensor]) -> tuple[torch.Tensor | None, ...]:
        loss = sum(result[k].square().sum() for k in ("energy", "force", "virial"))
        return torch.autograd.grad(loss, parameters, allow_unused=True)

    baseline = None
    for key in ("a", "b", "other", "c", "a"):
        model = executors[key].model
        expected = forward_graph(model, coord, atype, spin=spin)
        actual = forward_graph(model, coord, atype, spin=spin, executor=executors[key])
        if baseline is None:
            baseline = expected["energy"].detach()
        assert torch.allclose(expected["energy"], baseline) == (model is first)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(gradients(actual), gradients(expected))
    compiler.assert_called_once()
    other.assert_called_once()


def test_composite_spin_request() -> None:
    """Magnetic outputs follow the selected model's declared spin variables."""
    branch = water_model()
    composite = {
        "type": "linear_ener",
        "type_map": branch["type_map"],
        "models": [branch, water_model()],
        "weights": "mean",
    }
    spin = {"scheme": "native", "use_spin": ["O"]}
    positions = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.1]]], dtype=torch.float64)
    frames = AtomicFrames(
        positions,
        torch.tensor([[0, 1]]),
        conditions={"spin": torch.zeros_like(positions)},
    )
    request = execution.Request(("energy", "force", "force_mag"))
    for config in (branch, composite):
        model = build({**config, "spin": spin}).cpu().train()
        evaluate = execution.bind(
            model, request, execution.Target(positions.device), graph_method="dense"
        )
        assert evaluate(frames).valid("force_mag").tolist() == [[True, False]]
    plain = build(composite).cpu().train()
    with pytest.raises(ValueError, match="force_mag"):
        execution.bind(
            plain, request, execution.Target(positions.device), graph_method="dense"
        )


def test_composition_trace_preserves_coefficients_and_hooks() -> None:
    """Only a plain additive pair can share a single learned model trace."""
    branch = water_model()
    multiple = {
        "type": "linear_ener",
        "type_map": branch["type_map"],
        "models": [branch, water_model()],
        "weights": "sum",
    }
    scaled = {**multiple, "models": [branch], "weights": [0.5]}
    for config in (scaled, multiple):
        assert ModelParts.resolve(build(config).atomic_model) is None
    bridged = build({**branch, "bridging_method": "zbl"}).cpu().train()
    assert ModelParts.resolve(bridged.atomic_model) is not None
    assert not needs_joint_trace(bridged)
    with bridged.atomic_model.models[1].register_forward_hook(lambda *args: None):
        assert needs_joint_trace(bridged)


def test_compiled_global_counts_are_live(monkeypatch: pytest.MonkeyPatch) -> None:
    """A graph readout receives the actual global population on every call."""
    from deepmd.execution.search.dense import (
        build_neighbor_graph,
    )

    model = build(water_model()).cpu().eval()
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.1]]], dtype=torch.float64
    )
    atype = torch.tensor([[0, 1, 0]], dtype=torch.int64)
    graph = build_neighbor_graph(coord, atype, None, model.get_rcut())

    def intensive(
        model: torch.nn.Module, inputs: GraphInputs, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        count = inputs.graph.n_global
        return {"energy_redu": count[:, None].double().reciprocal()}

    monkeypatch.setattr(
        "deepmd.execution.geometry.frames.evaluate_graph_outputs", intensive
    )
    call = GraphCall.from_model(model, request=frozenset({"energy"}))
    executor = ModelExecutor(model, compiler=lambda graph, **kwargs: graph)
    for count in (3, 5):
        graph.n_global = torch.tensor([count])
        batch = GraphInputs(graph, atype.reshape(-1))
        output = evaluate_graph(call, batch, {}, executor=executor)
        assert output["energy"].item() == pytest.approx(1 / count)
    assert len(executor._graphs) == 1
