# SPDX-License-Identifier: LGPL-3.0-or-later
from dataclasses import (
    replace,
)
from typing import (
    ClassVar,
)

import pytest
import torch

from deepmd import (
    checkpoint,
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.atomistic.quantities import (
    QuantitySpec,
)
from deepmd.dpmodel.composition.evaluation.computation import (
    Computation,
    DirectValues,
)
from deepmd.dpmodel.composition.models.energy import (
    EnergyOutput,
)
from deepmd.execution.binding.evaluator import (
    Evaluator,
)
from deepmd.execution.kernels.matching.composition import (
    match,
)
from tests.cases.compositions.long_range import (
    _batch,
    _periodic_model,
)
from tests.cases.reference.pt_expt.trained_dimer import (
    SOURCE,
    load_dimer,
)


class Dimer(torch.nn.Module):
    """Two readouts share h = a x². The second also reads distance and volume."""

    output_specs = EnergyOutput.output_specs
    responses = EnergyOutput.responses
    feature_specs: ClassVar[dict[str, QuantitySpec]] = {"energy": QuantitySpec(())}

    def __init__(
        self, a: torch.nn.Parameter, k: torch.nn.Parameter, extra: bool
    ) -> None:
        super().__init__()
        self.a = a
        self.k = k
        self.extra = extra
        self.distances = []

    def select_computation(
        self, direct_outputs: tuple[str, ...], features: tuple[str, ...]
    ) -> Computation:
        assert direct_outputs == ("energy",)

        def compute(frames: AtomicFrames) -> DirectValues:
            x = frames.positions[:, 1, 0] - frames.positions[:, 0, 0]
            self.distances.append(x.detach())
            h = self.a * x.square()
            energy = self.k * h.square()
            if self.extra:
                energy = energy + (x + torch.linalg.det(frames.cell) - 1) * h
            return DirectValues({"energy": energy}, {"energy": h} if features else {})

        return Computation(compute, deterministic=True)


@pytest.mark.parametrize("compile", [False, True], ids=("eager", "compiled"))
def test_shared_readouts_and_curvature(compile: bool) -> None:
    """Use one parameter identity across force, strain and both HVP methods."""
    positions = torch.zeros((1, 2, 3), dtype=torch.float64)
    positions[0, 1, 0] = 2
    frames = AtomicFrames(
        positions,
        torch.zeros((1, 2), dtype=torch.int64),
        cell=torch.eye(3, dtype=positions.dtype)[None],
        pbc=True,
    )
    z = positions.new_tensor([[-1, 1, 1], [1, 1, 1]])[..., None]
    a, k = (torch.nn.Parameter(positions.new_ones(())) for _ in range(2))
    short, both = Dimer(a, k, False), Dimer(a, k, True)
    force = execution.Request(("energy", "force"), parameter_gradients=("force",))
    joint = execution.Request(
        ("energy", "force", "virial"),
        features=("energy",),
        parameter_gradients=("force",),
    )
    exact = execution.Request(("hvp",), parameter_gradients=("hvp",))
    difference = execution.Request(
        ("hvp",),
        parameter_gradients=("hvp",),
        hvp_method="finite_difference",
        step=0.25,
    )
    target = execution.Target(positions.device)
    local = execution.bind(short, force, target, compile=compile)
    total = execution.bind(both, joint, target, compile=compile)
    with torch.no_grad():
        first, second = local(frames), total(frames)
        projected = execution.bind(short, exact, target, compile=compile)(
            frames, hvp_probe=z
        )
        approx = execution.bind(short, difference, target, compile=compile)(
            frames, hvp_probe=z
        )
    assert [x.item() for x in short.distances] == [2, 2, 1.5, 2.5]
    assert len(both.distances) == 1
    assert not positions.requires_grad and not first["energy"].requires_grad
    assert first["energy"].item() == 16
    assert second.features["energy"].item() == 4
    assert second.outputs["energy"].item() == 24
    assert second.outputs["virial"][0, 0, 0].item() == -92
    for result, value, da, dk in (
        (second.outputs["force"][0, 1, 0], -44, -76, -32),
        (approx["hvp"][1, 0, 0], 98, 196, 98),
        (first["force"][0, 1, 0], -32, -64, -32),
        (projected["hvp"][1, 0, 0], 96, 192, 96),
    ):
        assert result.item() == value
        gradients = torch.autograd.grad(result, (a, k))
        assert tuple(g.item() for g in gradients) == (da, dk)
    hessian = execution.bind(
        short, execution.Request(("hessian",)), target, compile=compile
    )
    torch.testing.assert_close(
        hessian(frames)["hessian"][0] @ z.flatten(), projected["hvp"].flatten()
    )
    optimizer = torch.optim.SGD(short.parameters(), lr=1 / 128)
    local(frames)["force"][0, 1, 0].backward()
    optimizer.step()
    assert local(frames)["energy"].item() == 45
    assert total(frames).outputs["energy"].item() == 57
    with pytest.raises(ValueError, match="hvp_probe"):
        execution.bind(short, exact, target)(frames)


def test_analytical_training_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """A complete response reads live weights and accepts independent seeds."""
    from deepmd.execution.binding import tracing as compilers

    class Analytical(Dimer):
        def physical(self, frames: AtomicFrames) -> DirectValues:
            delta = frames.positions[:, 1] - frames.positions[:, 0]
            x = delta[:, 0]
            volume = torch.linalg.det(frames.cell)
            h = self.a * x.square()
            c = x + volume - 1
            slope = 2 * self.a * x * (2 * self.k * h + c) + h
            right = -slope[:, None] * delta.new_tensor([1, 0, 0])
            virial = right[:, :, None] * delta[:, None, :]
            virial -= (volume * h)[:, None, None] * torch.eye(3, dtype=x.dtype)
            return DirectValues(
                {
                    "energy": self.k * h.square() + c * h,
                    "force": torch.stack((-right, right), 1),
                    "virial": virial,
                },
                output_validity={"force": frames.atom_types >= 0},
            )

    outputs = ("energy", "force", "virial")
    request = execution.Request(outputs, parameter_gradients=outputs)

    @match.register(Analytical)
    def select(model: Analytical, selected: Evaluator) -> Evaluator:
        if not model.extra or selected.request != request:
            return selected
        return replace(selected, kernel=model.physical)

    def unexpected(_: Evaluator) -> None:
        pytest.fail("An analytical training step must not invoke the compiler")

    monkeypatch.setattr(compilers, "compile_callable", unexpected)
    positions = torch.tensor([[[0, 0, 0], [2, 0, 0]]], dtype=torch.float64)
    frames = AtomicFrames(
        positions,
        torch.tensor([0, 0]),
        cell=torch.eye(3, dtype=positions.dtype),
        pbc=True,
    )

    def step(kind: type[Dimer]) -> list[torch.Tensor]:
        a, k = (torch.nn.Parameter(positions.new_ones(())) for _ in range(2))
        model = kind(a, k, True)
        evaluate = execution.bind(
            model,
            request,
            execution.Target(positions.device),
            compile=kind is Analytical,
        )
        before = evaluate(frames)
        loss = (
            before["energy"][0]
            + before["force"][0, 1, 0] / 2
            + before["virial"][0, 0, 0] / 4
        )
        loss.backward()
        torch.optim.SGD(model.parameters(), lr=1 / 128).step()
        after = evaluate(frames)
        assert len(model.distances) == (2 if kind is Dimer else 0)
        return [*before.values(), a.grad, k.grad, a, k, *after.values()]

    torch.testing.assert_close(step(Analytical), step(Dimer), rtol=0, atol=0)


def test_mps_frame_reduction(mps_target: torch.device) -> None:
    """A force still depends on the double-precision sum of site energies."""
    model = checkpoint.read(SOURCE).restore().float()
    target = execution.Target(mps_target, geometry_dtype=torch.float32)
    force = execution.Request(("force",))
    with pytest.raises(ValueError, match=r"reduction.*float64.*MPS"):
        execution.bind(model, force, target)
    with pytest.raises(ValueError, match=r"Ranked neighbor.*float64.*MPS"):
        execution.bind(model, execution.Request(features=("descriptor",)), target)
    with pytest.raises(ValueError, match=r"Deployment.*mps"):
        execution.build_entry(model, execution.Request(("energy",)), target)
    # A direct frame function needs no site reduction for the same derivative.
    a, k = (torch.nn.Parameter(torch.ones((), dtype=torch.float32)) for _ in range(2))
    assert execution.bind(Dimer(a, k, False), force, target).target == target


def test_joint_checkpoint_prediction() -> None:
    """Use one descriptor call for the force and the invariant features."""
    model = checkpoint.read(SOURCE).restore().cpu().eval()
    coord, _, _, reference = load_dimer()
    positions = torch.full((1, 3, 3), torch.nan, dtype=torch.float64)
    positions[0, [0, 2]] = torch.tensor(coord[-1])
    expected_force = reference["force"][-1, 1, 0]
    frames = AtomicFrames(positions, torch.tensor([[0, -1, 1]]))
    features = ("descriptor", "atomic_feature", "structural_feature")
    request = execution.Request(("force", "virial", "atom_virial"), features=features)
    evaluate = execution.bind(model, request, execution.Target(positions.device))
    calls = []
    with model.get_descriptor().register_forward_hook(lambda *args: calls.append(1)):
        with torch.no_grad():
            prediction = evaluate(frames)
    assert calls == [1]
    assert tuple(prediction.outputs) == ("force", "virial", "atom_virial")
    torch.testing.assert_close(
        prediction.outputs["atom_virial"].sum(1), prediction.outputs["virial"]
    )
    assert prediction.outputs.valid("force").tolist() == [[True, False, True]]
    assert prediction.outputs["force"][0, 2, 0].item() == pytest.approx(
        expected_force, abs=1e-11
    )
    assert prediction.outputs["virial"][0, 0, 0].item() == pytest.approx(
        5 * prediction.outputs["force"][0, 2, 0].item(), abs=1e-11
    )
    activations = prediction.features
    contributors = activations.contributions("structural_feature")
    assert contributors.tolist() == [[True, False, True]]
    torch.testing.assert_close(
        activations["structural_feature"],
        activations["atomic_feature"][:, [0, 2]].sum(1),
    )
    standalone = execution.bind(
        model, execution.Request(features=features), execution.Target(positions.device)
    )(frames)
    for name in features:
        torch.testing.assert_close(activations[name], standalone[name])


def test_reciprocal_virial() -> None:
    """The wave vectors vary with the cell at fixed fractional coordinates."""
    positions, types = _batch()
    positions, types = positions[:1], types[:1]
    cell = positions.new_tensor([[10, 2, 0], [3, 8, 0], [1, 0, 10]])
    model = _periodic_model("sog", "ragged")
    evaluate = execution.bind(
        model,
        execution.Request(("energy", "virial")),
        execution.Target(positions.device),
    )

    def strained(step: float) -> AtomicFrames:
        scale = positions.new_tensor([1 + step, 1.0, 1.0])
        return AtomicFrames(positions * scale, types, pbc=True, cell=cell * scale)

    step = 1e-5
    result = evaluate(strained(0.0))
    difference = (
        evaluate(strained(-step))["energy"] - evaluate(strained(step))["energy"]
    )
    torch.testing.assert_close(
        result["virial"][:, 0, 0], difference / (2 * step), atol=2e-8, rtol=1e-8
    )


def test_open_pair_virial_with_periodic_model() -> None:
    """An inactive reciprocal term must not count the explicit pair gradient."""
    positions, types = _batch()
    model = _periodic_model("sog", "ragged")
    frames = AtomicFrames(positions, types)
    single = execution.bind(
        model, execution.Request(("atom_virial",)), execution.Target(positions.device)
    )(frames)
    joint = execution.bind(
        model,
        execution.Request(("force", "atom_virial", "virial")),
        execution.Target(positions.device),
    )(frames)
    torch.testing.assert_close(joint["atom_virial"], single["atom_virial"])
    torch.testing.assert_close(joint["atom_virial"].sum(1), joint["virial"])


@pytest.mark.parametrize("method", [None, "auto", "dense"])
def test_selected_energy_and_prepared_graph(method: str | None) -> None:
    """A selected readout scales both the force and its parameter derivative."""
    from deepmd.dpmodel import (
        build,
    )
    from deepmd.dpmodel.composition.evaluation.selection import (
        EnergyModel,
    )

    class Twice(EnergyModel):
        def select_computation(self, direct_outputs, features):
            selected = super().select_computation(direct_outputs, features)

            def compute(*args, **kwargs):
                values = selected.compute(*args, **kwargs)
                values.outputs["energy"] = 2 * values.outputs["energy"]
                return values

            return replace(selected, compute=compute)

    base = build(
        {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_a",
                "rcut": 3.0,
                "rcut_smth": 2.0,
                "sel": [2, 2],
                "neuron": [4, 8],
                "axis_neuron": 2,
                "seed": 17,
                "precision": "float64",
            },
            "fitting_net": {"neuron": [4], "precision": "float64", "seed": 17},
        }
    ).cpu()
    model = Twice(atomic_model_=base.atomic_model)
    positions = torch.zeros((1, 2, 3), dtype=torch.float64)
    positions[0, 1, 0] = 1.0
    frames = AtomicFrames(positions, torch.tensor([[0, 1]]))
    request = execution.Request(("energy", "force"), parameter_gradients=("force",))
    target = execution.Target(positions.device)
    fitting = base.get_fitting_net()
    members = set(vars(fitting))
    reference = execution.bind(base, request, target)(frames)
    evaluate = execution.bind(model, request, target, graph_method=method)
    assert set(vars(fitting)) == members
    weights = tuple(p for p in model.parameters() if p.requires_grad)

    def gradients(result):
        return torch.autograd.grad(result["force"][0, 1, 0], weights, allow_unused=True)

    expected = gradients(reference)
    prepared = evaluate.prepare_graph(frames)
    for batch in (None, prepared):
        actual = evaluate(frames, prepared_batch=batch)
        for name in request.outputs:
            torch.testing.assert_close(actual[name], 2 * reference[name])
        for value, original in zip(gradients(actual), expected, strict=True):
            if original is None:
                assert value is None
            else:
                torch.testing.assert_close(value, 2 * original)
    positions[0, 1, 0] += 0.1
    with pytest.raises(ValueError, match="different binding or frame batch"):
        evaluate(frames, prepared_batch=prepared)
