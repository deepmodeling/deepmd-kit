# SPDX-License-Identifier: LGPL-3.0-or-later
"""Simultaneous readouts and higher derivatives through the public binding."""

from typing import (
    ClassVar,
)

import numpy as np
import pytest
import torch

from deepmd import (
    execution,
)
from deepmd.dpmodel.computation import (
    Computation,
    DirectValues,
)
from deepmd.dpmodel.model.ener_model import (
    EnergyOutput,
)
from deepmd.execution.bindings.factory import (
    restore_checkpoint_head,
)
from deepmd.quantities import (
    QuantitySpec,
)
from deepmd.structures import (
    AtomicFrames,
)

from ...cases.paths import (
    REFERENCE,
)
from ..support.long_range import (
    _batch,
    _periodic_model,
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
    local = execution.bind(short, force, positions.device, compile=compile)
    total = execution.bind(both, joint, positions.device, compile=compile)
    with torch.no_grad():
        first, second = local(frames), total(frames)
        projected = execution.bind(short, exact, positions.device, compile=compile)(
            frames, hvp_probe=z
        )
        approx = execution.bind(short, difference, positions.device, compile=compile)(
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
        short, execution.Request(("hessian",)), positions.device, compile=compile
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
        execution.bind(short, exact, positions.device)(frames)


def test_joint_checkpoint_prediction() -> None:
    """Use one descriptor call for the force and the invariant features."""
    path = REFERENCE / "pt_expt" / "trained.pt"
    model, _, _ = restore_checkpoint_head(str(path))
    model.cpu()
    with np.load(path.with_suffix(".npz")) as reference:
        positions = torch.full((1, 3, 3), torch.nan, dtype=torch.float64)
        positions[0, [0, 2]] = torch.tensor(reference["coord"][-1])
        expected_force = reference["force"][-1, 1, 0]
    frames = AtomicFrames(positions, torch.tensor([[0, -1, 1]]))
    features = ("descriptor", "atomic_feature", "structural_feature")
    request = execution.Request(("force", "virial", "atom_virial"), features=features)
    evaluate = execution.bind(model, request, positions.device)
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
        model, execution.Request(features=features), positions.device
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
        model, execution.Request(("energy", "virial")), positions.device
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
        model, execution.Request(("atom_virial",)), positions.device
    )(frames)
    joint = execution.bind(
        model, execution.Request(("force", "atom_virial", "virial")), positions.device
    )(frames)
    torch.testing.assert_close(joint["atom_virial"], single["atom_virial"])
    torch.testing.assert_close(joint["atom_virial"].sum(1), joint["virial"])
