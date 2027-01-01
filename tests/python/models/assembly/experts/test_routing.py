# SPDX-License-Identifier: LGPL-3.0-or-later
import copy

import numpy as np
import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.expert_merge import (
    merge_experts,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.dpmodel.composition.evaluation.participation import (
    element_banks,
)
from deepmd.dpmodel.composition.terms.linear import (
    learned_atomic_models,
)
from deepmd.dpmodel.nn.experts.linear import (
    is_expert_parameter,
)
from deepmd.dpmodel.nn.experts.routing import (
    ExpertScenario,
    frame_states,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from tests.cases.model_inputs.dpa4 import (
    EXPERTS,
    activate_experts,
    expert_geometry,
    expert_inputs,
    expert_model_params,
    expert_parameters,
    expert_tasks,
)
from tests.python.models.outputs.reference.model_predictions import (
    assert_predictions,
)
from tests.support.training.experts import (
    assert_same_output,
    assert_task_sharing,
)

# Every training frame uses the weights of its elements.
EVERY_FRAME = {**EXPERTS, "mat_prob": 0.0}


def test_expert_parameters_energy_and_forces() -> None:
    batch = expert_inputs()
    model = build(expert_model_params(EXPERTS, EXPERTS)).to(DEVICE).eval()
    parameters = expert_parameters(model)
    expected = {
        "task_weight",
        "task_bias",
        "element_weight",
        "element_bias",
        "expert_weight",
        "expert_bias",
        "adam_task_embedding",
        "expert_router",
    }
    registered = {part for name in parameters for part in name.split(".")}
    assert expected <= registered
    assert all(parameter.requires_grad for parameter in parameters.values())
    assert not any(is_expert_parameter(name) for name, _ in model.named_buffers())
    activate_experts(model)
    out = forward_graph(model, *batch)
    assert_predictions("experts", {"energy": out["energy"]})
    step = 1e-5
    coord, atype, box = batch
    shifted = [coord.clone(), coord.clone()]
    shifted[0][0, 4] += step
    shifted[1][0, 4] -= step
    upper, lower = (
        forward_graph(model, c, atype, box)["energy"][0, 0].item() for c in shifted
    )
    derivative = (lower - upper) / (2 * step)
    assert abs(derivative) > 1e-6
    np.testing.assert_allclose(
        derivative,
        out["force"][0, 1, 1].item(),
        rtol=1e-5,
        atol=1e-8,
    )
    # A state dict restores the model.
    restored = build(expert_model_params(EXPERTS, EXPERTS)).to(DEVICE).eval()
    restored.load_state_dict(model.state_dict())
    assert_same_output(forward_graph(restored, *batch), out)


@pytest.mark.parametrize(
    ("descriptor", "fitting", "vacuum_ref"),
    [
        (EVERY_FRAME, EVERY_FRAME, True),
        (EVERY_FRAME, EVERY_FRAME, False),
        (EVERY_FRAME, None, True),
        (None, EVERY_FRAME, True),
        ({**EVERY_FRAME, "element": ["O", "C"]}, EVERY_FRAME, True),
    ],
)
def test_absent_elements_train_no_row(
    descriptor: dict | None, fitting: dict | None, vacuum_ref: bool
) -> None:
    """The element rows of the types absent from a batch have zero gradient."""
    coord, types, box = expert_inputs()
    params = expert_model_params(descriptor, fitting)
    params["fitting_net"]["vacuum_ref"] = vacuum_ref
    model = activate_experts(build(params).to(DEVICE)).train()
    # Neither H nor C occurs, and one atom of every frame is padding.
    atype = torch.full_like(types, 2)
    atype[:, -1] = -1
    out = forward_graph(model, coord, atype, box)
    (out["energy"].sum() + out["force"].square().sum()).backward()
    oxygen_rows = [
        config.get("element", ["H", "C", "O"]).index("O")
        for config in (descriptor, fitting)
        if config is not None
    ]
    for bank_group, oxygen in zip(element_banks(model), oxygen_rows, strict=True):
        peaks = (
            torch.stack(
                [
                    bank.grad.reshape(bank.shape[0], -1).abs().amax(dim=1)
                    for bank in bank_group.parameters
                ]
            )
            .amax(dim=0)
            .cpu()
        )
        assert torch.isfinite(peaks).all()
        expected = torch.arange(len(peaks), device="cpu") == oxygen
        torch.testing.assert_close(peaks > 0, expected)


def test_merge_aware_training_acts_in_training_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both components must drop their element weights on the same frames."""
    batch = expert_inputs()
    moe = {"n_experts": 2, "mat_prob": 0.5}
    model = activate_experts(build(expert_model_params(moe, moe)).to(DEVICE)).eval()
    full = forward_graph(model, *batch)["energy"].detach()

    dropped = copy.deepcopy(model)
    merge_experts(dropped, ExpertScenario())
    plain = forward_graph(dropped, *batch)["energy"].detach()
    assert torch.all((plain - full).abs() > 1e-8)

    draws = iter(((0.25, 0.75), (0.75, 0.25)))

    def sample(like: torch.Tensor, nframes: int) -> torch.Tensor:
        assert nframes == 2 and model.training
        return like.new_tensor(next(draws))

    monkeypatch.setattr(
        "deepmd.dpmodel.composition.evaluation.computation.xp_uniform", sample
    )
    model.train()
    for expected in (
        torch.stack([plain[0], full[1]]),
        torch.stack([full[0], plain[1]]),
    ):
        actual = forward_graph(model, *batch)["energy"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-8)
    assert next(draws, None) is None
    model.eval()
    torch.testing.assert_close(
        forward_graph(model, *batch)["energy"], full, rtol=0, atol=1e-12
    )


def test_output_statistics_evaluate_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model in training mode fits its bias to the energies it evaluates."""
    batch = expert_inputs()
    monkeypatch.setattr(
        "deepmd.dpmodel.composition.evaluation.computation.xp_uniform",
        lambda like, nframes: like.new_zeros(nframes),
    )
    moe = {"n_experts": 2, "mat_prob": 0.5}
    params = expert_model_params(moe, moe)
    # Without a preset, the bias follows the statistics of the model.
    params.pop("preset_out_bias")
    model = activate_experts(build(params).to(DEVICE)).eval()
    energy = forward_graph(model, *batch)["energy"].detach().cpu().numpy()
    energy += np.array([[0.5], [-1.25]])
    COORD, ATYPE, BOX = expert_geometry()
    sample = [
        {
            "coord": COORD[frame : frame + 1].reshape(1, -1),
            "atype": ATYPE[frame : frame + 1],
            "box": BOX[frame : frame + 1],
            "natoms": np.array([[6, 6, *np.bincount(ATYPE[frame])]]),
            "energy": energy[frame : frame + 1],
            "find_energy": np.float32(1.0),
        }
        for frame in range(2)
    ]
    model.train()
    model.get_descriptor().eval()
    modes = [module.training for module in model.modules()]
    with pytest.raises(RuntimeError, match="bias_adjust_mode"):
        model.change_out_bias(sample, bias_adjust_mode="invalid")
    assert [module.training for module in model.modules()] == modes
    model.change_out_bias(lambda: sample, bias_adjust_mode="change-by-statistic")
    assert [module.training for module in model.modules()] == modes
    calibrated = forward_graph(model.eval(), *batch)["energy"].detach().cpu().numpy()
    np.testing.assert_allclose(calibrated, energy, atol=1e-8, rtol=0)


def test_branches_share_networks_and_keep_their_task() -> None:
    models, _ = expert_tasks("zbl")
    assert_task_sharing(models)
    gas, bulk = (
        learned_atomic_models(models[key].atomic_model)[0] for key in ("gas", "bulk")
    )
    assert gas.descriptor.contact_clamp is not None
    assert gas.descriptor.contact_clamp is not bulk.descriptor.contact_clamp


def test_frame_states_compile_once_for_several_frames() -> None:
    """One compiled graph of the frame states serves every count of several frames."""
    frames = torch.tensor(
        [[2, 1], [0, 1], [2, 1], [1, 2], [0, 1], [2, 3], [1, 2]],
        dtype=torch.float64,
        device="cpu",
    )
    traced = make_fx(
        frame_states, tracing_mode="symbolic", _allow_non_fake_inputs=True
    )(frames)
    compiled = torch.compile(traced, backend="eager", dynamic=True, fullgraph=True)
    state, representative = compiled(frames.clone())
    torch.testing.assert_close(frames[representative[state]], frames)
    with torch.compiler.set_stance("fail_on_recompile"):
        for count in (5, 3, 2):
            batch = frames[:count].clone()
            for got, expected in zip(compiled(batch), frame_states(batch), strict=True):
                assert torch.equal(got, expected)


def test_spin_free_branch_holds_its_own_state() -> None:
    """A spin-free branch shares the common layers of its native-spin base."""
    models, params = expert_tasks(spin={"scheme": "native", "use_spin": ["O"]})
    shared = TaskModels(models).state_dict()
    own = TaskModels(
        {key: build(copy.deepcopy(value)) for key, value in params.items()}
    ).state_dict()
    assert shared.keys() == own.keys()
    gas, bulk = (
        learned_atomic_models(models[key].atomic_model)[0].descriptor
        for key in ("gas", "bulk")
    )
    assert bulk.spin_embedding is None
    assert bulk.env_seed_embedding.g_layer1.w is gas.env_seed_embedding.g_layer1.w
    for name, parameter in bulk.blocks.named_parameters():
        assert gas.blocks.get_parameter(name) is parameter
    gas.train()
    bulk.eval()
    assert gas.env_seed_embedding.g_layer1.training
    assert all(block.training for block in gas.blocks)
