# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 expert parity, forces, merging, parameter sharing and export."""

import copy
from collections.abc import (
    Iterable,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.cli.main import (
    main,
)
from deepmd.config.input import (
    normalize,
)
from deepmd.config.multi_task import (
    preprocess_shared_params,
)
from deepmd.config.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    learned_atomic_models,
)
from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP
from deepmd.dpmodel.model.expert_merge import (
    branch_local_parameters,
    element_banks,
    merge_experts,
)
from deepmd.dpmodel.nn.expert_linear import (
    is_expert_parameter,
)
from deepmd.dpmodel.nn.expert_route import (
    ALL_ELEMENTS,
    ExpertScenario,
    frame_states,
)
from deepmd.execution.bindings.factory import (
    get_model,
    restore_model_state,
)
from deepmd.execution.bindings.models import (
    BaseModel,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.checkpoint import (
    load_model_state,
    select_checkpoint_head,
)
from deepmd.execution.programs.tracing import (
    model_structure_key,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.export.checkpoint import (
    export_checkpoint,
)
from deepmd.export.serialization import (
    export_model_record,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.train.prepare.bias import (
    change_bias,
)
from deepmd.train.prepare.moe_merge import (
    moe_merge,
)
from deepmd.train.prepare.weights import (
    aligned_finetune_state,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.update.hybrid_muon import (
    parameter_roles,
)

from ...cases.models.dpa4 import (
    expert_geometry,
    expert_model_config,
    jitter_zero_arrays,
)
from ...cases.training.config import (
    minimal_input,
)
from ..support.energy import (
    _assert_energy_outputs,
)

EXPERTS = {"n_experts": 3}
# Every training frame uses the weights of its elements.
EVERY_FRAME = {**EXPERTS, "mat_prob": 0.0}


def model_params(
    descriptor_moe: dict | None = None, fitting_moe: dict | None = None
) -> dict:
    model = expert_model_config(descriptor_moe, fitting_moe, vacuum_ref=True)
    return normalize(minimal_input(model))["model"]


def multitask_models(
    bridging_method: str | None = None, spin: dict | None = None
) -> tuple[dict[str, BaseModel], dict]:
    """Share expert maps between two tasks with optional native spin on gas."""
    branch = {
        "type_map": "type_map",
        "descriptor": "descriptor",
        "fitting_net": "fitting",
    }
    if bridging_method is not None:
        branch["bridging_method"] = bridging_method
    gas = copy.deepcopy(branch)
    if spin is not None:
        gas["spin"] = spin
    model = expand_model_preset(
        {
            "preset": "dpa4.5-nano-v20261111",
            "shared_dict": {
                "type_map": ["H", "C", "O"],
                "descriptor": {
                    "sel": 40,
                    "seed": 1,
                    "add_chg_spin_ebd": True,
                    "default_chg_spin": [0.0, 1.0],
                    "moe": EXPERTS,
                },
                "fitting": {"seed": 1, "moe": EXPERTS},
            },
            "model_dict": {"gas": gas, "bulk": branch},
        }
    )
    return _shared_models(model)


def _shared_models(model: dict) -> tuple[dict[str, BaseModel], dict]:
    model, shared_links = preprocess_shared_params(model)
    config = normalize(
        {
            "model": model,
            "learning_rate": {"start_lr": 1e-3},
            "loss_dict": {key: {} for key in model["model_dict"]},
            "training": {
                "data_dict": {
                    key: {"training_data": {"systems": ["x"]}}
                    for key in model["model_dict"]
                },
                "model_prob": dict.fromkeys(model["model_dict"], 0.5),
                "numb_steps": 1,
            },
        },
        multi_task=True,
    )
    models = {
        key: get_model(copy.deepcopy(params)).to(DEVICE)
        for key, params in config["model"]["model_dict"].items()
    }
    wrapper = ModelState(models)
    wrapper.share_params(
        shared_links, model_key_prob_map=dict.fromkeys(models, 0.5), resume=True
    )
    return models, config["model"]["model_dict"]


def expert_parameters(model: BaseModel) -> dict[str, torch.nn.Parameter]:
    return {
        name: parameter
        for name, parameter in model.named_parameters()
        if is_expert_parameter(name)
    }


def _randomize(parameters: Iterable[torch.nn.Parameter], seed: int) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for parameter in parameters:
            parameter.copy_(0.05 * torch.randn(parameter.shape, generator=generator))


def trained_like(model: BaseModel, seed: int = 2) -> BaseModel:
    """Give the task and expert parameters nonzero values."""
    _randomize(expert_parameters(model).values(), seed)
    return model


def load_checkpoint(path: Path) -> tuple[BaseModel, dict]:
    selected = select_checkpoint_head(load_model_state(str(path)))
    return restore_model_state(selected.state).to(DEVICE).eval(), selected.params


def save_checkpoint(
    path: Path, models: BaseModel | dict[str, BaseModel], params: dict
) -> None:
    torch.save({"model": ModelState(models, model_params=params).state_dict()}, path)


def assert_same_output(actual: dict, expected: dict, atol: float = 1e-10) -> None:
    for key in ("energy", "atom_energy", "force", "virial"):
        torch.testing.assert_close(actual[key], expected[key], atol=atol, rtol=1e-7)


COORD, ATYPE, BOX = expert_geometry()


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(COORD.reshape(len(COORD), -1), device=DEVICE),
        torch.tensor(ATYPE, device=DEVICE),
        torch.tensor(BOX, device=DEVICE),
    )


def test_parity_with_dpmodel_and_forces() -> None:
    batch = _inputs()
    model = get_model(model_params(EXPERTS, EXPERTS)).to(DEVICE).eval()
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
    trained_like(model)
    out = model(*batch)
    reference = BaseModelDP.deserialize(model.serialize()).call_common(
        COORD,
        ATYPE,
        BOX,
        neighbor_graph_method="dense",
    )
    np.testing.assert_allclose(
        out["energy"].detach().cpu().numpy().ravel(),
        reference["energy_redu"].ravel(),
        atol=1e-10,
    )
    step = 1e-5
    coord, atype, box = batch
    shifted = [coord.clone(), coord.clone()]
    shifted[0][0, 4] += step
    shifted[1][0, 4] -= step
    upper, lower = (model(c, atype, box)["energy"][0, 0].item() for c in shifted)
    derivative = (lower - upper) / (2 * step)
    assert abs(derivative) > 1e-6
    np.testing.assert_allclose(
        derivative,
        out["force"][0, 1, 1].item(),
        rtol=1e-5,
        atol=1e-8,
    )
    # A state dict restores the model.
    restored = get_model(model_params(EXPERTS, EXPERTS)).to(DEVICE).eval()
    restored.load_state_dict(model.state_dict())
    assert_same_output(restored(*batch), out)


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
    coord, types, box = _inputs()
    params = model_params(descriptor, fitting)
    params["fitting_net"]["vacuum_ref"] = vacuum_ref
    model = trained_like(get_model(params).to(DEVICE)).train()
    # Neither H nor C occurs, and one atom of every frame is padding.
    atype = torch.full_like(types, 2)
    atype[:, -1] = -1
    out = model(coord, atype, box)
    (out["energy"].sum() + out["force"].square().sum()).backward()
    oxygen_rows = [
        config.get("element", ["H", "C", "O"]).index("O")
        for config in (descriptor, fitting)
        if config is not None
    ]
    for (banks, _), oxygen in zip(element_banks(model), oxygen_rows, strict=True):
        peaks = (
            torch.stack(
                [
                    bank.grad.reshape(bank.shape[0], -1).abs().amax(dim=1)
                    for bank in banks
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
    batch = _inputs()
    moe = {"n_experts": 2, "mat_prob": 0.5}
    model = trained_like(get_model(model_params(moe, moe)).to(DEVICE)).eval()
    full = model(*batch)["energy"].detach()

    merged = BaseModelDP.deserialize(model.serialize())
    merge_experts(merged, ExpertScenario())
    dropped = BaseModel.deserialize(merged.serialize()).to(DEVICE).eval()
    plain = dropped(*batch)["energy"].detach()
    assert torch.all((plain - full).abs() > 1e-8)

    draws = iter(((0.25, 0.75), (0.75, 0.25)))

    def sample(like: torch.Tensor, nframes: int) -> torch.Tensor:
        assert nframes == 2 and model.training
        return like.new_tensor(next(draws))

    monkeypatch.setattr(
        "deepmd.dpmodel.atomic_model.dp_atomic_model.xp_uniform", sample
    )
    model.train()
    for expected in (
        torch.stack([plain[0], full[1]]),
        torch.stack([full[0], plain[1]]),
    ):
        actual = model(*batch)["energy"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-8)
    assert next(draws, None) is None
    model.eval()
    torch.testing.assert_close(model(*batch)["energy"], full, rtol=0, atol=1e-12)


def test_output_statistics_evaluate_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model in training mode fits its bias to the energies it evaluates."""
    batch = _inputs()
    monkeypatch.setattr(
        "deepmd.dpmodel.atomic_model.dp_atomic_model.xp_uniform",
        lambda like, nframes: like.new_zeros(nframes),
    )
    moe = {"n_experts": 2, "mat_prob": 0.5}
    params = model_params(moe, moe)
    # Without a preset, the bias follows the statistics of the model.
    params.pop("preset_out_bias")
    model = trained_like(get_model(params).to(DEVICE)).eval()
    energy = model(*batch)["energy"].detach().cpu().numpy()
    energy += np.array([[0.5], [-1.25]])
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
    calibrated = model.eval()(*batch)["energy"].detach().cpu().numpy()
    np.testing.assert_allclose(calibrated, energy, atol=1e-8, rtol=0)


def test_merge_entry_point(tmp_path: Path) -> None:
    """Merging preserves the selected state or the model default if omitted."""
    batch = _inputs()
    params = model_params(EXPERTS, EXPERTS)
    model = trained_like(get_model(copy.deepcopy(params)).to(DEVICE).eval())
    checkpoint = tmp_path / "moe.pt"
    save_checkpoint(checkpoint, model, params)
    state_cs = torch.tensor([[1.0, 2.0]] * 2, device=DEVICE)
    expected = model(*batch, charge_spin=state_cs)

    # Keeping the weights of every element reproduces the model.
    args = ["moe-merge", str(checkpoint), "--charge-spin", "1", "2"]
    main([*args, "--elements", "all", "-o", str(tmp_path / "all.pt")])
    merged, merged_params = load_checkpoint(tmp_path / "all.pt")
    for key in ("descriptor", "fitting_net"):
        assert merged_params[key]["moe"]["n_experts"] == 0
        assert merged_params[key]["moe"]["element"] == ["H", "C", "O"]
    assert merged_params["descriptor"]["default_chg_spin"] == [1.0, 2.0]
    for kwargs in ({}, {"charge_spin": state_cs}):
        assert_same_output(merged(*batch, **kwargs), expected)

    # The selected charge state must not replace the preset's reference state.
    np.testing.assert_array_equal(
        merged_params["preset_out_bias"]["@charge_spin"], [[0.0, 1.0]] * 3
    )
    restored = BaseModel.deserialize(merged.serialize()).to(DEVICE).eval()
    np.testing.assert_array_equal(
        restored.atomic_model.vacuum_charge_spin.cpu().numpy(), [[0.0, 1.0]] * 3
    )
    assert_same_output(restored(*batch), expected)

    # Selected elements keep their weights on systems containing only those species.
    main([*args, "--elements", "H", "O", "-o", str(tmp_path / "ho.pt")])
    merged, merged_params = load_checkpoint(tmp_path / "ho.pt")
    assert merged_params["descriptor"]["moe"]["element"] == ["H", "O"]
    atype = torch.tensor([[0, 2, 2, 0, 0, 0], [2, 2, 0, 0, 2, 2]], device=DEVICE)
    coord, _, box = batch
    assert_same_output(
        merged(coord, atype, box), model(coord, atype, box, charge_spin=state_cs)
    )
    _check_merged_freeze(tmp_path / "ho.pt", merged, suffix=".pt2")

    # Dropping every element increment yields a model with no expert parameters.
    main(["moe-merge", str(checkpoint), "-o", str(tmp_path / "plain.pt")])
    merged, merged_params = load_checkpoint(tmp_path / "plain.pt")
    assert "moe" not in merged_params["descriptor"]
    assert "moe" not in merged_params["fitting_net"]
    assert (
        merged_params["descriptor"]["default_chg_spin"]
        == params["descriptor"]["default_chg_spin"]
    )
    assert not expert_parameters(merged)
    _check_merged_freeze(tmp_path / "plain.pt", merged)
    plain = model_params()
    assert {
        name: tuple(value.shape) for name, value in merged.state_dict().items()
    } == {
        name: tuple(value.shape)
        for name, value in get_model(plain).state_dict().items()
    }


def _check_merged_freeze(
    merged_file: Path, merged: BaseModel, *, suffix: str = ".pte"
) -> None:
    """Deployment retains a vacuum reference with or without element experts."""
    batch = _inputs()
    assert merged.atomic_model.fitting_net.needs_vacuum_descriptor()
    expected = merged(*batch)
    frozen_file = merged_file.with_suffix(suffix)
    export_checkpoint(str(merged_file), str(frozen_file), with_comm=False)
    with DeepPot(str(frozen_file)) as potential:
        result = potential.eval(
            COORD,
            BOX,
            ATYPE,
            mixed_type=True,
        )
    _assert_energy_outputs(result, expected, atomic=False, tol=1e-9)


def _hybrid_tasks() -> tuple[dict[str, BaseModel], dict]:
    leaf_cfg = expert_model_config(EXPERTS, EXPERTS, vacuum_ref=True)["descriptor"]
    mt_raw = {
        "shared_dict": {
            "type_map": ["H", "C", "O"],
            "descriptor": {"type": "hybrid", "list": [leaf_cfg]},
            "fitting": {
                "type": "ener",
                "neuron": [8],
                "seed": 1,
                "precision": "float64",
                "moe": EXPERTS,
            },
        },
        "model_dict": {
            key: {
                "type_map": "type_map",
                "descriptor": "descriptor",
                "fitting_net": "fitting",
            }
            for key in ("gas", "bulk")
        },
    }
    return _shared_models(mt_raw)


def _assert_task_sharing(models: dict[str, BaseModel]) -> None:
    assert model_structure_key(models["gas"]) != model_structure_key(models["bulk"])
    gas, bulk = (
        learned_atomic_models(models[key].atomic_model)[0] for key in ("gas", "bulk")
    )
    local = set(branch_local_parameters(models["gas"]))
    for name, parameter in gas.named_parameters():
        if parameter not in local:
            assert bulk.get_parameter(name) is parameter
    for mine, other in zip(
        branch_local_parameters(models["gas"]),
        branch_local_parameters(models["bulk"]),
        strict=True,
    ):
        assert mine is not other


@pytest.mark.parametrize("hybrid", [False, True])
def test_merge_selects_the_task_of_the_head(tmp_path: Path, hybrid: bool) -> None:
    """Each task merges its own increments into the shared leaf networks."""
    batch = _inputs()
    models, params = _hybrid_tasks() if hybrid else multitask_models()
    _assert_task_sharing(models)
    for seed, model in enumerate(models.values()):
        model.eval()
        _randomize(branch_local_parameters(model), seed)
    local_ids = {
        id(parameter)
        for model in models.values()
        for parameter in branch_local_parameters(model)
    }
    shared = (
        parameter
        for parameter in expert_parameters(models["gas"]).values()
        if id(parameter) not in local_ids
    )
    _randomize(shared, seed=7)
    checkpoint = tmp_path / "moe.pt"
    save_checkpoint(checkpoint, models, {"model_dict": params})
    with pytest.raises(ValueError, match="Select a task"):
        moe_merge(str(checkpoint), str(tmp_path / "none.pt"))
    energies = {}
    for head in ("gas", "bulk"):
        merged_file = tmp_path / f"{head}.pt"
        main(
            [
                "moe-merge",
                str(checkpoint),
                "--task",
                head,
                "--elements",
                "all",
                "-o",
                str(merged_file),
            ]
        )
        merged, merged_params = load_checkpoint(merged_file)
        assert merged_params["task"] == head
        expected = models[head](*batch)
        actual = merged(*batch)
        assert_same_output(actual, expected, atol=1e-10 if hybrid else 1e-5)
        energies[head] = actual["energy"][0].item()
    assert abs(energies["gas"] - energies["bulk"]) > 1e-4
    single = tmp_path / "gas.pt"
    with pytest.raises(ValueError, match="single-task"):
        moe_merge(str(single), str(tmp_path / "again.pt"), ["all"], head="gas")


def test_bias_change_selects_the_branch(tmp_path: Path) -> None:
    """A bias change of one branch keeps the other branch and every task."""
    models, params = multitask_models()
    checkpoint, output = tmp_path / "moe.pt", tmp_path / "bias.pt"
    save_checkpoint(checkpoint, models, {"model_dict": params})
    change_bias(
        str(checkpoint),
        bias_value=[0.1, 0.2, 0.3],
        model_branch="gas",
        output=str(output),
    )
    before, after = (
        torch.load(path, map_location=DEVICE, weights_only=True)["model"]
        for path in (checkpoint, output)
    )
    assert before.keys() == after.keys()
    assert before["_extra_state"] == after["_extra_state"]
    changed = [
        key
        for key in before
        if key != "_extra_state" and not torch.equal(before[key], after[key])
    ]
    assert changed == ["model.gas.atomic_model.out_bias"]
    np.testing.assert_allclose(
        after[changed[0]].detach().cpu().numpy().reshape(-1), [0.1, 0.2, 0.3]
    )


def test_branches_share_networks_and_keep_their_task() -> None:
    models, _ = multitask_models("zbl")
    _assert_task_sharing(models)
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


def test_export_refuses_a_router(tmp_path: Path) -> None:
    model = get_model(model_params(EXPERTS))
    with pytest.raises(ValueError, match="moe-merge"):
        export_model_record(str(tmp_path / "model.pt2"), {"model": model.serialize()})


def test_spin_free_branch_holds_its_own_state() -> None:
    """A spin-free branch shares the common layers of its native-spin base."""
    models, params = multitask_models(spin={"scheme": "native", "use_spin": ["O"]})
    shared = ModelState(models).state_dict()
    own = ModelState(
        {key: get_model(copy.deepcopy(value)) for key, value in params.items()}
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


def test_merge_refusals(tmp_path: Path) -> None:
    params = model_params(EXPERTS, EXPERTS)
    checkpoint = tmp_path / "moe.pt"
    save_checkpoint(checkpoint, get_model(copy.deepcopy(params)), params)
    output = str(tmp_path / "merged.pt")
    with pytest.raises(ValueError, match="Use '--elements all' alone"):
        moe_merge(str(checkpoint), output, ["all", "H"])
    with pytest.raises(ValueError, match="single-task checkpoint"):
        moe_merge(str(checkpoint), output, head="water")
    with pytest.raises(ValueError, match="no weights of their own"):
        moe_merge(str(checkpoint), output, ["Xx"])
    # Without a router nothing reads the charge and spin multiplicity.
    params = model_params({"n_experts": 0}, {"n_experts": 0})
    save_checkpoint(checkpoint, get_model(copy.deepcopy(params)), params)
    with pytest.raises(ValueError, match="No descriptor router"):
        moe_merge(str(checkpoint), output, charge_spin=[1, 2])
    assert not (tmp_path / "merged.pt").exists()


def test_task_increments_take_the_adam_path() -> None:
    """HybridMuon assigns task weights to AdamW, task biases and embeddings to Adam,
    and element and expert weight matrices to Muon.
    """
    models, _ = multitask_models()
    model = models["gas"]
    roles = dict(zip(model.parameters(), parameter_roles(model), strict=True))
    for component in (model.get_descriptor(), model.get_fitting_net()):
        assert len(component.task_weight) > 0
        assert all(roles[weight] == "adamw" for weight in component.task_weight)
        assert all(roles[bias] == "adam" for bias in component.task_bias)
        assert roles[component.adam_task_embedding] == "adam"
    for name, parameter in model.named_parameters():
        if {"element_weight", "expert_weight"}.intersection(name.split(".")):
            assert roles[parameter] == "muon", name


@pytest.mark.parametrize(
    ("source", "trainable"),
    [
        (None, [False, True]),
        ({"n_experts": 0, "element": False}, False),
        ({"n_experts": 0}, True),
    ],
    ids=["plain", "task", "element"],
)
def test_growing_experts_preserves_energy_and_force(
    source: dict | None, trainable: bool | list[bool], tmp_path: Path
) -> None:
    """Only the extra expert increments start at zero during weight transfer."""
    batch = _inputs()
    params = model_params(source, source)
    target_params = model_params(EXPERTS, EXPERTS)
    for config in (params, target_params):
        config["fitting_net"]["trainable"] = trainable
    original = trained_like(get_model(copy.deepcopy(params)).to(DEVICE)).eval()
    with torch.no_grad():
        original.atomic_model.fitting_net.nets[()].output_layer.w.add_(0.25)
    expected = original(*batch)
    target = get_model(copy.deepcopy(target_params)).to(DEVICE).eval()
    assert not torch.allclose(target(*batch)["energy"], expected["energy"])
    with pytest.raises(RuntimeError, match="Missing key"):
        copy.deepcopy(target).load_state_dict(original.state_dict())
    path = tmp_path / "source.pt"
    save_checkpoint(path, original, params)
    record = TrainingSource.load(init_model=str(path))
    record.restore_weights(ModelState(target))
    state = target.state_dict()
    missing = state.keys() - original.state_dict().keys()
    assert missing
    for name in missing:
        if ".expert_router." not in name:
            assert not torch.count_nonzero(state[name]), name
    assert_same_output(target(*batch), expected)

    if source is None:
        save_checkpoint(path, target, target_params)
        with pytest.raises(ValueError, match="entries absent from the target model"):
            TrainingSource.load(init_model=str(path)).restore_weights(
                ModelState(original)
            )
        key = next(iter(dict(original.named_parameters())))
    else:
        key = "atomic_model.fitting_net.task_weight.1"
    record.model_state.pop(f"model.Default.{key}")
    with pytest.raises(ValueError, match=key):
        record.restore_weights(ModelState(target))


def test_existing_experts_require_complete_weights(tmp_path: Path) -> None:
    """A missing router or task increment must not fall back to its initial value."""
    params = _hybrid_expert_params(EXPERTS, EXPERTS)
    original = trained_like(get_model(copy.deepcopy(params)).to(DEVICE)).eval()
    path = tmp_path / "experts.pt"
    save_checkpoint(path, original, params)
    record = TrainingSource.load(init_model=str(path))
    target = get_model(copy.deepcopy(params)).to(DEVICE).eval()
    record.restore_weights(ModelState(target))
    assert_same_output(target(*_inputs()), original(*_inputs()))
    for suffix in (
        "descriptor.descrpt_list.0.expert_router.adamw_head",
        "fitting_net.task_weight.1",
    ):
        key = f"model.Default.atomic_model.{suffix}"
        saved = record.model_state.pop(key)
        with pytest.raises(ValueError, match=suffix):
            record.restore_weights(ModelState(target))
        record.model_state[key] = saved


def _hybrid_expert_params(
    descriptor_moe: dict | None = None,
    fitting_moe: dict | None = None,
    *,
    extra_descriptors: list[dict] | None = None,
) -> dict:
    model = expert_model_config(descriptor_moe, fitting_moe, vacuum_ref=True)
    model["type"] = "standard"
    children = [model["descriptor"], *(extra_descriptors or [])]
    model["descriptor"] = {"type": "hybrid", "list": children}
    params = normalize(minimal_input(model))["model"]
    params["type"] = "standard"
    return params


def test_hybrid_dpa4_experts_forward_merge_and_freeze(tmp_path: Path) -> None:
    """A single-leaf hybrid DPA4 MoE matches standalone semantics through merge and freeze."""
    batch = _inputs()
    standalone_cfg = expert_model_config(EXPERTS, EXPERTS, vacuum_ref=True)
    standalone_cfg["type"] = "standard"
    standalone_params = normalize(minimal_input(standalone_cfg))["model"]
    standalone_params["type"] = "standard"
    hybrid_params = _hybrid_expert_params(EXPERTS, EXPERTS)
    standalone = trained_like(
        get_model(copy.deepcopy(standalone_params)).to(DEVICE).eval(), seed=9
    )
    hybrid = get_model(copy.deepcopy(hybrid_params)).to(DEVICE).eval()
    src_state = standalone.state_dict()
    dst_state = {
        key: src_state[
            key.replace(".descriptor.descrpt_list.0.", ".descriptor.")
        ].clone()
        for key in hybrid.state_dict()
    }
    hybrid.load_state_dict(dst_state)

    desc = hybrid.atomic_model.descriptor
    leaf = desc.descrpt_list[0]
    assert desc.has_experts() is leaf.has_experts() is True
    assert desc.has_expert_router() is leaf.has_expert_router() is True
    assert desc.router_reads_state() is leaf.router_reads_state() is True
    assert desc.slot_elements() == leaf.slot_elements() == ["H", "C", "O"]
    assert len(desc.branch_local_parameters()) == len(leaf.branch_local_parameters())
    assert len(desc.element_banks()[0]) == len(leaf.element_banks()[0])

    state_cs = torch.tensor([[1.0, 2.0], [0.0, 1.0]], device=DEVICE)
    actual = hybrid(*batch, charge_spin=state_cs)
    assert_same_output(actual, standalone(*batch, charge_spin=state_cs))
    reference = BaseModelDP.deserialize(hybrid.serialize()).call_common(
        COORD,
        ATYPE,
        BOX,
        charge_spin=state_cs.cpu().numpy(),
        neighbor_graph_method="dense",
    )
    np.testing.assert_allclose(
        actual["energy"].detach().cpu().numpy().ravel(),
        reference["energy_redu"].ravel(),
        atol=1e-10,
    )

    with pytest.raises(ValueError, match="moe-merge"):
        export_model_record(str(tmp_path / "router.pt2"), {"model": hybrid.serialize()})

    checkpoint = tmp_path / "hybrid_moe.pt"
    save_checkpoint(checkpoint, hybrid, hybrid_params)
    fixed_cs = torch.tensor([[1.0, 2.0]] * 2, device=DEVICE)
    expected_fixed = hybrid(*batch, charge_spin=fixed_cs)

    merged_all = tmp_path / "hybrid_all.pt"
    moe_merge(str(checkpoint), str(merged_all), ["all"], charge_spin=[1.0, 2.0])
    merged, merged_params = load_checkpoint(merged_all)
    assert "moe" not in merged_params["descriptor"]
    assert "default_chg_spin" not in merged_params["descriptor"]
    leaf_params = merged_params["descriptor"]["list"][0]
    assert leaf_params["moe"]["n_experts"] == 0
    assert leaf_params["moe"]["element"] == ["H", "C", "O"]
    assert leaf_params["default_chg_spin"] == [1.0, 2.0]
    assert_same_output(merged(*batch), expected_fixed)
    _check_merged_freeze(merged_all, merged)

    merged_plain = tmp_path / "hybrid_plain.pt"
    moe_merge(str(checkpoint), str(merged_plain))
    plain_model, plain_params = load_checkpoint(merged_plain)
    assert "moe" not in plain_params["descriptor"]["list"][0]
    assert not expert_parameters(plain_model)
    assert not plain_model.atomic_model.has_experts()


def test_hybrid_expert_slots() -> None:
    """Each leaf follows its own slot order through merging and fine-tuning."""
    batch = _inputs()
    second_leaf = expert_model_config(
        {"n_experts": 0, "element": ["O", "H"]}, vacuum_ref=True
    )["descriptor"]
    second_leaf["seed"] = 2
    two_params = _hybrid_expert_params(
        {"n_experts": 2, "element": ["H", "O"]}, extra_descriptors=[second_leaf]
    )
    two_model = trained_like(
        get_model(copy.deepcopy(two_params)).to(DEVICE).eval(), seed=11
    )
    banks = element_banks(two_model)
    assert len(banks) == 2
    assert banks[0][1] == [1, 0, 2]
    assert banks[1][1] == [2, 0, 1]
    with pytest.raises(ValueError, match="different element slot"):
        two_model.atomic_model.descriptor.element_banks()

    fixed_cs = torch.tensor([[1.0, 2.0]] * 2, device=DEVICE)
    record = jitter_zero_arrays(two_model.serialize(), np.random.default_rng(11))
    original = BaseModel.deserialize(record).to(DEVICE).eval()
    expected = original(*batch, charge_spin=fixed_cs)
    dp_two = BaseModelDP.deserialize(record)
    merge_experts(dp_two, ExpertScenario(charge_spin=[1.0, 2.0], elements=ALL_ELEMENTS))
    merged_two = BaseModel.deserialize(dp_two.serialize()).to(DEVICE).eval()
    assert merged_two.get_default_chg_spin() == [1.0, 2.0]
    np.testing.assert_array_equal(
        merged_two.atomic_model.preset_out_bias["@charge_spin"],
        original.atomic_model.preset_out_bias["@charge_spin"],
    )
    assert_same_output(merged_two(*batch), expected)
    assert_same_output(merged_two(*batch, charge_spin=fixed_cs), expected)

    swapped_leaf = copy.deepcopy(second_leaf)
    swapped_leaf["moe"] = {"n_experts": 0, "element": ["H", "O"]}
    swapped_model = get_model(
        _hybrid_expert_params(
            {"n_experts": 2, "element": ["H", "O"]}, extra_descriptors=[swapped_leaf]
        )
    ).to(DEVICE)
    aligned_finetune_state(
        two_model,
        get_model(copy.deepcopy(two_params)).to(DEVICE),
        fresh_fitting={"atomic_model."},
    )
    with pytest.raises(ValueError, match=r"descrpt_list\.1:.*in this order"):
        aligned_finetune_state(
            two_model, swapped_model, fresh_fitting={"atomic_model."}
        )
