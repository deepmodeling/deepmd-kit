# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    checkpoint,
    deploy,
    execution,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.cli.main import (
    main,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.expert_merge import (
    branch_local_parameters,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.session.input import (
    normalize,
)
from deepmd.train.weights.moe_merge import (
    moe_merge,
)
from tests.cases.model_inputs.dpa4 import (
    EXPERTS,
    activate_experts,
    expert_geometry,
    expert_inputs,
    expert_model_config,
    expert_model_params,
    expert_parameters,
    expert_tasks,
    hybrid_expert_params,
    randomize_expert_parameters,
    shared_expert_models,
)
from tests.cases.training.config import (
    minimal_input,
)
from tests.python.models.outputs.reference.model_predictions import (
    assert_predictions,
)
from tests.support.training.experts import (
    assert_same_output,
    assert_task_sharing,
    save_checkpoint,
)


def load_checkpoint(path: Path) -> tuple[BaseModel, dict]:
    saved = checkpoint.read(path, include_progress=True)
    assert not saved.progress
    assert "train_infos" not in saved.state["_extra_state"]
    return saved.restore().to(default_device()).eval(), saved.definition


def test_merge_entry_point(tmp_path: Path) -> None:
    """Merging preserves the selected state or the model default if omitted."""
    batch = expert_inputs()
    params = expert_model_params(EXPERTS, EXPERTS)
    model = activate_experts(build(copy.deepcopy(params)).to(default_device()).eval())
    checkpoint = tmp_path / "moe.pt"
    save_checkpoint(checkpoint, model, params)
    state_cs = torch.tensor([[1.0, 2.0]] * 2, device=default_device())
    expected = forward_graph(model, *batch, charge_spin=state_cs)

    # Keeping the weights of every element reproduces the model.
    args = ["moe-merge", str(checkpoint), "--charge-spin", "1", "2"]
    main([*args, "--elements", "all", "-o", str(tmp_path / "all.pt")])
    merged, merged_params = load_checkpoint(tmp_path / "all.pt")
    for key in ("descriptor", "fitting_net"):
        assert merged_params[key]["moe"]["n_experts"] == 0
        assert merged_params[key]["moe"]["element"] == ["H", "C", "O"]
    assert merged_params["descriptor"]["default_chg_spin"] == [1.0, 2.0]
    assert merged.fixed_charge_spin == (1.0, 2.0)
    for kwargs in ({}, {"charge_spin": state_cs}):
        assert_same_output(forward_graph(merged, *batch, **kwargs), expected)

    # The selected charge state must not replace the preset's reference state.
    np.testing.assert_array_equal(
        merged_params["preset_out_bias"]["@charge_spin"], [[0.0, 1.0]] * 3
    )
    restored = BaseModel.deserialize(merged.serialize()).to(default_device()).eval()
    np.testing.assert_array_equal(
        restored.atomic_model.vacuum_charge_spin.cpu().numpy(), [[0.0, 1.0]] * 3
    )
    assert_same_output(forward_graph(restored, *batch), expected)

    # Selected elements keep their weights on systems containing only those species.
    main([*args, "--elements", "H", "O", "-o", str(tmp_path / "ho.pt")])
    merged, merged_params = load_checkpoint(tmp_path / "ho.pt")
    assert merged_params["descriptor"]["moe"]["element"] == ["H", "O"]
    atype = torch.tensor(
        [[0, 2, 2, 0, 0, 0], [2, 2, 0, 0, 2, 2]], device=default_device()
    )
    coord, _, box = batch
    assert_same_output(
        forward_graph(merged, coord, atype, box),
        forward_graph(model, coord, atype, box, charge_spin=state_cs),
    )
    _check_merged_freeze(tmp_path / "ho.pt", merged)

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
    plain = expert_model_params()
    assert {
        name: tuple(value.shape) for name, value in merged.state_dict().items()
    } == {name: tuple(value.shape) for name, value in build(plain).state_dict().items()}


def _check_merged_freeze(merged_file: Path, merged: BaseModel) -> None:
    """Deployment retains a vacuum reference with or without element experts."""
    batch = expert_inputs()
    assert merged.atomic_model.fitting_net.needs_vacuum_descriptor()
    expected = forward_graph(merged, *batch)
    frozen_file = merged_file.with_suffix(".pt2")
    names = ("energy", "force", "virial")
    deploy.freeze(
        merged_file,
        frozen_file,
        entries=(
            (execution.Request(outputs=names), execution.Target(default_device())),
        ),
    )
    COORD, ATYPE, BOX = expert_geometry()
    frames = AtomicFrames(COORD, ATYPE, pbc=True, cell=BOX.reshape(-1, 3, 3))
    with infer.open_session(frozen_file, device=default_device()) as session:
        assert session.type_map == tuple(merged.get_type_map())
        result = session.predict(frames, outputs=names)
    shapes = {"energy": (2,), "force": COORD.shape, "virial": (2, 3, 3)}
    for name in names:
        reference = expected[name].detach().cpu().numpy()
        assert np.isfinite(reference).all(), name
        np.testing.assert_allclose(
            result[name],
            reference.reshape(shapes[name]),
            atol=1e-9,
            rtol=1e-9,
            err_msg=name,
        )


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
    return shared_expert_models(mt_raw)


@pytest.mark.parametrize("hybrid", [False, True])
def test_merge_selects_the_task_of_the_head(tmp_path: Path, hybrid: bool) -> None:
    """Each task merges its own increments into the shared leaf networks."""
    batch = expert_inputs()
    models, params = _hybrid_tasks() if hybrid else expert_tasks()
    assert_task_sharing(models)
    for seed, model in enumerate(models.values()):
        model.eval()
        randomize_expert_parameters(branch_local_parameters(model), seed)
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
    randomize_expert_parameters(shared, seed=7)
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
        expected = forward_graph(models[head], *batch)
        actual = forward_graph(merged, *batch)
        assert_same_output(actual, expected, atol=1e-10 if hybrid else 1e-5)
        energies[head] = actual["energy"][0].item()
    assert abs(energies["gas"] - energies["bulk"]) > 1e-4
    single = tmp_path / "gas.pt"
    with pytest.raises(ValueError, match="single-task"):
        moe_merge(str(single), str(tmp_path / "again.pt"), ["all"], task="gas")


def test_export_refuses_a_router(tmp_path: Path) -> None:
    model = build(expert_model_params(EXPERTS))
    with pytest.raises(ValueError, match="moe-merge"):
        deploy.freeze(model, tmp_path / "model.pt2")


def test_merge_refusals(tmp_path: Path) -> None:
    params = expert_model_params(EXPERTS, EXPERTS)
    checkpoint = tmp_path / "moe.pt"
    save_checkpoint(checkpoint, build(copy.deepcopy(params)), params)
    output = str(tmp_path / "merged.pt")
    with pytest.raises(ValueError, match="Use '--elements all' alone"):
        moe_merge(str(checkpoint), output, ["all", "H"])
    with pytest.raises(ValueError, match="single-task checkpoint"):
        moe_merge(str(checkpoint), output, task="water")
    with pytest.raises(ValueError, match="no weights of their own"):
        moe_merge(str(checkpoint), output, ["Xx"])
    # Without a router nothing reads the charge and spin multiplicity.
    params = expert_model_params({"n_experts": 0}, {"n_experts": 0})
    save_checkpoint(checkpoint, build(copy.deepcopy(params)), params)
    with pytest.raises(ValueError, match="No descriptor router"):
        moe_merge(str(checkpoint), output, charge_spin=[1, 2])
    assert not (tmp_path / "merged.pt").exists()


def test_hybrid_dpa4_experts_forward_merge_and_freeze(tmp_path: Path) -> None:
    """A single-leaf hybrid DPA4 MoE matches standalone semantics through merge and freeze."""
    batch = expert_inputs()
    standalone_cfg = expert_model_config(EXPERTS, EXPERTS, vacuum_ref=True)
    standalone_cfg["type"] = "standard"
    standalone_params = normalize(minimal_input(standalone_cfg))["model"]
    standalone_params["type"] = "standard"
    hybrid_params = hybrid_expert_params(EXPERTS, EXPERTS)
    standalone = activate_experts(
        build(copy.deepcopy(standalone_params)).to(default_device()).eval(), seed=9
    )
    hybrid = build(copy.deepcopy(hybrid_params)).to(default_device()).eval()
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

    state_cs = torch.tensor([[1.0, 2.0], [0.0, 1.0]], device=default_device())
    actual = forward_graph(hybrid, *batch, charge_spin=state_cs)
    assert_same_output(actual, forward_graph(standalone, *batch, charge_spin=state_cs))
    assert_predictions("hybrid-experts", {"energy": actual["energy"]})

    with pytest.raises(ValueError, match="moe-merge"):
        deploy.freeze(hybrid, tmp_path / "router.pt2")

    checkpoint = tmp_path / "hybrid_moe.pt"
    save_checkpoint(checkpoint, hybrid, hybrid_params)
    fixed_cs = torch.tensor([[1.0, 2.0]] * 2, device=default_device())
    expected_fixed = forward_graph(hybrid, *batch, charge_spin=fixed_cs)

    merged_all = tmp_path / "hybrid_all.pt"
    moe_merge(str(checkpoint), str(merged_all), ["all"], charge_spin=[1.0, 2.0])
    merged, merged_params = load_checkpoint(merged_all)
    assert "moe" not in merged_params["descriptor"]
    assert "default_chg_spin" not in merged_params["descriptor"]
    leaf_params = merged_params["descriptor"]["list"][0]
    assert leaf_params["moe"]["n_experts"] == 0
    assert leaf_params["moe"]["element"] == ["H", "C", "O"]
    assert leaf_params["default_chg_spin"] == [1.0, 2.0]
    assert_same_output(forward_graph(merged, *batch), expected_fixed)
    _check_merged_freeze(merged_all, merged)

    merged_plain = tmp_path / "hybrid_plain.pt"
    moe_merge(str(checkpoint), str(merged_plain))
    plain_model, plain_params = load_checkpoint(merged_plain)
    assert "moe" not in plain_params["descriptor"]["list"][0]
    assert not expert_parameters(plain_model)
    assert not plain_model.atomic_model.has_experts()
