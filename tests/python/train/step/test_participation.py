# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import copy
import math
from contextlib import (
    closing,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.conditions.charge_state import (
    CHARGE_OFFSET,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.train import (
    run,
)
from deepmd.train.sampling.delivery.batch import (
    Batch,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.compositions.long_range import _config as long_range_config
from tests.cases.compositions.virtual_spin import (
    SPIN_DPA3_DATA,
)
from tests.cases.model_inputs.dpa2 import (
    DPA2_CONFIG,
)
from tests.cases.model_inputs.dpa3 import (
    deployment_config,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.sources.lmdb import (
    training_array,
    training_frame,
    write_mixed_lmdb,
)
from tests.cases.sources.npy import (
    _create_small_system,
)
from tests.cases.training.config import (
    _DESCRIPTOR_DPA1_NO_ATTN,
    _decay_config,
    normalize_model,
)
from tests.cases.training.multitask import (
    _descriptor_se_e2_a,
    _make_multitask_config,
)


@pytest.mark.parametrize("family", ["dpa2", "dpa3", "dpa4"])
def test_embedding_row_clocks(water: dict, family: str) -> None:
    """A measured zero residual advances a row, a missing observation preserves it."""
    _create_small_system("data", natoms_o=2, natoms_h=2, nframes=2)
    model = {
        "dpa2": deepcopy(DPA2_CONFIG),
        "dpa3": deployment_config(),
        "dpa4": dpa4_model_config(),
    }[family]
    if family != "dpa2":
        model["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0, 1])
    model.update(preset_out_bias={"energy": [0.0, 0.0]}, data_stat_nbatch=1)
    config = _decay_config(model)
    config["training"]["training_data"]["batch_size"] = 2
    config["training"]["numb_steps"] = 3
    config["loss"].update(start_pref_f=1, limit_pref_f=1)
    with closing(Trainer(*resolve_training(config))) as trainer:
        trainer.on_train_begin()
        task = trainer.tasks["Default"]
        batch = trainer.next_batch()
        inputs = batch.inputs
        types = inputs["atype"]
        types[0].fill_(0)
        types[1].fill_(1)
        descriptor = task.model.atomic_model.descriptor
        tables = []
        if family != "dpa4":
            tables.append((descriptor.type_embedding.embedding_net[0].w, 0, 1))
        if family != "dpa2":
            inputs["charge_spin"] = types.new_tensor([[1, 2], [0, 1]])
            if family == "dpa3":
                charge = descriptor.chg_embedding.embedding_net[0].w
                spin = descriptor.spin_embedding.embedding_net[0].w
            else:
                condition = descriptor.charge_spin_embedding
                charge = condition.charge_embedding.adam_type_embedding
                spin = condition.spin_embedding.adam_type_embedding
            tables.extend([(charge, CHARGE_OFFSET + 1, CHARGE_OFFSET), (spin, 2, 1)])
        labels = batch.labels
        with patch.object(trainer, "next_batch", return_value=Batch(inputs, labels)):
            assert trainer.train_step(task, 0).step_applied
            output = forward_graph(
                task.model, **inputs, request=frozenset(("energy", "force"))
            )
            measured = torch.tensor(
                [True, False], dtype=torch.bool, device=types.device
            )
            labels.update(
                find_energy=measured,
                find_force=~measured,
                energy=output["energy"].detach(),
            )
            assert trainer.train_step(task, 1).step_applied
            before = {p: p.detach().clone() for p, _, _ in tables}
            state = trainer.optimizer.state
            saved = {p: deepcopy(state[p]) for p in before}
            measured.fill_(False)
            assert trainer.train_step(task, 2).step_applied
            for p, absent, active in tables:
                expected = torch.zeros(len(p), dtype=torch.float32)
                expected[absent], expected[active] = 2, 3
                assert torch.equal(state[p]["step"], expected)
                assert saved[p]["exp_avg"][absent].abs().max() > 0
                assert torch.equal(p[absent], before[p][absent])
                assert not torch.equal(p[active], before[p][active])
                for name in ("exp_avg", "exp_avg_sq"):
                    assert torch.equal(state[p][name][absent], saved[p][name][absent])


@pytest.mark.parametrize(
    ("oxygen_x", "zero_mean", "active"),
    [
        (0.0, True, False),
        (0.0, False, True),
        (3.0, True, False),
        (3.0, False, True),
        (5.9, True, True),
    ],
)
def test_repinit_neighbor_and_vacancy_rows(
    water: dict, oxygen_x: float, zero_mean: bool, active: bool
) -> None:
    """An excluded center can supply the neighbor type of a real or vacant slot."""
    _create_small_system("data", natoms_o=1, natoms_h=2, nframes=1)
    Path("data/nopbc").touch()
    np.save("data/set.000/coord.npy", [[oxygen_x, 0, 0, 7, 0, 0, 8.1, 0, 0]])
    model = deepcopy(DPA2_CONFIG)
    model["descriptor"]["repinit"].update(
        set_davg_zero=zero_mean, tebd_input_mode="concat"
    )
    model.update(atom_exclude_types=[0], preset_out_bias={"energy": [0.0, 0.0]})
    with closing(Trainer(*resolve_training(_decay_config(model)))) as trainer:
        task = trainer.tasks["Default"]
        table = task.model.atomic_model.descriptor.type_embedding.embedding_net[0].w
        before = table[0].detach().clone()
        batch = trainer.next_batch()
        if oxygen_x == 3.0:
            # At the 4 Å cutoff, a nonzero mean retains the occupied
            # embedding. Put H first so vacancies cannot read the O row.
            for name in ("atype", "coord"):
                value = batch.inputs[name]
                batch.inputs[name] = value.reshape(1, 3, -1).flip(1).reshape_as(value)
        with patch.object(trainer, "next_batch", return_value=batch):
            assert trainer.train_step(task, 0).step_applied
        assert bool(table.grad[0].count_nonzero()) == active
        assert torch.equal(before, table[0]) != active
        assert trainer.optimizer.state[table]["step"].tolist() == [int(active), 1]


@pytest.mark.parametrize("activation", ["linear", "tanh"])
def test_hybrid_embedding_response(water: dict, activation: str) -> None:
    """Only a nonlinear readout mixes the short branch into the long-range force."""
    _create_small_system("data", natoms_o=0, natoms_h=2, nframes=1)
    Path("data/nopbc").touch()
    np.save("data/set.000/coord.npy", [[0.0, 0.0, 0.0, 1.1, 0.0, 0.0]])
    model = deployment_config()
    short = model["descriptor"]
    short["repflow"].update(e_rcut=0.8, e_rcut_smth=0.5, a_rcut=0.7, a_rcut_smth=0.5)
    model["descriptor"] = {
        "type": "hybrid",
        "list": [deepcopy(_DESCRIPTOR_DPA1_NO_ATTN), short],
    }
    model["fitting_net"].update(activation_function=activation)
    model.update(preset_out_bias={"energy": [0.0, 0.0]})
    config = _decay_config(model, force=True)
    with closing(Trainer(*resolve_training(config))) as trainer:
        task = trainer.tasks["Default"]
        _, branch = task.model.atomic_model.descriptor.iter_leaf_descriptors()
        table = branch.type_embedding.embedding_net[0].w
        before = table.detach().clone()
        assert trainer.train_step(task, 0).step_applied
        if activation == "linear":
            assert torch.equal(before, table)
            assert table not in trainer.optimizer.state
        else:
            assert table.grad[1].count_nonzero() > 0
            assert trainer.optimizer.state[table]["step"].tolist() == [0, 1]


@pytest.mark.parametrize("family", ["dpa4", "se", "dos"])
def test_absent_center_state(water: dict, family: str) -> None:
    """Only H centers participate, including normalized vacant O slots."""
    _create_small_system("data", natoms_o=0, natoms_h=4, nframes=1)
    model = dpa4_model_config() if family == "dpa4" else se_a_water_model()
    model["descriptor"].update(precision="float64")
    model["fitting_net"].update(precision="float64")
    model["data_stat_nbatch"] = 1
    if family == "se":
        model["descriptor"]["type_one_side"] = False
    if family == "dos":
        np.save("data/set.000/atom_dos.npy", np.arange(12.0).reshape(1, 12))
        model["fitting_net"].update(type="dos", numb_dos=3)
    else:
        model["preset_out_bias"] = {"energy": [0.0, 0.0]}
    config = _decay_config(model)
    if family == "dos":
        config["loss"] = {
            "type": "dos",
            "start_pref_ados": 1,
            "limit_pref_ados": 1,
            "start_pref_dos": 0,
            "limit_pref_dos": 0,
        }
    with closing(Trainer(*resolve_training(config))) as trainer:
        task = trainer.tasks["Default"]
        atomic = task.model.atomic_model
        descriptor = atomic.descriptor
        before = {p: p.detach().clone() for p in atomic.parameters()}
        assert trainer.train_step(task, 0).step_applied
        state = trainer.optimizer.state
        if family == "dpa4":
            for table in (
                descriptor.type_embedding.adam_type_embedding,
                descriptor.env_seed_embedding.env_type_embed.adam_type_embedding,
            ):
                assert state[table]["step"].tolist() == [0, 1, 0]
                assert torch.equal(table[0], before[table][0])
                assert not torch.equal(table[1], before[table][1])
        else:
            nets = descriptor.embeddings if family == "se" else atomic.fitting_net.nets
            absent = (0, 2) if family == "se" else (0,)
            for index in absent:
                for parameter in nets[index].parameters():
                    assert parameter not in state
                    assert torch.equal(parameter, before[parameter])
            assert nets[1].layers[0].w.grad.abs().max() > 0


@pytest.mark.parametrize("quantity", ["energy", "force", "virial"])
@pytest.mark.parametrize("activation", ["linear", "tanh"])
@pytest.mark.usefixtures("deterministic_reductions")
def test_angular_block_participation(
    water: dict, quantity: str, activation: str
) -> None:
    """A single H neighbor forms a diagonal pair even at zero residual."""
    _create_small_system("data", natoms_o=0, natoms_h=2, nframes=1)
    np.save("data/set.000/box.npy", (np.eye(3) * 10).reshape(1, 9))
    np.save("data/set.000/coord.npy", [[1.0, 1.0, 1.0, 2.0, 1.0, 1.0]])
    model = se_a_water_model()
    model["fitting_net"]["activation_function"] = activation
    angular = {"type": "se_e3", "sel": [2, 1], "rcut": 3.0, "seed": 1}
    model["descriptor"] = {
        "type": "hybrid",
        "list": [
            angular,
            dict(angular, rcut=0.8),
            dict(angular, exclude_types=[[1, 1]]),
        ],
    }
    model["preset_out_bias"] = {"energy": [0.0, 0.0]}
    config = _decay_config(model, force=quantity == "force")
    if quantity == "virial":
        config["loss"].update(
            start_pref_e=0, limit_pref_e=0, start_pref_v=1, limit_pref_v=1
        )
    with closing(Trainer(*resolve_training(config))) as trainer:
        trainer.on_train_begin()
        task = trainer.tasks["Default"]
        descriptor = task.model.atomic_model.descriptor
        real, vacant, excluded = descriptor.iter_leaf_descriptors()
        # The short branch has one normalized vacant O row. The excluded
        # H edge occupies its slot and prevents the same vacancy contribution.
        vacant.davg[1, 1, 1] = 0.25
        excluded.davg[1, 2, 1] = 0.25
        batch = trainer.next_batch()
        labels = dict(batch.labels)
        labels[quantity] = forward_graph(
            task.model, **batch.inputs, request=frozenset(("energy", quantity))
        )[quantity].detach()
        with patch.object(
            trainer, "next_batch", return_value=Batch(batch.inputs, labels)
        ):
            assert trainer.train_step(task, 0).step_applied
        active = {(real, (1, 1))}
        if quantity == "energy" or activation != "linear":
            active.add((vacant, (0, 0)))
        for leaf in (real, vacant, excluded):
            for pair in ((0, 0), (0, 1), (1, 1)):
                weight = leaf.embeddings[pair].layers[0].w
                if (leaf, pair) in active:
                    assert weight in trainer.optimizer.state
                    assert torch.equal(weight.grad, torch.zeros_like(weight))
                else:
                    assert weight.grad is None and weight not in trainer.optimizer.state


@pytest.mark.parametrize(
    ("distance", "excluded"), [(2.0, False), (6.0, False), (2.0, True)]
)
def test_interaction_response(water: dict, distance: float, excluded: bool) -> None:
    """Only the charge path reads the backbone beyond the local cutoff."""
    _create_small_system("data", natoms_o=1, natoms_h=1, nframes=1)
    Path("data/nopbc").touch()
    np.save("data/set.000/coord.npy", [[0.0, 0.0, 0.0, distance, 0.0, 0.0]])
    model = long_range_config(constraint=None)
    if excluded:
        model["pair_exclude_types"] = [[0, 1]]
    model["type_map"] = ["O", "H"]
    model["preset_out_bias"] = {"energy": [0.0, 0.0]}
    config = _decay_config(model, force=True)
    with closing(Trainer(*resolve_training(config))) as trainer:
        task = trainer.tasks["Default"]
        atomic = task.model.atomic_model
        applied = trainer.train_step(task, 0).step_applied
        state = trainer.optimizer.state
        if excluded:
            assert not applied and not state
            return
        assert applied
        for component in (atomic.descriptor, atomic.long_range.charge_net):
            assert any(
                p in state and p.grad.abs().max() > 0 for p in component.parameters()
            )
        local = any(p in state for p in atomic.fitting_net.parameters())
        assert local == (distance < model["descriptor"]["rcut"])


@pytest.mark.parametrize("neutral", [False, True])
def test_charge_constraint_rows(water: dict, neutral: bool) -> None:
    """Only the charge correction can couple isolated O to the H-H force."""
    _create_small_system("data", natoms_o=1, natoms_h=2, nframes=1)
    Path("data/nopbc").touch()
    np.save("data/set.000/coord.npy", [[0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 7.0, 0.0, 0.0]])
    model = long_range_config(constraint={"source": "neutral"} if neutral else None)
    model["type_map"] = ["O", "H"]
    model["preset_out_bias"] = {"energy": [0.0, 0.0]}
    model["pair_exclude_types"] = [[0, 1]]
    model["fitting_net"]["moe"] = {
        "n_experts": 0,
        "element": ["O", "H"],
        "mat_prob": 0.0,
    }
    config = _decay_config(model, force=True)
    with closing(Trainer(*resolve_training(config))) as trainer:
        task = trainer.tasks["Default"]
        atomic = task.model.atomic_model
        assert trainer.train_step(task, 0).step_applied
        state = trainer.optimizer.state
        table = atomic.descriptor.type_embedding.adam_type_embedding
        assert state[table]["step"].tolist() == [int(neutral), 1, 0]
        for layer in atomic.fitting_net.nets[0].layers:
            assert state[layer.element_weight]["step"].tolist() == [0, 1]
        bias = atomic.long_range.charge_net.nets[0].output_layer.b
        assert (bias in state) == (not neutral)


def _paired_config(model: dict, quantity: str) -> dict:
    model["preset_out_bias"] = {"energy": [0.0, 0.0]}
    config = _decay_config(model)
    config["loss"] = {
        "type": "ener_spin",
        **{
            f"{stage}_pref_{key}": int(key == quantity)
            for stage in ("start", "limit")
            for key in ("e", "fr", "fm", "v")
        },
    }
    return config


@pytest.mark.parametrize("quantity", ["fr", "v", "fm"])
@pytest.mark.parametrize(
    "descriptor",
    [
        se_a_water_model()["descriptor"],
        {"type": "se_e3", "sel": [6, 12, 6, 12], "rcut": 3.0, "seed": 1},
        {"type": "se_e3_tebd", "sel": 6, "rcut": 3.0, "seed": 1},
        DPA2_CONFIG["descriptor"],
        SPIN_DPA3_DATA["descriptor"],
    ],
    ids=lambda descriptor: descriptor["type"],
)
def test_paired_site_participation(
    water: dict, quantity: str, descriptor: dict
) -> None:
    """An isolated atom's partner moves only under a magnetic variation."""
    _create_small_system("data", natoms_o=1, natoms_h=0, nframes=1)
    np.save("data/set.000/spin.npy", np.array([[1.0, 0.0, 0.0]]))
    np.save("data/set.000/force_mag.npy", np.ones((1, 3)))
    model = se_a_water_model()
    model["descriptor"] = deepcopy(descriptor)
    model["spin"] = {"use_spin": ["O"], "virtual_scale": 0.4}
    config = _paired_config(model, quantity)
    with closing(Trainer(*resolve_training(config))) as trainer:
        task = trainer.tasks["Default"]
        before = {p: p.detach().clone() for p in task.model.parameters()}
        applied = trainer.train_step(task, 0).step_applied
        assert applied == (quantity == "fm")
        if not applied:
            for parameter, value in before.items():
                assert parameter not in trainer.optimizer.state
                assert torch.equal(parameter, value)
            return
        nets = task.model.atomic_model.fitting_net.nets
        assert nets[0].layers[0].w.grad.abs().max() > 0
        for net in list(nets)[1:]:
            assert all(p not in trainer.optimizer.state for p in net.parameters())


@pytest.mark.parametrize("quantity", ["fr", "v", "fm"])
def test_paired_hybrid_cutoff(water: dict, quantity: str) -> None:
    """Only the short-range child sees the 1 Å virtual O-H interaction."""
    _create_small_system("data", natoms_o=1, natoms_h=1, nframes=1)
    np.save("data/set.000/box.npy", (np.eye(3) * 10).reshape(1, 9))
    np.save("data/set.000/coord.npy", [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]])
    np.save("data/set.000/spin.npy", [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    np.save("data/set.000/force_mag.npy", np.ones((1, 6)))
    model = se_a_water_model()
    short = dict(model["descriptor"], rcut=1.5, exclude_types=[[0, 2]])
    long = dict(short, rcut=3.0, exclude_types=[[0, 1], [1, 2], [0, 2]])
    model["descriptor"] = {"type": "hybrid", "list": [short, long]}
    model["spin"] = {"use_spin": ["O"], "virtual_scale": 1.0}
    config = _paired_config(model, quantity)
    with closing(Trainer(*resolve_training(config))) as trainer:
        task = trainer.tasks["Default"]
        weight = task.model.atomic_model.fitting_net.nets[1].layers[0].w
        before = weight.detach().clone()
        assert trainer.train_step(task, 0).step_applied
        assert weight.grad.abs().max() > 0
        assert not torch.equal(weight, before)


def test_self_image_virial_selection(water: dict) -> None:
    """A periodic self-image responds only in the virial-labeled frame."""
    oxygen, hydrogen = (training_frame(1, seed) for seed in (0, 1))
    oxygen.update(atom_numbs=[1, 0], atom_types=training_array(np.array([0])))
    del hydrogen["forces"]
    hydrogen["virials"] = training_array(np.eye(3))
    for frame in (oxygen, hydrogen):
        frame["cells"] = training_array(np.eye(3) * 2.0)
    write_mixed_lmdb("data.lmdb", [1, 1], [oxygen, hydrogen])
    model = se_a_water_model()
    model["preset_out_bias"] = {"energy": [0.0, 0.0]}
    config = _decay_config(model, force=True)
    config["training"]["training_data"].update(systems="data.lmdb", batch_size=2)
    config["loss"].update(start_pref_v=1.0, limit_pref_v=1.0)
    with closing(Trainer(*resolve_training(config))) as trainer:
        task = trainer.tasks["Default"]
        nets = task.model.atomic_model.fitting_net.nets
        assert trainer.train_step(task, 0).step_applied
        assert all(p not in trainer.optimizer.state for p in nets[0].parameters())
        assert nets[1].layers[0].w.grad.abs().max() > 0


@pytest.mark.usefixtures("deterministic_reductions")
@pytest.mark.parametrize(
    ("distance", "force", "exact"),
    [(1.0, False, False), (2.5, True, False), (1.7, True, False), (1.7, True, True)],
)
def test_switch_participation(
    water: dict, distance: float, force: bool, exact: bool
) -> None:
    """The additive offset contributes to force only inside the switch."""
    _create_small_system("data", natoms_o=2, natoms_h=0, nframes=1)
    Path("data/nopbc").touch()
    np.save("data/set.000/coord.npy", [[0, 0, 0, distance, 0, 0]])
    np.save("data/set.000/force.npy", np.zeros((1, 6)))
    np.save("data/set.000/energy.npy", [7.0])
    radius = np.arange(1, 31) * 0.1
    table = np.column_stack((radius, (3 - radius[:, None]) ** 2 * np.arange(1, 7)))
    np.savetxt("pair.table", table)
    model = se_a_water_model()
    model.update(
        type_map=["O", "H", "B"],
        use_srtab="pair.table",
        sw_rmin=1.2,
        sw_rmax=2.2,
        smin_alpha=0.1,
        descriptor=copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN),
        preset_out_bias={"energy": [0.0] * 3},
    )
    model["fitting_net"]["precision"] = "float64"
    config = _decay_config(model, force=force)
    with closing(Trainer(*resolve_training(config))) as trainer:
        task = trainer.tasks["Default"]
        net = task.model.atomic_model.models[0].fitting_net.nets[0]
        bias = net.output_layer.b
        before = bias.detach().clone()
        trainer.on_train_begin()
        batch = trainer.next_batch()
        labels = dict(batch.labels)
        if exact:
            labels["force"] = forward_graph(
                task.model, **batch.inputs, request=frozenset(("energy", "force"))
            )["force"].detach()
        with patch.object(
            trainer, "next_batch", return_value=Batch(batch.inputs, labels)
        ):
            result = trainer.train_step(task, 0)
        assert result.step_applied == (distance > 1.2)
        if distance < 1.2:
            assert not trainer.optimizer.state
        if distance == 1.7:
            assert bias in trainer.optimizer.state
            if exact:
                assert torch.count_nonzero(bias.grad) == 0
                torch.testing.assert_close(
                    bias, before * (1 - 0.5 * result.learning_rate)
                )
            else:
                assert bias.grad.abs().max() > 0
        else:
            assert bias not in trainer.optimizer.state
            assert torch.equal(bias, before)


@pytest.mark.parametrize("excluded", [False, True], ids=["zero_weight", "no_centers"])
def test_inactive_term_has_no_update(water: dict, excluded: bool) -> None:
    """An unused learned term has neither optimizer slots nor AdamW decay."""
    children = [dpa4_model_config(), dpa4_model_config()]
    if excluded:
        _create_small_system("hydrogen", natoms_o=0, natoms_h=4, nframes=2)
        water["training"]["training_data"]["systems"] = ["hydrogen"]
        children[0]["atom_exclude_types"] = [1]
    water["model"] = {
        "type": "linear_ener",
        "type_map": ["O", "H"],
        "models": children,
        "weights": [1.0 if excluded else 0.0, 1.0],
        "preset_out_bias": {"energy": [0.0, 0.0]},
    }
    water["optimizer"] = {"type": "AdamW", "weight_decay": 0.5}
    with closing(Trainer(*resolve_training(water))) as trainer:
        task = trainer.tasks["Default"]
        dormant, active = task.model.atomic_model.models
        before = [p.detach().clone() for p in dormant.parameters()]
        assert trainer.train_step(task, 0).step_applied
        assert any(p in trainer.optimizer.state for p in active.descriptor.parameters())
        for p, initial in zip(dormant.parameters(), before, strict=True):
            assert p.grad is None
            assert p not in trainer.optimizer.state
            torch.testing.assert_close(p, initial, rtol=0, atol=0)


def test_no_active_term_to_train(water: dict) -> None:
    """An identically zero sum cannot learn even when both networks are unfrozen."""
    water["model"] = {
        "type": "linear_ener",
        "type_map": ["O", "H"],
        "models": [dpa4_model_config(), dpa4_model_config()],
        "weights": [0.0, 0.0],
        "preset_out_bias": {"energy": [0.0, 0.0]},
    }
    with pytest.raises(ValueError, match="No trainable parameter"):
        run(water)
    assert not list(Path().glob("*.pt"))


@pytest.mark.parametrize("field", ["energy", "atom_ener_coeff", "atom_pref"])
def test_nonfinite_mae_rejected_before_update(water: dict, field: str) -> None:
    """Identify a shuffled source frame even when the MAE gradient stays finite."""
    _create_small_system("water", nframes=4)
    labels = np.zeros(4 if field == "energy" else (4, 6))
    if field == "atom_ener_coeff":
        water["loss"]["enable_atom_ener_coeff"] = True
        labels[:, 0] = -1.0
    if field == "atom_pref":
        water["loss"].update(start_pref_pf=1.0, limit_pref_pf=1.0)
    labels[2] = -1.0 if field == "atom_pref" else np.nan
    np.save(f"water/set.000/{field}.npy", labels)
    water["model"] = se_a_water_model()
    water["model"]["preset_out_bias"] = {"energy": [0.0, 0.0]}
    water["loss"].update(loss_func="mae", start_pref_f=0, limit_pref_f=0)
    water["training"]["training_data"].update(systems=["water"], batch_size=4)
    water["training"]["disp_training"] = False
    with closing(Trainer(*resolve_training(water))) as trainer:
        with pytest.raises(RuntimeError if field == "energy" else ValueError) as error:
            trainer.run()
        message = str(error.value)
        assert "Rank 0, task 'Default', source 0" in message
        assert f"({Path('water').absolute()}), frame 2" in message
        assert field in message
        if field == "energy":
            assert "Non-finite training loss for energy" in message
        assert not trainer.optimizer.state
        assert trainer.clock.updates_applied == 0
    assert not list(Path().glob("*.pt"))


@pytest.mark.parametrize(
    ("gradient", "clip", "precision", "failure"),
    [
        (math.inf, 0.0, "float32", "gradient norm"),
        (1e308, 1.0, "float64", "gradient norm"),
        (1e21, 0.0, "float32", "optimizer state"),
    ],
)
def test_nonfinite_update_stops_before_ema(
    water: dict, gradient: float, clip: float, precision: str, failure: str
) -> None:
    """Reject a bad norm before AdamW and a bad moment before advancing time."""
    water["model"] = se_a_water_model()
    for component in ("descriptor", "fitting_net"):
        water["model"][component]["precision"] = precision
    water["training"].update(
        gradient_max_norm=clip, disp_training=False, enable_ema=True
    )
    water["optimizer"] = {"type": "AdamW", "weight_decay": 0.5}
    with closing(Trainer(*resolve_training(water))) as trainer:
        parameter = next(
            p
            for p in trainer.wrapper.parameters()
            if p.requires_grad and p.numel() >= 4
        )
        before = parameter.detach().clone()
        shadows = copy.deepcopy(trainer.model_ema.shadow_params)
        with (
            parameter.register_hook(lambda grad: torch.full_like(grad, gradient)),
            pytest.raises(FloatingPointError, match=failure),
        ):
            trainer.run()
        if failure == "gradient norm":
            assert not trainer.optimizer.state
            torch.testing.assert_close(parameter, before, rtol=0, atol=0)
        assert trainer.clock.updates_applied == 0
        torch.testing.assert_close(
            trainer.model_ema.shadow_params, shadows, rtol=0, atol=0
        )
    assert not list(Path().glob("*.pt"))


@pytest.mark.usefixtures("deterministic_reductions")
def test_missing_labels_and_zero_residual(
    training_config: dict[str, Any],
) -> None:
    """Force supervision excludes a constant bias, a zero energy residual includes it."""
    training_config["model"] = normalize_model(se_a_water_model())
    training_config["training"].update(
        enable_ema=True, ema_decay=0.5, disp_training=False
    )
    training_config["optimizer"].update(type="AdamW", weight_decay=0.5)
    with closing(Trainer(training_config)) as trainer:
        trainer.on_train_begin()
        task = trainer.tasks["Default"]
        batch = trainer.next_batch()
        bias = task.model.get_fitting_net().nets[0][-1].b
        name = next(name for name, p in task.model.named_parameters() if p is bias)
        shadow = trainer.model_ema.shadow_params[name]
        before = bias.detach().clone()
        energy = torch.zeros(batch.frames, dtype=torch.bool, device=bias.device)
        force = torch.zeros_like(energy)
        labels = {**batch.labels, "find_energy": energy, "find_force": force}
        with patch.object(
            trainer, "next_batch", return_value=Batch(batch.inputs, labels)
        ):
            assert not trainer.train_step(task, 0).step_applied
            assert not trainer.optimizer.state and trainer.clock.updates_applied == 0
            force.fill_(True)
            labels["force"] = forward_graph(
                task.model, **batch.inputs, request=frozenset(("energy", "force"))
            )["force"].detach()
            assert trainer.train_step(task, 1).step_applied
            projection = task.model.get_fitting_net().nets[0].output_layer.w
            assert projection in trainer.optimizer.state
            torch.testing.assert_close(
                projection.grad, torch.zeros_like(projection), atol=0, rtol=0
            )
            assert bias.grad is None and bias not in trainer.optimizer.state
            torch.testing.assert_close(bias, before, atol=0, rtol=0)
            torch.testing.assert_close(shadow, before, atol=0, rtol=0)

            output = forward_graph(
                task.model, **batch.inputs, request=frozenset(("energy", "force"))
            )
            labels["energy"] = output["energy"].detach()
            energy.fill_(True)
            force.fill_(False)
            fitted = trainer.train_step(task, 2)
            assert fitted.step_applied and trainer.clock.updates_applied == 2
            torch.testing.assert_close(
                bias.grad, torch.zeros_like(bias), atol=0, rtol=0
            )
            torch.testing.assert_close(bias, before * (1 - 0.5 * fitted.learning_rate))
            torch.testing.assert_close(shadow, (before + bias) * 0.5)


@pytest.mark.parametrize("activation", ["tanh", "linear"])
def test_shared_readouts_follow_labeled_species(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, activation: str
) -> None:
    """A force-only species uses hidden weights but no additive energy bias."""
    monkeypatch.chdir(tmp_path)
    config = _make_multitask_config(
        _descriptor_se_e2_a, numb_steps=2, share_fitting=True
    )
    config["model"]["shared_dict"]["my_fitting"]["activation_function"] = activation
    config["optimizer"] = {"type": "AdamW", "weight_decay": 0.5}
    config["training"]["disp_training"] = False
    for model in config["model"]["model_dict"].values():
        model["preset_out_bias"] = {"energy": [0.0, 0.0]}
    for observed, task in enumerate(config["training"]["data_dict"].values()):
        frames = []
        for species in range(2):
            frame = training_frame(2, species)
            frame.update(
                atom_types=training_array(np.full(2, species, dtype=np.int64)),
                atom_numbs=[2, 0] if species == 0 else [0, 2],
                coords=training_array(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])),
            )
            if species != observed:
                del frame["energies"]
                if observed == 1:
                    del frame["forces"]
            frames.append(frame)
        path = tmp_path / f"{observed}.lmdb"
        write_mixed_lmdb(path, [2, 2], frames)
        task["training_data"].update(systems=str(path), batch_size=2)
        task.pop("validation_data")
    with closing(Trainer(*resolve_training(config))) as trainer:
        trainer.on_train_begin()
        first, second = trainer.tasks.values()
        nets = first.model.get_fitting_net().nets
        oxygen, hydrogen = nets[0], nets[1]
        assert (
            oxygen.output_layer.b
            is second.model.get_fitting_net().nets[0].output_layer.b
        )
        # Hydrogen has forces but no energy. Its constant bias has no
        # derivative path, despite being materialized by the shared readout.
        assert trainer.train_step(first, 0).step_applied
        bias = hydrogen.output_layer.b
        assert bias.grad is None and bias not in trainer.optimizer.state
        for layer in hydrogen.layers:
            assert layer.w.grad is not None
            constant = layer is hydrogen.output_layer or activation == "linear"
            assert (layer.b.grad is None) == constant
        # The second task observes only hydrogen. Neither decay nor existing
        # moments may move any part of the oxygen network.
        before = {
            p: (p.detach().clone(), deepcopy(trainer.optimizer.state[p]))
            for p in oxygen.parameters()
        }
        assert any(state["exp_avg"].count_nonzero() for _, state in before.values())
        assert trainer.train_step(second, 1).step_applied
        assert bias.grad is not None and bias in trainer.optimizer.state
        for parameter, (weight, state) in before.items():
            assert parameter.grad is None
            torch.testing.assert_close(parameter, weight, atol=0, rtol=0)
            torch.testing.assert_close(
                trainer.optimizer.state[parameter], state, atol=0, rtol=0
            )
