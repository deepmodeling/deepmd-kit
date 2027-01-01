# SPDX-License-Identifier: LGPL-3.0-or-later
"""Two-rank training, gradient reduction and checkpoint transfer on NCCL or Gloo."""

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
import torch.distributed as dist

from deepmd.data.sampling import (
    compute_total_numb_batch,
)
from deepmd.dpmodel.model.expert_merge import (
    branch_local_parameters,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.run import (
    Trainer,
    TrainStepResult,
)
from deepmd.train.tasks import (
    TrainingBindings,
    TrainingTask,
)
from deepmd.train.workflow import (
    resolve_training,
)

from ...cases.data.lmdb import (
    write_training_lmdb,
)
from ...cases.models.bounded_descriptors import (
    DPA2_CONFIG,
)
from ...cases.models.dpa3 import (
    deployment_config,
)
from ...cases.models.dpa4 import (
    dpa4_model_config,
)
from ...cases.paths import (
    REFERENCE,
    WATER_TRAIN,
)
from ...cases.training.compiled import (
    expect_compiled_training,
)
from ...cases.training.config import (
    _create_small_system,
    _make_config,
    se_a_water_model,
)
from ...cases.training.multitask import (
    _descriptor_se_e2_a,
    _make_multitask_config,
)
from ...cases.training.restart import (
    _assert_records_equal,
    _record_training,
)
from .ddp_launcher import (
    run_two_ranks,
    spawn_two_ranks,
)

pytestmark = pytest.mark.skipif(
    DEVICE.type == "cuda" and torch.cuda.device_count() < 2,
    reason="NCCL DDP tests require at least two GPUs",
)


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    """Seven training frames expose rounding at the end of a two-rank epoch."""
    root = tmp_path_factory.mktemp("ddp_data")
    training, validation = str(root / "train"), str(root / "validation")
    _create_small_system(training, nframes=7)
    _create_small_system(validation, nframes=2)
    for path, frames in ((training, 7), (validation, 2)):
        np.save(Path(path) / "set.000" / "dipole.npy", np.ones((frames, 3)))
    return training, validation


def _trainer(
    config: dict, source: TrainingSource | None = None, branch: str = ""
) -> Trainer:
    trainer = Trainer(*resolve_training(config, source, model_branch=branch))
    assert next(trainer._unwrapped.parameters()).device == DEVICE
    return trainer


def _training_weights(rank: int, trainer: Trainer) -> dict[str, torch.Tensor]:
    """Only the chief writes the learning curve and checkpoints."""
    assert Path("lcurve.out").is_file() == (rank == 0)
    assert any(Path.cwd().glob("*.pt")) == (rank == 0)
    return {name: p.detach().cpu() for name, p in trainer._unwrapped.named_parameters()}


def _worker_epoch_schedule(rank: int, data: tuple[str, str]) -> dict:
    # Different batch sizes create genuinely different local epoch lengths.
    # Every rank must use the chief's schedule to avoid mismatched collectives.
    config = _make_config(*data)
    del config["training"]["numb_steps"]
    config["training"]["numb_epoch"] = 1.0
    config["training"]["training_data"]["batch_size"] = 1 + rank
    trainer = _trainer(config)
    try:
        reader = trainer.tasks["Default"].training_data
        local = compute_total_numb_batch(
            reader.get_epoch_batch_counts(dist.get_world_size()), reader.sys_probs
        )
        return {"local": local, "steps": trainer.num_steps}
    finally:
        trainer.close()


def _synchronize_contacts(rank: int) -> None:
    from deepmd.execution.neighbor.contact_clamp import (
        ContactClamp,
    )
    from deepmd.train.update.distributed import (
        synchronize_contact_edges,
    )

    values = torch.tensor(
        ([0.5, 0.7], [0.6, 0.8])[rank], dtype=torch.float64, device=DEVICE
    )
    atom_type = torch.zeros_like(values, dtype=torch.int64)
    clamp = ContactClamp(["O", "H"], inner=0.75, support=2).to(DEVICE)
    clamp.observe(
        values, atom_type, atom_type + 1, values > 0, torch.arange(2, device=DEVICE)
    )
    synchronize_contact_edges([clamp])
    torch.testing.assert_close(clamp.contacts[0, 1], values.new_tensor([0.5, 0.6]))
    assert clamp.edges[0, 1].item() == pytest.approx(0.6)


def test_ranks_adopt_the_same_contact_record(tmp_path: Path) -> None:
    spawn_two_ranks(_synchronize_contacts, tmp_path, device=DEVICE.type)


def test_ranks_share_the_chief_epoch_length(data: tuple[str, str]) -> None:
    first, second = run_two_ranks(_worker_epoch_schedule, data)
    assert first["local"] == 4
    assert second["local"] != first["local"]
    assert first["steps"] == second["steps"] == 4


def _worker_filtered_train(rank: int) -> dict:
    config = _make_config(WATER_TRAIN, WATER_TRAIN, numb_steps=4)
    training = config["training"]
    # Only about a quarter of the water frames have no pair closer than 0.92 Å.
    training["training_data"].update(batch_size=2, min_pair_dist=0.92)
    training["seed"] += rank
    trainer = _trainer(config)
    sizes = []
    fetch = trainer.next_batch

    def counting_fetch(*args: Any, **kwargs: Any) -> Any:
        batch = fetch(*args, **kwargs)
        if kwargs.get("is_train", True):
            kept = batch.labels["pair_margin"].reshape(-1)
            assert (kept >= 1.0).all()
            sizes.append(kept.numel())
        return batch

    trainer.next_batch = counting_fetch
    trainer.run()
    return {"sizes": sizes, "weights": _training_weights(rank, trainer)}


def test_filtered_ranks_stay_in_lockstep() -> None:
    first, second = run_two_ranks(_worker_filtered_train)
    assert min(len(first["sizes"]), len(second["sizes"])) >= 4
    assert min(first["sizes"] + second["sizes"]) == 1
    torch.testing.assert_close(first["weights"], second["weights"])


def _gradients(trainer: Trainer) -> dict[str, torch.Tensor]:
    """Copy each available gradient before the next optimizer update."""
    return {
        name: p.grad.detach().cpu().clone()
        for name, p in trainer._unwrapped.named_parameters()
        if p.grad is not None
    }


def _run_training(trainer: Trainer) -> list[str]:
    """Exclude precompilation and validation from observations of each update."""
    tasks = []
    train_step = trainer.train_step

    def record_step(task: TrainingTask, step: int) -> TrainStepResult:
        tasks.append(task.key)
        if trainer.enable_compile:
            with expect_compiled_training(task):
                return train_step(task, step)
        return train_step(task, step)

    with patch.object(trainer, "train_step", record_step):
        trainer.run()
    return tasks


def _worker_train(rank: int, config: dict) -> dict:
    """Record reduced gradients and task choices at the optimizer boundary."""
    trainer = _trainer(config)
    gradients = []

    def record_gradients(
        optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
    ) -> None:
        gradients.append(_gradients(trainer))

    with trainer.optimizer.register_step_pre_hook(record_gradients):
        tasks = _run_training(trainer)
    return {
        "weights": _training_weights(rank, trainer),
        "gradients": gradients,
        "tasks": tasks,
    }


def _check_updates(config: dict) -> tuple[list[str], list[str]]:
    first, second = run_two_ranks(_worker_train, config)
    torch.testing.assert_close(first["weights"], second["weights"])
    assert len(first["gradients"]) == config["training"]["numb_steps"]
    assert all(first["gradients"])
    torch.testing.assert_close(first["gradients"], second["gradients"], atol=0, rtol=0)
    return first["tasks"], second["tasks"]


def test_ddp_multitask_gradient(data: tuple[str, str]) -> None:
    config = _make_multitask_config(_descriptor_se_e2_a, data[0], 2)
    first, second = _check_updates(config)
    assert first == second
    assert set(first) == {"model_1", "model_2"}


def test_ddp_depth_attention(data: tuple[str, str]) -> None:
    """Single-source attention leaves unused weights on consecutive steps."""
    model = dpa4_model_config()
    model["descriptor"].update(
        so2_attn_res="independent", mixing_layers=2, random_gamma=False
    )
    _check_updates(_make_config(*data, numb_steps=2, model=model))


def test_ddp_molecular_token_readout(tmp_path: Path) -> None:
    """Without encoder layers the token readout bypasses the pair projections."""
    data = str(tmp_path / "molecules")
    _create_small_system(data)
    (Path(data) / "nopbc").touch()
    config = _make_config(data, data, numb_steps=2, model=se_a_water_model())
    config["model"]["descriptor"] = {
        "type": "unimol",
        "encoder_layers": 0,
        "no_final_head_layer_norm": True,
        "encoder_embed_dim": 8,
        "encoder_attention_heads": 2,
        "seed": 17,
    }
    config["loss"].update(start_pref_f=0, limit_pref_f=0)
    _check_updates(config)


def test_ddp_population() -> None:
    """Both ranks agree on consecutive population updates."""
    data = REFERENCE / "population" / "data"
    config = _make_config(str(data), str(data), numb_steps=2)
    config["model"] = {
        "preset": "dpa4c-mini-v20261111",
        "type_map": ["Ti", "O"],
        "bridging_method": "none",
        "descriptor": {
            "add_chg_spin_ebd": True,
            "default_chg_spin": [1.0, 2.0],
            "seed": 1,
        },
        "fitting_net": {"type": "population", "neuron": [8], "seed": 1},
        "data_stat_nbatch": 1,
    }
    config["loss"] = {"type": "population"}
    _check_updates(config)


def test_ddp_compile_single_task(data: tuple[str, str]) -> None:
    config = _make_config(*data, numb_steps=2, model=se_a_water_model())
    config["training"]["enable_compile"] = True
    _check_updates(config)


def test_ddp_compile_multitask(data: tuple[str, str]) -> None:
    config = _make_multitask_config(_descriptor_se_e2_a, data[0], 2)
    config["training"].update(enable_compile=True, task_sampling="independent")
    first, second = _check_updates(config)
    assert first != second
    assert set(first) == set(second) == {"model_1", "model_2"}


def _backward(
    trainer: Trainer,
    inputs: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    learning_rate: float,
) -> dict[str, torch.Tensor]:
    """Run a backward pass without an optimizer update."""
    trainer.wrapper.train()
    trainer.optimizer.zero_grad(set_to_none=True)
    loss, _, _ = trainer.wrapper(**inputs, cur_lr=learning_rate, label=labels)
    loss.backward()
    return _gradients(trainer)


def _worker_gradients(rank: int, config: dict) -> dict:
    """Retain both updates and the local batches for single-process replay."""
    trainer = _trainer(config)
    initial = _state(trainer)

    def snapshot(trainer: Trainer, result: TrainStepResult) -> dict:
        gradients = _gradients(trainer)
        assert {
            name
            for name, param in trainer._unwrapped.named_parameters()
            if param in trainer.optimizer.state
        } == gradients.keys()
        return {
            "grads": gradients,
            "weights": _state(trainer),
            "lr": result.learning_rate,
        }

    records = _record_training(trainer, snapshot=snapshot)
    return {
        "initial": initial,
        "steps": records,
        "detect_unused": trainer.wrapper.find_unused_parameters,
    }


def _gradient_config(data: tuple[str, str], case: str) -> tuple[dict, set[str]]:
    """Identify the projections and residual groups bypassed by each fitting."""
    config = _make_config(*data, numb_steps=2, model=se_a_water_model())
    config["training"]["seed"] = 42
    config["optimizer"] = {"type": "AdamW", "weight_decay": 0.03}
    unused = set()
    if case == "se_e3":
        descriptor = config["model"]["descriptor"]
        descriptor["type"] = case
        del descriptor["type_one_side"], descriptor["axis_neuron"]
        unused = {
            "embeddings._module_networks.1.layers.0",
            "embeddings._module_networks.1.layers.1",
        }
    elif case == "dpa2":
        config["model"] = deepcopy(DPA2_CONFIG)
        config["model"]["descriptor"]["repformer"].update(
            update_g1_has_conv=False, update_g1_has_grrg=False
        )
        unused = {"repformers.g2_embd"}
    elif case == "dpa4":
        config["model"] = dpa4_model_config()
        config["model"]["descriptor"].update(
            n_blocks=0, lmax=0, mmax=0, kmax=0, random_gamma=False
        )
        unused = {
            "radial_embedding.net.0",
            "radial_embedding.net.1",
            "radial_embedding.net.3",
        }
    elif case.startswith("dpa3"):
        model = config["model"] = deployment_config()
        if case == "dpa3-sequential":
            model["descriptor"]["repflow"]["sequential_update"] = True
        elif case == "dpa3-empty-edge-projection":
            model["descriptor"]["repflow"].update(
                sequential_update=True,
                optim_update=False,
                a_compress_rate=1,
                a_compress_e_rate=0,
                a_compress_use_split=False,
            )
            unused = {
                "repflows.layers.0.a_compress_e_linear",
                "repflows.layers.1.a_compress_e_linear",
            }
        else:
            unused = {
                "repflows.layers.1.angle_self_linear",
                "repflows.layers.1.a_residual",
            }
            if case == "dpa3-dipole":
                model["fitting_net"].update(type="dipole")
                config["loss"] = {"type": "tensor", "pref": 1.0, "pref_atomic": 0.0}
            else:
                unused.update(
                    {
                        "repflows.layers.0.angle_self_linear",
                        "repflows.layers.0.a_residual",
                        "repflows.layers.1.edge_self_linear",
                        "repflows.layers.1.edge_angle_linear1",
                        "repflows.layers.1.edge_angle_linear2",
                        "repflows.layers.1.e_residual",
                    }
                )
    for key in ("descriptor", "fitting_net"):
        config["model"][key]["precision"] = "float64"
    return config, unused


@pytest.mark.parametrize(
    "case",
    [
        "se_e2_a",
        "se_e3",
        "dpa2",
        "dpa3",
        "dpa3-sequential",
        "dpa3-empty-edge-projection",
        "dpa3-dipole",
        "dpa4",
    ],
)
def test_ddp_gradient_equals_average(
    data: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    config, unused = _gradient_config(data, case)
    first, second = run_two_ranks(_worker_gradients, config)
    assert first["detect_unused"] == second["detect_unused"] == bool(unused)
    monkeypatch.chdir(tmp_path)
    trainer = _trainer(config)
    state = trainer._unwrapped.state_dict()
    state.update(first["initial"])
    assert len(first["steps"]) == 2
    for left, right in zip(first["steps"], second["steps"], strict=True):
        assert not torch.equal(left[1][0]["coord"], right[1][0]["coord"])
        torch.testing.assert_close(left[2], right[2], atol=0, rtol=0)
        trainer._unwrapped.load_state_dict(state)
        local = []
        for _, (inputs, labels), _ in (left, right):
            local.append(
                _backward(
                    trainer,
                    {key: value.to(DEVICE) for key, value in inputs.items()},
                    {
                        key: torch.as_tensor(value, device=DEVICE)
                        for key, value in labels.items()
                    },
                    left[2]["lr"],
                )
            )
        assert local[0] and local[0].keys() == local[1].keys()
        expected = {key: (local[0][key] + local[1][key]) / 2 for key in local[0]}
        torch.testing.assert_close(left[2]["grads"], expected, atol=1e-10, rtol=1e-10)
        missing = {
            name
            for name, p in trainer._unwrapped.named_parameters()
            if p.requires_grad and name not in expected
        }
        assert {
            name.split(".descriptor.")[-1].rsplit(".", 1)[0] for name in missing
        } == unused
        weights = left[2]["weights"]
        assert all(torch.equal(weights[name], state[name]) for name in missing)
        assert any(not torch.equal(weights[name], state[name]) for name in expected)
        state.update(weights)
    trainer.close()


def _state(trainer: Trainer) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in trainer._unwrapped.state_dict().items()
        if isinstance(value, torch.Tensor)
    }


@pytest.fixture(scope="module")
def pretrained(
    data: tuple[str, str], tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, dict[str, torch.Tensor]]:
    """Share one immutable single-process checkpoint and its in-memory reference."""
    root = tmp_path_factory.mktemp("pretrained")
    with pytest.MonkeyPatch.context() as patcher:
        patcher.chdir(root)
        trainer = _trainer(_make_config(*data, numb_steps=2))
        trainer.run()
        return root / "model.ckpt-2.pt", _state(trainer)


def _type_embeddings(trainer: Trainer) -> dict[str, dict[str, torch.Tensor]]:
    """Match the learned embedding rows by element, excluding padding."""
    embeddings = {}
    for key, task in trainer.tasks.items():
        rows = task.model.get_descriptor().type_embedding().detach().cpu().clone()
        embeddings[key] = {
            name: rows[i] for i, name in enumerate(task.model.get_type_map())
        }
    return embeddings


def _worker_transfer(
    rank: int, config: dict, path: Path, mode: str, branch: str = ""
) -> dict:
    source = TrainingSource.load(**{f"{mode}_model": str(path)})
    trainer = _trainer(config, source, branch)
    initial = _state(trainer)
    embeddings = _type_embeddings(trainer) if len(trainer.tasks) > 1 else None
    start_step = trainer.start_step
    lr = float(trainer.scheduler.get_last_lr()[0])
    trainer.run()
    return {
        "initial": initial,
        "embeddings": embeddings,
        "step": start_step,
        "lr": lr,
        "weights": _training_weights(rank, trainer),
    }


@pytest.mark.parametrize("mode", ["init", "restart"])
def test_single_process_checkpoint_under_ddp(
    data: tuple[str, str], pretrained: tuple[Path, dict], mode: str
) -> None:
    path, weights = pretrained
    step = 2 if mode == "restart" else 0
    config = _make_config(*data, numb_steps=step + 1)
    config["learning_rate"].update(decay_steps=1, decay_rate=0.5)
    first, second = run_two_ranks(_worker_transfer, config, path, mode)
    for rank in (first, second):
        assert rank["step"] == step
        assert rank["lr"] == pytest.approx(1e-3 * 0.5**step, abs=1e-10)
        torch.testing.assert_close(rank["initial"], weights)
    torch.testing.assert_close(first["weights"], second["weights"])


@pytest.mark.parametrize("branch", ["", "RANDOM"], ids=["inherit", "random"])
def test_ddp_finetune(
    data: tuple[str, str], pretrained: tuple[Path, dict], branch: str
) -> None:
    path, weights = pretrained
    first, second = run_two_ranks(
        _worker_transfer, _make_config(*data, numb_steps=1), path, "finetune", branch
    )
    initial = first["initial"]
    torch.testing.assert_close(initial, second["initial"])
    torch.testing.assert_close(first["weights"], second["weights"])
    descriptor = {name for name in weights if ".descriptor." in name}
    fitting = {name for name in weights if ".fitting" in name}
    assert descriptor and fitting
    inherited = descriptor if branch else descriptor | fitting
    for name in inherited:
        torch.testing.assert_close(initial[name], weights[name])
    if branch:
        assert any(
            not torch.equal(initial[name], weights[name])
            for name in fitting
            if "bias_atom_e" not in name and initial[name].is_floating_point()
        )


def test_ddp_multitask_finetune(
    data: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adding a species preserves shared rows and distributes the new statistics."""
    monkeypatch.chdir(tmp_path)
    descriptor = {
        "type": "dpa1",
        "sel": 12,
        "rcut_smth": 0.5,
        "rcut": 3.0,
        "neuron": [4, 8],
        "axis_neuron": 4,
        "attn": 4,
        "attn_layer": 1,
        "attn_dotr": True,
        "seed": 1,
    }
    config = _make_multitask_config(descriptor, data[0], 2)
    trainer = _trainer(config)
    trainer.run()
    previous = _state(trainer)
    path = tmp_path / "model.ckpt-2.pt"

    # One frame makes the target statistics independent of the sampler.
    target = tmp_path / "target"
    _create_small_system(str(target), nframes=1)
    (target / "type_map.raw").write_text("O\nH\nB\n")
    (target / "type.raw").write_text("0 0 1 1 2 2\n")
    config = _make_multitask_config(descriptor, str(target), 1)
    config["model"]["shared_dict"]["my_type_map"].append("B")
    heads = config["model"]["model_dict"]
    training = config["training"]
    for name in ("model_3", "model_4"):
        heads[name] = deepcopy(heads["model_2"])
        config["loss_dict"][name] = deepcopy(config["loss_dict"]["model_2"])
        training["data_dict"][name] = deepcopy(training["data_dict"]["model_2"])
        training["data_dict"][name]["stat_file"] = f"./stat_files/{name}"
    training["model_prob"] = dict.fromkeys(heads, 0.25)
    # The first task resumes. Two tasks select the same source head. The
    # fourth task inherits only the shared descriptor and starts a new fitting.
    for name in ("model_2", "model_3"):
        heads[name]["finetune_head"] = "model_2"

    first, second = run_two_ranks(_worker_transfer, config, path, "finetune")
    initial = first["initial"]
    torch.testing.assert_close(initial, second["initial"])
    torch.testing.assert_close(first["weights"], second["weights"])

    # Expanding the type map can reparameterize the residual connection.
    # Compare the shared embedding outputs before the first fine-tuning step.
    original = _type_embeddings(trainer)["model_1"]
    assert set(original) == {"O", "H"}
    assert first["embeddings"].keys() == heads.keys()
    torch.testing.assert_close(first["embeddings"], second["embeddings"])
    for rows in first["embeddings"].values():
        for name, expected in original.items():
            torch.testing.assert_close(rows[name], expected)
        assert rows["B"].shape == original["O"].shape
        assert torch.isfinite(rows["B"]).all()

    # A direct calibration on the target frame supplies the new element's
    # row independently of the distributed transfer and the shared descriptor.
    single = _make_config(
        str(target), str(target), numb_steps=1, model=se_a_water_model()
    )
    single["model"].update(type_map=["O", "H", "B"], descriptor=descriptor)
    calibrated = _trainer(single)
    target_state = _state(calibrated)
    calibrated.close()
    checked = set()
    for name, value in initial.items():
        if "type_embedding" in name:
            continue
        field = name.rsplit(".", 1)[-1]
        target_value = target_state["model.Default." + name.split(".", 2)[2]]
        if field in {"type_mask", "_min_nbor_dist"}:
            # Masks follow the target types and distances follow the target frames.
            torch.testing.assert_close(value, target_value, msg=name)
            checked.add(field)
            continue
        if "model_4." in name and ".descriptor." not in name:
            continue
        if "model_1." not in name and name.endswith(("out_bias", "out_std")):
            continue
        key = name.replace("model_3.", "model_2.")
        old = previous[key.replace("model_4.", "model_1.")]
        if field in {"mean", "stddev"}:
            torch.testing.assert_close(value[2], target_value[2])
            checked.add(field)
        if old.shape != value.shape:
            axis = 1 if field in {"out_bias", "out_std"} else 0
            assert old.shape[axis] == 2 and value.shape[axis] == 3, name
            value = value.narrow(axis, 0, 2)
        torch.testing.assert_close(value, old, msg=name)
    assert checked == {"mean", "stddev", "type_mask", "_min_nbor_dist"}


def _tensor_shapes(state: dict) -> dict[str, list[int]]:
    return {
        key: list(value.shape)
        for key, value in state.items()
        if isinstance(value, torch.Tensor)
    }


def _check_positional_restart(config: dict[str, Any], checkpoint: str) -> None:
    """Restore a replicated optimizer's integer slots into the sharded tensors."""
    source = TrainingSource.load(restart_model=checkpoint)
    assert source is not None
    saved = source.progress.optimizer
    assert saved is not None
    group = saved["param_groups"][0]
    names = group["params"]
    group["params"] = list(range(len(names)))
    saved["state"] = {
        index: saved["state"][name]
        for index, name in enumerate(names)
        if name in saved["state"]
    }
    resumed = Trainer(config, TrainingBindings(source=source))
    try:
        for index, parameter in enumerate(resumed.wrapper.parameters()):
            if index not in saved["state"]:
                assert parameter not in resumed.optimizer.state
                continue
            actual = resumed.optimizer.state[parameter]
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    actual[key].full_tensor().cpu(),
                    saved["state"][index][key],
                    rtol=0,
                    atol=0,
                )
    finally:
        resumed.close()


def _local_weights(trainer: Trainer) -> dict[str, torch.Tensor]:
    """Keep local shards on each rank, including empty partitions."""
    from torch.distributed.tensor import (
        DTensor,
    )

    return {
        name: (value.to_local() if isinstance(value, DTensor) else value)
        .detach()
        .clone()
        for name, value in trainer._unwrapped.named_parameters()
    }


def _local_moments(trainer: Trainer) -> dict[str, dict[str, torch.Tensor]]:
    """Match optimizer state to parameter names, including equal-shaped shards."""
    from torch.distributed.tensor import (
        DTensor,
    )

    optimizer = trainer.optimizer
    if trainer.sharding.shards_only_optimizer_state:
        optimizer = optimizer.optim
    return {
        name: {
            key: value.to_local() if isinstance(value, DTensor) else value
            for key, value in optimizer.state[parameter].items()
            if key in ("exp_avg", "exp_avg_sq")
        }
        for name, parameter in trainer._unwrapped.named_parameters()
        if parameter in optimizer.state
    }


def _worker_sharded_norm(rank: int) -> None:
    from torch.distributed.device_mesh import (
        init_device_mesh,
    )
    from torch.distributed.tensor import (
        Replicate,
        Shard,
        distribute_tensor,
    )

    from deepmd.train.update.gradient import (
        NonFiniteGradGuard,
        clip_grad_norm_,
    )

    mesh = init_device_mesh(DEVICE.type, (2,))
    for dtype, magnitude in ((torch.float32, 1e19), (torch.float64, 1e200)):
        params = []
        for size, layout in ((13, Shard(0)), (3, Replicate())):
            grad = torch.full((size,), magnitude, dtype=dtype, device=DEVICE)
            param = torch.nn.Parameter(distribute_tensor(grad, mesh, [layout]))
            param.grad = param.detach().clone()
            params.append(param)
        norm = clip_grad_norm_(params, 2.0)
        assert norm.item() == pytest.approx(4 * magnitude)
        for p in params:
            actual = p.grad.full_tensor()
            torch.testing.assert_close(actual, torch.full_like(actual, 0.5))

    # Only rank one holds a non-finite value. Its peer must stop without
    # trying to reduce the gradient of a locally absent parameter.
    guard = NonFiniteGradGuard()
    if rank == 1:
        params[0].grad.to_local()[0] = float("inf")
    else:
        params[0].grad = None
    guard.accumulate_local_max(params)
    message = "sharded: max_abs=inf" if rank == 1 else "other ranks"
    with pytest.raises(RuntimeError, match=message):
        guard.raise_if_nonfinite(lambda: [("sharded", params[0])], synchronize=True)


def test_sharded_norm_counts_replica_once(tmp_path: Path) -> None:
    spawn_two_ranks(_worker_sharded_norm, tmp_path, device=DEVICE.type, timeout=30)


def _worker_zero_stage(rank: int, data: tuple[str, str], stage: int) -> None:
    """Resume the third update from the second step on each rank."""
    # Spawned ranks do not inherit the parent's reduction policy.
    torch.use_deterministic_algorithms(True)
    config = _make_config(*data, numb_steps=3)
    config["training"].update(zero_stage=stage, gradient_max_norm=5.0, save_freq=2)
    config = resolve_training(config)[0]
    trainer = Trainer(deepcopy(config))
    assert next(trainer.wrapper.parameters()).device == DEVICE
    steps = []

    def record_step(
        optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
    ) -> None:
        steps.append((_local_weights(trainer), trainer.scheduler.get_last_lr()[0]))

    with trainer.optimizer.register_step_pre_hook(record_step):
        batches = _record_training(trainer)
    dist.barrier()
    checkpoint = "model.ckpt-2.pt"
    assert len(steps) == len(batches) == 3
    trained, learning_rate = steps[-1]
    if stage == 2:
        _check_positional_restart(deepcopy(config), checkpoint)
    source = TrainingSource.load(restart_model=checkpoint)
    saved = source.progress.optimizer["state"]
    counters = [slot["step"] for slot in saved.values()]
    before = [step.clone() for step in counters]
    resumed = Trainer(config, TrainingBindings(source=source))
    assert resumed.start_step == 2
    assert resumed.scheduler.get_last_lr()[0] == learning_rate
    torch.testing.assert_close(_local_weights(resumed), trained, rtol=0, atol=0)
    _assert_records_equal(batches[-1:], _record_training(resumed))
    torch.testing.assert_close(counters, before, rtol=0, atol=0)
    updated = _local_weights(resumed)
    assert any(not torch.equal(value, updated[name]) for name, value in trained.items())
    torch.testing.assert_close(updated, _local_weights(trainer), rtol=0, atol=0)
    moments = _local_moments(trainer)
    assert moments and all(
        set(slot) == {"exp_avg", "exp_avg_sq"} for slot in moments.values()
    )
    torch.testing.assert_close(_local_moments(resumed), moments, rtol=0, atol=0)


@pytest.mark.parametrize("stage", [1, 2, 3])
@pytest.mark.usefixtures("deterministic_reductions")
def test_sharded_checkpoint_restores_whole_model(
    data: tuple[str, str], pretrained: tuple[Path, dict], stage: int, tmp_path: Path
) -> None:
    _, unsharded = pretrained
    spawn_two_ranks(_worker_zero_stage, tmp_path, data, stage, device=DEVICE.type)
    checkpoint = torch.load(
        tmp_path / "model.ckpt-2.pt", map_location="cpu", weights_only=True
    )
    assert _tensor_shapes(checkpoint["model"]) == _tensor_shapes(unsharded)


def _full_weights(trainer: Trainer) -> dict[str, torch.Tensor]:
    """Gather sharded parameters onto CPU for cross-rank equality checks."""
    from torch.distributed.tensor import (
        DTensor,
    )

    return {
        name: (value.full_tensor() if isinstance(value, DTensor) else value)
        .detach()
        .cpu()
        .clone()
        for name, value in trainer._unwrapped.named_parameters()
    }


def _worker_fsdp2_fp16_overflow(
    rank: int, data: tuple[str, str], stage: int
) -> dict[str, Any]:
    """Verify FSDP2 + FP16 AMP keeps scale, LR and shards synchronized on overflow."""

    def make_config() -> dict[str, Any]:
        config = _make_config(*data, numb_steps=3, model=se_a_water_model())
        config["training"].pop("validation_data", None)
        for key in ("descriptor", "fitting_net"):
            config["model"][key]["precision"] = "float32"
        config["learning_rate"].update(decay_steps=1, decay_rate=0.5)
        config["training"].update(
            zero_stage=stage,
            enable_amp="fp16",
            gradient_max_norm=5.0,
            save_freq=1,
            disp_freq=1,
        )
        for bound in ("start", "limit"):
            config["loss"].update({f"{bound}_pref_e": 0.001, f"{bound}_pref_f": 0.001})
        return resolve_training(config)[0]

    config = make_config()
    trainer = Trainer(deepcopy(config))
    resumed = None
    try:
        trainer.on_train_begin()
        # Exercise TensorBoard's dist.gather_object collective without tensorboard.
        trainer.tensorboard.directory = str(Path.cwd() / "tb")
        trainer.tensorboard.frequency = 1
        task = trainer.tasks["Default"]
        scaler = trainer.training_amp.scaler
        assert scaler is not None
        initial_scale = scaler.get_scale()
        initial_local = _local_weights(trainer)
        inject_rank = 0 if stage == 2 else 1
        inject_value = float("inf") if stage == 2 else float("nan")
        original_step = trainer._optimizer_step

        def inject_overflow() -> bool:
            if rank == inject_rank:
                injected = False
                for param in trainer.wrapper.parameters():
                    if param.grad is None:
                        continue
                    local = param.grad.to_local()
                    if local.numel() == 0:
                        continue
                    if stage == 2 and param.shape[0] != 1:
                        continue
                    local.fill_(inject_value)
                    injected = True
                    break
                assert injected
            else:
                for param in trainer.wrapper.parameters():
                    if param.grad is not None:
                        assert torch.isfinite(param.grad.to_local()).all()
            return original_step()

        trainer._optimizer_step = inject_overflow
        step0 = trainer.train_step(task, 0)
        trainer._optimizer_step = original_step
        assert not step0.step_applied
        assert not trainer.optimizer.state
        assert trainer.scheduler.last_epoch == 0
        scale0 = scaler.get_scale()
        assert scale0 == initial_scale / 2
        lr0 = float(trainer.scheduler.get_last_lr()[0])
        torch.testing.assert_close(
            _local_weights(trainer), initial_local, rtol=0, atol=0
        )
        trainer.save_checkpoint(1)
        dist.barrier()

        step1 = trainer.train_step(task, 1)
        assert step1.step_applied
        after_step1 = _local_weights(trainer)
        scale1 = scaler.get_scale()
        lr1 = float(trainer.scheduler.get_last_lr()[0])
        epoch1 = trainer.scheduler.last_epoch
        assert any(
            value.numel() and not torch.equal(value, initial_local[name])
            for name, value in after_step1.items()
        )

        # Restarting from the step-0 overflow checkpoint must match step 1.
        source = TrainingSource.load(restart_model="model.ckpt-1.pt")
        resumed = Trainer(deepcopy(config), TrainingBindings(source=source))
        resumed.on_train_begin()
        assert resumed.start_step == 1
        assert resumed.scheduler.last_epoch == 0
        assert resumed.training_amp.scaler is not None
        assert resumed.training_amp.scaler.get_scale() == scale0
        resumed_step1 = resumed.train_step(resumed.tasks["Default"], 1)
        assert resumed_step1.step_applied
        assert resumed.scheduler.last_epoch == epoch1
        assert float(resumed.scheduler.get_last_lr()[0]) == lr1
        assert resumed.training_amp.scaler.get_scale() == scale1
        torch.testing.assert_close(
            _local_weights(resumed), after_step1, atol=1e-6, rtol=1e-6
        )

        torch.testing.assert_close(
            _local_moments(resumed), _local_moments(trainer), atol=1e-6, rtol=1e-6
        )
        if stage == 2:
            trainer.save_checkpoint(2)
            dist.barrier()
        step2 = trainer.train_step(task, 2)
        assert step2.step_applied
        after_step2 = _local_weights(trainer)
        if stage == 2:
            # The same AMP update must also run on replicated parameters.
            # Their fused Adam path consumes the scaler state differently.
            config["training"]["zero_stage"] = 0
            source = TrainingSource.load(restart_model="model.ckpt-2.pt")
            with closing(Trainer(config, TrainingBindings(source=source))) as replica:
                replica.on_train_begin()
                result = replica.train_step(replica.tasks["Default"], 2)
                assert result.step_applied
                assert (
                    replica.scheduler.get_last_lr() == trainer.scheduler.get_last_lr()
                )
                assert replica.training_amp.scaler.state_dict() == scaler.state_dict()
                torch.testing.assert_close(
                    _full_weights(replica), _full_weights(trainer), atol=1e-6, rtol=1e-6
                )
        assert any(
            value.numel() and not torch.equal(value, after_step1[name])
            for name, value in after_step2.items()
        )
        return {
            "scales": (scale0, scale1, scaler.get_scale()),
            "lrs": (lr0, lr1, float(trainer.scheduler.get_last_lr()[0])),
            "epochs": (0, epoch1, trainer.scheduler.last_epoch),
            "weights": _full_weights(trainer),
        }
    finally:
        if resumed is not None:
            resumed.close()
        trainer.close()


@pytest.mark.cuda_ci
@pytest.mark.parametrize("stage", [2, 3])
def test_fsdp2_fp16_single_rank_overflow_stays_synchronized(
    data: tuple[str, str], stage: int, tmp_path: Path
) -> None:
    if DEVICE.type != "cuda" or torch.cuda.get_device_capability()[0] < 7:
        pytest.skip("FP16 AMP requires CUDA compute capability 7.0")
    spawn_two_ranks(
        _worker_fsdp2_fp16_overflow,
        tmp_path,
        data,
        stage,
        device=DEVICE.type,
        shared=True,
        timeout=60,
    )
    first = torch.load(tmp_path / "0.pt", weights_only=True)
    second = torch.load(tmp_path / "1.pt", weights_only=True)
    assert first["scales"] == second["scales"]
    assert first["lrs"] == second["lrs"]
    assert first["epochs"] == second["epochs"] == (0, 1, 2)
    assert first["lrs"][0] > first["lrs"][1] > first["lrs"][2]
    torch.testing.assert_close(first["weights"], second["weights"], rtol=0, atol=0)


def _worker_zero_stage_muon(rank: int, data: Path) -> dict:
    """Checkpoint a ZeRO-1 run with HybridMuon parameter roles."""
    config = _make_config(str(data), numb_steps=2)
    config["training"]["zero_stage"] = 1
    config["training"]["training_data"]["systems"] = str(data)
    config["training"].pop("validation_data")
    config["optimizer"] = {"type": "HybridMuon"}
    config = resolve_training(config)[0]
    trainer = Trainer(deepcopy(config))
    assert next(trainer.wrapper.parameters()).device == DEVICE
    trainer.on_train_begin()
    if DEVICE.type == "cuda":
        assert trainer.wrapper.gradient_as_bucket_view
        assert trainer.optimizer.parameters_as_bucket_view
        assert trainer._prefetch is not None
        trainer._prefetch.submit()
    trainer.train_step(trainer.tasks["Default"], 0)
    trainer.save_checkpoint(1)
    prefetched = None
    if trainer._prefetch is not None:
        trainer._prefetch.submit()
        prefetched = trainer._prefetch.take()
        assert prefetched is not None
    dist.barrier()
    path = "model.ckpt-1.pt"
    source = TrainingSource.load(restart_model=path)
    resumed = Trainer(config, TrainingBindings(source=source))
    if prefetched is not None:
        fresh = resumed.next_batch()
        torch.testing.assert_close(
            fresh.inputs["coord"], prefetched.inputs["coord"], rtol=0, atol=0
        )
        torch.testing.assert_close(fresh.labels, prefetched.labels, rtol=0, atol=0)
    # Identical next gradients isolate optimizer restoration from the sampler.
    for run in (trainer, resumed):
        for param in run.wrapper.parameters():
            if param.requires_grad:
                param.grad = torch.ones_like(param)
        run.optimizer.step()
    for a, b in zip(
        trainer.wrapper.parameters(), resumed.wrapper.parameters(), strict=True
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    trainer.close()
    resumed.close()
    groups = torch.load(path, map_location="cpu", weights_only=True)["optimizer"][
        "param_groups"
    ]
    for group in groups:
        assert not {"named_parameters", "roles"}.intersection(group)
    return {
        "tensor_keys": sorted(
            key
            for group in groups
            for key, value in group.items()
            if _holds_tensor(value)
        )
    }


def _holds_tensor(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, (list, tuple)):
        return any(_holds_tensor(item) for item in value)
    return False


def test_zero_stage_1_keeps_weights_out_of_optimizer_state(tmp_path: Path) -> None:
    data = tmp_path / "train.lmdb"
    write_training_lmdb(str(data), nframes=8, natoms=6)
    for rank in run_two_ranks(_worker_zero_stage_muon, data, shared=True):
        assert rank["tensor_keys"] == [
            "bias_correction1",
            "bias_correction2",
            "lr_device",
        ]


def _worker_zero_stage_muon_split_clock(rank: int, data: tuple[str, str]) -> dict:
    """Reconcile HybridMuon Adam clocks when only rank 0 splits under ZeRO-1."""

    def make_config(numb_steps: int, *, with_energy: bool) -> dict:
        config = _make_config(*data, numb_steps=numb_steps)
        config["model"] = {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa1",
                "sel": 12,
                "rcut_smth": 0.5,
                "rcut": 3.0,
                "neuron": [4, 8],
                "axis_neuron": 4,
                "attn": 4,
                "attn_layer": 1,
                "attn_dotr": True,
                "seed": 1,
            },
            "fitting_net": {"neuron": [6, 6], "seed": 1},
            "data_stat_nbatch": 1,
        }
        config["learning_rate"].update(start_lr=0.05, stop_lr=0.05, decay_steps=100)
        config["loss"].update(
            start_pref_e=1.0 if with_energy else 0.0,
            limit_pref_e=1.0 if with_energy else 0.0,
            start_pref_f=10.0,
            limit_pref_f=10.0,
        )
        config["optimizer"] = {"type": "HybridMuon", "weight_decay": 0.0}
        config["training"].update(zero_stage=1, disp_freq=100, save_freq=100)
        return resolve_training(config)[0]

    # Phase 1: force-only training leaves the fitting output bias without a gradient.
    phase1 = Trainer(make_config(2, with_energy=False))
    phase1.run()
    phase1.close()
    dist.barrier()

    ckpt2 = torch.load("model.ckpt-2.pt", map_location="cpu", weights_only=True)
    beta1, beta2 = ckpt2["optimizer"]["param_groups"][0]["adam_betas"]
    torch.testing.assert_close(
        ckpt2["optimizer"]["param_groups"][0]["bias_correction1"],
        torch.tensor(1.0 - beta1**2),
        rtol=0.0,
        atol=1e-6,
    )
    names = [aliases[0] for aliases, _ in ckpt2["optimizer_parameters"]]
    delayed_slots = [
        i for i in range(len(names)) if i not in ckpt2["optimizer"]["state"]
    ]
    assert len(delayed_slots) == 1

    # Phase 2: enabling energy activates the delayed bias on rank 0 while rank 1's
    # Adam parameters stay on the shared group clock across two updates.
    source2 = TrainingSource.load(restart_model="model.ckpt-2.pt")
    phase2 = Trainer(make_config(5, with_energy=True), TrainingBindings(source=source2))
    phase2.on_train_begin()
    phase2.train_step(phase2.tasks["Default"], 2)
    phase2.train_step(phase2.tasks["Default"], 3)
    phase2.save_checkpoint(4)
    dist.barrier()

    local = phase2.optimizer.optim
    live_unsplit_adam = sum(
        1
        for slot in local.state.values()
        if "exp_avg" in slot and "bias_correction1" not in slot
    )
    # Rank 0 split onto per-parameter clocks; rank 1 remains live on the group clock.
    assert local._per_parameter_adam_clock == (rank == 0)
    if rank == 1:
        assert live_unsplit_adam > 0

    ckpt4 = torch.load("model.ckpt-4.pt", map_location="cpu", weights_only=True)
    group4 = ckpt4["optimizer"]["param_groups"][0]
    assert "bias_correction1" not in group4 and "bias_correction2" not in group4
    delayed = delayed_slots[0]
    for slot_id, slot in ckpt4["optimizer"]["state"].items():
        if "exp_avg" not in slot:
            continue
        steps = 2 if slot_id == delayed else 4
        torch.testing.assert_close(
            slot["bias_correction1"],
            torch.tensor(1.0 - beta1**steps),
            rtol=0.0,
            atol=1e-6,
        )
        torch.testing.assert_close(
            slot["bias_correction2"],
            torch.tensor(1.0 - beta2**steps),
            rtol=0.0,
            atol=1e-6,
        )

    # Phase 3: restarting from ckpt-4 must match uninterrupted continuation on step 5.
    source4 = TrainingSource.load(restart_model="model.ckpt-4.pt")
    resumed = Trainer(
        make_config(5, with_energy=True), TrainingBindings(source=source4)
    )
    resumed.on_train_begin()
    phase2.train_step(phase2.tasks["Default"], 4)
    resumed.train_step(resumed.tasks["Default"], 4)
    for expected, actual in zip(
        phase2._unwrapped.parameters(), resumed._unwrapped.parameters(), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-6)

    # Saving again after uninterrupted continuation must still report rank 1's 5-step clock.
    phase2.save_checkpoint(5)
    dist.barrier()
    ckpt5 = torch.load("model.ckpt-5.pt", map_location="cpu", weights_only=True)
    assert "bias_correction1" not in ckpt5["optimizer"]["param_groups"][0]
    for slot_id, slot in ckpt5["optimizer"]["state"].items():
        if "exp_avg" not in slot:
            continue
        steps = 3 if slot_id == delayed else 5
        torch.testing.assert_close(
            slot["bias_correction1"],
            torch.tensor(1.0 - beta1**steps),
            rtol=0.0,
            atol=1e-6,
        )
    phase2.close()
    resumed.close()
    return {"live_unsplit_adam": live_unsplit_adam}


def test_zero_stage_1_reconciles_split_muon_adam_clocks(
    data: tuple[str, str],
) -> None:
    first, second = run_two_ranks(
        _worker_zero_stage_muon_split_clock, data, shared=True
    )
    assert first["live_unsplit_adam"] == 0
    assert second["live_unsplit_adam"] > 0


def _experts_config(data: tuple[str, str], multi_task: bool) -> dict:
    """The router uses element weights on every frame."""
    descriptor = {
        "sel": 40,
        "seed": 1,
        "add_chg_spin_ebd": True,
        "default_chg_spin": [0.0, 1.0],
        "moe": {"n_experts": 3, "mat_prob": 0.0},
    }
    fitting = {"seed": 1, "moe": {"n_experts": 2, "mat_prob": 0.0}}
    if multi_task:
        config = _make_multitask_config(
            descriptor, data[0], numb_steps=2, share_fitting=True
        )
        config["model"]["shared_dict"]["my_fitting"] = fitting
    else:
        config = _make_config(*data, numb_steps=2)
        config["model"].update(descriptor=descriptor, fitting_net=fitting)
    config["model"]["preset"] = "dpa4.5-nano-v20261111"
    config["optimizer"] = {"type": "HybridMuon", "weight_decay": 0.03}
    return config


def _worker_experts_train(rank: int, config: dict) -> dict:
    trainer = _trainer(config)
    tasks = _run_training(trainer)
    assert len(tasks) == config["training"]["numb_steps"]
    local = [
        parameter
        for task in trainer.tasks.values()
        for parameter in branch_local_parameters(task.model)
    ]
    assert len(set(local)) == len(local)
    return _training_weights(rank, trainer)


def _check_experts(config: dict) -> None:
    weights, other = run_two_ranks(_worker_experts_train, config)
    torch.testing.assert_close(weights, other)
    # Expert and element weights start at zero. Only multiple tasks need
    # trainable task increments alongside the shared weights.
    trained = {name for name, value in weights.items() if value.any()}
    for key in ("element_weight", "expert_weight"):
        assert any(key in name for name in trained), key
    tasks = {
        name
        for name in weights
        if "task_weight" in name or "adam_task_embedding" in name
    }
    assert tasks
    assert bool(tasks & trained) == ("model_dict" in config["model"])


@pytest.mark.parametrize("multi_task", [False, True], ids=["single", "shared"])
def test_ddp_experts(data: tuple[str, str], multi_task: bool) -> None:
    config = _experts_config(data, multi_task)
    # Sharding a shared network must preserve distinct per-task increments.
    if multi_task:
        config["training"]["zero_stage"] = 1
    _check_experts(config)


def test_ddp_experts_compiled(data: tuple[str, str]) -> None:
    config = _experts_config(data, multi_task=False)
    config["training"]["enable_compile"] = True
    _check_experts(config)


def _worker_experts_gradients(rank: int, data: tuple[str, str]) -> dict:
    config = _experts_config(data, multi_task=False)
    config["model"]["type_map"] = ["O", "H", "B", "C"]
    trainer = _trainer(config)
    inputs, labels = trainer.next_batch(is_train=True)
    parameters = {
        name: parameter
        for name, parameter in trainer.wrapper.named_parameters()
        if parameter.requires_grad
    }

    def loss(module: torch.nn.Module) -> torch.Tensor:
        torch.manual_seed(rank)
        value, _, _ = module(**inputs, cur_lr=1e-3, label=labels, task_key="Default")
        return value

    reduced = 0
    all_reduce = dist.all_reduce

    def counting_all_reduce(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        nonlocal reduced
        reduced += tensor.numel()
        return all_reduce(tensor, *args, **kwargs)

    counts = []
    # Only rank zero sees H on the first step. Both ranks lose it on the second.
    for step in range(2):
        if rank == 1 or step == 1:
            inputs["atype"] = torch.zeros_like(inputs["atype"])
        trainer.optimizer.zero_grad(set_to_none=True)
        gradients = torch.autograd.grad(
            loss(trainer._unwrapped), parameters.values(), allow_unused=True
        )
        active = torch.tensor([g is not None for g in gradients], device=DEVICE)
        dist.all_reduce(active, op=dist.ReduceOp.MAX)
        reduced = 0
        trainer._element_rows.observe(inputs["atype"])
        with patch.object(dist, "all_reduce", counting_all_reduce):
            loss(trainer.wrapper).backward()
        counts.append(reduced)
        for (name, parameter), gradient, used in zip(
            parameters.items(), gradients, active.tolist(), strict=True
        ):
            if not used:
                assert parameter.grad is None, name
                continue
            whole = torch.zeros_like(parameter, memory_format=torch.contiguous_format)
            if gradient is not None:
                whole.copy_(gradient)
            dist.all_reduce(whole)
            whole.div_(dist.get_world_size())
            assert parameter.grad is not None, name
            # GPU accumulation order can change small nonzero entries. Unused
            # rows must be exactly zero, including H after its last active step.
            error = (parameter.grad - whole).abs()
            tolerance = torch.where(whole == 0, 0.0, 1e-4 * whole.abs().max())
            assert torch.all(error <= tolerance), name
    return {
        "reduced": counts,
        "whole": sum(parameter.numel() for parameter in parameters.values()),
    }


def test_element_rows_reduce_to_the_whole_average(data: tuple[str, str]) -> None:
    """Reducing rows of the present elements agrees with full all-reduce."""
    for result in run_two_ranks(_worker_experts_gradients, data):
        both, oxygen = result["reduced"]
        assert 0 < oxygen < both < result["whole"]


def _worker_fsdp2_hybrid_muon_shapes(rank: int) -> None:
    """Check FSDP2 HybridMuon parity on single-slice, mixed-rank and flat shapes."""
    from torch.distributed.device_mesh import (
        init_device_mesh,
    )
    from torch.distributed.fsdp import (
        fully_shard,
    )

    from deepmd.train.update.hybrid_muon import (
        HybridMuonOptimizer,
    )

    mesh = init_device_mesh(DEVICE.type, (2,))
    for shapes, mode in (
        ([(32, 64), (3, 32, 64), (1, 32, 64)], "slice"),
        ([(3, 32, 64), (1, 32, 64)], "flat"),
    ):
        torch.manual_seed(19)
        init_w = [torch.randn(shape, device=DEVICE) for shape in shapes]
        init_g = [torch.randn(shape, device=DEVICE) for shape in shapes]

        ref_params = [torch.nn.Parameter(w.clone()) for w in init_w]
        ref_opt = HybridMuonOptimizer(
            ref_params,
            lr=1e-2,
            weight_decay=0.01,
            muon_mode=mode,
            use_foreach=False,
            use_cuda_graph=False,
        )
        for _ in range(2):
            for param, grad in zip(ref_params, init_g, strict=True):
                param.grad = grad.clone()
            ref_opt.step()

        class _MixedModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weights = torch.nn.ParameterList(
                    [torch.nn.Parameter(w.clone()) for w in init_w]
                )

            def forward(self, grads: list[torch.Tensor]) -> torch.Tensor:
                return sum(
                    (p * g).sum() for p, g in zip(self.weights, grads, strict=True)
                )

        module = fully_shard(_MixedModel(), mesh=mesh, reshard_after_forward=False)
        opt = HybridMuonOptimizer(
            module.parameters(),
            lr=1e-2,
            weight_decay=0.01,
            muon_mode=mode,
            use_foreach=False,
            use_cuda_graph=False,
        )
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            module(init_g).backward()
            opt.step()
        for expected, sharded in zip(ref_params, module.parameters(), strict=True):
            torch.testing.assert_close(
                sharded.full_tensor(), expected, atol=1e-4, rtol=1e-4
            )


def test_fsdp2_hybrid_muon_handles_single_slice_and_flat_shapes(
    tmp_path: Path,
) -> None:
    """FSDP2 HybridMuon matches unsharded updates across size-1, mixed and flat shapes."""
    spawn_two_ranks(
        _worker_fsdp2_hybrid_muon_shapes, tmp_path, device=DEVICE.type, timeout=60
    )


def _worker_fsdp2_dpa4_pro_and_les(
    rank: int, data: tuple[str, str], case: str
) -> dict[str, torch.Tensor]:
    """Train with FSDP2 + HybridMuon, restart on FSDP2 and resume unsharded."""
    if case == "dpa45-pro":
        model: dict[str, Any] = {
            "preset": "dpa4.5-pro-v20261111",
            "type_map": ["O", "H"],
            "descriptor": {
                "channels": 32,
                "focus_dim": 16,
                "l_schedule": [2, 2],
                "mixing_layers": [2, 2],
                "seed": 1,
            },
            "fitting_net": {"seed": 1},
        }
    else:
        model = {
            "preset": "dpa4c-mini-v20261111",
            "type_map": ["O", "H"],
            "descriptor": {"seed": 1},
            "fitting_net": {"seed": 1},
            "long_range": {"type": "latent_charge", "periodic": True},
        }
    config = _make_config(*data, numb_steps=2, model=model)
    config["training"].pop("validation_data", None)
    config["training"].update(zero_stage=2, save_freq=2)
    config["optimizer"] = {"type": "HybridMuon", "weight_decay": 0.01}

    with closing(_trainer(deepcopy(config))) as trainer:
        trainer.run()
    dist.barrier()

    checkpoint = "model.ckpt-2.pt"
    config["training"].update(numb_steps=3, save_freq=10)
    with closing(
        _trainer(deepcopy(config), TrainingSource.load(restart_model=checkpoint))
    ) as resumed:
        resumed.run()
        weights = _full_weights(resumed)
    dist.barrier()

    config["training"]["zero_stage"] = 0
    with closing(
        _trainer(deepcopy(config), TrainingSource.load(restart_model=checkpoint))
    ) as replica:
        replica.run()
        unsharded = _full_weights(replica)
    return {"sharded": weights, "unsharded": unsharded}


@pytest.mark.parametrize("case", ["dpa45-pro", "dpa4c-les"])
def test_fsdp2_v20261111_readout_and_les_kernel(
    data: tuple[str, str], case: str
) -> None:
    """FSDP2 HybridMuon trains and restarts DPA4.5 so3_readout='none' and LES models."""
    first, second = run_two_ranks(
        _worker_fsdp2_dpa4_pro_and_les, data, case, shared=True
    )
    torch.testing.assert_close(first["sharded"], second["sharded"], rtol=0, atol=0)
    torch.testing.assert_close(first["unsharded"], second["unsharded"], rtol=0, atol=0)


def _worker_dpa4_gated_fast_path(rank: int, data: tuple[str, str]) -> dict[str, Any]:
    """Verify last-block gated DPA4 with so3_readout='none' keeps DDP fast path."""
    model = dpa4_model_config()
    model["descriptor"].update(
        lmax=2,
        n_blocks=1,
        mixing_layers=2,
        so3_readout="none",
        ffn_so3_grid=False,
        s2_activation=[False, False],
        sandwich_norm=[False, True, True, False],
        random_gamma=False,
    )
    config = _make_config(*data, numb_steps=2, model=model)
    with closing(_trainer(config)) as trainer:
        detect_unused = trainer.wrapper.find_unused_parameters
        trainer.run()
        return {
            "detect_unused": detect_unused,
            "weights": _training_weights(rank, trainer),
        }


def test_ddp_dpa4_last_block_gated_uses_fast_path(data: tuple[str, str]) -> None:
    """Last-block gated activation with scalar readout runs DDP without unused scan."""
    first, second = run_two_ranks(_worker_dpa4_gated_fast_path, data)
    assert first["detect_unused"] is False
    assert second["detect_unused"] is False
    torch.testing.assert_close(first["weights"], second["weights"])


def test_dpa4c_and_les_state_dict_contracts() -> None:
    """Verify DPA4C unused SOC detection and legacy 0D LES log_alpha loading."""
    from deepmd.dpmodel.descriptor.dpa4c_nn.pair_film import (
        OrderedPairFiLM,
    )
    from deepmd.execution.descriptors.dpa4c import (
        DescrptDPA4C,
    )
    from deepmd.execution.heads.ener_fitting import (
        EnergyFittingNet,
    )
    from deepmd.execution.layers.radial import (
        LESKernel,
    )

    base = DescrptDPA4C(rcut=4.0, ntypes=2, channels=8, lmax=2, seed=1)
    fitting = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=base.get_dim_out(),
        neuron=[8],
        mixed_types=True,
        seed=1,
    )
    assert not base.may_have_unused_parameters(fitting)

    record = base.serialize()
    record["pair_film"] = OrderedPairFiLM(8, soc_channels=1, seed=11).serialize()
    with_soc = DescrptDPA4C.deserialize(record)
    assert with_soc.may_have_unused_parameters(fitting)
    with_soc.pair_film.adamw_soc_pair_film.requires_grad_(False)
    assert not with_soc.may_have_unused_parameters(fitting)

    kernel = LESKernel(alpha=1.0)
    assert kernel.log_alpha.shape == (1,)
    kernel.load_state_dict(
        {"log_alpha": torch.tensor(float(np.log(0.5)), dtype=torch.float64)}
    )
    assert kernel.log_alpha.shape == (1,)
    torch.testing.assert_close(
        kernel.log_alpha.cpu(),
        torch.tensor([float(np.log(0.5))], dtype=torch.float64),
    )
