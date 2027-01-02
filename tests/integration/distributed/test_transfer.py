# SPDX-License-Identifier: LGPL-3.0-or-later
"""Checkpoint initialization, restart and fine-tuning across ranks."""

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.loop import (
    Trainer,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.sources.npy import (
    _create_small_system,
)
from tests.cases.training.config import (
    _make_config,
)
from tests.cases.training.multitask import (
    _make_multitask_config,
)
from tests.integration.distributed.training import (
    _state,
    _trainer,
    _training_weights,
)
from tests.integration.distributed.training import data as data
from tests.integration.distributed.training import pretrained as pretrained
from tests.integration.distributed.two_ranks import (
    run_two_ranks,
)

pytestmark = pytest.mark.skipif(
    default_device().type == "cuda" and torch.cuda.device_count() < 2,
    reason="NCCL training tests require at least two GPUs",
)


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
    rank: int, config: dict, path: Path, mode: str, branch: str | None = None
) -> dict:
    source = TrainingSource.load(**{f"{mode}_model": str(path)})
    trainer = _trainer(config, source, branch)
    initial = _state(trainer)
    embeddings = _type_embeddings(trainer) if len(trainer.tasks) > 1 else None
    start_step = trainer.start_step
    lr = float(trainer.learning_rate)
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


@pytest.mark.parametrize("branch", [None, "RANDOM"], ids=["inherit", "random"])
def test_ddp_finetune(
    data: tuple[str, str], pretrained: tuple[Path, dict], branch: str | None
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
