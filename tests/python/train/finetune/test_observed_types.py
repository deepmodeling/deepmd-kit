# SPDX-License-Identifier: LGPL-3.0-or-later
"""Element coverage inherited from checkpoints or measured on target data."""

from collections.abc import (
    Sequence,
)
from contextlib import (
    chdir,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.cli.inspection import (
    checkpoint_report,
)
from deepmd.train import (
    run,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.model_inputs.dpa4 import (
    single_block_config,
)
from tests.cases.sources.npy import (
    write_system,
)
from tests.cases.training.config import (
    _make_config,
)
from tests.cases.training.multitask import (
    _make_multitask_config,
)

_ELEMENTS = ("O", "H", "Au")
_WATER_BIAS = {"energy": {"O": -1.0, "H": 0.0}}
_GOLD_BIAS = {"energy": {"O": -1.0, "Au": 0.0}}
_OXYGEN_BIAS = {"energy": {"O": -1.0}}
_ENERGY_ONLY = {
    "start_pref_e": 1.0,
    "limit_pref_e": 1.0,
    "start_pref_f": 0.0,
    "limit_pref_f": 0.0,
}
_DESCRIPTOR = {
    "type": "dpa1",
    "sel": 12,
    "rcut_smth": 0.5,
    "rcut": 3.0,
    "neuron": [4, 8],
    "axis_neuron": 2,
    "attn": 4,
    "attn_layer": 1,
    "seed": 1,
}


def _system(
    path: Path,
    atypes: list[int],
    type_map: Sequence[str] = _ELEMENTS,
    *,
    nframes: int = 2,
) -> str:
    coords = np.array(
        [
            [[a * 1.1 + 0.05 * f, (a % 2) * 0.8, 0.0] for a in range(len(atypes))]
            for f in range(nframes)
        ],
        dtype=np.float64,
    )
    energies = -1.0 - 0.1 * np.arange(nframes)
    system = write_system(
        path,
        np.asarray(atypes, dtype=np.int32),
        [{"coord": coords.reshape(nframes, -1), "energy": energies}],
        type_map=list(type_map),
    )
    (Path(system) / "nopbc").touch()
    return system


def _config(
    system: str,
    type_map: Sequence[str] = _ELEMENTS,
    *,
    preset: dict | None = None,
    observed: list[str] | None = None,
    change_bias_after: bool = False,
) -> dict:
    config = _make_config(system, system, numb_steps=1)
    config["training"].pop("validation_data")
    config["training"]["change_bias_after_training"] = change_bias_after
    config["loss"].update(_ENERGY_ONLY)
    config["model"].update(
        type_map=list(type_map),
        descriptor=deepcopy(_DESCRIPTOR),
        fitting_net={"neuron": [8], "seed": 1},
        data_stat_nbatch=2,
    )
    if preset is not None:
        config["model"]["preset_out_bias"] = deepcopy(preset)
    if observed is not None:
        config["model"]["info"] = {"observed_type": list(observed)}
    return config


def _train(
    workdir: Path,
    config: dict,
    source: TrainingSource | None = None,
    *,
    source_task: str | None = None,
) -> tuple[Path, dict]:
    workdir.mkdir()
    with chdir(workdir):
        resolved, bindings = resolve_training(config, source, source_task=source_task)
        trainer = Trainer(resolved, bindings, compute_neighbor_stats=False)
        trainer.run()
        params = trainer.wrapper.state_dict()["_extra_state"]["model_params"]
    return workdir / "model.ckpt.pt", params


@pytest.fixture(scope="module")
def water_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The type table contains gold. Only hydrogen and oxygen occur in training."""
    root = tmp_path_factory.mktemp("source")
    water = _system(root / "water", [0, 1, 1])
    path, _ = _train(root / "model", _config(water, preset=_WATER_BIAS))
    return path


@pytest.mark.parametrize(
    "mode,expected", [("init_model", ["H", "O"]), ("finetune_model", ["O", "Au"])]
)
def test_transferred_elements(
    tmp_path: Path, water_checkpoint: Path, mode: str, expected: list[str]
) -> None:
    """Initialization inherits coverage and calibrated transfer measures the target."""
    gold = _system(tmp_path / "gold", [0, 2])
    calibrate = mode == "finetune_model"
    target, params = _train(
        tmp_path / "transfer",
        _config(gold, preset=_GOLD_BIAS if calibrate else None),
        TrainingSource.load(**{mode: str(water_checkpoint)}),
    )
    assert params["info"]["observed_type"] == expected
    report = checkpoint_report(str(target), {"observed-type", "model-branch"}, None)
    task = report["tasks"]["Default"]
    assert task["observed-type"] == expected
    assert task["model-branch"]["info"]["observed_type"] == expected

    water = _system(tmp_path / "water", [0, 1, 1])
    _, override = _train(
        tmp_path / "override",
        _config(water, observed=["O", "Au"], preset=_WATER_BIAS if calibrate else None),
        TrainingSource.load(**{mode: str(water_checkpoint)}),
    )
    assert override["info"]["observed_type"] == ["O", "Au"]


def test_restart_cannot_introduce_a_preset(tmp_path: Path) -> None:
    """An empty output table disables a fit, while an empty outer mapping does not."""
    water = _system(tmp_path / "water", [0, 1, 1])
    cfg = _config(water)
    original = run(cfg, launch_dir=tmp_path, skip_neighbor_stat=True)
    cfg["training"].update(numb_steps=2, save_dir="resumed")

    def resume() -> int:
        return run(
            cfg,
            launch_dir=tmp_path,
            restart=original.final_checkpoint.path,
            skip_neighbor_stat=True,
        ).updates_applied

    for table in ({}, "unavailable.json"):
        cfg["model"]["preset_out_bias"] = {"energy": table}
        with pytest.raises(ValueError, match="preset_out_bias differs"):
            resume()
    cfg["model"]["preset_out_bias"] = {}
    assert resume() == 2


def test_input_statistics_do_not_consume_energy_bias(tmp_path: Path) -> None:
    """Input moments include silicon even when only water contributes updates."""
    types = ["O", "H", "Si"]
    water = _system(tmp_path / "water", [0, 1, 1], types)
    silicon = _system(tmp_path / "silicon", [0, 2, 2], types)
    cfg = _config(water, types, preset=_WATER_BIAS)
    data = cfg["training"]["training_data"]
    data.update(systems=[water, silicon], sys_probs=[1.0, 0.0])
    cfg["training"]["stat_file"] = str(tmp_path / "cache")
    for mode in ("update", "read"):
        cfg["training"]["stat_file_mode"] = mode
        _, params = _train(tmp_path / mode, cfg)
        assert params["info"]["observed_type"] == ["H", "O", "Si"]

    data["sys_probs"] = [0.0, 1.0]
    with pytest.raises(ValueError, match=r"silicon.*frame [01].*energy.*'Si'"):
        _train(tmp_path / "selected", cfg)


def test_child_preset_uses_the_child_element_order(tmp_path: Path) -> None:
    """A term owns its isolated reference and exclusions in its element order."""
    types = ["O", "H"]
    water = _system(tmp_path / "water", [0, 1, 1], types)
    child = single_block_config(
        type_map=types[::-1], preset_out_bias={"energy": {"H": 0.0}}
    )
    child["fitting_net"]["vacuum_ref"] = True
    cfg = _config(water, types)
    cfg["model"] = {
        "type": "linear_ener",
        "weights": [1.0, 1.0],
        "type_map": types,
        "models": [child, single_block_config(type_map=types)],
        "preset_out_bias": _WATER_BIAS,
    }
    with pytest.raises(ValueError, match=r"models\[0\].*energy.*'O'"):
        _train(tmp_path / "missing", cfg)
    cfg["model"]["weights"][0] = 0.0
    _train(tmp_path / "zero_weight", cfg)
    cfg["model"]["weights"][0] = 1.0
    child["atom_exclude_types"] = [1]
    _train(tmp_path / "excluded", cfg)


def test_preset_coverage_follows_the_training_run(
    tmp_path: Path, water_checkpoint: Path
) -> None:
    """Initialization keeps the reference while restart keeps the active checks."""
    gold = _system(tmp_path / "gold", [0, 2])
    cfg = _config(gold, change_bias_after=True)
    initialized = run(
        cfg,
        launch_dir=tmp_path,
        init_model=water_checkpoint,
        use_pretrain_script=True,
        skip_neighbor_stat=True,
    )
    cfg["training"].update(numb_steps=2, save_dir="resumed")
    resumed = run(
        cfg,
        launch_dir=tmp_path,
        restart=initialized.final_checkpoint.path,
        skip_neighbor_stat=True,
    )
    assert resumed.updates_applied == 2
    cfg["training"].update(reset_data_progress=True, save_dir="original")
    with pytest.raises(ValueError, match=r"preset_out_bias.*elements \['Au'\]"):
        run(cfg, launch_dir=tmp_path, restart=water_checkpoint, skip_neighbor_stat=True)


@pytest.mark.parametrize("table", [{}, {"Au": 0.0}, [None, None, None]])
def test_declared_output_needs_contributing_elements(
    tmp_path: Path, table: dict | list
) -> None:
    water = _system(tmp_path / "water", [0, 1, 1], nframes=1)
    cfg = _config(water, preset={"energy": table})
    with pytest.raises(ValueError, match=r"frame 0.*preset_out_bias.*\['O', 'H'\]"):
        run(cfg, launch_dir=tmp_path, skip_neighbor_stat=True)


def test_init_without_observed_elements(tmp_path: Path, water_checkpoint: Path) -> None:
    """Initialization does not infer missing coverage from the element biases."""
    legacy = tmp_path / "legacy.pt"
    raw = torch.load(water_checkpoint, map_location="cpu", weights_only=True)
    raw["model"]["_extra_state"]["model_params"]["info"].pop("observed_type")
    torch.save(raw, legacy)
    water = _system(tmp_path / "water", [0, 1, 1])
    _, params = _train(
        tmp_path / "init", _config(water), TrainingSource.load(init_model=str(legacy))
    )
    assert "observed_type" not in params.get("info", {})


@pytest.mark.parametrize("mode", ["init_model", "finetune_model"])
def test_bias_requires_physical_elements(
    tmp_path: Path, water_checkpoint: Path, mode: str
) -> None:
    """A declared list cannot remove a measured element from the bias fit."""
    water = _system(tmp_path / "water", [0, 1, 1])
    config = _config(
        water,
        preset=_OXYGEN_BIAS,
        observed=["O"],
        change_bias_after=mode == "init_model",
    )
    with pytest.raises(ValueError, match=r"preset_out_bias.*elements \['H'\]"):
        _train(
            tmp_path / "fit",
            config,
            TrainingSource.load(**{mode: str(water_checkpoint)}),
        )


def test_random_head_measures_elements(tmp_path: Path) -> None:
    water = _system(tmp_path / "water", [0, 1, 1])
    source, _ = _train(
        tmp_path / "declared", _config(water, preset=_WATER_BIAS, observed=["O", "Au"])
    )
    _, params = _train(
        tmp_path / "random",
        _config(water, preset=_WATER_BIAS),
        TrainingSource.load(finetune_model=str(source)),
        source_task="RANDOM",
    )
    assert params["info"]["observed_type"] == ["H", "O"]


def test_new_type_requires_its_own_bias(tmp_path: Path) -> None:
    water = _system(tmp_path / "water", [0, 1, 1], ["O", "H"])
    source, _ = _train(
        tmp_path / "source", _config(water, ["O", "H"], preset=_WATER_BIAS)
    )
    gold = _system(tmp_path / "gold", [0, 2], nframes=1)
    _, params = _train(
        tmp_path / "transfer",
        _config(gold, preset=_GOLD_BIAS),
        TrainingSource.load(finetune_model=str(source)),
    )
    assert params["info"]["observed_type"] == ["O", "Au"]
    with pytest.raises(ValueError, match=r"preset_out_bias.*elements \['Au'\]") as err:
        _train(
            tmp_path / "missing",
            _config(gold, preset=_WATER_BIAS, observed=["H", "O"]),
            TrainingSource.load(finetune_model=str(source)),
        )
    assert f"Rank 0, task 'Default', source 0 ({gold}), frame 0" in str(err.value)


def test_finetune_head_coverage(tmp_path: Path) -> None:
    """Resumed heads retain coverage restricted to the target type map."""
    water = _system(tmp_path / "water", [0, 1, 1])
    gold_oxide = _system(tmp_path / "gold", [0, 2])
    water_two = _system(tmp_path / "water_two", [0, 1, 1], ["O", "H"])
    mt_source = _make_multitask_config(
        deepcopy(_DESCRIPTOR), data_dir=water, numb_steps=1
    )
    mt_source["model"]["shared_dict"]["my_type_map"] = ["O", "H", "Au"]
    for key in ("model_1", "model_2"):
        mt_source["loss_dict"][key].update(_ENERGY_ONLY)
        mt_source["training"]["data_dict"][key].pop("validation_data")
        mt_source["training"]["data_dict"][key].pop("stat_file")
        mt_source["model"]["model_dict"][key]["preset_out_bias"] = deepcopy(_WATER_BIAS)
    mt_source["model"]["model_dict"]["model_2"]["info"] = {"observed_type": ["O", "Au"]}
    mt_ckpt, _ = _train(tmp_path / "source", deepcopy(mt_source))

    for head in mt_source["model"]["model_dict"].values():
        head.pop("preset_out_bias")
        head.pop("info", None)
    mt_ft = deepcopy(mt_source)
    heads = mt_ft["model"]["model_dict"]
    for key, branch, system, bias in (
        ("model_3", "model_2", water, _WATER_BIAS),
        ("model_4", "RANDOM", gold_oxide, _GOLD_BIAS),
    ):
        heads[key] = {
            **deepcopy(heads["model_1"]),
            "finetune_head": branch,
            "preset_out_bias": deepcopy(bias),
        }
        mt_ft["loss_dict"][key] = deepcopy(mt_ft["loss_dict"]["model_1"])
        mt_ft["training"]["data_dict"][key] = {
            "training_data": {"systems": [system], "batch_size": 1}
        }
    mt_ft["training"]["model_prob"] = dict.fromkeys(mt_ft["model"]["model_dict"], 0.25)
    _, mt_params = _train(
        tmp_path / "transfer", mt_ft, TrainingSource.load(finetune_model=str(mt_ckpt))
    )
    assert {
        k: b["info"]["observed_type"] for k, b in mt_params["model_dict"].items()
    } == {
        "model_1": ["H", "O"],
        "model_2": ["O", "Au"],
        "model_3": ["H", "O"],
        "model_4": ["O", "Au"],
    }

    mt_subset = deepcopy(mt_source)
    mt_subset["model"]["shared_dict"]["my_type_map"] = ["O", "H"]
    for key in ("model_1", "model_2"):
        mt_subset["training"]["data_dict"][key] = {
            "training_data": {"systems": [water_two], "batch_size": 1}
        }
    mt_sub_ckpt, mt_sub_params = _train(
        tmp_path / "subset", mt_subset, TrainingSource.load(finetune_model=str(mt_ckpt))
    )
    assert {
        k: b["info"]["observed_type"] for k, b in mt_sub_params["model_dict"].items()
    } == {
        "model_1": ["H", "O"],
        "model_2": ["O"],
    }
    report = checkpoint_report(str(mt_sub_ckpt), {"observed-type"}, "model_2")
    assert report["tasks"] == {"model_2": {"observed-type": ["O"]}}
