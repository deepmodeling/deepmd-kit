# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import logging
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest

from deepmd.checkpoint import (
    read,
)
from deepmd.cli.main import (
    main,
)
from deepmd.train import (
    resolve,
    run,
)
from deepmd.train.prepare.initialization import (
    prepare_task_configs,
)
from deepmd.train.session.parallel import (
    _training_process_group,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.data.paths import (
    WATER_VALIDATION,
)
from tests.cases.model_inputs.se_a import (
    energy_model_params,
)
from tests.cases.sources.neighbor_batches import (
    write_neighbor_batches,
)
from tests.cases.sources.npy import (
    write_system,
)


@pytest.mark.parametrize("args", [["--init-frz-model", "model.pt2"], ["--force-load"]])
def test_unsupported_training_options_fail_before_reading_input(
    args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        main(["train", "missing.json", *args])
    assert error.value.code == 2
    assert args[0] in capsys.readouterr().err


def test_training_source_options_precede_file_access() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        run("missing.json", init_model="init", restart="restart")
    with pytest.raises(ValueError, match="--task requires"):
        run("missing.json", source_task="water")
    with pytest.raises(ValueError, match="--task requires a nonempty"):
        main(["train", "missing.json", "--finetune", "source.pt", "--task", ""])
    with pytest.raises(ValueError, match="--task requires"):
        resolve_training({}, source_task="water")
    with pytest.raises(ValueError, match="--use-pretrain-script requires"):
        run("missing.json", use_pretrain_script=True)
    with pytest.raises(ValueError, match="--use-pretrain-script requires"):
        resolve_training({}, use_pretrain_script=True)


def test_train_and_resume_from_prefix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The resolved input and checkpoint preserve the selected neighborhood."""
    monkeypatch.chdir(tmp_path)
    source = Path(WATER_VALIDATION)
    frame = {
        key: np.load(source / "set.000" / f"{key}.npy")[:1]
        for key in ("box", "coord", "energy", "force")
    }
    system = write_system(
        tmp_path / "water",
        np.loadtxt(source / "type.raw", dtype=np.int64),
        [frame],
        type_map=(source / "type_map.raw").read_text().split(),
    )
    model = energy_model_params()
    model["descriptor"]["sel"] = "auto"
    model["fitting_net"] = {"type": "ener", "neuron": [8]}
    config = {
        "model": model,
        "learning_rate": {"start_lr": 1e-3, "stop_lr": 1e-6, "decay_steps": 50},
        "loss": {"type": "ener"},
        "training": {
            "training_data": {"systems": [system], "batch_size": 1},
            "numb_steps": 1,
            "save_freq": 1,
            "enable_compile": False,
            "seed": 4,
        },
    }
    Path("input.json").write_text(json.dumps(config))
    main(["train", "input.json", "-o", "resolved.json"])
    resolved = json.loads(Path("resolved.json").read_text())
    first = read("model.ckpt-1.pt")
    selection = resolved["model"]["descriptor"]["sel"]
    assert (
        isinstance(selection, list)
        and selection == first.definition["descriptor"]["sel"]
    )
    minimum = first.restore().get_min_nbor_dist()
    assert minimum is not None and minimum > 0

    # An unnamed model and a named task called Default use different EMA keys.
    named = {
        "model": {"model_dict": {"Default": config["model"]}},
        "loss_dict": {"Default": config["loss"]},
        "learning_rate": config["learning_rate"],
        "training": {
            "numb_steps": 2,
            "data_dict": {
                "Default": {"training_data": config["training"]["training_data"]}
            },
        },
    }
    Path("named.json").write_text(json.dumps(named))
    with pytest.raises(ValueError, match="model_dict layout"):
        run("named.json", restart="model.ckpt-1")
    for invalid in ({}, {"model": None}, {"model": "water"}):
        Path("missing-model.json").write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="requires a model section"):
            run("missing-model.json", restart="model.ckpt-1")

    # A restart reads the saved definition even if the named preset is absent.
    resolved["model"] = {"preset": "archived-model", "descriptor": {"sel": "auto"}}
    resolved["training"]["numb_steps"] = 2
    Path("resume.json").write_text(json.dumps(resolved))
    main(["train", "resume.json", "--restart", "model.ckpt-1", "--skip-neighbor-stat"])
    resumed = read("model.ckpt-2.pt")
    assert resumed.definition == first.definition
    assert resumed.restore().get_min_nbor_dist() == minimum


def test_training_launch_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The launch directory binds paths while names and shared references survive."""
    from tests.cases.training.restart import (
        _config,
        _write_directory,
    )

    monkeypatch.chdir(tmp_path)
    base = Path("job")
    (base / "inputs").mkdir(parents=True)
    _write_directory(base / "data")
    (base / "atoms.json").write_text(json.dumps({"O": -1.0, "H": -0.1}))
    (base / "omat24").write_text("not a bias table")
    config = _config("data", mode="directory")
    first, second = config["model"]["model_dict"].values()
    config["model"]["shared_dict"] = {"features": first["descriptor"]}
    first.update(descriptor="features", preset_out_bias={"energy": "atoms.json"})
    second.update(descriptor="features", preset_out_bias={"energy": "omat24"})
    training = config["training"]
    training.update(
        numb_steps=1, save_freq=1, save_ckpt="models/net.ckpt", save_dir="numbered"
    )
    group = training["data_dict"]["first"]
    group.update(
        stat_file="cache", training_data=[{"systems": "data", "batch_size": 1}]
    )
    source = base / "inputs" / "input.json"
    text = json.dumps(config)
    source.write_text(text)
    with patch(
        "os.chdir", side_effect=AssertionError("changed the caller's directory")
    ):
        resolved = resolve("inputs/input.json", launch_dir=base)
        assert resolved.systems["first"]["training_data"] == (
            str(base.absolute() / "data"),
        )
        with pytest.raises(ValueError, match="override"):
            run(resolved, restart="missing.pt")
        with pytest.raises(ValueError, match="protected"):
            run(resolved, extra_inputs=["protected"], extra_outputs=["protected"])
        assert not (base / "protected").exists()
        result = run(resolved, output="resolved.json")
        training["numb_steps"] = 2
        original = deepcopy(config)
        resumed = run(config, launch_dir=base, restart="models/net.ckpt")
    assert config == original
    assert source.read_text() == text
    assert list(Path.cwd().iterdir()) == [base.absolute()]
    assert result.final_checkpoint.path == base.absolute() / "numbered/net.ckpt-1.pt"
    assert resumed.final_checkpoint.path == base.absolute() / "numbered/net.ckpt-2.pt"
    assert (base / "lcurve.out").is_file()
    assert (base / "cache").is_dir()
    effective = json.loads((base / "resolved.json").read_text())
    assert effective["training"]["save_ckpt"] == "models/net.ckpt"
    assert (
        effective["training"]["data_dict"]["first"]["training_data"][0]["systems"]
        == "data"
    )
    assert [
        task["descriptor"] for task in effective["model"]["model_dict"].values()
    ] == ["features", "features"]


def test_training_process_group_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the owner releases a process group, including on failure."""
    import torch
    import torch.distributed as dist

    from deepmd.execution.runtime import (
        env,
    )

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("The CPU process group requires Gloo.")
    initialize = dist.init_process_group

    def local_group(*, backend: str) -> None:
        initialize(backend, store=dist.HashStore(), rank=0, world_size=1)

    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(dist, "init_process_group", local_group)
    with (
        pytest.raises(RuntimeError, match="training failed"),
        _training_process_group(),
    ):
        with _training_process_group():
            assert dist.get_world_size() == 1
        assert dist.is_initialized()
        raise RuntimeError("training failed")
    assert not dist.is_initialized()


def test_reserved_model_key() -> None:
    with pytest.raises(ValueError, match="RANDOM"):
        model = {"model_dict": {"RANDOM": {"type_map": ["O", "H"]}}}
        resolve_training({"model": model})


@pytest.mark.parametrize(
    ("preset", "overrides"),
    [
        ("dpa4.5-nano-v20261111", {}),
        ("dpa4.5-nano-v20261111", {"sel": "auto"}),
        ("dpa4.5-nano-v20261111", {"sel": "auto:1.2"}),
        ("dpa4c-nano-v20261111", {}),
    ],
)
def test_full_neighbor_presets_need_no_survey(
    preset: str,
    overrides: dict,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A full neighborhood needs neither a statistics reader nor a measured minimum."""
    config, _ = resolve_training(
        {
            "model": {
                "preset": preset,
                "type_map": ["O", "H"],
                "descriptor": overrides,
            },
            "learning_rate": {"start_lr": 0.001, "decay_steps": 1},
            "loss": {"type": "ener"},
            "training": {
                "training_data": {"systems": [WATER_VALIDATION], "batch_size": 1},
                "numb_steps": 1,
            },
        }
    )
    original = deepcopy(config)
    with (
        caplog.at_level(logging.INFO),
        patch(
            "deepmd.train.sampling.plan.sources.DataSelection.neighbor_data"
        ) as reader,
    ):
        tasks = prepare_task_configs(config, compute_neighbor_stats=True)
    reader.assert_not_called()
    assert "neighbor statistics" not in caplog.text.lower()
    assert config == original
    assert tasks["Default"].min_nbor_dist is None


@pytest.mark.parametrize("model_type", [None, "standard", "ener"])
def test_auto_selection_uses_selected_device(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_type: str | None,
) -> None:
    import torch

    from deepmd.execution.geometry.statistics import (
        NeighborStatOP,
    )
    from deepmd.execution.runtime.env import (
        DEVICE,
    )

    write_neighbor_batches(tmp_path / "system")
    # The shortest pair is in the final frame of the second set.
    expected = 0.03125
    monkeypatch.setenv("DP_NEIGHBOR_STAT_BATCH_SIZE", "3")
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", "1000000")
    config = {
        "model": {
            "descriptor": {"type": "dpa1", "rcut": 1.0, "sel": "auto"},
            "type_map": ["A", "B"],
            "fitting_net": {"type": "ener"},
        },
        "training": {
            "numb_steps": 1,
            "training_data": {"systems": [str(tmp_path / "system")], "batch_size": 1},
        },
        "learning_rate": {"start_lr": 1e-3},
    }
    config, _ = resolve_training(config)
    if model_type is None:
        del config["model"]["type"]
    else:
        config["model"]["type"] = model_type
    with pytest.raises(ValueError, match="--skip-neighbor-stat"):
        prepare_task_configs(config, compute_neighbor_stats=False)

    evaluate = NeighborStatOP.call
    sizes = []

    def record(
        op: NeighborStatOP,
        coord: torch.Tensor,
        atype: torch.Tensor,
        cell: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert isinstance(coord, torch.Tensor) and coord.device == DEVICE
        assert atype.device == coord.device
        assert cell is not None and cell.device == coord.device
        sizes.append(coord.shape[0])
        return evaluate(op, coord, atype, cell)

    monkeypatch.setattr(NeighborStatOP, "call", record)
    tasks = prepare_task_configs(config, compute_neighbor_stats=True)
    assert isinstance(config["model"]["descriptor"]["sel"], int)
    assert tasks["Default"].min_nbor_dist == pytest.approx(
        expected, rel=1e-12, abs=1e-12
    )
    assert sum(sizes) == 17 and max(sizes) <= 3


def test_multitask_neighbor_statistics_keep_each_result(tmp_path: Path) -> None:
    """Only components with finite slots consult their training systems."""
    distances = {"estimate": 0.125, "bounded": 0.75}
    data = {}
    for key, distance in distances.items():
        system = tmp_path / key
        directory = system / "set.000"
        directory.mkdir(parents=True)
        (system / "type.raw").write_text("0 0\n")
        (system / "type_map.raw").write_text("H\n")
        (system / "nopbc").touch()
        np.save(directory / "coord.npy", [[0, 0, 0, distance, 0, 0]])
        data[key] = {"training_data": {"systems": [str(system)], "batch_size": 1}}

    data["full"] = {"training_data": {"systems": ["unopened"], "batch_size": 1}}
    config = {
        "model": {
            "fitting_net": {"type": "ener"},
            "model_dict": {
                "estimate": {
                    "type_map": ["H"],
                    "descriptor": {"type": "dpa1", "rcut": 2.0, "sel": "auto:2"},
                },
                "full": {
                    "type_map": ["H"],
                    "descriptor": {"type": "dpa4c", "rcut": 2.0},
                },
                "bounded": {
                    "type_map": ["H"],
                    "descriptor": {"type": "se_e2_a", "rcut": 2.0, "sel": "auto"},
                },
            },
        },
        "loss_dict": {key: {"type": "ener"} for key in data},
        "training": {"numb_steps": 1, "data_dict": data},
        "learning_rate": {"start_lr": 1e-3},
    }
    config, _ = resolve_training(config)
    tasks = prepare_task_configs(config, compute_neighbor_stats=True)
    assert tasks["full"].min_nbor_dist is None
    for key, distance in distances.items():
        assert tasks[key].min_nbor_dist == pytest.approx(distance)
    models = config["model"]["model_dict"]
    assert models == {key: task.model_params for key, task in tasks.items()}
    assert "sel" not in models["full"]["descriptor"]
    assert models["estimate"]["descriptor"]["sel"] == 4
    assert models["bounded"]["descriptor"]["sel"] == [4]
