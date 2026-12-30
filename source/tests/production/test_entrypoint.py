# SPDX-License-Identifier: LGPL-3.0-or-later
import json
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.main import (
    main,
)
from deepmd.model.checkpoint import (
    restore_checkpoint,
)
from deepmd.model.records import (
    load_model_state,
)
from deepmd.train.commands import (
    _training_process_group,
    resolve_training,
    train,
    update_neighbor_stat,
)

from ..common.stat_file import (
    energy_model_params,
)
from .data_files import (
    WATER_SINGLE,
)


@pytest.mark.parametrize("args", [["--init-frz-model", "model.pte"], ["--force-load"]])
def test_unsupported_training_options_fail_before_reading_input(
    args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        main(["train", "missing.json", *args])
    assert error.value.code == 2
    assert args[0] in capsys.readouterr().err


def test_training_source_options_precede_file_access() -> None:
    with pytest.raises(ValueError, match="Choose only one"):
        train("missing.json", init_model="init", restart="restart")
    with pytest.raises(ValueError, match="--task requires"):
        train("missing.json", model_branch="water")
    with pytest.raises(ValueError, match="--use-pretrain-script requires"):
        train("missing.json", use_pretrain_script=True)


def test_train_and_resume_from_prefix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The resolved input and checkpoint preserve the selected neighborhood."""
    monkeypatch.chdir(tmp_path)
    model = energy_model_params()
    model["descriptor"]["sel"] = "auto"
    model["fitting_net"] = {"type": "ener", "neuron": [8]}
    config = {
        "model": model,
        "learning_rate": {"start_lr": 1e-3, "stop_lr": 1e-6, "decay_steps": 50},
        "loss": {"type": "ener"},
        "training": {
            "training_data": {"systems": [WATER_SINGLE], "batch_size": 1},
            "numb_steps": 1,
            "save_freq": 1,
            "enable_compile": False,
            "seed": 4,
        },
    }
    Path("input.json").write_text(json.dumps(config))
    main(["train", "input.json", "-o", "resolved.json"])
    resolved = json.loads(Path("resolved.json").read_text())
    first = restore_checkpoint(load_model_state("model.ckpt-1.pt"))
    selection = resolved["model"]["descriptor"]["sel"]
    assert (
        isinstance(selection, list) and selection == first.params["descriptor"]["sel"]
    )
    minimum = first.model.get_min_nbor_dist()
    assert minimum is not None and minimum > 0

    # A restart reads the saved definition even if the named preset is absent.
    resolved["model"] = {"preset": "archived-model"}
    resolved["training"]["numb_steps"] = 2
    Path("resume.json").write_text(json.dumps(resolved))
    main(["train", "resume.json", "--restart", "model.ckpt-1", "--skip-neighbor-stat"])
    resumed = restore_checkpoint(load_model_state("model.ckpt-2.pt"))
    assert resumed.params == first.params
    assert resumed.model.get_min_nbor_dist() == minimum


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


@pytest.mark.parametrize("model_type", [None, "standard", "ener"])
def test_dpa4c_statistics_use_selected_device(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_type: str | None,
) -> None:
    import torch

    from deepmd.dpmodel.neighbor.neighbor_stat import (
        NeighborStatOP,
    )
    from deepmd.execution.runtime.env import (
        DEVICE,
    )

    from ..common.test_neighbor_stat_batching import (
        make_data,
        reference_stat,
    )

    data = make_data(tmp_path / "system")
    expected = reference_stat(data, 1e-6, True)[0]
    monkeypatch.setenv("DP_NEIGHBOR_STAT_BATCH_SIZE", "3")
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", "1000000")
    config = {
        "model": {
            "descriptor": {"type": "dpa4c", "rcut": 6.0},
            "type_map": ["A", "B"],
            "fitting_net": {"type": "ener"},
        },
        "training": {
            "training_data": {"systems": [str(tmp_path / "system")], "batch_size": 1}
        },
    }
    if model_type is not None:
        config["model"]["type"] = model_type
    original_config = deepcopy(config)

    evaluate = NeighborStatOP.call
    sizes = []

    def record(
        op: NeighborStatOP,
        coord: torch.Tensor,
        atype: torch.Tensor,
        cell: torch.Tensor | None,
        nbuff: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert isinstance(coord, torch.Tensor) and coord.device == DEVICE
        assert nbuff is not None and nbuff.device == coord.device
        sizes.append(coord.shape[0])
        return evaluate(op, coord, atype, cell, nbuff)

    monkeypatch.setattr(NeighborStatOP, "call", record)
    updated, minimum = update_neighbor_stat(config)
    assert updated == original_config
    assert minimum["Default"] == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert sum(sizes) == 17 and max(sizes) <= 3


def test_multitask_neighbor_statistics_keep_each_result(tmp_path: Path) -> None:
    """Full and bounded neighborhoods use statistics from their own systems."""
    distances = {"full": 0.125, "bounded": 0.75}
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

    config = {
        "model": {
            "model_dict": {
                "full": {
                    "type_map": ["H"],
                    "descriptor": {"type": "dpa4c", "rcut": 2.0},
                },
                "bounded": {
                    "type_map": ["H"],
                    "descriptor": {"type": "se_e2_a", "rcut": 2.0, "sel": "auto"},
                },
            }
        },
        "training": {"data_dict": data},
    }
    original = deepcopy(config)
    result, measured = update_neighbor_stat(config)
    assert config == original
    assert measured == pytest.approx(distances)
    models = result["model"]["model_dict"]
    assert "sel" not in models["full"]["descriptor"]
    assert models["bounded"]["descriptor"]["sel"] == [4]
