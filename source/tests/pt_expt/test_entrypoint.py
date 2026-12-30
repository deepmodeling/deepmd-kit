# SPDX-License-Identifier: LGPL-3.0-or-later
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.dpmodel.train import (
    TrainEntrypointOptions,
)
from deepmd.main import (
    main,
)
from deepmd.pt_expt.entrypoints.main import (
    PTExptTrainEntrypoint,
)


@pytest.mark.parametrize("args", [["--init-frz-model", "model.pte"], ["--force-load"]])
def test_unsupported_training_options_fail_before_reading_input(
    args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        main(["train", "missing.json", *args])
    assert error.value.code == 2
    assert args[0] in capsys.readouterr().err


def test_pt_expt_train_entrypoint_normalizes_checkpoint_prefixes() -> None:
    options = TrainEntrypointOptions(
        input_file="input.json",
        init_model="init",
        restart="restart.pte",
        finetune="pretrain.pt2",
    )

    prepared = PTExptTrainEntrypoint().prepare_options(options)

    assert prepared.init_model == "init.pt"
    assert prepared.restart == "restart.pte"
    assert prepared.finetune == "pretrain.pt2"


@pytest.mark.parametrize("initialized", [False, True])
def test_pt_expt_entrypoint_process_group_ownership(
    monkeypatch: pytest.MonkeyPatch, initialized: bool
) -> None:
    import torch.distributed as dist

    state = {"initialized": initialized}
    calls: list[str] = []
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: state["initialized"])

    def init_process_group(*args: object, **kwargs: object) -> None:
        calls.append("init")
        state["initialized"] = True

    def destroy_process_group() -> None:
        calls.append("destroy")
        state["initialized"] = False

    monkeypatch.setattr(dist, "init_process_group", init_process_group)
    monkeypatch.setattr(dist, "destroy_process_group", destroy_process_group)

    entrypoint = PTExptTrainEntrypoint()
    options = TrainEntrypointOptions(input_file="input.json")
    entrypoint.setup_run(options, {})
    entrypoint.teardown_run(options, {})
    entrypoint.teardown_run(options, {})

    assert calls == ([] if initialized else ["init", "destroy"])


def test_pt_expt_entrypoint_rejects_random_model_key() -> None:
    entrypoint = PTExptTrainEntrypoint()

    with pytest.raises(ValueError, match="RANDOM"):
        entrypoint.preprocess_config(
            {"model": {"model_dict": {"RANDOM": {"type_map": ["O", "H"]}}}},
            TrainEntrypointOptions(input_file="input.json"),
        )


@pytest.mark.parametrize("model_type", [None, "standard", "ener"])
def test_dpa4c_statistics_use_selected_device(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_type: str | None,
) -> None:
    from deepmd.dpmodel.neighbor.neighbor_stat import NeighborStat as NPStat
    from deepmd.pt_expt.neighbor.statistics import NeighborStat as TorchStat
    from deepmd.pt_expt.runtime.env import (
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

    def forbidden(*args, **kwargs):
        raise AssertionError("DPA4C entered the NumPy statistics path")

    monkeypatch.setattr(NPStat, "iterator", forbidden)
    original_op = TorchStat.__init__
    devices, sizes = [], []

    def instrument(self, *args, **kwargs):
        original_op(self, *args, **kwargs)
        op = self.op

        def record(coord, atype, cell, nbuff):
            devices.append(coord.device)
            sizes.append(coord.shape[0])
            assert nbuff is not None and nbuff.device == coord.device
            return op(coord, atype, cell, nbuff)

        self.op = record

    monkeypatch.setattr(TorchStat, "__init__", instrument)
    updated, minimum = PTExptTrainEntrypoint().update_neighbor_stat(
        config,
        TrainEntrypointOptions(input_file="input.json"),
        multi_task=False,
    )
    assert updated == original_config
    assert minimum == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert devices and all(device == DEVICE for device in devices)
    assert sum(sizes) == 17 and max(sizes) <= 3


def test_multitask_neighbor_statistics_keep_each_result(tmp_path: Path) -> None:
    """Graph and dense tasks measure their own systems without changing the input."""
    distances = {"graph": 0.125, "dense": 0.75}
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
                "graph": {
                    "type_map": ["H"],
                    "descriptor": {"type": "dpa4c", "rcut": 2.0},
                },
                "dense": {
                    "type_map": ["H"],
                    "descriptor": {"type": "se_e2_a", "rcut": 2.0, "sel": "auto"},
                },
            }
        },
        "training": {"data_dict": data},
    }
    original = deepcopy(config)
    result, measured = PTExptTrainEntrypoint().update_neighbor_stat(
        config,
        TrainEntrypointOptions(input_file="input.json"),
        multi_task=True,
    )
    assert config == original
    assert measured == pytest.approx(distances)
    models = result["model"]["model_dict"]
    assert "sel" not in models["graph"]["descriptor"]
    assert models["dense"]["descriptor"]["sel"] == [4]
