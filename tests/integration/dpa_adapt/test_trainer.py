# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training inputs, physical frame alignment and reuse of numbered outputs."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt import (
    DPATrainer,
    MFTFineTuner,
)
from dpa_adapt.data.errors import (
    DPADataError,
)


def test_training_requirements(tmp_path: Path) -> None:
    systems = {"train_systems": "train", "valid_systems": "valid"}
    with pytest.raises(ValueError, match="train_systems"):
        DPATrainer(valid_systems="valid", type_map=["O"])
    with pytest.raises(ValueError, match="type_map"):
        DPATrainer(**systems)
    with pytest.raises(ValueError, match="LP requires"):
        DPATrainer(**systems, type_map=["O"], freeze_backbone=True)
    with pytest.raises(ValueError, match="not found"):
        DPATrainer(**systems, pretrained=str(tmp_path / "absent.pt"))
    for width in (-1, "3"):
        with pytest.raises(ValueError, match="fparam_dim must be a non-negative"):
            DPATrainer(**systems, type_map=["O"], fparam_dim=width)


def test_scratch_config(systems_npy: list[str], tmp_path: Path) -> None:
    trainer = DPATrainer(
        train_systems=str(tmp_path / "system_*"),
        valid_systems=systems_npy,
        type_map=["O", "H"],
        fitting_net_params={"dim_case_embd": 99, "n_neuron": [32]},
        seed=12345,
        output_dir=str(tmp_path / "out"),
    )
    config = trainer._build_config()
    training = config["training"]
    assert training["training_data"]["systems"] == systems_npy
    assert training["validation_data"]["systems"] == systems_npy
    descriptor = config["model"]["descriptor"]
    fitting = config["model"]["fitting_net"]
    assert descriptor["seed"] == fitting["seed"] == training["seed"] == 12345
    assert "seed" not in config
    assert descriptor["activation_function"] == "silut:3.0"
    assert descriptor["repflow"]["fix_stat_std"] == 0.3
    assert fitting["dim_case_embd"] == 99
    assert fitting["neuron"] == [32]
    assert "n_neuron" not in fitting
    assert "numb_fparam" not in fitting

    trainer.train_systems = "missing/*"
    with pytest.raises(ValueError, match="0 systems"):
        trainer._build_config()


def test_existing_checkpoint(tmp_path: Path) -> None:
    for step in (9, 100):
        (tmp_path / f"model.ckpt-{step}.pt").touch()
    trainer = DPATrainer(
        train_systems="unused",
        valid_systems="unused",
        type_map=["H", "O"],
        max_steps=50,
        output_dir=str(tmp_path),
    )
    assert trainer.fit() == str(tmp_path / "model.ckpt-100.pt")


def test_conditions_per_set(systems_npy: list[str]) -> None:
    """Reject malformed conditions even in a later set of the validation systems."""
    first, second = (Path(path) / "set.000" for path in systems_npy)
    np.save(first / "fparam.npy", np.zeros((2, 2)))
    np.save(second / "fparam.npy", np.zeros((1, 2)))
    last = second.with_name("set.001")
    last.mkdir()
    np.save(last / "coord.npy", np.zeros((3, 6)))
    trainer = DPATrainer(
        train_systems=systems_npy[0],
        valid_systems=systems_npy,
        type_map=["O", "H"],
        fparam_dim=2,
    )
    with pytest.raises(DPADataError, match="is missing"):
        trainer._build_config()
    for shape, message in [((3,), "2-D"), ((3, 1), "has shape"), ((4, 2), "rows")]:
        np.save(last / "fparam.npy", np.zeros(shape))
        with pytest.raises(DPADataError, match=message):
            trainer._build_config()
    np.save(last / "fparam.npy", np.zeros((3, 2)))
    assert trainer._build_config()["model"]["fitting_net"]["numb_fparam"] == 2


def test_joint_conditions(pretrained: str, systems_npy: list[str]) -> None:
    tuner = MFTFineTuner("model.pt", property_name="gap", fparam_dim=3)
    with pytest.raises(DPADataError, match="is missing"):
        tuner.fit(train_data=systems_npy, aux_data=systems_npy)

    data = Path(systems_npy[0]) / "set.000"
    np.save(data / "fparam.npy", np.zeros((2, 2)))
    energy = MFTFineTuner(
        pretrained, aux_branch="source", downstream_task_type="ener", fparam_dim=2
    )
    with pytest.raises(ValueError, match=r"numb_fparam=0.*fparam_dim=2"):
        energy.fit(systems_npy[0], systems_npy[1])
