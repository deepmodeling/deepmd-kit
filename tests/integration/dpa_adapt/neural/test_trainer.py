# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training inputs, physical frame alignment and identity of published outputs."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt import (
    DPATrainer,
    MFTFineTuner,
    NeuralModel,
)
from dpa_adapt.data.errors import (
    DPADataError,
)
from tests.integration.dpa_adapt.fixtures.pretrained import pretrained as pretrained
from tests.integration.dpa_adapt.fixtures.pretrained import systems_npy as systems_npy


@pytest.mark.cpu_ci
def test_training_requirements(tmp_path: Path) -> None:
    systems = {"train_systems": "train", "valid_systems": "valid"}
    with pytest.raises(ValueError, match="train_systems"):
        DPATrainer(valid_systems="valid", type_map=["O"]).fit()
    with pytest.raises(ValueError, match="type_map"):
        DPATrainer(**systems).fit()
    with pytest.raises(
        ValueError, match=r"pretrained checkpoint.*freeze_backbone=False"
    ):
        DPATrainer(**systems, type_map=["O"], freeze_backbone=True).fit()
    with pytest.raises(ValueError, match="not found"):
        DPATrainer(**systems, pretrained=str(tmp_path / "absent.pt")).fit()
    for width in (-1, "3", True):
        with pytest.raises(ValueError, match="fparam_dim must be a non-negative"):
            DPATrainer(**systems, type_map=["O"], fparam_dim=width)
    with pytest.raises(ValueError, match="task_dim"):
        DPATrainer(**systems, type_map=["O"], task_dim=True)


@pytest.mark.cpu_ci
def test_scratch_config(systems_npy: list[str], tmp_path: Path) -> None:
    trainer = DPATrainer(
        train_systems=str(tmp_path / "system_*"),
        valid_systems=systems_npy,
        type_map=["O", "H"],
        fitting_net_params={"dim_case_embd": 99, "n_neuron": [32]},
        seed=12345,
        output_dir=str(tmp_path / "out"),
    )
    config, _ = trainer._build_config()
    training = config["training"]
    assert training["training_data"]["systems"] == systems_npy
    assert training["validation_data"]["systems"] == systems_npy
    descriptor = config["model"]["descriptor"]
    fitting = config["model"]["fitting_net"]
    assert training["numb_steps"] == 100_000
    assert fitting["property_name"] == "homo"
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


@pytest.mark.cpu_ci
def test_selection_batch_rules_and_nested_systems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate batch rules and preserve nested parent/child order without rediscovery."""
    from deepmd.data.reading import paths as data_paths
    from dpa_adapt.neural.training import (
        training_selection,
    )
    from tests.integration.dpa_adapt.fixtures.systems import (
        write_system,
    )

    parent = write_system(tmp_path / "nested", nframes=2)
    child = write_system(parent / "child", nframes=2)

    bad = DPATrainer(
        train_systems=str(parent),
        valid_systems=str(parent),
        type_map=["H", "O"],
        batch_size=0,
    )
    with pytest.raises(ValueError, match="positive integer"):
        bad._build_config()
    bad.batch_size = "unknown:4"
    with pytest.raises(ValueError, match="Unknown batch_size rule"):
        bad._build_config()

    selection = training_selection(str(parent), "training_data")
    assert selection.systems == [str(child), str(parent)]

    def fail_expand(*args: object, **kwargs: object) -> list[str]:
        raise AssertionError("Pre-built DataSelection must not re-discover systems.")

    monkeypatch.setattr(data_paths, "expand_sys_str", fail_expand)
    trainer = DPATrainer(
        train_systems=selection,
        valid_systems=selection,
        type_map=["H", "O"],
        batch_size=2,
    )
    config, selected = trainer._build_config()
    assert config["training"]["training_data"] == {
        "systems": [str(parent)],
        "batch_size": 2,
    }
    assert selected["training_data"] == [str(child), str(parent)]
    assert selected["validation_data"] == [str(child), str(parent)]


@pytest.mark.cpu_ci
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
    config, _ = trainer._build_config()
    assert config["model"]["fitting_net"]["numb_fparam"] == 2


@pytest.mark.cpu_ci
def test_conditions_across_npy_sources(tmp_path: Path) -> None:
    """Expand a glob across systems while retaining a literal validation path."""
    from tests.integration.dpa_adapt.fixtures.systems import (
        write_system,
    )

    # A sibling file cannot change the meaning of a directory pattern.
    (tmp_path / "samples").touch()
    first = write_system(tmp_path / "samples#0", fparam=np.ones((3, 1)))
    second = write_system(tmp_path / "samples#1", nframes=2)
    valid = write_system(tmp_path / "valid[0]", fparam=np.zeros((3, 1)))
    trainer = DPATrainer(
        train_systems=str(tmp_path / "samples#[01]"),
        valid_systems=[valid],
        type_map=["H", "O"],
        fparam_dim=1,
    )
    with pytest.raises(
        DPADataError, match=r"samples#1/set\.000/fparam\.npy is missing"
    ):
        trainer._build_config()

    np.save(second / "set.000/fparam.npy", np.zeros((2, 1)))
    _, selected = trainer._build_config()
    assert selected["training_data"] == [str(first), str(second)]
    assert selected["validation_data"] == [str(valid)]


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


def test_training_result_identity(
    pretrained: str,
    systems_npy: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind the actual returned file, even when planned paths and tasks differ."""
    from dataclasses import (
        replace,
    )

    from deepmd import (
        train,
    )

    directory = tmp_path / "run"
    trainer = DPATrainer(
        pretrained=pretrained,
        init_branch="source",
        freeze_backbone=True,
        property_name="gap",
        train_systems=systems_npy[0],
        valid_systems=systems_npy[1],
        fitting_net_params={"neuron": [4], "precision": "float64"},
        max_steps=1,
        save_freq=0,
        batch_size=1,
        output_dir=str(directory),
    )
    run = train.run
    resolve = train.resolve

    def publish_elsewhere(config: dict, **kwargs: object) -> train.ResolvedTraining:
        config["training"]["save_ckpt"] = str(directory / "online")
        return resolve(config, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(train, "resolve", publish_elsewhere)
        trained = trainer.fit()
    assert trained.checkpoint.path == directory / "online-1.pt"
    assert trained.task is None
    record = directory / "result.json"
    saved = record.read_bytes()
    published = train.TrainingResult(1, 1, trained.checkpoint, (None,))
    for result, error, message in (
        (replace(published, final_checkpoint=None), RuntimeError, "no new checkpoint"),
        (replace(published, tasks=("Default",)), ValueError, "training tasks"),
    ):
        monkeypatch.setattr(train, "run", lambda *a, result=result, **k: result)
        with pytest.raises(error, match=message):
            trainer.fit()
        assert record.read_bytes() == saved

    # The same step and task in a second fit can carry different weights.
    trainer.output_dir = str(tmp_path / "other")
    trainer.seed += 1
    monkeypatch.setattr(train, "run", run)
    other = trainer.fit()
    other.checkpoint.path.replace(trained.checkpoint.path)
    monkeypatch.setattr(train, "run", lambda *a, **k: published)
    with pytest.raises(ValueError, match="contents changed"):
        trainer.fit()
    for bound in (trained, NeuralModel.load(directory)):
        with pytest.raises(ValueError, match="contents changed"):
            bound.predict(systems_npy)
    assert record.read_bytes() == saved
