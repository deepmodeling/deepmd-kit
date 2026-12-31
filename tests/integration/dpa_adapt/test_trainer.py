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
from dpa_adapt.evaluation import (
    NeuralTask,
    _ReadoutTester,
    regression_scores,
)


def test_training_requirements(tmp_path: Path) -> None:
    systems = {"train_systems": "train", "valid_systems": "valid"}
    with pytest.raises(ValueError, match="train_systems"):
        DPATrainer(valid_systems="valid", type_map=["O"])
    with pytest.raises(ValueError, match="type_map"):
        DPATrainer(**systems)
    with pytest.raises(
        ValueError, match=r"pretrained checkpoint.*freeze_backbone=False"
    ):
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


def test_invalid_checkpoint(tmp_path: Path, systems_npy: list[str]) -> None:
    path = tmp_path / "model.ckpt-100.pt"
    path.touch()
    trainer = DPATrainer(
        train_systems=systems_npy,
        valid_systems=systems_npy,
        type_map=["H", "O"],
        max_steps=50,
        output_dir=str(tmp_path),
    )
    with pytest.raises(EOFError):
        trainer.fit()
    assert path.read_bytes() == b""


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


def test_trainer_evaluate_streams_without_concatenation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Summary evaluation streams unequal chunks, deduplicates systems and preserves R2."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from tests.cases.models.dpa3 import (
        deployment_config,
    )
    from tests.cases.training.checkpoints import (
        _save_pt_checkpoint,
    )

    from .systems import (
        write_system,
    )

    # The target architecture is identical for these two different backbones.
    params = {name: deployment_config() for name in ("first", "second")}
    params["first"]["model_branch_alias"] = ["source"]
    params["second"]["descriptor"]["seed"] = 2
    models = {name: get_model(config) for name, config in params.items()}
    pretrained = str(tmp_path / "source.pt")
    _save_pt_checkpoint(models, {"model_dict": params}, pretrained)
    # A 4-atom budget splits the 2-atom systems into unequal 2-frame and 1-frame chunks.
    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "4")
    # Large constant offset tests numerical stability of streaming variance for R2.
    offset = 1e9
    labels_a = offset + np.array([[1.0, 2.0], [3.0, 6.0], [5.0, 8.0]])
    labels_b = offset + np.array([[2.0, 4.0], [4.0, 10.0]])
    sys_a = str(write_system(tmp_path / "sys_a", nframes=3, levels=labels_a))
    sys_b = str(write_system(tmp_path / "sys_b", nframes=2, levels=labels_b))

    trainer = DPATrainer(
        pretrained=pretrained,
        init_branch="source",
        freeze_backbone=True,
        property_name="levels",
        task_dim=2,
        train_systems=sys_a,
        valid_systems=sys_b,
        fitting_net_params={"neuron": [4], "precision": "float64"},
        max_steps=1,
        batch_size=1,
        output_dir=str(tmp_path / "out"),
    )
    ckpt = trainer.fit()
    original = Path(ckpt).read_bytes()
    # Checkpoint identity is independent of the editable input script.
    Path(ckpt).with_name("input.json").unlink()
    trainer.type_map = None
    trainer.init_branch = "first"
    assert trainer.fit() == ckpt
    assert trainer.type_map == ["O", "H"]
    for field, value in (("learning_rate", 1e-6), ("loss_function", "smooth_mae")):
        saved = getattr(trainer, field)
        setattr(trainer, field, value)
        with pytest.raises(ValueError, match="fresh output_dir"):
            trainer.fit()
        setattr(trainer, field, saved)
    trainer.init_branch = "second"
    with pytest.raises(ValueError, match="fresh output_dir"):
        trainer.fit()
    trainer.init_branch = "first"
    trainer.property_name = "other"
    with pytest.raises(ValueError, match="fresh output_dir"):
        trainer.fit()
    trainer.property_name = "levels"
    trainer.valid_systems = sys_a
    with pytest.raises(ValueError, match="fresh output_dir"):
        trainer.fit()
    assert Path(ckpt).read_bytes() == original

    # Deduplication keeps first occurrence: sys_b (2 frames) then sys_a (3 frames).
    order = [sys_b, sys_a, sys_b]
    task = NeuralTask(ckpt)
    full = task.evaluate(order)
    assert full.n_frames == 5
    assert full.n_systems == 2
    expected_labels = np.vstack((labels_b, labels_a))
    np.testing.assert_array_equal(full.labels, expected_labels)
    assert full.predictions.shape == expected_labels.shape

    evaluate_chunk = _ReadoutTester.evaluate_chunk

    def check_summary(tester: _ReadoutTester, *args: object, **kwargs: object) -> dict:
        totals = evaluate_chunk(tester, *args, **kwargs)
        assert not tester.predictions and not tester.labels
        return totals

    monkeypatch.setattr(_ReadoutTester, "evaluate_chunk", check_summary)
    trainer_metrics = trainer.evaluate(order)
    streamed = task.evaluate(order, include_arrays=False)

    diff = full.predictions - expected_labels
    expected_mae = float(np.mean(np.abs(diff)))
    expected_rmse = float(np.sqrt(np.mean(diff**2)))
    expected_r2 = 1 - np.mean(diff**2) / np.var(expected_labels - offset)

    assert set(trainer_metrics) == {"mae", "rmse", "n_frames", "n_systems"}
    assert trainer_metrics["mae"] == pytest.approx(expected_mae)
    assert trainer_metrics["rmse"] == pytest.approx(expected_rmse)
    assert trainer_metrics["n_frames"] == 5
    assert trainer_metrics["n_systems"] == 2

    assert set(streamed) == {"mae", "rmse", "r2", "n_frames", "n_systems"}
    assert streamed.mae == pytest.approx(expected_mae)
    assert streamed.rmse == pytest.approx(expected_rmse)
    assert streamed.r2 == pytest.approx(expected_r2, rel=1e-12, abs=1e-12)


def test_summary_variance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-binary constant has zero variance for every evaluation chunk size."""
    from .systems import (
        write_system,
    )

    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "4")
    const = np.full(3, 0.1)
    system = write_system(tmp_path / "const", levels=const)
    assert np.isnan(regression_scores(np.zeros(3), const)[2])
    tester = _ReadoutTester(
        predict=lambda coord, box, types, output: {output: np.zeros(len(coord))},
        label="levels",
        width=1,
        include_r2=True,
    )
    tester.evaluate(str(system))
    assert tester.n_frames == 3
    assert np.isnan(tester.variance.score())
    assert not tester.labels and not tester.predictions
