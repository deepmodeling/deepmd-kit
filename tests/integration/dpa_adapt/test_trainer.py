# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training inputs, physical frame alignment and reuse of numbered outputs."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt import (
    DPAFineTuner,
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
    from deepmd.data import paths as data_paths
    from dpa_adapt.data.loader import (
        training_selection,
    )

    from .systems import (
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
def test_conditions_in_hdf5_groups(tmp_path: Path) -> None:
    from tests.cases.data.columns import (
        write_system,
    )

    path = tmp_path / "train.h5"
    write_system(path, np.array([0]), [{"coord": np.zeros((2, 3))}], group="samples")
    trainer = DPATrainer(
        train_systems=str(path), valid_systems=str(path), type_map=["O"], fparam_dim=1
    )
    with pytest.raises(DPADataError, match=r"samples/set\.000/fparam\.npy is missing"):
        trainer._build_config()
    group = write_system(
        path,
        np.array([0]),
        [{"coord": np.zeros((2, 3)), "fparam": np.ones((2, 1))}],
        group="valid[0]",
    )
    trainer.train_systems = trainer.valid_systems = group
    _, selected = trainer._build_config()
    assert selected["training_data"] == selected["validation_data"] == [group]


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
    training = tmp_path / "training"
    sys_a = str(write_system(training / "sys_a", nframes=3, levels=labels_a))
    sys_b = str(write_system(tmp_path / "sys_b", nframes=2, levels=labels_b))

    trainer = DPATrainer(
        pretrained=pretrained,
        init_branch="source",
        freeze_backbone=True,
        property_name="levels",
        task_dim=2,
        train_systems=str(training),
        valid_systems=sys_b,
        fitting_net_params={"neuron": [4], "precision": "float64"},
        max_steps=1,
        batch_size=1,
        output_dir=str(tmp_path / "out"),
    )
    ckpt = trainer.fit()
    manifest = Path(ckpt).with_name("manifest_train.txt")
    assert manifest.read_text().splitlines() == [sys_a]
    _check_checkpoint_reuse(trainer, ckpt)
    reopened = DPATrainer(output_dir=trainer.output_dir)
    assert reopened.evaluate(sys_b) == trainer.evaluate(sys_b)
    for field, value in (("intensive", False), ("fparam_dim", 2)):
        with pytest.raises(ValueError, match="requested property"):
            DPATrainer(output_dir=trainer.output_dir, **{field: value}).evaluate(sys_b)

    # The parent and the explicit child select sys_a only once.
    order = [sys_b, str(training), sys_a, sys_b]
    task = NeuralTask(ckpt)
    full = task.evaluate(order)
    assert full.n_frames == 5
    assert full.n_systems == 2
    expected_labels = np.vstack((labels_b, labels_a))
    np.testing.assert_array_equal(full.labels, expected_labels)
    assert full.predictions.shape == expected_labels.shape

    evaluate_chunk = _ReadoutTester.evaluate_chunk
    chunks = []

    def check_summary(
        tester: _ReadoutTester, data: object, test_data: dict, context: object
    ) -> dict:
        chunks.append(len(test_data["levels"]))
        totals = evaluate_chunk(tester, data, test_data, context)
        assert not tester.predictions and not tester.labels
        return totals

    monkeypatch.setattr(_ReadoutTester, "evaluate_chunk", check_summary)
    trainer_metrics = trainer.evaluate(order)
    assert chunks == [2, 2, 1]
    chunks.clear()
    streamed = task.evaluate(order, include_arrays=False)
    assert chunks == [2, 2, 1]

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

    write_system(training / "sys_c", nframes=2, levels=labels_b)
    with pytest.raises(ValueError, match="fresh output_dir"):
        trainer.fit()


def _check_checkpoint_reuse(trainer: DPATrainer, ckpt: str) -> None:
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
    valid = trainer.valid_systems
    trainer.valid_systems = trainer.train_systems
    with pytest.raises(ValueError, match="fresh output_dir"):
        trainer.fit()
    trainer.valid_systems = valid
    assert Path(ckpt).read_bytes() == original


def test_checkpoint_reuse_steps_weights_and_pinned_task(
    pretrained: str, systems_npy: list[str], tmp_path: Path
) -> None:
    """Bind checkpoint reuse to planned steps, completed steps, weights and fitted task."""
    import torch

    from deepmd.execution.checkpoint import (
        read_checkpoint,
    )

    out = tmp_path / "run"
    trainer = DPATrainer(
        pretrained=pretrained,
        init_branch="source",
        freeze_backbone=True,
        property_name="gap",
        train_systems=systems_npy[0],
        valid_systems=systems_npy[1],
        fitting_net_params={"neuron": [4], "precision": "float64"},
        max_steps=2,
        save_freq=1,
        batch_size=1,
        output_dir=str(out),
    )
    ckpt2 = trainer.fit()
    assert ckpt2 == str(out / "model.ckpt-2.pt")
    ckpt1 = out / "model.ckpt-1.pt"
    assert ckpt1.is_file()
    original2 = Path(ckpt2).read_bytes()

    # Output cadence alone does not invalidate reuse of the completed step.
    trainer.save_freq = 100
    trainer.disp_freq = 100
    assert trainer.fit() == ckpt2
    assert Path(ckpt2).read_bytes() == original2

    # Content-identical checkpoint copies share source identity; perturbed weights do not.
    copied = tmp_path / "source_copy.pt"
    copied.write_bytes(Path(pretrained).read_bytes())
    trainer.pretrained = str(copied)
    assert trainer.fit() == ckpt2

    state, run = read_checkpoint(str(copied))
    weight_key = next(
        key
        for key, value in state.items()
        if key.startswith("model.selected.")
        and torch.is_tensor(value)
        and value.is_floating_point()
    )
    state[weight_key] = state[weight_key] + 1.0
    torch.save({"model": state, **(run or {})}, copied)
    with pytest.raises(ValueError, match="fresh output_dir"):
        trainer.fit()
    assert Path(ckpt2).read_bytes() == original2
    trainer.pretrained = pretrained

    # A shorter step request must not silently reuse a longer completed checkpoint.
    trainer.max_steps = 1
    with pytest.raises(ValueError, match="fresh output_dir"):
        trainer.fit()
    assert Path(ckpt2).read_bytes() == original2
    trainer.max_steps = 2

    # Evaluation stays pinned to the fitted checkpoint even if a higher number appears.
    expected = trainer.evaluate(systems_npy)
    decoy = out / "model.ckpt-99.pt"
    decoy.touch()
    assert trainer.evaluate(systems_npy) == expected

    # Reopening a completed step needs only the trained file and test data.
    def reopen(step: int, name: str = "gap", width: int = 1) -> DPAFineTuner:
        return DPAFineTuner(
            "absent-source.pt",
            strategy="frozen_head",
            property_name=name,
            task_dim=width,
            max_steps=step,
            output_dir=str(out),
        )

    assert reopen(2).predict(systems_npy).mae == pytest.approx(expected["mae"])
    with pytest.raises(ValueError, match="requested property"):
        reopen(2, name="other").evaluate(systems_npy)
    with pytest.raises(ValueError, match="requested property"):
        reopen(2, width=2).predict(systems_npy)
    with pytest.raises(RuntimeError, match="checkpoint"):
        reopen(3).evaluate(systems_npy)
    with pytest.raises(ValueError, match="completed step"):
        reopen(1).evaluate(systems_npy)
    decoy.write_bytes(original2)
    with pytest.raises(ValueError, match="completed step"):
        reopen(99).evaluate(systems_npy)
    decoy.unlink()

    # An intermediate checkpoint from a longer LR plan cannot satisfy a shorter plan.
    original1 = ckpt1.read_bytes()
    Path(ckpt2).unlink()
    trainer.max_steps = 1
    with pytest.raises(ValueError, match="fresh output_dir"):
        trainer.fit()
    assert ckpt1.read_bytes() == original1

    # Requesting more steps than an existing completed run trains to the new step.
    longer = tmp_path / "grow"
    grow = DPATrainer(
        pretrained=pretrained,
        init_branch="source",
        freeze_backbone=True,
        property_name="gap",
        train_systems=systems_npy[0],
        valid_systems=systems_npy[1],
        fitting_net_params={"neuron": [4], "precision": "float64"},
        max_steps=1,
        batch_size=1,
        output_dir=str(longer),
    )
    first = grow.fit()
    assert first == str(longer / "model.ckpt-1.pt")
    grow.max_steps = 2
    second = grow.fit()
    assert second == str(longer / "model.ckpt-2.pt")
    grown_state, _ = read_checkpoint(second)
    assert grown_state["_extra_state"]["train_infos"]["step"] == 2


@pytest.mark.cpu_ci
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


@pytest.mark.cpu_ci
def test_masked_readout_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A literal type label is distinct from the atom types in each chunk."""
    from tests.cases.data.lmdb import (
        _array,
        water_frame,
        write_lmdb,
    )

    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "4")
    frames = [
        {**water_frame(2), "type": _array(np.array(value)), "frame_mask": i != 1}
        for i, value in enumerate((1.0, np.nan, 3.0))
    ]
    meta = {"nframes": 3, "frame_idx_fmt": "012d", "type_map": ["O", "H"]}
    path = write_lmdb(tmp_path / "data.lmdb", meta, frames)
    tester = _ReadoutTester(
        predict=lambda coord, box, types, output: {output: np.zeros(len(coord))},
        label="type",
        width=1,
    )
    errors = tester.evaluate(path).metrics
    assert errors["mae"].value == 2.0 and errors["mae"].weight == 2
    frames[2]["type"] = _array(np.array(np.nan))
    invalid = write_lmdb(tmp_path / "bad.lmdb", meta, frames)
    with pytest.raises(ValueError, match=r"Non-finite 'type'.*bad\.lmdb.*frame 2"):
        tester.evaluate(invalid)
    tester.predict = lambda coord, box, types, output: {
        output: np.full(len(coord), np.inf)
    }
    with pytest.raises(ValueError, match=r"prediction for 'type'.*data\.lmdb.*frame 0"):
        tester.evaluate(path)
