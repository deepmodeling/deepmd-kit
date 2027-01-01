# SPDX-License-Identifier: LGPL-3.0-or-later
"""Joint training and direct downstream evaluation of multi-task checkpoints."""

import json
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.infer import (
    DeepEval,
)
from dpa_adapt import (
    DPAFineTuner,
    MFTFineTuner,
)
from dpa_adapt.evaluation import (
    NeuralTask,
)


@pytest.mark.parametrize("task", ["ener", "property"])
def test_joint_training_and_evaluation(
    task: str,
    pretrained: str,
    systems_npy: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read total energies or properties from the trained head in input order."""
    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "2")
    fparam = None
    if task == "property":
        for system, values in zip(systems_npy, ([0.0, 2.0], [1.0]), strict=True):
            data = Path(system) / "set.000"
            np.save(data / "fparam.npy", np.array(values)[:, None])
            gap = np.load(data / "gap.npy")
            np.save(data / "levels.npy", np.hstack((gap, gap + 1)))
        fparam = np.array([[1.0], [0.0], [2.0]])

    output = tmp_path / "out"
    tuner = DPAFineTuner(
        pretrained,
        strategy="mft",
        type_map=["Cu"] if task == "ener" else None,
        aux_branch="source",
        downstream_task_type=task,
        property_name="levels",
        fparam_dim=1 if task == "property" else 0,
        task_dim=2 if task == "property" else 1,
        max_steps=2,
        aux_batch_size=1,
        downstream_batch_size=1,
        output_dir=str(output),
    )
    output_dir = tuner.fit(
        systems_npy,
        aux_data=systems_npy,
        valid_data=systems_npy,
        type_map=["H", "O"] if task == "ener" else None,
    )
    assert output_dir == str(output)
    assert tuner.type_map == ["H", "O"]
    config = json.loads((output / "mft_input.json").read_text())
    assert config["model"]["shared_dict"]["type_map"] == ["H", "O"]
    selected = config["model"]["model_dict"]["selected"]["fitting_net"]
    assert selected.get("numb_fparam", 0) == selected.get("numb_aparam", 0) == 0

    result = tuner.evaluate([systems_npy[1], *systems_npy])
    assert result.n_frames == 3
    assert result.n_systems == 2
    coords = np.zeros((3, 2, 3))
    coords[:, 1, 0] = [1.8, 1.5, 1.7]
    cells = np.tile((10 * np.eye(3)).ravel(), (3, 1))
    name = "property" if task == "property" else "DOWNSTREAM"
    with DeepEval(str(output / "model.ckpt-2.pt"), head=name) as model:
        reference = model.eval(coords, cells, [0, 1], fparam=fparam)
    expected = reference[0]
    labels = coords[:, 1, :1]
    if task == "property":
        labels = np.hstack((2 * labels, 2 * labels + 1))
    np.testing.assert_allclose(result.labels, labels)
    np.testing.assert_allclose(result.predictions, expected)
    assert result.mae == pytest.approx(np.mean(np.abs(expected - labels)))
    assert result.rmse == pytest.approx(np.sqrt(np.mean((expected - labels) ** 2)))

    if task == "property":
        np.testing.assert_allclose(
            tuner.predict(systems_npy[1]).predictions, expected[:1]
        )
        rejected_dir = tmp_path / "rejected"
        for suffix in (".pt", ".dp", ".pth"):
            with pytest.raises(ValueError, match=r"\.pte or \.pt2"):
                tuner.freeze(rejected_dir / f"property{suffix}")
        assert not rejected_dir.exists()
        path = tuner.freeze()
        assert path == str((tmp_path / "frozen_model.pt2").absolute())
        with DeepEval(path) as frozen:
            np.testing.assert_allclose(
                frozen.eval(coords, cells, [0, 1], fparam=fparam)[0], expected
            )
    else:
        selected = NeuralTask(str(output / "model.ckpt-2.pt"), head=name, kind=task)
        summary = selected.evaluate(
            [systems_npy[1], *systems_npy], include_arrays=False
        )
        assert set(summary) == {"mae", "rmse", "r2", "n_frames", "n_systems"}
        for key, value in summary.items():
            assert value == pytest.approx(result[key])
        with pytest.raises(RuntimeError, match="only supported"):
            tuner.predict(systems_npy)
        path = tuner.freeze(tmp_path / "downstream.001")
        assert path == str((tmp_path / "downstream.001.pt2").absolute())
        with DeepEval(path) as frozen:
            actual = frozen.eval(coords, cells, [0, 1])
        for before, after, shape in zip(
            reference, actual, ((3, 1), (3, 2, 3), (3, 9)), strict=True
        ):
            assert before.shape == after.shape == shape
            assert np.any(before != 0)
            np.testing.assert_allclose(after, before)


@pytest.mark.cpu_ci
def test_evaluate_missing_checkpoint(tmp_path: Path) -> None:
    tuner = MFTFineTuner("model.pt", property_name="gap", output_dir=str(tmp_path))
    with pytest.raises(RuntimeError, match="checkpoint"):
        tuner.evaluate("system")


def test_mft_fitted_task_stays_pinned(
    pretrained: str, systems_npy: list[str], tmp_path: Path
) -> None:
    """Keep a fitted MFT runner pinned to its trained checkpoint and downstream head."""
    output = tmp_path / "out"
    tuner = MFTFineTuner(
        pretrained,
        aux_branch="source",
        downstream_task_type="property",
        property_name="gap",
        max_steps=1,
        aux_batch_size=1,
        downstream_batch_size=1,
        output_dir=str(output),
    )
    tuner.fit(systems_npy, aux_data=systems_npy)
    expected_ckpt = str(output / "model.ckpt-1.pt")
    assert tuner.checkpoint() == expected_ckpt
    expected = tuner.evaluate(systems_npy)

    # Later directory entries or step changes do not redirect a fitted tuner.
    decoy = output / "model.ckpt-5.pt"
    decoy.touch()
    tuner.max_steps = 5
    assert tuner.checkpoint() == expected_ckpt
    assert tuner.downstream_task() == NeuralTask(expected_ckpt, "property", "property")
    assert tuner.evaluate(systems_npy).mae == pytest.approx(expected.mae)
    decoy.unlink()

    # An unfitted runner opening the directory resolves the requested step explicitly.
    reopened = MFTFineTuner(
        "absent-source.pt",
        aux_branch="source",
        downstream_task_type="property",
        property_name="gap",
        max_steps=5,
        output_dir=str(output),
    )
    with pytest.raises(RuntimeError, match="checkpoint"):
        reopened.checkpoint()
    reopened.max_steps = 1
    assert reopened.checkpoint() == expected_ckpt
    assert reopened.evaluate(systems_npy).mae == pytest.approx(expected.mae)
    reopened.property_name = "other"
    with pytest.raises(ValueError, match="requested property"):
        reopened.evaluate(systems_npy)
    # Even an implicit Default alias cannot turn a joint run into a single task.
    import torch

    checkpoint = torch.load(expected_ckpt, map_location="cpu", weights_only=True)
    tasks = checkpoint["model"]["_extra_state"]["model_params"]["model_dict"]
    tasks["property"]["model_branch_alias"] = ["Default"]
    saved = tmp_path / "aliased"
    saved.mkdir()
    torch.save(checkpoint, saved / "model.ckpt-1.pt")
    with pytest.raises(ValueError, match="Select a task"):
        DPAFineTuner(
            "absent-source.pt",
            strategy="finetune",
            property_name="gap",
            max_steps=1,
            output_dir=str(saved),
        ).evaluate(systems_npy)
