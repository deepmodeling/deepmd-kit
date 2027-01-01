# SPDX-License-Identifier: LGPL-3.0-or-later
"""Joint training and direct downstream evaluation of multi-task checkpoints."""

import json
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.infer import (
    open_session,
)
from dpa_adapt import (
    MFTFineTuner,
    NeuralModel,
)
from tests.integration.dpa_adapt.fixtures.pretrained import pretrained as pretrained
from tests.integration.dpa_adapt.fixtures.pretrained import systems_npy as systems_npy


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
    tuner = MFTFineTuner(
        pretrained,
        type_map=["H", "O"] if task == "ener" else None,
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
    trained = tuner.fit(
        systems_npy,
        aux_data=systems_npy,
        valid_data=systems_npy,
    )
    assert trained.checkpoint.path == output / "model.ckpt-2.pt"
    assert tuner.type_map == (["H", "O"] if task == "ener" else None)
    config = json.loads((output / "mft_input.json").read_text())
    assert config["model"]["shared_dict"]["type_map"] == ["H", "O"]
    selected = config["model"]["model_dict"]["auxiliary"]["fitting_net"]
    assert selected.get("numb_fparam", 0) == selected.get("numb_aparam", 0) == 0

    record = json.loads((output / "result.json").read_text())
    expected_aux = 0.5 if task == "property" else 1 / 3
    assert record["probabilities"]["auxiliary"] == pytest.approx(expected_aux)
    assert record["batches_consumed"] == record["updates_applied"] == 2
    Path(pretrained).unlink()
    (output / "model.ckpt-99.pt").touch()
    selected = NeuralModel.load(output)
    assert selected == trained
    result = selected.evaluate(systems_npy[::-1])
    assert result.n_frames == 3
    assert result.n_systems == 2
    coords = np.zeros((3, 2, 3))
    coords[:, 1, 0] = [1.8, 1.5, 1.7]
    cells = np.tile((10 * np.eye(3)).ravel(), (3, 1))
    name = "property" if task == "property" else "DOWNSTREAM"
    assert selected.task == name
    frames = AtomicFrames(
        coords,
        [0, 1],
        pbc=True,
        cell=cells.reshape(-1, 3, 3),
        conditions={"fparam": fparam} if fparam is not None else {},
    )
    with open_session(trained.checkpoint.path, task=name) as model:
        outputs = ("energy", "force", "virial") if task == "ener" else ("levels",)
        reference = model.predict(frames, outputs=outputs)
    expected = reference[selected.output].reshape(len(coords), -1)
    labels = coords[:, 1, :1]
    if task == "property":
        labels = np.hstack((2 * labels, 2 * labels + 1))
    np.testing.assert_allclose(result.labels, labels)
    np.testing.assert_allclose(result.predictions, expected)
    assert result.mae == pytest.approx(np.mean(np.abs(expected - labels)))
    assert result.rmse == pytest.approx(np.sqrt(np.mean((expected - labels) ** 2)))

    np.testing.assert_allclose(selected.predict(systems_npy[1]), expected[:1])

    with pytest.raises(ValueError, match=r"\.pt2"):
        selected.freeze(tmp_path / "downstream.pth")
    path = selected.freeze(destination=tmp_path / "downstream.pt2")
    assert path == tmp_path / "downstream.pt2"
    with open_session(path) as frozen:
        assert frozen.task == selected.task
        actual = frozen.predict(frames, outputs=outputs)
    for key, before in reference.items():
        np.testing.assert_allclose(actual[key], before)
        np.testing.assert_array_equal(actual.valid(key), reference.valid(key))
