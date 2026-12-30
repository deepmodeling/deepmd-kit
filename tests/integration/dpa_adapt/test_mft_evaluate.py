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
    assert config["model"]["model_dict"]["selected"]["fitting_net"]["neuron"] == [
        16,
        16,
    ]

    result = tuner.evaluate([systems_npy[1], *systems_npy])
    assert result.n_frames == 3
    assert result.n_systems == 2
    coords = np.zeros((3, 2, 3))
    coords[:, 1, 0] = [1.8, 1.5, 1.7]
    cells = np.tile((10 * np.eye(3)).ravel(), (3, 1))
    name = "property" if task == "property" else "DOWNSTREAM"
    with DeepEval(str(output / "model.ckpt-2.pt"), head=name) as model:
        expected = model.eval(coords, cells, [0, 1], fparam=fparam)[0]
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
        path = tuner.freeze(str(tmp_path / "property.pte"))
        with DeepEval(path) as frozen:
            np.testing.assert_allclose(
                frozen.eval(coords, cells, [0, 1], fparam=fparam)[0], expected
            )
    else:
        with pytest.raises(RuntimeError, match="only supported"):
            tuner.predict(systems_npy)


def test_evaluate_missing_checkpoint(tmp_path: Path) -> None:
    tuner = MFTFineTuner("model.pt", property_name="gap", output_dir=str(tmp_path))
    with pytest.raises(RuntimeError, match="checkpoint"):
        tuner.evaluate("system")
