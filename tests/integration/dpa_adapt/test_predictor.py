# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prediction order, error definitions and model disagreement after saving."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt import (
    DPAFineTuner,
    DPAPredictor,
)

pytestmark = pytest.mark.usefixtures("descriptor_session")


@pytest.fixture
def molecules(tmp_path: Path) -> str:
    """Create a system with two distinct, correlated target series."""
    root = tmp_path / "molecules"
    folder = root / "set.000"
    folder.mkdir(parents=True)
    (root / "type.raw").write_text("0\n1\n")
    (root / "type_map.raw").write_text("Cu\nO\n")
    rows = np.arange(50, dtype=float)
    np.save(folder / "coord.npy", np.zeros((len(rows), 6)))
    np.save(folder / "box.npy", np.tile(np.eye(3).ravel(), (len(rows), 1)))
    np.save(folder / "energy.npy", rows)
    np.save(folder / "gap.npy", 2 * rows + 1)
    return str(root)


def test_scalar_regression(molecules: str, tmp_path: Path) -> None:
    import torch

    tuner = DPAFineTuner("fake.pt", model_branch="source", predictor="linear")
    tuner.fit(molecules, target_key="energy")
    path = tuner.freeze(str(tmp_path / "ridge.pth"))
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    assert bundle["format_version"] == 1
    assert bundle["model_branch"] == "source"

    predictor = DPAPredictor(path)
    result = predictor.evaluate(molecules)
    np.testing.assert_allclose(result.predictions, tuner.predict(molecules).predictions)
    np.testing.assert_allclose(
        result.predictions,
        DPAPredictor(path, n_committee=1).predict(molecules).predictions,
    )
    labels = np.arange(50, dtype=float)[:, None]
    np.testing.assert_array_equal(result.labels, labels)
    errors = result.predictions - labels
    assert result.mae == pytest.approx(np.mean(np.abs(errors)))
    assert result.rmse == pytest.approx(np.sqrt(np.mean(errors**2)))
    assert result.r2 == pytest.approx(1 - np.mean(errors**2) / labels.var())
    with pytest.raises(ValueError, match="Ridge regression"):
        predictor.predict(molecules, return_uncertainty=True)


@pytest.mark.parametrize("kind", ["ridge", "rf", "mlp"])
def test_named_targets(kind: str, molecules: str, tmp_path: Path) -> None:
    """A multi-output bundle must retain both column order and metric names."""
    keys = ["gap", "energy"]
    tuner = DPAFineTuner("fake.pt", predictor=kind)
    tuner.fit(molecules, target_key=keys)
    fit = tuner.evaluate(molecules)
    predictor = DPAPredictor(tuner.freeze(str(tmp_path / "model.pth")))
    result = predictor.evaluate(molecules)
    assert result.predictions.shape == (50, 2)
    np.testing.assert_allclose(result.predictions, fit.predictions)
    rows = np.arange(50, dtype=float)
    labels = np.stack((2 * rows + 1, rows), axis=1)
    np.testing.assert_array_equal(result.labels, labels)
    residual = result.predictions - labels
    for metrics in (fit, result):
        assert list(metrics.mae) == list(metrics.rmse) == list(metrics.r2) == keys
        for index, key in enumerate(keys):
            errors = residual[:, index]
            assert metrics.mae[key] == pytest.approx(np.mean(np.abs(errors)))
            mse = np.mean(errors**2)
            assert metrics.rmse[key] == pytest.approx(np.sqrt(mse))
            assert metrics.r2[key] == pytest.approx(1 - mse / labels[:, index].var())
    if kind == "rf":
        _check_disagreement(predictor, molecules, 2)


def _check_disagreement(predictor: DPAPredictor, molecules: str, width: int) -> None:
    average = predictor.predict(molecules)
    result = predictor.predict(molecules, return_uncertainty=True)
    assert "uncertainty" not in average
    np.testing.assert_allclose(result.predictions, average.predictions)
    assert result.uncertainty.shape == result.predictions.shape == (50, width)
    assert np.all(result.uncertainty >= 0)
    assert np.all(np.any(result.uncertainty > 0, axis=0))


def test_tree_disagreement(molecules: str, tmp_path: Path) -> None:
    tuner = DPAFineTuner("fake.pt", predictor="rf")
    tuner.fit(molecules, target_key="energy")
    predictor = DPAPredictor(tuner.freeze(str(tmp_path / "forest.pth")))
    _check_disagreement(predictor, molecules, 1)


def test_committee_disagreement(molecules: str, tmp_path: Path) -> None:
    import torch
    from sklearn.neural_network import (
        MLPRegressor,
    )
    from sklearn.pipeline import (
        make_pipeline,
    )
    from sklearn.preprocessing import (
        StandardScaler,
    )

    path = tmp_path / "committee.pth"
    torch.save(
        {
            "predictor": make_pipeline(
                StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(10, 5), max_iter=300, random_state=42),
            ),
            "target_key": "energy",
            "type_map": ["Cu", "O"],
            "task_dim": 1,
            "pretrained": "fake.pt",
            "pooling": "mean",
        },
        path,
    )
    predictor = DPAPredictor(str(path), n_committee=5)
    predictor.fit(molecules, target_key="energy")
    _check_disagreement(predictor, molecules, 1)
    spread = predictor.predict(molecules, return_uncertainty=True).uncertainty
    assert predictor.uncertainty_threshold_ == pytest.approx(np.percentile(spread, 95))
