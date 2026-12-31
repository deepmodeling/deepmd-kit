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
    extract_descriptors,
)

from .systems import (
    write_system,
)

pytestmark = [pytest.mark.cpu_ci, pytest.mark.usefixtures("descriptor_session")]


@pytest.fixture
def molecules(tmp_path: Path) -> str:
    """Create a system with two distinct, correlated target series."""
    rows = np.arange(50, dtype=float)
    root = write_system(
        tmp_path / "molecules",
        elements=("Cu", "O"),
        nframes=len(rows),
        energy=rows,
        gap=2 * rows + 1,
    )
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
        forests = tuner.predictor[-1].estimators_
        features = tuner.predictor[:-1].transform(_features(molecules))
        _check_trees(predictor, molecules, forests, features)


def _features(molecules: str) -> np.ndarray:
    """Mean of the two atomic features from the deterministic descriptor session."""
    return extract_descriptors(molecules, "fake.pt", pooling="mean")


def _check_trees(
    predictor: DPAPredictor, molecules: str, forests: list, features: np.ndarray
) -> None:
    result = predictor.predict(molecules, return_uncertainty=True)
    trees = np.stack(
        [[tree.predict(features) for tree in forest.estimators_] for forest in forests]
    )
    np.testing.assert_allclose(result.predictions, trees.mean(axis=1).T)
    np.testing.assert_allclose(result.uncertainty, trees.std(axis=1).T)
    assert np.all(np.any(result.uncertainty > 0, axis=0))


def test_tree_disagreement(molecules: str, tmp_path: Path) -> None:
    tuner = DPAFineTuner("fake.pt", predictor="rf")
    tuner.fit(molecules, target_key="energy")
    predictor = DPAPredictor(tuner.freeze(str(tmp_path / "forest.pth")), n_committee=3)
    predictor.fit(molecules, target_key="energy")
    means = np.stack(
        [member.predict(_features(molecules)) for member in predictor.estimators_]
    )
    average = predictor.predict(molecules)
    assert "uncertainty" not in average
    np.testing.assert_allclose(average.predictions[:, 0], means.mean(axis=0))
    features = tuner.predictor[:-1].transform(_features(molecules))
    _check_trees(predictor, molecules, [tuner.predictor[-1]], features)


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
                MLPRegressor(
                    hidden_layer_sizes=(10, 5),
                    solver="lbfgs",
                    max_iter=500,
                    random_state=42,
                ),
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
    members = np.stack(
        [member.predict(_features(molecules)) for member in predictor.estimators_]
    )
    result = predictor.predict(molecules, return_uncertainty=True)
    np.testing.assert_allclose(result.predictions[:, 0], members.mean(axis=0))
    assert members.shape == (5, 50)
    spread = members.std(axis=0)
    assert np.max(spread) > 1e-4
    np.testing.assert_allclose(result.uncertainty[:, 0], spread)
    assert predictor.uncertainty_threshold_ == pytest.approx(np.percentile(spread, 95))


def test_committee_target_layout(molecules: str, tmp_path: Path) -> None:
    keys = ["gap", "energy"]
    tuner = DPAFineTuner("fake.pt", predictor="ridge")
    tuner.fit(molecules, target_key=keys)
    predictor = DPAPredictor(tuner.freeze(str(tmp_path / "ridge.pth")), n_committee=2)
    predictor.fit(molecules, target_key=keys[::-1])
    result = predictor.evaluate(molecules)
    np.testing.assert_allclose(result.predictions, tuner.predict(molecules).predictions)
    for invalid in (["gap"], ["gap", "other"], ["gap", "gap"]):
        with pytest.raises(ValueError, match="saved targets"):
            predictor.fit(molecules, target_key=invalid)

    np.save(Path(molecules) / "set.000/gap.npy", np.full(50, 0.1))
    constant = predictor.evaluate(molecules)
    assert np.isnan(constant.r2["gap"]) and np.isfinite(constant.rmse["gap"])
    labels = np.arange(50, dtype=float)
    labels[4] = np.nan
    np.save(Path(molecules) / "set.000/gap.npy", labels)
    with pytest.raises(ValueError, match=r"Non-finite 'gap'.*molecules.*frame 4"):
        predictor.evaluate(molecules)
