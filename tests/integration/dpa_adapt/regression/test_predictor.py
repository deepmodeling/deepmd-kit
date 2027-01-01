# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prediction order, error definitions and model disagreement after saving."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt import (
    DPARegressor,
    FittedRegressor,
    extract_descriptors,
)
from tests.integration.dpa_adapt.fixtures.pretrained import pretrained as pretrained
from tests.integration.dpa_adapt.fixtures.systems import (
    write_system,
)

pytestmark = pytest.mark.cpu_ci


@pytest.fixture
def molecules(tmp_path: Path) -> str:
    """Create a system with two distinct, correlated target series."""
    rows = np.arange(50, dtype=float)
    root = write_system(
        tmp_path / "molecules",
        elements=("H", "O"),
        nframes=len(rows),
        energy=rows,
        gap=2 * rows + 1,
    )
    return str(root)


def test_scalar_regression(molecules: str, tmp_path: Path, pretrained: str) -> None:
    import torch

    tuner = DPARegressor(pretrained, model_branch="source", predictor="ridge").fit(
        molecules, target_key="energy"
    )
    path = tuner.save(str(tmp_path / "ridge.pth"))
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    assert bundle["format_version"] == 2
    assert bundle["features"]["task"] == "selected"

    predictor = FittedRegressor.load(path)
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
def test_named_targets(
    kind: str, molecules: str, tmp_path: Path, pretrained: str
) -> None:
    """A multi-output bundle must retain both column order and metric names."""
    keys = ["gap", "energy"]
    tuner = DPARegressor(pretrained, "selected", predictor=kind).fit(
        molecules, target_key=keys
    )
    fit = tuner.evaluate(molecules)
    predictor = FittedRegressor.load(tuner.save(str(tmp_path / "model.pth")))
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
        pipeline = tuner.members[0]
        features = pipeline[:-1].transform(
            extract_descriptors(molecules, pretrained, "source")
        )
        forests = pipeline[-1].estimators_
        result = predictor.predict(molecules, return_uncertainty=True)
        trees = np.stack(
            [
                [tree.predict(features) for tree in forest.estimators_]
                for forest in forests
            ]
        )
        np.testing.assert_allclose(result.predictions, trees.mean(axis=1).T)
        np.testing.assert_allclose(result.uncertainty, trees.std(axis=1).T)
        assert np.all(np.any(result.uncertainty > 0, axis=0))


@pytest.mark.parametrize("kind", ["rf", "mlp"])
def test_committee_disagreement(
    kind: str, molecules: str, tmp_path: Path, pretrained: str
) -> None:
    model = DPARegressor(pretrained, "selected", predictor=kind, n_committee=2)
    fit = model.fit(molecules, target_key="energy")
    restored = FittedRegressor.load(fit.save(tmp_path / "committee.pth"))
    features = extract_descriptors(molecules, pretrained, "selected")
    members = np.stack([member.predict(features) for member in fit.members])
    result = restored.predict(molecules, return_uncertainty=True)
    np.testing.assert_allclose(result.predictions[:, 0], members.mean(axis=0))
    np.testing.assert_array_equal(
        result.predictions, restored.predict(molecules).predictions
    )
    np.testing.assert_array_equal(
        result.predictions, restored.evaluate(molecules).predictions
    )
    np.testing.assert_allclose(result.uncertainty[:, 0], members.std(axis=0))
    assert result.uncertainty.max() > 1e-4


def test_target_layout(molecules: str, tmp_path: Path, pretrained: str) -> None:
    keys = ["gap", "energy"]
    with pytest.raises(ValueError, match="Ridge regression"):
        DPARegressor(pretrained, "selected", predictor="ridge", n_committee=2)
    tuner = DPARegressor(pretrained, "selected", predictor="ridge").fit(
        molecules, target_key=keys
    )
    path = tuner.save(tmp_path / "ridge.pth")
    predictor = FittedRegressor.load(path, target_key=keys)
    for invalid in (["gap"], ["gap", "other"], ["gap", "gap"], keys[::-1]):
        with pytest.raises(ValueError, match=r"saved targets|distinct"):
            FittedRegressor.load(path, target_key=invalid)

    np.save(Path(molecules) / "set.000/gap.npy", np.full(50, 0.1))
    constant = predictor.evaluate(molecules)
    assert np.isnan(constant.r2["gap"]) and np.isfinite(constant.rmse["gap"])
    labels = np.arange(50, dtype=float)
    labels[4] = np.nan
    np.save(Path(molecules) / "set.000/gap.npy", labels)
    with pytest.raises(ValueError, match=r"Non-finite 'gap'.*molecules.*frame 4"):
        predictor.evaluate(molecules)

    mask = np.ones(50)
    mask[4] = 0
    np.save(Path(molecules) / "set.000/frame_mask.npy", mask)
    result = predictor.evaluate(molecules)
    assert result.n_valid == {"gap": 49, "energy": 49}
    assert result.predictions.shape == (50, 2)


def test_array_labels(molecules: str, pretrained: str) -> None:
    labels = np.arange(50.0)
    folder = Path(molecules) / "set.000"
    np.save(folder / "property.npy", -labels)
    mask = np.ones(50)
    mask[1] = 0
    np.save(folder / "frame_mask.npy", mask)
    labels[1] = np.nan
    recipe = DPARegressor(pretrained, "selected", predictor="ridge")
    from dpa_adapt.data.errors import (
        DPADataError,
    )

    for shape in ((49,), (50, 2, 1)):
        with pytest.raises(DPADataError, match="50 frames"):
            recipe.fit(molecules, labels=np.zeros(shape))
    fit = recipe.fit(molecules, labels=labels)
    assert fit.members[0][0].n_samples_seen_ == 49
    with pytest.raises(ValueError, match="Supply labels"):
        fit.evaluate(molecules)
    result = fit.evaluate(molecules, labels=labels)
    assert result.n_valid == 49
    np.testing.assert_array_equal(result.labels[:, 0], labels)
