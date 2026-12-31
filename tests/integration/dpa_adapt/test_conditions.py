# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame context is scaled on the training population and retained for prediction."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt import (
    ConditionManager,
    DPAConditionError,
    DPAFineTuner,
    DPAPredictor,
)

pytestmark = pytest.mark.cpu_ci


def test_training_scale(tmp_path: Path) -> None:
    context = ConditionManager()
    with pytest.raises(DPAConditionError, match="before fit"):
        context.transform({"T": np.array([1.0])})
    for invalid in ({}, {"T": np.ones((2, 2))}, {"T": np.ones(2), "P": np.ones(3)}):
        with pytest.raises(DPAConditionError):
            context.fit(invalid)
    values = np.array([[3.0, 300.0], [1.0, 400.0], [2.0, 500.0]])
    scaled = context.fit_transform({"T": values[:, 1], "P": values[:, 0]})
    expected = (values - values.mean(axis=0)) / values.std(axis=0)
    np.testing.assert_allclose(scaled, expected)
    path = str(tmp_path / "context.pkl")
    context.save(path)
    restored = ConditionManager.load(path)
    np.testing.assert_array_equal(
        restored.transform({"P": values[:1, 0], "T": values[:1, 1]}), scaled[:1]
    )
    with pytest.raises(DPAConditionError, match="missing from transform"):
        restored.transform({"P": values[:, 0]})
    with pytest.raises(DPAConditionError, match=r"finite.*T"):
        restored.transform({"P": values[:, 0], "T": np.full(3, np.nan)})


@pytest.mark.usefixtures("descriptor_session")
def test_prediction_conditions(systems_npy: list[str], tmp_path: Path) -> None:
    system = systems_npy[0]
    folder = Path(system) / "set.000"
    unconditioned = DPAFineTuner("fake.pt", predictor="linear")
    unconditioned.fit(system, target_key="energy")
    original = unconditioned.predict(system).predictions
    np.save(folder / "fparam.npy", [[0.0], [1.0]])
    np.testing.assert_array_equal(unconditioned.predict(system).predictions, original)

    tuner = DPAFineTuner("fake.pt", predictor="linear", fparam_dim=1)
    tuner.fit(system, target_key="energy")
    assert tuner.predictor.n_features_in_ == unconditioned.predictor.n_features_in_ + 1
    predictor = DPAPredictor(tuner.freeze(str(tmp_path / "predictor.pth")))
    reference = tuner.predict(system).predictions
    np.testing.assert_allclose(predictor.predict(system).predictions, reference)
    np.save(folder / "fparam.npy", [[1.0], [0.0]])
    assert not np.allclose(predictor.predict(system).predictions, reference)
    with pytest.raises(DPAConditionError, match="fit with fparam"):
        predictor.predict(systems_npy[1])
    np.save(folder / "fparam.npy", [[1.0], [np.nan]])
    with pytest.raises(DPAConditionError, match=r"finite.*fparam\.npy"):
        predictor.predict(system)
