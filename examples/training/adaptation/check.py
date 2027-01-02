# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the gap predictions and frozen features in the QM9 example."""

from pathlib import (
    Path,
)

import numpy as np

from dpa_adapt import (
    FittedRegressor,
    NeuralModel,
    extract_descriptors,
)


def main() -> None:
    systems = sorted(Path("datasets/qm9/gap/test").glob("sys_*"))
    labels = np.stack([np.load(path / "set.000/gap.npy") for path in systems])
    predictions = np.load("adapt-gaps.npy")
    assert predictions.shape == labels.shape == (3, 1)
    assert np.isfinite(predictions).all() and np.isfinite(labels).all()
    with FittedRegressor.load("adapt-gap.pth") as model:
        individual = np.concatenate(
            [model.predict(path).predictions for path in systems]
        )
        metrics = model.evaluate(systems)
    np.testing.assert_allclose(individual, predictions)
    np.testing.assert_allclose(metrics.predictions, predictions)
    np.testing.assert_array_equal(metrics.labels, labels)
    errors = predictions - labels
    np.testing.assert_allclose(metrics.mae, np.mean(np.abs(errors)))
    np.testing.assert_allclose(metrics.rmse, np.sqrt(np.mean(errors**2)))

    neural = NeuralModel.load("adapt-head")
    paths = [str(path) for path in systems]
    scores = neural.evaluate(paths)
    individual = np.concatenate([neural.predict(path) for path in paths])
    np.testing.assert_array_equal(scores.labels, labels)
    np.testing.assert_allclose(scores.predictions, individual)

    source = extract_descriptors(systems, "adapt-source-2.pt", cache=False)
    frozen = extract_descriptors(systems, str(neural.checkpoint.path), cache=False)
    assert source.shape == frozen.shape == (3, 70)
    assert np.isfinite(source).all() and np.isfinite(frozen).all()
    np.testing.assert_allclose(frozen, source, rtol=1e-6, atol=1e-7)
    print(f"Checked {len(labels)} gaps and {source.shape[1]} descriptor components.")


if __name__ == "__main__":
    main()
