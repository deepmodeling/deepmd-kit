# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stable, per-target scores shared by fixed and trainable representations."""

from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.metrics.errors import (
    compute_error_stat,
)


class DotDict(dict):
    """A dict subclass that allows attribute-style access."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'DotDict' has no attribute '{name}'") from None

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __delattr__(self, name: str) -> None:
        try:
            del self[name]
        except KeyError:
            raise AttributeError(f"'DotDict' has no attribute '{name}'") from None


@dataclass
class Variance:
    """Merge centered sums of squares around the first observed label."""

    count: int = 0
    origin: float = 0.0
    mean: float = 0.0
    m2: float = 0.0
    residual: float = 0.0

    def add(self, reference: np.ndarray, squared_error: float) -> None:
        count = reference.size
        if not count:
            return
        if not self.count:
            self.origin = float(reference.flat[0])
        shifted = np.subtract(reference, self.origin, dtype=np.float64)
        mean = float(shifted.mean())
        shifted -= mean
        # Chan's merge combines within-batch and between-batch deviations.
        total = self.count + count
        delta = mean - self.mean
        self.mean += delta * (count / total)
        self.m2 += float(np.sum(shifted * shifted)) + delta**2 * (
            self.count * count / total
        )
        self.count = total
        self.residual += squared_error

    def score(self) -> float:
        return 1.0 - self.residual / self.m2 if self.m2 > 0 else float("nan")


def regression_scores(
    predicted: np.ndarray, reference: np.ndarray
) -> tuple[float, float, float]:
    """Compute MAE, RMSE and R² over one scalar or vector target."""
    if not reference.size and not predicted.size:
        return np.nan, np.nan, np.nan
    errors = compute_error_stat(predicted, reference)
    if not np.isfinite((errors.mae, errors.rmse)).all():
        raise ValueError("Non-finite regression MAE or RMSE.")
    variance = Variance()
    variance.add(reference, errors.squared)
    return errors.mae, errors.rmse, variance.score()


def evaluate_regressor(
    predictions: np.ndarray,
    labels: np.ndarray,
    comparable: np.ndarray,
    targets: tuple[str, ...],
) -> DotDict:
    """Keep the prediction axis intact and score each observed scalar separately."""
    if predictions.shape != labels.shape or comparable.shape != labels.shape:
        raise ValueError(
            f"Expected predictions and masks matching {labels.shape}, got "
            f"{predictions.shape} and {comparable.shape}."
        )
    names = targets or tuple(range(labels.shape[1]))
    scores = {}
    for i, key in enumerate(names):
        mask = comparable[:, i]
        count = int(mask.sum())
        if count == 0:
            raise ValueError(f"No comparable observations for {key!r}.")
        scores[key] = (*regression_scores(predictions[mask, i], labels[mask, i]), count)
    result = DotDict(
        predictions=predictions,
        labels=labels,
        comparable=comparable,
        n_frames=len(predictions),
    )
    for index, name in enumerate(("mae", "rmse", "r2", "n_valid")):
        values = {key: score[index] for key, score in scores.items()}
        result[name] = values if len(names) > 1 else values[names[0]]
    return result
