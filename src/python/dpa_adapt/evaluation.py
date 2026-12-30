# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame-level predictions and metrics for adapted DeePMD models."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.evaluation.dataset import (
    ChunkContext,
    ModelTester,
)
from deepmd.evaluation.inputs import (
    model_conditions,
)
from deepmd.evaluation.metrics import (
    compute_error_stat,
)
from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.data.loader import (
    expand_systems,
)

if TYPE_CHECKING:
    from deepmd.data.sources import (
        TestSystem,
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
class _R2:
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


@dataclass(kw_only=True)
class _ReadoutTester(ModelTester):
    """Stream frame-level predictions, error sums and optional frame arrays."""

    label: str
    width: int
    collect_arrays: bool = False
    include_r2: bool = False
    report = ()

    n_frames: int = field(default=0, init=False)
    predictions: list[np.ndarray] = field(default_factory=list, init=False)
    labels: list[np.ndarray] = field(default_factory=list, init=False)
    variance: _R2 = field(default_factory=_R2, init=False)

    def label_requirements(self) -> list[DataRequirementItem]:
        return [DataRequirementItem(self.label, self.width, must=True, high_prec=True)]

    def evaluate_chunk(
        self,
        data: TestSystem,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        output = self.predict_batch(data, test_data, output=self.label)
        pred = output[self.label].reshape(-1, self.width)
        ref = test_data[self.label].reshape(-1, self.width)
        stat = compute_error_stat(pred, ref)
        self.n_frames += len(ref)
        if self.include_r2:
            self.variance.add(ref, stat.squared)
        if self.collect_arrays:
            self.predictions.append(pred)
            self.labels.append(ref)
        return stat.totals("mae", "rmse")


@dataclass(frozen=True)
class NeuralTask:
    """Checkpoint and selected readout of a trained neural model."""

    checkpoint: str
    head: str | None = None
    kind: str = "property"

    def predict(self, data: str | list[str]) -> DotDict:
        """Return labeled property predictions and the associated MAE and RMSE."""
        if self.kind != "property":
            raise RuntimeError(
                "MFT predict() is only supported for downstream_task_type='property'. "
                "Use evaluate() for energy-mode MFT."
            )
        return self._evaluate(data, include_arrays=True)

    def evaluate(
        self,
        data: str | list[str],
        *,
        include_r2: bool = True,
        include_arrays: bool = True,
    ) -> DotDict:
        """Score the property or energy selected for the downstream task."""
        return self._evaluate(
            data, include_r2=include_r2, include_arrays=include_arrays
        )

    def _evaluate(
        self,
        data: str | list[str],
        *,
        include_r2: bool = False,
        include_arrays: bool = False,
    ) -> DotDict:
        from deepmd.infer import (
            DeepEval,
        )

        systems = expand_systems(data, "test_data")
        with DeepEval(self.checkpoint, head=self.head) as model:
            if model.output_kind not in ("property", "ener"):
                raise ValueError("Adaptation requires a property or energy model.")
            readout = model.output_def.readout(model.output_kind)
            if readout is None:
                raise ValueError("Adaptation requires a frame-level prediction.")
            tester = _ReadoutTester(
                predict=model.predict,
                conditions=model_conditions(model),
                uniform_charge_spin=model.requires_uniform_charge_spin,
                label=readout.frame,
                width=readout.field.size,
                collect_arrays=include_arrays,
                include_r2=include_r2,
            )
            errors = tester.evaluate(systems, type_map=model.get_type_map()).metrics

        result = DotDict(
            mae=errors["mae"].value,
            rmse=errors["rmse"].value,
            n_frames=tester.n_frames,
            n_systems=len(systems),
        )
        if include_r2:
            result.r2 = tester.variance.score()
        if include_arrays:
            result.predictions = np.concatenate(tester.predictions)
            result.labels = np.concatenate(tester.labels)
        return result


def regression_scores(
    predicted: np.ndarray, reference: np.ndarray
) -> tuple[float, float, float]:
    """Compute MAE, RMSE and R² over one scalar or vector target."""
    errors = compute_error_stat(predicted, reference)
    variance = _R2()
    variance.add(reference, errors.squared)
    return errors.mae, errors.rmse, variance.score()


def evaluate_regressor(
    predictions: np.ndarray, labels: np.ndarray, target_key: str | list[str]
) -> DotDict:
    """Score named properties separately or one vector-valued target jointly."""
    labels = labels.reshape(len(labels), -1)
    if predictions.shape != labels.shape:
        raise DPADataError(
            f"Shape mismatch: predictions {predictions.shape} vs labels {labels.shape}."
        )
    result = DotDict(predictions=predictions, labels=labels)
    if isinstance(target_key, list):
        result.update(mae={}, rmse={}, r2={})
        for key, pred, ref in zip(target_key, predictions.T, labels.T, strict=True):
            result.mae[key], result.rmse[key], result.r2[key] = regression_scores(
                pred, ref
            )
    else:
        result.mae, result.rmse, result.r2 = regression_scores(predictions, labels)
    return result
