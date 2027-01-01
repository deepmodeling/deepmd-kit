# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame-level predictions and metrics for adapted DeePMD models."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    field,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.data.batch import (
    frame_label,
)
from deepmd.evaluation.dataset import (
    ChunkContext,
    ModelTester,
)
from deepmd.evaluation.inputs import (
    model_conditions,
)
from deepmd.metrics.errors import (
    compute_error_stat,
)
from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.data.loader import (
    _get_source,
    data_selection,
)

if TYPE_CHECKING:
    import dpdata

    from deepmd.data.fields import (
        DataRequirementItem,
    )
    from deepmd.data.sources import (
        TestSystem,
    )
    from deepmd.metrics.reduction import (
        MetricTotal,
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

    def __post_init__(self) -> None:
        self._target = frame_label(self.label, self.width)

    def label_requirements(self) -> list[DataRequirementItem]:
        return [self._target]

    def evaluate_chunk(
        self,
        data: TestSystem,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, MetricTotal]:
        count = len(test_data["type"])
        mask = test_data.get("frame_mask")
        ref = test_data[self._target.key].reshape(count, self.width)
        check_regression_values(ref, self.label, context, frame_mask=mask)
        output = self.predict_batch(data, test_data, output=self.label)
        pred = output[self.label].reshape(count, self.width)
        check_regression_values(
            pred, self.label, context, prediction=True, frame_mask=mask
        )
        # Returned arrays follow the reader's frame order. A frame mask only
        # changes which rows contribute to the error and variance estimates.
        self.n_frames += count
        if self.collect_arrays:
            self.predictions.append(pred)
            self.labels.append(ref)
        if mask is not None:
            pred, ref = pred[mask], ref[mask]
        stat = compute_error_stat(pred, ref)
        if self.include_r2:
            self.variance.add(ref, stat.squared)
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

        selection = data_selection(data, "test_data")
        systems = list(dict.fromkeys(selection.systems))
        with DeepEval(Path(self.checkpoint), head=self.head) as model:
            if self.kind not in ("property", "ener") or model.output_kind != self.kind:
                raise ValueError(
                    f"Expected a {self.kind!r} task in {self.checkpoint!r}, "
                    f"got {model.output_kind!r}."
                )
            readout = model.output_def.readout(model.output_kind)
            if readout is None:
                raise ValueError("Adaptation requires a frame-level prediction.")
            tester = _ReadoutTester(
                predict=model.predict,
                conditions=model_conditions(model),
                label=readout.frame,
                width=readout.field.size,
                collect_arrays=include_arrays,
                include_r2=include_r2,
            )
            errors = tester.evaluate(
                systems,
                type_map=model.get_type_map(),
                uniform_charge_spin=model.requires_uniform_charge_spin,
            ).metrics

        if not errors:
            raise ValueError(f"No unmasked frames to evaluate {tester.label!r}.")
        if not np.isfinite((errors["mae"].value, errors["rmse"].value)).all():
            raise ValueError(f"Non-finite MAE or RMSE for {tester.label!r}.")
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


def check_regression_values(
    values: np.ndarray,
    key: str,
    systems: list[dpdata.System] | ChunkContext,
    *,
    prediction: bool = False,
    frame_mask: np.ndarray | None = None,
) -> None:
    """Report the first invalid regression sample in its source system."""
    invalid = ~np.isfinite(values)
    if frame_mask is not None:
        invalid[~frame_mask] = False
    if not invalid.any():
        return
    frame = int(invalid.reshape(len(values), -1).any(axis=1).argmax())
    if isinstance(systems, ChunkContext):
        source = systems.system
        frame += systems.frame_offset
    else:
        for index, system in enumerate(systems):
            if frame < len(system):
                source = _get_source(system) or f"system {index}"
                break
            frame -= len(system)
        else:
            raise ValueError(f"More rows for {key!r} than input frames.")
    role = "prediction for " if prediction else ""
    raise ValueError(f"Non-finite {role}{key!r} in {source} at frame {frame}.")


def regression_scores(
    predicted: np.ndarray, reference: np.ndarray
) -> tuple[float, float, float]:
    """Compute MAE, RMSE and R² over one scalar or vector target."""
    errors = compute_error_stat(predicted, reference)
    if not np.isfinite((errors.mae, errors.rmse)).all():
        raise ValueError("Non-finite regression MAE or RMSE.")
    variance = _R2()
    variance.add(reference, errors.squared)
    return errors.mae, errors.rmse, variance.score()


def evaluate_regressor(
    predictions: np.ndarray,
    labels: np.ndarray,
    target_key: str | list[str],
    systems: list[dpdata.System],
) -> DotDict:
    """Score named properties separately or one vector-valued target jointly."""
    labels = labels.reshape(len(labels), -1)
    if predictions.shape != labels.shape:
        raise DPADataError(
            f"Shape mismatch: predictions {predictions.shape} vs labels {labels.shape}."
        )

    def score(
        key: str, pred: np.ndarray, ref: np.ndarray
    ) -> tuple[float, float, float]:
        check_regression_values(ref, key, systems)
        check_regression_values(pred, key, systems, prediction=True)
        return regression_scores(pred, ref)

    result = DotDict(predictions=predictions, labels=labels)
    if isinstance(target_key, list):
        result.update(mae={}, rmse={}, r2={})
        for key, pred, ref in zip(target_key, predictions.T, labels.T, strict=True):
            result.mae[key], result.rmse[key], result.r2[key] = score(key, pred, ref)
    else:
        result.mae, result.rmse, result.r2 = score(target_key, predictions, labels)
    return result
