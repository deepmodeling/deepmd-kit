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

from deepmd.data.batch import (
    frame_label,
)
from deepmd.evaluation.dataset import (
    ChunkContext,
    ModelTester,
)
from deepmd.metrics.errors import (
    compute_error_stat,
    observed_frames,
)
from dpa_adapt.data.loader import (
    _get_source,
)
from dpa_adapt.scoring import (
    Variance,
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


@dataclass(kw_only=True)
class ReadoutTester(ModelTester):
    """Stream frame-level predictions, error sums and optional frame arrays."""

    label: str
    width: int
    collect_arrays: bool = False
    references: bool = True
    report = ()

    n_frames: int = field(default=0, init=False)
    predictions: list[np.ndarray] = field(default_factory=list, init=False)
    labels: list[np.ndarray] = field(default_factory=list, init=False)
    comparable: list[np.ndarray] = field(default_factory=list, init=False)
    variance: Variance = field(default_factory=Variance, init=False)

    def __post_init__(self) -> None:
        self._target = frame_label(self.label, self.width, must=False)

    def label_requirements(self) -> list[DataRequirementItem]:
        return [self._target] if self.references else []

    def evaluate_chunk(
        self,
        data: TestSystem,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, MetricTotal]:
        count = len(test_data["type"])
        mask = (
            observed_frames(test_data, self._target.key)
            if self.references
            else observed_frames(test_data)
        )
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
        if not self.references:
            return {}
        ref = test_data[self._target.key].reshape(count, self.width)
        check_regression_values(ref, self.label, context, frame_mask=mask)
        if self.collect_arrays:
            self.labels.append(ref)
            self.comparable.append(mask)
        if not mask.all():
            pred, ref = pred[mask], ref[mask]
        stat = compute_error_stat(pred, ref)
        self.variance.add(ref, stat.squared)
        return stat.totals("mae", "rmse")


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
