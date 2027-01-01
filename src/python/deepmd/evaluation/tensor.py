# SPDX-License-Identifier: LGPL-3.0-or-later
"""Testing of atomic tensor models, such as dipole and polarizability."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from itertools import (
    groupby,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
)

import numpy as np

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.evaluation.dataset import (
    REFERENCE_UNITS,
    ChunkContext,
    ModelTester,
)
from deepmd.metrics.errors import (
    observed_frames,
)
from deepmd.metrics.reduction import (
    MetricTotal,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.data.sources import (
        TestSystem,
    )


@dataclass(kw_only=True)
class TensorTester(ModelTester):
    """Test a model of an atomic tensor, summed over atoms unless per-atom.

    A tensor model is evaluated over the atoms its selected types cover, so
    both the reported error and the detail layout follow from the number of
    such atoms. If a frame contains none, a global tensor still has a defined
    RMSE, but its atom-normalized errors and all atomic metrics are omitted.
    """

    label: str
    output: str
    ndof: int
    available_outputs: frozenset[str]
    atomic: bool = False
    components: ClassVar[tuple[str, ...]]
    report_footer = REFERENCE_UNITS
    per_system_only = ("rmse_sqrtn", "rmse_n")
    selected_types: list[int] | None = None

    def label_requirements(self) -> list[DataRequirementItem]:
        return [
            DataRequirementItem(
                self.label,
                self.ndof,
                atomic=self.atomic,
                must=True,
                type_sel=self.selected_types if self.atomic else None,
                output_natoms_for_type_sel=True,
            )
        ]

    def evaluate_chunk(
        self,
        data: TestSystem,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, MetricTotal]:
        """Evaluate one chunk of a tensor test."""
        types = test_data["type"]
        selected = observed_frames(test_data)
        if not selected.any():
            return {}
        mask = (types >= 0) & selected[:, None]
        outputs = None
        if self.selected_types is not None:
            mask &= np.isin(types, self.selected_types)
        elif "mask" in self.available_outputs:
            # Both unrestricted and fully excluded heads can report an empty
            # type list. Only the site mask distinguishes them for zero tensors.
            outputs = self.predict_batch(data, test_data, output=(self.output, "mask"))
            mask &= outputs["mask"].reshape(types.shape) != 0
        counts = mask.sum(axis=1)
        populated = counts > 0
        if self.atomic and not populated.any():
            return {}

        if outputs is None:
            outputs = self.predict_batch(data, test_data, output=self.output)
        prediction = outputs[self.output]
        if self.atomic:
            shape = (*types.shape, self.ndof)
            prediction = prediction.reshape(shape)[mask]
            reference = test_data[self.label].reshape(shape)[mask]
        else:
            prediction = prediction.reshape(len(types), self.ndof)
            reference = test_data[self.label].reshape(len(types), self.ndof)
            if not selected.all():
                prediction, reference = prediction[selected], reference[selected]
                counts, populated = counts[selected], populated[selected]

        diff = np.subtract(prediction, reference, dtype=np.float64)
        squared = diff * diff
        errors = {"rmse": MetricTotal(float(squared.sum()), diff.size, "rms")}
        if not self.atomic and populated.any():
            frame_error = squared[populated]
            n = counts[populated, None]
            errors["rmse_sqrtn"] = MetricTotal(
                float((frame_error / n).sum()), frame_error.size, "rms"
            )
            errors["rmse_n"] = MetricTotal(
                float((frame_error / (n * n)).sum()), frame_error.size, "rms"
            )

        if context.detail_path is not None:
            if self.atomic:
                counts = counts[populated]
            context.write_detail(
                context.path(".out"),
                self._detail_blocks(reference, prediction, counts),
                header=self._detail_header(None if data.mixed_type else int(counts[0])),
            )

        return errors

    def _detail_blocks(
        self, reference: np.ndarray, prediction: np.ndarray, counts: np.ndarray
    ) -> Iterator[np.ndarray]:
        """Keep one row per frame, grouping only consecutive equal widths."""
        if not self.atomic:
            yield np.hstack((reference, prediction))
            return
        start = 0
        for count, run in groupby(counts):
            stop = start + sum(run)
            width = count * self.ndof
            yield np.hstack(
                (
                    reference[start:stop].reshape(-1, width),
                    prediction[start:stop].reshape(-1, width),
                )
            )
            start = stop

    def _detail_header(self, count: int | None) -> str:
        """Use numbered atom columns only for a fixed selection."""
        if count is None and self.atomic:
            return (
                "Each row lists all selected reference tensors, then predictions "
                f"in the same atom order. Components are {', '.join(self.components)}."
            )
        indices = range(1, count + 1) if count is not None and self.atomic else ("",)
        return " ".join(
            f"{prefix}_{component}{index}"
            for prefix in ("data", "pred")
            for index in indices
            for component in self.components
        )


class DipoleTester(TensorTester):
    """Test a dipole model."""

    components = ("x", "y", "z")
    report = (
        ("rmse", "Dipole  RMSE", None),
        ("rmse_sqrtn", "Dipole  RMSE/sqrtN", None),
        ("rmse_n", "Dipole  RMSE/N", None),
    )


class PolarTester(TensorTester):
    """Test a polarizability model."""

    components = ("pxx", "pxy", "pxz", "pyx", "pyy", "pyz", "pzx", "pzy", "pzz")
    report = (
        ("rmse", "Polarizability  RMSE", None),
        ("rmse_sqrtn", "Polarizability  RMSE/sqrtN", None),
        ("rmse_n", "Polarizability  RMSE/N", None),
    )
