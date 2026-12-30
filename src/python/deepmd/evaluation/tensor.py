# SPDX-License-Identifier: LGPL-3.0-or-later
"""Testing of atomic tensor models, such as dipole and polarizability."""

from collections.abc import (
    Iterator,
)
from dataclasses import (
    dataclass,
)
from itertools import (
    groupby,
)
from typing import (
    Any,
    ClassVar,
)

import numpy as np

from deepmd.data.array.reader import (
    DeepmdData,
)
from deepmd.evaluation.dataset import (
    ChunkContext,
    ModelTester,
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
    components: ClassVar[tuple[str, ...]]
    report_footer = "The unit of error is the same as the unit of provided label."
    per_system_only = ("rmse_sqrtn", "rmse_n")
    selected_types: list[int] | None = None

    def add_data_requirements(self, data: DeepmdData) -> None:
        """Declare the label a tensor test consumes."""
        super().add_data_requirements(data)
        data.add(
            self.label,
            self.ndof,
            atomic=self.atomic,
            must=True,
            high_prec=False,
            type_sel=self.selected_types if self.atomic else None,
            output_natoms_for_type_sel=True,
        )

    def evaluate_chunk(
        self,
        data: DeepmdData,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """Evaluate one chunk of a tensor test."""
        types = test_data["type"]
        mask = types >= 0
        if self.selected_types is not None:
            mask &= np.isin(types, self.selected_types)
        counts = mask.sum(axis=1)
        populated = counts > 0
        if self.atomic and not populated.any():
            return {}

        outputs = self.predict(data, test_data, atomic=self.atomic, output=self.output)
        prediction = outputs[self.output]
        if self.atomic:
            shape = (*types.shape, self.ndof)
            prediction = prediction.reshape(shape)[mask]
            reference = test_data[self.label].reshape(shape)[mask]
        else:
            prediction = prediction.reshape(len(types), self.ndof)
            reference = test_data[self.label].reshape(len(types), self.ndof)

        diff = np.subtract(prediction, reference, dtype=np.float64)
        squared = diff * diff
        errors = {"rmse": (float(squared.sum()), diff.size)}
        if not self.atomic and populated.any():
            frame_error = squared[populated]
            n = counts[populated, None]
            errors["rmse_sqrtn"] = (float((frame_error / n).sum()), frame_error.size)
            errors["rmse_n"] = (float((frame_error / (n * n)).sum()), frame_error.size)

        if context.detail_path is not None:
            if self.atomic:
                counts = counts[populated]
            context.write_detail(
                context.group_path(".out"),
                self._detail_blocks(reference, prediction, counts),
                header=self._detail_header(int(counts[0])),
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

    def _detail_header(self, sel_natoms: int) -> str:
        """Return the detail-file header for the layout in use."""
        if not self.atomic:
            return " ".join(
                [f"data_{name}" for name in self.components]
                + [f"pred_{name}" for name in self.components]
            )
        return " ".join(
            [
                f"{prefix}_{name}{number}"
                for prefix in ("data", "pred")
                for number in range(1, sel_natoms + 1)
                for name in self.components
            ]
        )


class DipoleTester(TensorTester):
    """Test a dipole model."""

    components = ("x", "y", "z")
    report = (
        ("rmse", "Dipole  RMSE       : {}"),
        ("rmse_sqrtn", "Dipole  RMSE/sqrtN : {}"),
        ("rmse_n", "Dipole  RMSE/N     : {}"),
    )


class PolarTester(TensorTester):
    """Test a polarizability model."""

    components = ("pxx", "pxy", "pxz", "pyx", "pyy", "pyz", "pzx", "pzy", "pzz")
    report = (
        ("rmse", "Polarizability  RMSE       : {}"),
        ("rmse_sqrtn", "Polarizability  RMSE/sqrtN : {}"),
        ("rmse_n", "Polarizability  RMSE/N     : {}"),
    )
