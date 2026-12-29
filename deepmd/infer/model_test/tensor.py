# SPDX-License-Identifier: LGPL-3.0-or-later
"""Testing of atomic tensor models, such as dipole and polarizability."""

from collections.abc import (
    Iterator,
)
from itertools import (
    groupby,
)
from typing import (
    ClassVar,
)

import numpy as np

from deepmd.data.reader import (
    DeepmdData,
)
from deepmd.evaluation.metrics import (
    rmse,
)
from deepmd.infer.deep_tensor import (
    DeepTensor,
)
from deepmd.infer.inputs import (
    evaluate_batch,
)
from deepmd.infer.model_test.base import (
    ChunkContext,
    ModelTester,
    _detail_output_path,
)

__all__ = ["DipoleTester", "PolarTester", "TensorTester"]


class TensorTester(ModelTester):
    """Test a model of an atomic tensor, summed over atoms unless per-atom.

    A tensor model is evaluated over the atoms its selected types cover, so
    both the reported error and the detail layout follow from the number of
    such atoms. If a frame contains none, a global tensor still has a defined
    RMSE, but its atom-normalized errors and all atomic metrics are omitted.
    """

    #: Label of the per-frame quantity, and of its per-atom counterpart.
    label: ClassVar[str]
    atomic_label: ClassVar[str]
    #: Number of components of the tensor.
    ndof: ClassVar[int]
    #: Per-component names used in the detail header.
    components: ClassVar[tuple[str, ...]]

    def __init__(self, dp: DeepTensor, *, atomic: bool) -> None:
        super().__init__(dp, atomic=atomic)
        # An empty selection in the evaluator metadata denotes all types.
        self.selected_types = list(dp.get_sel_type()) or None

    def add_data_requirements(self, data: DeepmdData) -> None:
        """Declare the label a tensor test consumes."""
        super().add_data_requirements(data)
        data.add(
            self.atomic_label if self.atomic else self.label,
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
        test_data: dict,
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

        prediction = evaluate_batch(self.dp, data, test_data)
        if self.atomic:
            shape = (*types.shape, self.ndof)
            prediction = prediction.reshape(shape)[mask]
            reference = test_data[self.atomic_label].reshape(shape)[mask]
        else:
            # Global-only models already return one tensor per frame.
            if prediction.ndim == 3:
                prediction = prediction.sum(axis=1, where=mask[:, :, None])
            reference = test_data[self.label].reshape(len(types), self.ndof)

        diff = prediction - reference
        errors: dict[str, tuple[float, float]] = {"rmse": (rmse(diff), diff.size)}
        if not self.atomic and populated.any():
            frame_diff = diff[populated]
            n = counts[populated, None]
            errors["rmse_sqrtn"] = (rmse(frame_diff / np.sqrt(n)), frame_diff.size)
            errors["rmse_n"] = (rmse(frame_diff / n), frame_diff.size)

        if context.detail_path is not None:
            if self.atomic:
                counts = counts[populated]
            context.write_detail(
                _detail_output_path(context, ".out"),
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

    label = "dipole"
    atomic_label = "atom_dipole"
    ndof = 3
    components = ("x", "y", "z")
    report = (
        ("rmse", "Dipole  RMSE       : {}"),
        ("rmse_sqrtn", "Dipole  RMSE/sqrtN : {}"),
        ("rmse_n", "Dipole  RMSE/N     : {}"),
    )
    report_footer = "The unit of error is the same as the unit of provided label."
    per_system_only = ("rmse_sqrtn", "rmse_n")


class PolarTester(TensorTester):
    """Test a polarizability model."""

    label = "polarizability"
    atomic_label = "atom_polarizability"
    ndof = 9
    components = ("pxx", "pxy", "pxz", "pyx", "pyy", "pyz", "pzx", "pzy", "pzz")
    report = (
        ("rmse", "Polarizability  RMSE       : {}"),
        ("rmse_sqrtn", "Polarizability  RMSE/sqrtN : {}"),
        ("rmse_n", "Polarizability  RMSE/N     : {}"),
    )
    report_footer = "The unit of error is the same as the unit of provided label."
    per_system_only = ("rmse_sqrtn", "rmse_n")
