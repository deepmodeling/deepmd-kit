# SPDX-License-Identifier: LGPL-3.0-or-later
"""Testing of frame properties and their atomic contributions."""

from typing import (
    ClassVar,
)

from deepmd.data.reader import (
    DeepmdData,
)
from deepmd.evaluation.metrics import (
    compute_error_stat,
    compute_per_atom_error_stat,
)
from deepmd.infer.inputs import (
    evaluate_batch,
)
from deepmd.infer.model_test.base import (
    ChunkContext,
    ModelTester,
    _write_per_frame_details,
)

__all__ = ["PropertyTester"]


class PropertyTester(ModelTester):
    """Test a per-frame vector and its optional per-atom contributions."""

    suffix: ClassVar[str] = "property"
    per_atom_metrics: ClassVar[tuple[str, str] | None] = None
    report = (
        ("mae_property", "PROPERTY MAE            : {} units"),
        ("rmse_property", "PROPERTY RMSE           : {} units"),
        ("mae_aproperty", "Atomic PROPERTY MAE     : {} units"),
        ("rmse_aproperty", "Atomic PROPERTY RMSE    : {} units"),
    )
    per_system_only = ("mae_aproperty", "rmse_aproperty")

    def _field(self) -> tuple[str, int]:
        """Return the label name and component count of the selected head."""
        return self.dp.get_var_name(), self.dp.task_dim

    def add_data_requirements(self, data: DeepmdData) -> None:
        """Declare the frame and atomic labels of the same width."""
        super().add_data_requirements(data)
        label, width = self._field()
        data.add(label, width, atomic=False, must=True, high_prec=True)
        if self.atomic:
            data.add(f"atom_{label}", width, atomic=True, must=True, high_prec=True)

    def evaluate_chunk(
        self,
        data: DeepmdData,
        test_data: dict,
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """Compare all frame components and only real atomic components."""
        label, width = self._field()
        nframes, natoms = test_data["type"].shape
        outputs = evaluate_batch(self.dp, data, test_data, atomic=self.atomic)
        prediction = outputs[0].reshape(nframes, width)
        reference = test_data[label].reshape(nframes, width)
        errors = compute_error_stat(prediction, reference).as_weighted_average_errors(
            f"mae_{self.suffix}", f"rmse_{self.suffix}"
        )
        if context.detail_path is not None:
            _write_per_frame_details(
                context, suffix=self.suffix, reference=reference, prediction=prediction
            )

        if not self.atomic and self.per_atom_metrics is None:
            return errors
        real = test_data["type"] >= 0
        if self.per_atom_metrics is not None:
            normalized = compute_per_atom_error_stat(
                prediction, reference, real.sum(axis=1)
            )
            if normalized is not None:
                errors.update(
                    normalized.as_weighted_average_errors(*self.per_atom_metrics)
                )

        if self.atomic:
            atom_prediction = outputs[1].reshape(nframes, natoms, width)
            atom_reference = test_data[f"atom_{label}"].reshape(nframes, natoms, width)
            if real.any():
                errors.update(
                    compute_error_stat(
                        atom_prediction[real], atom_reference[real]
                    ).as_weighted_average_errors(*self.per_system_only)
                )
            if context.detail_path is not None:
                _write_per_frame_details(
                    context,
                    suffix=f"a{self.suffix}",
                    reference=atom_reference,
                    prediction=atom_prediction,
                )

        return errors
