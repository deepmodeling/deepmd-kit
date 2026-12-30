# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate frame properties, spectra, grid densities and atomic populations."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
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
from deepmd.evaluation.metrics import (
    compute_error_stat,
)

if TYPE_CHECKING:
    from deepmd.data.sources import (
        TestSystem,
    )


@dataclass(kw_only=True)
class PropertyTester(ModelTester):
    """Compare a frame vector and its optional per-atom contributions."""

    label: str
    atomic_label: str
    width: int
    suffix: ClassVar[str] = "property"
    per_atom_metrics: ClassVar[tuple[str, str] | None] = None
    report_footer = REFERENCE_UNITS
    report = (
        ("mae_property", "PROPERTY MAE", None),
        ("rmse_property", "PROPERTY RMSE", None),
        ("mae_aproperty", "Atomic PROPERTY MAE", None),
        ("rmse_aproperty", "Atomic PROPERTY RMSE", None),
    )
    per_system_only = ("mae_aproperty", "rmse_aproperty")

    def label_requirements(self) -> list[DataRequirementItem]:
        fields = [
            DataRequirementItem(self.label, self.width, must=True, high_prec=True)
        ]
        if self.atomic:
            fields.append(
                DataRequirementItem(
                    self.atomic_label,
                    self.width,
                    atomic=True,
                    must=True,
                    high_prec=True,
                )
            )
        return fields

    def evaluate_chunk(
        self,
        data: TestSystem,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """Compare frame components and real atomic components."""
        nframes, natoms = test_data["type"].shape
        fields = (self.label, self.atomic_label) if self.atomic else (self.label,)
        outputs = self.predict_batch(data, test_data, atomic=self.atomic, output=fields)
        prediction = outputs[self.label].reshape(nframes, self.width)
        reference = test_data[self.label].reshape(nframes, self.width)
        errors = compute_error_stat(prediction, reference).totals(
            f"mae_{self.suffix}", f"rmse_{self.suffix}"
        )
        if context.detail_path is not None:
            context.write_frames(self.suffix, reference, prediction)

        real = test_data["type"] >= 0
        if self.per_atom_metrics is not None:
            counts = real.sum(axis=1)
            populated = counts > 0
            if populated.any():
                size = counts[populated, None]
                normalized = compute_error_stat(
                    prediction[populated] / size, reference[populated] / size
                )
                errors.update(normalized.totals(*self.per_atom_metrics))

        if self.atomic:
            key = self.atomic_label
            shape = (nframes, natoms, self.width)
            pred, ref = outputs[key].reshape(shape), test_data[key].reshape(shape)
            if real.any():
                errors.update(
                    compute_error_stat(pred[real], ref[real]).totals(
                        *self.per_system_only
                    )
                )
            if context.detail_path is not None:
                context.write_frames(f"a{self.suffix}", ref, pred, real)

        return errors


class DosTester(PropertyTester):
    """Report the spectrum both per frame and per real atom."""

    suffix = "dos"
    report_footer = None
    per_atom_metrics = ("mae_dosa", "rmse_dosa")
    report = (
        ("mae_dos", "DOS MAE", "Occupation/eV"),
        ("rmse_dos", "DOS RMSE", "Occupation/eV"),
        ("mae_dosa", "DOS MAE/Natoms", "Occupation/eV"),
        ("rmse_dosa", "DOS RMSE/Natoms", "Occupation/eV"),
        ("mae_ados", "Atomic DOS MAE", "Occupation/eV"),
        ("rmse_ados", "Atomic DOS RMSE", "Occupation/eV"),
    )
    per_system_only = ("mae_ados", "rmse_ados")


class DensityTester(ModelTester):
    """Compare electron density at the query points included by the model."""

    report_footer = REFERENCE_UNITS
    report = (
        ("mae_density", "DENSITY MAE", None),
        ("rmse_density", "DENSITY RMSE", None),
    )

    def label_requirements(self) -> list[DataRequirementItem]:
        return [
            DataRequirementItem(
                key, width, must=True, high_prec=True, special_shape="frame_major"
            )
            for key, width in (("grid", 3), ("density", 1))
        ]

    def evaluate_chunk(
        self,
        data: TestSystem,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """A query without neighbors remains valid unless the center is excluded."""
        nframes = len(test_data["type"])
        grid = test_data["grid"].reshape(nframes, -1, 3)
        outputs = self.predict_batch(data, test_data, grid=grid, atomic=True)
        prediction = outputs["density"].reshape(nframes, -1)
        label = test_data["density"].reshape(prediction.shape)
        mask = outputs["mask"].reshape(prediction.shape).astype(bool, copy=False)
        if not mask.any():
            return {}
        if context.detail_path is not None:
            context.write_frames("density", label, prediction, mask)
        if not mask.all():
            prediction, label = prediction[mask], label[mask]
        return compute_error_stat(prediction, label).totals(
            "mae_density", "rmse_density"
        )


class PopulationTester(ModelTester):
    """Compare both spin channels on the atoms included by the model."""

    report = (
        ("mae_population", "Atomic population MAE", "electrons"),
        ("rmse_population", "Atomic population RMSE", "electrons"),
    )

    def label_requirements(self) -> list[DataRequirementItem]:
        return [
            DataRequirementItem(
                "atom_population", 2, atomic=True, must=True, high_prec=True
            )
        ]

    def evaluate_chunk(
        self,
        data: TestSystem,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """Pool the two components of every included atom in frame order."""
        outputs = self.predict_batch(data, test_data, atomic=True)
        mask = outputs["mask"].reshape(-1).astype(bool)
        mask &= test_data["type"].reshape(-1) >= 0
        if not mask.any():
            return {}
        prediction = outputs["population"].reshape(-1, 2)[mask]
        reference = test_data["atom_population"].reshape(-1, 2)[mask]
        if context.detail_path is not None:
            context.write_detail(
                context.path(".population.out"),
                np.hstack((reference, prediction)),
                header=f"{context.system} - data_alpha data_beta pred_alpha pred_beta",
            )
        return compute_error_stat(prediction, reference).totals(
            "mae_population", "rmse_population"
        )
