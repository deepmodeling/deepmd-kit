# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate frame properties, spectra, grid densities and atomic populations."""

from dataclasses import (
    dataclass,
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
from deepmd.evaluation.metrics import (
    compute_error_stat,
)


@dataclass(kw_only=True)
class PropertyTester(ModelTester):
    """Compare a frame vector and its optional per-atom contributions."""

    label: str
    atomic_label: str
    width: int
    suffix: ClassVar[str] = "property"
    per_atom_metrics: ClassVar[tuple[str, str] | None] = None
    report = (
        ("mae_property", "PROPERTY MAE            : {} units"),
        ("rmse_property", "PROPERTY RMSE           : {} units"),
        ("mae_aproperty", "Atomic PROPERTY MAE     : {} units"),
        ("rmse_aproperty", "Atomic PROPERTY RMSE    : {} units"),
    )
    per_system_only = ("mae_aproperty", "rmse_aproperty")

    def add_data_requirements(self, data: DeepmdData) -> None:
        super().add_data_requirements(data)
        data.add(self.label, self.width, atomic=False, must=True, high_prec=True)
        if self.atomic:
            data.add(
                self.atomic_label, self.width, atomic=True, must=True, high_prec=True
            )

    def evaluate_chunk(
        self,
        data: DeepmdData,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """Compare frame components and real atomic components."""
        nframes, natoms = test_data["type"].shape
        fields = (self.label, self.atomic_label) if self.atomic else (self.label,)
        outputs = self.predict(data, test_data, atomic=self.atomic, output=fields)
        prediction = outputs[self.label].reshape(nframes, self.width)
        reference = test_data[self.label].reshape(nframes, self.width)
        errors = compute_error_stat(prediction, reference).totals(
            f"mae_{self.suffix}", f"rmse_{self.suffix}"
        )
        if context.detail_file is not None:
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
            if context.detail_file is not None:
                context.write_frames(f"a{self.suffix}", ref, pred, real)

        return errors


class DosTester(PropertyTester):
    """Report the spectrum both per frame and per real atom."""

    suffix = "dos"
    per_atom_metrics = ("mae_dosa", "rmse_dosa")
    report = (
        ("mae_dos", "DOS MAE            : {} Occupation/eV"),
        ("rmse_dos", "DOS RMSE           : {} Occupation/eV"),
        ("mae_dosa", "DOS MAE/Natoms     : {} Occupation/eV"),
        ("rmse_dosa", "DOS RMSE/Natoms    : {} Occupation/eV"),
        ("mae_ados", "Atomic DOS MAE     : {} Occupation/eV"),
        ("rmse_ados", "Atomic DOS RMSE    : {} Occupation/eV"),
    )
    per_system_only = ("mae_ados", "rmse_ados")


class DensityTester(ModelTester):
    """Compare electron density at the query points included by the model."""

    report = (
        ("mae_density", "DENSITY MAE             : {} units"),
        ("rmse_density", "DENSITY RMSE            : {} units"),
    )

    def add_data_requirements(self, data: DeepmdData) -> None:
        super().add_data_requirements(data)
        for key, width in (("grid", 3), ("density", 1)):
            data.add(
                key,
                width,
                atomic=False,
                must=True,
                high_prec=True,
                special_shape="frame_major",
            )

    def evaluate_chunk(
        self,
        data: DeepmdData,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """A query without neighbors remains valid unless the center is excluded."""
        nframes = len(test_data["type"])
        grid = test_data["grid"].reshape(nframes, -1, 3)
        outputs = self.predict(data, test_data, grid=grid, atomic=True)
        prediction = outputs["density"].reshape(nframes, -1)
        label = test_data["density"].reshape(prediction.shape)
        mask = outputs["mask"].reshape(prediction.shape).astype(bool, copy=False)
        if not mask.any():
            return {}
        if context.detail_file is not None:
            context.write_frames("density", label, prediction, mask)
        if not mask.all():
            prediction, label = prediction[mask], label[mask]
        return compute_error_stat(prediction, label).totals(
            "mae_density", "rmse_density"
        )


class PopulationTester(ModelTester):
    """Compare both spin channels on the atoms included by the model."""

    report = (
        ("mae_population", "Atomic population MAE   : {} electrons"),
        ("rmse_population", "Atomic population RMSE  : {} electrons"),
    )

    def add_data_requirements(self, data: DeepmdData) -> None:
        super().add_data_requirements(data)
        data.add("atom_population", 2, atomic=True, must=True, high_prec=True)

    def evaluate_chunk(
        self,
        data: DeepmdData,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """Pool the two components of every included atom in frame order."""
        outputs = self.predict(data, test_data, atomic=True)
        mask = outputs["mask"].reshape(-1).astype(bool)
        mask &= test_data["type"].reshape(-1) >= 0
        if not mask.any():
            return {}
        prediction = outputs["population"].reshape(-1, 2)[mask]
        reference = test_data["atom_population"].reshape(-1, 2)[mask]
        if context.detail_file is not None:
            context.write_detail(
                context.group_path(".population.out"),
                np.hstack((reference, prediction)),
                header=f"{context.system} - data_alpha data_beta pred_alpha pred_beta",
            )
        return compute_error_stat(prediction, reference).totals(
            "mae_population", "rmse_population"
        )
