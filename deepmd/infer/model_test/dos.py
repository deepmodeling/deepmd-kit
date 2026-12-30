# SPDX-License-Identifier: LGPL-3.0-or-later
"""Testing of density-of-states models."""

from deepmd.infer.model_test.property import (
    PropertyTester,
)

__all__ = ["DosTester"]


class DosTester(PropertyTester):
    """Test the density of states, including its per-atom normalization."""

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

    def _field(self) -> tuple[str, int]:
        return "dos", self.dp.numb_dos
