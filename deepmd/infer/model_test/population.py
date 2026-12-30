# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluation of atomic electron populations."""

import numpy as np

from deepmd.data.reader import (
    DeepmdData,
)
from deepmd.evaluation.metrics import (
    compute_error_stat,
)
from deepmd.infer.inputs import (
    evaluate_batch,
)
from deepmd.infer.model_test.base import (
    ChunkContext,
    ModelTester,
    _detail_output_path,
)

__all__ = ["PopulationTester"]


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
        test_data: dict,
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """Pool the two components of every included atom in frame order."""
        # Request the inclusion mask alongside the public population array.
        outputs = evaluate_batch(
            self.dp, data, test_data, evaluate=self.dp.deep_eval.eval, atomic=True
        )
        mask = outputs["mask"].reshape(-1).astype(bool)
        if not mask.any():
            return {}
        prediction = outputs["population"].reshape(-1, 2)[mask]
        reference = test_data["atom_population"].reshape(-1, 2)[mask]
        if context.detail_path is not None:
            context.write_detail(
                _detail_output_path(context, ".population.out"),
                np.hstack((reference, prediction)),
                header=f"{context.system} - data_alpha data_beta pred_alpha pred_beta",
            )
        return compute_error_stat(prediction, reference).as_weighted_average_errors(
            "mae_population", "rmse_population"
        )
