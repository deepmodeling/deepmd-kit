# SPDX-License-Identifier: LGPL-3.0-or-later
"""Testing of models predicting charge density on grid points."""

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
    _write_per_frame_details,
)

__all__ = ["DensityTester"]


class DensityTester(ModelTester):
    """Test a model of charge density on grid points."""

    report = (
        ("mae_density", "DENSITY MAE             : {} units"),
        ("rmse_density", "DENSITY RMSE            : {} units"),
    )

    def add_data_requirements(self, data: DeepmdData) -> None:
        """Declare the labels a density test consumes."""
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
        test_data: dict,
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """Evaluate one chunk of a density test."""
        nframes = test_data["box"].shape[0]
        grid = test_data["grid"].reshape(nframes, -1, 3)
        outputs = evaluate_batch(
            self.dp,
            data,
            test_data,
            evaluate=self.dp._eval_grid,
            grid=grid,
            atomic=True,
        )
        prediction = outputs["density"]
        label = test_data["density"].reshape(prediction.shape)
        # A query with no neighbors is valid unless the model excludes its center.
        mask = outputs["mask"].astype(bool, copy=False)
        if not mask.any():
            return {}

        if context.detail_path is not None:
            _write_per_frame_details(
                context,
                suffix="density",
                reference=label,
                prediction=prediction,
                mask=mask,
            )

        if not mask.all():
            prediction, label = prediction[mask], label[mask]
        return compute_error_stat(prediction, label).as_weighted_average_errors(
            "mae_density", "rmse_density"
        )
