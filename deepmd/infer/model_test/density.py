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
        # The grid and the density are defined on grid points rather than on
        # atoms, and their extent (ngrid) is not known until the data is
        # loaded. They are declared frame-major so the loader keeps the
        # (nframes, ngrid, ndof) layout without reshaping to natoms.
        data.add(
            "grid",
            3,
            atomic=False,
            must=True,
            high_prec=True,
            special_shape="frame_major",
        )
        data.add(
            "density",
            1,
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
        # DeepDensity.eval requires the grid-point axis even for flat labels.
        grid = test_data["grid"].reshape(nframes, -1, 3)
        prediction = evaluate_batch(self.dp, data, test_data, grid=grid).reshape(
            nframes, -1
        )
        label = test_data["density"].reshape(nframes, -1)

        if context.detail_path is not None:
            _write_per_frame_details(
                context,
                suffix="density",
                reference=label,
                prediction=prediction,
            )

        return compute_error_stat(prediction, label).as_weighted_average_errors(
            "mae_density", "rmse_density"
        )
