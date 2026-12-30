# SPDX-License-Identifier: LGPL-3.0-or-later
"""Scikit-learn pipelines shared by adaptation and cross-validation."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from sklearn.pipeline import (
        Pipeline,
    )


def build_regressor(predictor_type: str, seed: int, n_outputs: int = 1) -> Pipeline:
    """Scale pooled features and fit one estimator per output or a joint MLP."""
    from sklearn.pipeline import (
        make_pipeline,
    )
    from sklearn.preprocessing import (
        StandardScaler,
    )

    if predictor_type in ("linear", "ridge"):
        from sklearn.linear_model import (
            Ridge,
        )

        estimator = Ridge(alpha=1.0, random_state=seed)
    elif predictor_type == "rf":
        from sklearn.ensemble import (
            RandomForestRegressor,
        )

        estimator = RandomForestRegressor(n_estimators=100, random_state=seed)
    elif predictor_type == "mlp":
        from sklearn.neural_network import (
            MLPRegressor,
        )

        estimator = MLPRegressor(
            hidden_layer_sizes=(512, 512, 256),
            max_iter=2000,
            alpha=0.0,
            learning_rate_init=1e-3,
            random_state=seed,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
        )
    else:
        raise ValueError(
            f"Unknown predictor type: {predictor_type!r}. "
            "Supported: 'rf', 'linear'/'ridge', 'mlp'."
        )

    if n_outputs > 1 and predictor_type != "mlp":
        from sklearn.multioutput import (
            MultiOutputRegressor,
        )

        estimator = MultiOutputRegressor(estimator)
    return make_pipeline(StandardScaler(), estimator)
