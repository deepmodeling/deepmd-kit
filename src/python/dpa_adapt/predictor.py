# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inference and committee estimates for fitted scikit-learn predictors."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from dpa_adapt._validation import (
    validate_predictor_path,
)
from dpa_adapt.data.loader import (
    load_data,
    load_labels,
)
from dpa_adapt.descriptors import (
    DescriptorExtractor,
)
from dpa_adapt.evaluation import (
    DotDict,
    evaluate_regressor,
)

if TYPE_CHECKING:
    import dpdata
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


def _rf_tree_predictions(est: Any, features: np.ndarray) -> np.ndarray:
    """Return RF per-tree predictions with shape ``(n_trees, n_frames, dim)``."""
    from sklearn.ensemble import (
        RandomForestRegressor,
    )
    from sklearn.multioutput import (
        MultiOutputRegressor,
    )

    if isinstance(est, MultiOutputRegressor):
        per_output = []
        for rf in est.estimators_:
            if not isinstance(rf, RandomForestRegressor):
                raise TypeError(
                    "Expected MultiOutputRegressor(RandomForestRegressor), "
                    f"got wrapped estimator {type(rf).__name__!r}."
                )
            per_output.append(
                np.array([tree.predict(features) for tree in rf.estimators_])
            )
        return np.stack(per_output, axis=-1)

    if isinstance(est, RandomForestRegressor):
        tree_preds = np.array([tree.predict(features) for tree in est.estimators_])
        return tree_preds.reshape(len(est.estimators_), -1, 1)

    raise TypeError(
        "RF uncertainty requires RandomForestRegressor or "
        f"MultiOutputRegressor(RandomForestRegressor), got {type(est).__name__!r}."
    )


class DPAPredictor:
    """
    Predict properties or fit a committee from a trusted scikit-learn bundle.

    Parameters
    ----------
    model_path : str
        Path to a trusted sklearn predictor bundle from ``DPAFineTuner.freeze()``.
    n_committee : int
        Number of committee members for uncertainty estimation.
        Default 1 uses the single estimator from the bundle unchanged.
    """

    def __init__(self, model_path: str, n_committee: int = 1) -> None:
        import torch

        validate_predictor_path(model_path)
        # The trusted predictor bundle stores the fitted scikit-learn estimator.
        bundle = torch.load(model_path, map_location="cpu", weights_only=False)
        if not isinstance(bundle, dict) or "predictor" not in bundle:
            raise ValueError("Expected a dpa_adapt predictor bundle from freeze().")

        fmt = bundle.get("format_version")
        if fmt is not None and fmt != 1:
            raise ValueError(
                f"Unsupported frozen-model format version {fmt}. "
                "This version of dpa_adapt only supports format_version 1. "
                "Re-freeze the model with the current dpa_adapt version."
            )

        if "pooling" not in bundle:
            raise ValueError(
                "The predictor bundle has no pooling method. "
                "Save the fitted model again with freeze()."
            )

        self._predictor = bundle["predictor"]
        self._target_key = bundle["target_key"]
        self._task_dim = bundle["task_dim"]
        self._extractor = DescriptorExtractor(
            bundle["pretrained"],
            bundle.get("model_branch"),
            bundle["pooling"],
            bundle["type_map"],
        )
        self._condition_manager = bundle.get("condition_manager")
        self._fparam_dim = bundle.get("fparam_dim", 0)
        self.n_committee = n_committee

    def fit(
        self,
        data: str | list[str],
        target_key: str | list[str] | None = None,
        labels: np.ndarray | None = None,
        fmt: str | None = None,
    ) -> None:
        """Train committee members for uncertainty estimation.

        Only valid when *n_committee* > 1.  Clones the frozen sklearn
        pipeline *n_committee* times with different random seeds and
        stores the ensemble as ``self.estimators_``.  Also computes
        ``self.uncertainty_threshold_`` (95th-percentile train-set std).
        """
        if self.n_committee <= 1:
            raise RuntimeError(
                "fit() requires n_committee > 1. "
                "The single-estimator predictor is ready to use as-is."
            )

        from sklearn.base import (
            clone,
        )

        if target_key is not None and labels is not None:
            raise ValueError("target_key and labels are mutually exclusive")
        if target_key is None and labels is None:
            raise ValueError("Either target_key or labels must be provided")

        systems = load_data(data, fmt=fmt)
        features = self._extractor.transform(
            systems, self._condition_manager, self._fparam_dim
        )

        if labels is not None:
            y = np.asarray(labels)
        else:
            y = load_labels(systems, target_key)

        y_flat = y.ravel() if y.ndim == 1 or y.shape[-1] == 1 else y

        self.estimators_ = []
        for seed in range(self.n_committee):
            est = clone(self._predictor)
            if "random_state" in est[-1].get_params(deep=False):
                est[-1].set_params(random_state=seed)
            est.fit(features, y_flat)
            self.estimators_.append(est)

        preds = np.array([e.predict(features) for e in self.estimators_])
        preds = preds.reshape(self.n_committee, -1, self._task_dim)
        self.uncertainty_threshold_ = float(np.percentile(np.std(preds, axis=0), 95))

    def predict(
        self,
        data: str | list[str],
        fmt: str | None = None,
        return_uncertainty: bool = False,
    ) -> DotDict:
        """
        Run inference on ``data``.

        fparam is automatically read from ``set.*/fparam.npy`` when the
        model was fit with fparam.

        Parameters
        ----------
        data : str | list[str]
            Path(s) to deepmd/npy system directories.
        fmt : str, optional
            dpdata input format.
        return_uncertainty : bool
            When True, include ``"uncertainty"`` (per-sample std) in the
            result.  Behaviour depends on estimator type and committee
            configuration.

        Returns
        -------
        DotDict
            ``predictions`` : np.ndarray, shape (n_frames, task_dim)
            ``uncertainty`` : np.ndarray, shape (n_frames, task_dim)  (if requested)
        """
        return self._predict(load_data(data, fmt=fmt), return_uncertainty)

    def _predict(
        self, systems: list[dpdata.System], return_uncertainty: bool = False
    ) -> DotDict:
        features = self._extractor.transform(
            systems, self._condition_manager, self._fparam_dim
        )

        if return_uncertainty:
            return self._predict_with_uncertainty(features)

        if self.n_committee > 1:
            preds = np.array([e.predict(features) for e in self.estimators_])
            preds = preds.reshape(self.n_committee, -1, self._task_dim)
            return DotDict({"predictions": np.mean(preds, axis=0)})

        raw = self._predictor.predict(features)
        predictions = np.asarray(raw).reshape(-1, self._task_dim)
        return DotDict({"predictions": predictions})

    def _predict_with_uncertainty(self, features: np.ndarray) -> DotDict:
        """Per-estimator uncertainty dispatch."""
        from sklearn.ensemble import (
            RandomForestRegressor,
        )
        from sklearn.linear_model import (
            Ridge,
        )
        from sklearn.multioutput import (
            MultiOutputRegressor,
        )

        head = self._predictor[-1]
        base = head.estimator if isinstance(head, MultiOutputRegressor) else head
        if isinstance(base, RandomForestRegressor):
            transformed = self._predictor[:-1].transform(features)
            tree_preds = _rf_tree_predictions(head, transformed)
            tree_preds = tree_preds.reshape(tree_preds.shape[0], -1, self._task_dim)
            return DotDict(
                {
                    "predictions": np.mean(tree_preds, axis=0),
                    "uncertainty": np.std(tree_preds, axis=0),
                }
            )

        if isinstance(base, Ridge):
            raise ValueError(
                "Ridge regression has a unique closed-form solution and "
                "cannot produce uncertainty estimates. "
                "Use estimator='rf' or estimator='mlp' for uncertainty."
            )

        if self.n_committee > 1:
            preds = np.array([e.predict(features) for e in self.estimators_])
            preds = preds.reshape(self.n_committee, -1, self._task_dim)
            return DotDict(
                {
                    "predictions": np.mean(preds, axis=0),
                    "uncertainty": np.std(preds, axis=0),
                }
            )

        raise RuntimeError(
            f"Uncertainty estimation requires either estimator='rf' "
            f"or n_committee > 1 (for committee-based uncertainty). "
            f"Got estimator={type(base).__name__!r} "
            f"with n_committee={self.n_committee}."
        )

    def evaluate(self, data: str | list[str], fmt: str | None = None) -> DotDict:
        """
        Predict on ``data`` and compute evaluation metrics against stored labels.

        Parameters
        ----------
        data : str | list[str]
            Path(s) to deepmd/npy system directories with label files.
        fmt : str, optional
            dpdata input format.

        Returns
        -------
        DotDict
            mae, rmse, r2 : float
            predictions   : np.ndarray, shape (n_frames, task_dim)
            labels        : np.ndarray, shape (n_frames, task_dim)
        """
        systems = load_data(data, fmt=fmt)
        result = self._predict(systems)
        labels = load_labels(systems, self._target_key)
        return evaluate_regressor(result.predictions, labels, self._target_key)
