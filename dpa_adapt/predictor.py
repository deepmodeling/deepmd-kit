# SPDX-License-Identifier: LGPL-3.0-or-later
# dpa_adapt/predictor.py

from typing import (
    Any,
)

import numpy as np

from dpa_adapt.conditions import (
    DPAConditionError,
)
from dpa_adapt.data.loader import (
    load_data,
)
from dpa_adapt.utils.dotdict import (
    DotDict,
)


def _unwrap_multioutput(est: Any) -> Any:
    """If *est* is a ``MultiOutputRegressor``, return the wrapped estimator."""
    from sklearn.multioutput import (
        MultiOutputRegressor,
    )

    if isinstance(est, MultiOutputRegressor):
        return est.estimator
    return est


def _is_rf(est: Any) -> bool:
    from sklearn.ensemble import (
        RandomForestRegressor,
    )

    return isinstance(_unwrap_multioutput(est), RandomForestRegressor)


def _is_ridge(est: Any) -> bool:
    from sklearn.linear_model import (
        Ridge,
    )

    return isinstance(_unwrap_multioutput(est), Ridge)


def _is_mlp(est: Any) -> bool:
    from sklearn.neural_network import (
        MLPRegressor,
    )

    return isinstance(est, MLPRegressor)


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
    Read-only inference wrapper for a frozen DPA+sklearn bundle.

    Parameters
    ----------
    model_path : str
        Path to a frozen model file produced by ``DPAFineTuner.freeze()``.
    n_committee : int
        Number of committee members for uncertainty estimation.
        Default 1 uses the single estimator from the bundle unchanged.
    """

    def __init__(self, model_path: str, n_committee: int = 1) -> None:
        from dpa_adapt._backend import (
            load_torch_file,
        )

        bundle = load_torch_file(model_path)

        # Reject bundles from future versions we cannot read.
        fmt = bundle.get("format_version")
        if fmt is not None and fmt != 1:
            raise ValueError(
                f"Unsupported frozen-model format version {fmt}. "
                "This version of dpa_adapt only supports format_version 1. "
                "Re-freeze the model with the current dpa_adapt version."
            )

        # Detect models frozen with dpa_adapt <0.2 (missing modern metadata).
        if "predictor" in bundle and "pooling" not in bundle:
            raise ValueError(
                "This model was frozen with dpa_adapt <0.2. "
                "Re-freeze with the current version: "
                "model.freeze(output_dir)."
            )

        self._predictor = bundle["predictor"]
        self._target_key = bundle["target_key"]  # str or list[str]
        self._type_map = bundle["type_map"]
        self._task_dim = bundle["task_dim"]
        self._pretrained = bundle["pretrained"]
        self._model_branch = bundle.get("model_branch")
        self._pooling = bundle["pooling"]
        self._condition_manager = bundle.get("condition_manager")
        self._fparam_dim = bundle.get("fparam_dim", 0)
        self.n_committee = n_committee

        # Detect estimator type from the final pipeline step.
        final_est = self._predictor.steps[-1][1]
        if _is_rf(final_est):
            self._estimator_type = "rf"
        elif _is_ridge(final_est):
            self._estimator_type = "ridge"
        elif _is_mlp(final_est):
            self._estimator_type = "mlp"
        else:
            self._estimator_type = "unknown"

        from dpa_adapt.finetuner import (
            DPAFineTuner,
        )

        # TODO: replace with dedicated DescriptorExtractor class after refactor.
        # For now, DPAFineTuner is reused purely as a descriptor feature extractor.
        self._extractor = DPAFineTuner(
            pretrained=self._pretrained,
            model_branch=self._model_branch,
            predictor="linear",
            pooling=self._pooling,
            type_map=self._type_map,
            fparam_dim=self._fparam_dim,
        )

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

        from dpa_adapt.finetuner import (
            _load_labels,
        )

        if target_key is not None and labels is not None:
            raise ValueError("target_key and labels are mutually exclusive")
        if target_key is None and labels is None:
            raise ValueError("Either target_key or labels must be provided")

        systems = load_data(data, fmt=fmt)
        features = self._extract_and_condition(systems)
        if labels is not None:
            y = np.asarray(labels)
        else:
            y = _load_labels(systems, target_key)

        expected = (len(features), self._task_dim)
        if y.ndim == 1:
            y = y[:, None]
        if y.shape != expected:
            raise ValueError(f"Expected labels with shape {expected}, got {y.shape}")
        y_flat = y.ravel() if self._task_dim == 1 else y

        members = []
        for seed in range(self.n_committee):
            est = clone(self._predictor)
            head = est[-1]
            params = {
                k: seed
                for k in head.get_params()
                if k.split("__")[-1] == "random_state"
            }
            head.set_params(**params)
            est.fit(features, y_flat)
            members.append(est)

        preds = self._member_predictions(members, features)
        threshold = float(np.percentile(preds.std(axis=0), 95))
        self.estimators_ = members
        self.uncertainty_threshold_ = threshold
        if target_key is not None:
            self._target_key = (
                target_key.copy() if isinstance(target_key, list) else target_key
            )

    def _member_predictions(self, members: list, features: np.ndarray) -> np.ndarray:
        """Return one prediction per member, input frame and target."""
        predictions = np.stack([member.predict(features) for member in members])
        if predictions.ndim == 2:
            predictions = predictions[..., None]
        if predictions.shape != (len(members), len(features), self._task_dim):
            raise ValueError(
                f"Unexpected committee prediction shape {predictions.shape}"
            )
        return predictions

    def _extract_and_condition(self, systems: list) -> np.ndarray:
        from dpa_adapt.finetuner import (
            _read_fparam_from_systems,
        )

        if self._extractor._model is None:
            self._extractor._model = self._extractor._load_descriptor_model()
        self._extractor._validate_type_map(self._type_map, systems)
        features = self._extractor._extract_features(systems)

        if self._condition_manager is not None:
            try:
                conditions = _read_fparam_from_systems(
                    systems,
                    expected_dim=self._fparam_dim if self._fparam_dim else None,
                )
            except DPAConditionError as e:
                raise DPAConditionError(
                    "This model was fit with fparam but set.*/fparam.npy "
                    f"could not be read from the prediction data: {e}"
                ) from e
            X_cond = self._condition_manager.transform(conditions)
            features = np.concatenate([features, X_cond], axis=1)

        return features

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
            Reserved for future format support.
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
        if return_uncertainty and self._estimator_type in ("ridge", "linear"):
            raise ValueError(
                "Ridge regression has a unique closed-form solution and "
                "cannot produce uncertainty estimates. "
                "Use estimator='rf' or estimator='mlp' for uncertainty."
            )

        if self.n_committee > 1 and not hasattr(self, "estimators_"):
            raise RuntimeError("Call fit() before predicting with a committee.")
        features = self._extract_and_condition(load_data(data, fmt=fmt))
        if self.n_committee > 1:
            preds = self._member_predictions(self.estimators_, features)
            result = DotDict({"predictions": preds.mean(axis=0)})
            if return_uncertainty:
                result["uncertainty"] = preds.std(axis=0)
            return result
        if return_uncertainty:
            return self._predict_with_uncertainty(features)

        raw = self._predictor.predict(features)
        predictions = np.asarray(raw).reshape(-1, self._task_dim)
        return DotDict({"predictions": predictions})

    def _predict_with_uncertainty(self, features: np.ndarray) -> DotDict:
        """Per-estimator uncertainty dispatch."""
        if self._estimator_type == "rf":
            X_t = features
            for _, step in self._predictor.steps[:-1]:
                X_t = step.transform(X_t)
            rf = self._predictor.steps[-1][1]
            tree_preds = _rf_tree_predictions(rf, X_t)
            tree_preds = tree_preds.reshape(tree_preds.shape[0], -1, self._task_dim)
            return DotDict(
                {
                    "predictions": np.mean(tree_preds, axis=0),
                    "uncertainty": np.std(tree_preds, axis=0),
                }
            )

        raise RuntimeError(
            f"Uncertainty estimation requires either estimator='rf' "
            f"or n_committee > 1 (for committee-based uncertainty). "
            f"Got estimator_type={self._estimator_type!r} "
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
            Reserved for future format support.

        Returns
        -------
        DotDict
            mae, rmse, r2 : float
            predictions   : np.ndarray, shape (n_frames, task_dim)
            labels        : np.ndarray, shape (n_frames, task_dim)
        """
        from dpa_adapt.data.errors import (
            DPADataError,
        )
        from dpa_adapt.finetuner import (
            _load_labels,
        )

        result = self.predict(data, fmt=fmt)
        predictions = result.predictions

        systems = load_data(data, fmt=fmt)
        labels = _load_labels(systems, self._target_key)
        labels = labels.reshape(predictions.shape)

        if predictions.shape != labels.shape:
            raise DPADataError(
                f"Shape mismatch: predictions {predictions.shape} vs "
                f"labels {labels.shape}."
            )

        err = predictions - labels
        if isinstance(self._target_key, list):
            # Per-property metrics
            keys = self._target_key
            mae, rmse, r2 = {}, {}, {}
            for i, key in enumerate(keys):
                e_i = err[:, i]
                mae[key] = float(np.mean(np.abs(e_i)))
                rmse[key] = float(np.sqrt(np.mean(e_i**2)))
                ss_res_i = np.sum(e_i**2)
                ss_tot_i = np.sum((labels[:, i] - labels[:, i].mean()) ** 2)
                r2[key] = (
                    float(1.0 - ss_res_i / ss_tot_i) if ss_tot_i > 0 else float("nan")
                )
        else:
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err**2)))
            ss_res = np.sum(err**2)
            ss_tot = np.sum((labels - labels.mean()) ** 2)
            r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

        return DotDict(
            {
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "predictions": predictions,
                "labels": labels,
            }
        )
