# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inference and committee estimates for fitted scikit-learn predictors."""

from __future__ import (
    annotations,
)

import logging
from contextlib import (
    ExitStack,
)
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Self,
)

import numpy as np

from deepmd.files import (
    check_output_paths,
)
from dpa_adapt._validation import (
    REGRESSORS,
    validate_fparam_dim,
    validate_pooling,
    validate_predictor_path,
)
from dpa_adapt.data.loader import (
    _DataInput,
    load_data,
    load_labels,
    regression_targets,
)
from dpa_adapt.descriptors import (
    DescriptorExtractor,
    regression_features,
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

    from dpa_adapt.conditions import (
        ConditionManager,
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
            f"Unknown predictor type: {predictor_type!r}. Choose one of {REGRESSORS}."
        )

    if n_outputs > 1 and predictor_type != "mlp":
        from sklearn.multioutput import (
            MultiOutputRegressor,
        )

        estimator = MultiOutputRegressor(estimator)
    return make_pipeline(StandardScaler(), estimator)


@dataclass(frozen=True)
class DPARegressor:
    """Fit a scikit-learn pipeline to pooled features from one checkpoint task."""

    pretrained: str | Path
    model_branch: str | None = None
    predictor: str = "rf"
    pooling: str = "mean"
    seed: int = 42
    fparam_dim: int = 0
    type_map: list[str] | None = None

    def __post_init__(self) -> None:
        validate_pooling(self.pooling)
        validate_fparam_dim(self.fparam_dim)

    def fit(
        self,
        data: _DataInput,
        target_key: str | list[str] | None = None,
        labels: np.ndarray | None = None,
        fmt: str | None = None,
    ) -> FittedRegressor:
        """Fit named target columns or an array in the same frame order."""
        systems = load_data(data, fmt=fmt)
        extractor = DescriptorExtractor(
            self.pretrained, self.model_branch, self.pooling, self.type_map
        )
        with ExitStack() as cleanup:
            cleanup.callback(extractor.close)
            extractor.check_target_keys(target_key, fparam_dim=self.fparam_dim)
            values, width = regression_targets(systems, target_key, labels)
            extractor.bind_checkpoint()
            features = regression_features(
                extractor.extract(systems), systems, self.fparam_dim
            )
            predictor = build_regressor(self.predictor, self.seed, width)
            predictor.fit(features, values)
            name = target_key if target_key is not None else "property"
            result = FittedRegressor(
                extractor,
                predictor,
                list(name) if isinstance(name, list) else name,
                width,
                self.predictor,
                self.fparam_dim,
            )
            cleanup.pop_all()
            return result


@dataclass
class FittedRegressor:
    """A fitted pipeline and its exact descriptor, condition and target layout."""

    extractor: DescriptorExtractor
    predictor: Pipeline
    target_key: str | list[str]
    task_dim: int
    predictor_type: str | None
    fparam_dim: int
    condition_manager: ConditionManager | None = None

    def close(self) -> None:
        """Release the descriptor session without discarding the estimator."""
        self.extractor.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    @classmethod
    def load(cls, path: str) -> FittedRegressor:
        """Load the feature transform and estimator from a trusted bundle."""
        import torch

        validate_predictor_path(path)
        bundle = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(bundle, dict) or "predictor" not in bundle:
            raise ValueError("Expected a dpa_adapt predictor bundle from save().")
        version = bundle.get("format_version")
        if version is not None and version != 1:
            raise ValueError(
                f"Unsupported frozen-model format version {version}. "
                "Save the fitted model with format_version 1."
            )
        if "pooling" not in bundle:
            raise ValueError(
                "The predictor bundle has no pooling method. "
                "Save the fitted model again with save()."
            )
        source = bundle["pretrained"]
        digest = bundle.get("checkpoint_digest")
        extractor = DescriptorExtractor(
            Path(source) if digest else source,
            bundle.get("model_branch"),
            bundle["pooling"],
            bundle["type_map"],
        )
        if digest:
            extractor.bind_checkpoint(digest)
        return cls(
            extractor,
            bundle["predictor"],
            bundle["target_key"],
            bundle["task_dim"],
            bundle.get("predictor_type"),
            bundle.get("fparam_dim", 0),
            bundle.get("condition_manager"),
        )

    def save(self, path: str) -> str:
        """Persist the fitted feature layout together with the estimator."""
        import torch

        from deepmd.files import (
            staged_file_path,
        )

        validate_predictor_path(path)
        if self.extractor.checkpoint_digest is not None:
            self.extractor.bind_checkpoint(self.extractor.checkpoint_digest)
        check_output_paths([path], [self.extractor.pretrained])
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "format_version": 1,
            "pretrained": self.extractor.pretrained,
            "checkpoint_digest": self.extractor.checkpoint_digest,
            "model_branch": self.extractor.model_branch,
            "pooling": self.extractor.pooling,
            "type_map": self.extractor.type_map,
            "predictor": self.predictor,
            "target_key": self.target_key,
            "task_dim": self.task_dim,
            "predictor_type": self.predictor_type,
            "condition_manager": self.condition_manager,
            "fparam_dim": self.fparam_dim,
        }
        with staged_file_path(path) as staged:
            torch.save(bundle, staged)
        logging.getLogger(__name__).info("Saved predictor bundle to %s.", path)
        return path

    def features(self, systems: list[dpdata.System]) -> np.ndarray:
        return regression_features(
            self.extractor.extract(systems),
            systems,
            self.fparam_dim,
            self.condition_manager,
        )

    def predict(self, data: _DataInput) -> DotDict:
        """Return one row per input frame, in the fitted target order."""
        raw = self.predictor.predict(self.features(load_data(data)))
        return DotDict(predictions=np.asarray(raw).reshape(-1, self.task_dim))

    def evaluate(
        self, data: _DataInput, predictions: np.ndarray | None = None
    ) -> DotDict:
        """Score a single estimator or supplied committee mean on the same frames."""
        systems = load_data(data)
        if predictions is None:
            predictions = self.predict(systems).predictions
        labels = load_labels(systems, self.target_key)
        return evaluate_regressor(predictions, labels, self.target_key, systems)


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
        Path to a trusted sklearn predictor bundle from ``FittedRegressor.save()``.
    n_committee : int
        Number of committee members for uncertainty estimation.
        Default 1 uses the single estimator from the bundle unchanged.
    """

    def __init__(self, model_path: str, n_committee: int = 1) -> None:
        self._result = FittedRegressor.load(model_path)
        self.n_committee = n_committee
        self.estimators_: list[Pipeline] = []

    def close(self) -> None:
        """Release the descriptor session while keeping the fitted predictors."""
        self._result.extractor.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def fit(
        self,
        data: _DataInput,
        target_key: str | list[str] | None = None,
        labels: np.ndarray | None = None,
        fmt: str | None = None,
    ) -> None:
        """Train committee members for uncertainty estimation.

        Only valid when *n_committee* > 1.  Clones the frozen sklearn
        pipeline *n_committee* times with different random seeds and
        stores the ensemble as ``self.estimators_``. The 95th percentile
        of training-set standard deviations gives ``uncertainty_threshold_``
        for this committee. It does not apply to spread across trees of the
        saved random forest.
        Named targets must match the bundle and are read in its saved order.
        Supply unnamed ``labels`` in that same order and width.
        """
        if self.n_committee <= 1:
            raise RuntimeError(
                "fit() requires n_committee > 1. "
                "The single-estimator predictor is ready to use as-is."
            )

        from sklearn.base import (
            clone,
        )

        if target_key is not None:
            saved = self._result.target_key
            expected = [saved] if isinstance(saved, str) else saved
            keys = [target_key] if isinstance(target_key, str) else target_key
            if len(keys) != len(expected) or set(keys) != set(expected):
                raise ValueError(f"Expected saved targets {expected!r}, got {keys!r}.")
            target_key = saved
        self._result.extractor.check_target_keys(
            target_key,
            fparam_dim=self._result.fparam_dim,
            has_condition_manager=self._result.condition_manager is not None,
        )
        systems = load_data(data, fmt=fmt)
        values, width = regression_targets(systems, target_key, labels)
        if width != self._result.task_dim:
            raise ValueError(
                f"Expected {self._result.task_dim} outputs per frame, got {width}."
            )
        features = self._result.features(systems)
        members = []
        for seed in range(self.n_committee):
            pipeline = clone(self._result.predictor)
            head = pipeline[-1]
            if "estimator__random_state" in head.get_params():
                head.set_params(estimator__random_state=seed)
            elif "random_state" in head.get_params(deep=False):
                head.set_params(random_state=seed)
            pipeline.fit(features, values)
            members.append(pipeline)

        predictions = self._member_predictions(features, members)
        self.uncertainty_threshold_ = float(np.percentile(predictions.std(axis=0), 95))
        self.estimators_ = members

    def _member_predictions(
        self, features: np.ndarray, members: list[Pipeline]
    ) -> np.ndarray:
        if not members:
            raise RuntimeError("Call DPAPredictor.fit() before committee prediction.")
        return np.stack(
            [
                member.predict(features).reshape(-1, self._result.task_dim)
                for member in members
            ]
        )

    def predict(
        self,
        data: _DataInput,
        fmt: str | None = None,
        return_uncertainty: bool = False,
    ) -> DotDict:
        """
        Run inference on ``data``.

        fparam is automatically read from ``set.*/fparam.npy`` when the
        model was fit with fparam.

        Parameters
        ----------
        data : str, Path, dpdata.System or list
            DeePMD system directories or loaded systems.
        fmt : str, optional
            dpdata input format.
        return_uncertainty : bool
            When True, include ``"uncertainty"`` (per-sample std) in the
            result. For a random forest, the mean and standard deviation
            use the saved forest's trees, even when a committee was fitted.
            For an MLP, both use the fitted committee. Ridge supports only
            point estimates. Without uncertainty, a fitted committee supplies
            the mean for all estimator types.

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
        if not return_uncertainty and self.n_committee <= 1:
            return self._result.predict(systems)
        features = self._result.features(systems)
        if return_uncertainty:
            members = self._uncertainty_samples(features)
            return DotDict(
                predictions=members.mean(axis=0), uncertainty=members.std(axis=0)
            )
        members = self._member_predictions(features, self.estimators_)
        return DotDict(predictions=members.mean(axis=0))

    def _uncertainty_samples(self, features: np.ndarray) -> np.ndarray:
        """Use trees of the saved forest or independently fitted MLPs."""
        from sklearn.ensemble import (
            RandomForestRegressor,
        )
        from sklearn.linear_model import (
            Ridge,
        )
        from sklearn.multioutput import (
            MultiOutputRegressor,
        )

        pipeline = self._result.predictor
        head = pipeline[-1]
        base = head.estimator if isinstance(head, MultiOutputRegressor) else head
        if isinstance(base, RandomForestRegressor):
            return _rf_tree_predictions(head, pipeline[:-1].transform(features))
        help_text = (
            "Use DPARegressor with predictor='rf' or predictor='mlp'. "
            "For an MLP, set n_committee > 1 and call DPAPredictor.fit()."
        )
        if isinstance(base, Ridge):
            raise ValueError(
                "Ridge regression provides only point estimates. " + help_text
            )
        if not self.estimators_:
            raise RuntimeError(help_text)
        return self._member_predictions(features, self.estimators_)

    def evaluate(self, data: _DataInput, fmt: str | None = None) -> DotDict:
        """
        Predict on ``data`` and compute evaluation metrics against stored labels.

        Parameters
        ----------
        data : str, Path, dpdata.System or list
            DeePMD system directories or loaded systems with labels.
        fmt : str, optional
            dpdata input format.

        Returns
        -------
        DotDict
            Each of ``mae``, ``rmse`` and ``r2`` is a float for one label name,
            including a vector-valued label. For a list of names, each metric
            is a dictionary keyed by label name.
            predictions   : np.ndarray, shape (n_frames, task_dim)
            labels        : np.ndarray, shape (n_frames, task_dim)
        """
        systems = load_data(data, fmt=fmt)
        predictions = (
            self._predict(systems).predictions if self.n_committee > 1 else None
        )
        return self._result.evaluate(systems, predictions)
