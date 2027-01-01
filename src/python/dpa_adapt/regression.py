# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fit, persist and evaluate scikit-learn models on pooled atomic features."""

from __future__ import (
    annotations,
)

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
    Self,
)

import numpy as np

from deepmd.files import (
    check_output_paths,
    staged_file_path,
)
from deepmd.numeric import (
    is_real_dtype,
)
from deepmd.quantities import (
    QuantitySpec,
)
from dpa_adapt._validation import (
    REGRESSORS,
    check_target_conditions,
    label_name,
    validate_fparam_dim,
    validate_pooling,
    validate_predictor_path,
)
from dpa_adapt.conditions import (
    DPAConditionError,
    check_condition_values,
)
from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.data.labels import (
    column_unit,
)
from dpa_adapt.data.samples import (
    check_condition_sources,
    open_sources,
    source_batches,
)
from dpa_adapt.features import (
    DescriptorExtractor,
)
from dpa_adapt.scoring import (
    DotDict,
    evaluate_regressor,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
        Sequence,
    )

    from sklearn.pipeline import (
        Pipeline,
    )

    from deepmd.data.batch import (
        SampleBatch,
    )
    from deepmd.data.dataset import (
        Dataset,
    )
    from dpa_adapt.data.loader import (
        _DataInput,
    )
    from dpa_adapt.data.samples import (
        Source,
    )


def target_names(target_key: str | Sequence[str]) -> tuple[str, ...]:
    """Preserve the exact order of the requested scalar columns."""
    names = (target_key,) if isinstance(target_key, str) else tuple(target_key)
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Expected distinct nonempty target names, got {names}.")
    return tuple(label_name(key) for key in names)


def regression_units(
    sources: list[Source], keys: tuple[str, ...]
) -> dict[str, str | None]:
    result = {}
    for key in keys:
        units = {column_unit(key, src.info.get("units", {})) for src in sources} - {
            None
        }
        if len(units) > 1:
            raise ValueError(f"Conflicting units for {key!r}: {sorted(units)}.")
        result[key] = next(iter(units), None)
    return result


@dataclass(frozen=True)
class RegressionRows:
    """One feature window with per-target comparability in original frame order."""

    source: int
    frames: range | np.ndarray
    features: np.ndarray
    labels: np.ndarray
    comparable: np.ndarray

    @property
    def complete(self) -> np.ndarray:
        """Rows available to fit a joint multi-target estimator."""
        return self.comparable.all(axis=1)


def _target_values(
    batch: SampleBatch,
    targets: tuple[str, ...],
    labels: np.ndarray | None,
    eligible: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Retain separate observation masks even when several targets share a frame."""
    if labels is not None:
        return labels, np.broadcast_to(eligible[:, None], labels.shape)
    n = len(eligible)
    values = np.zeros((n, len(targets)), dtype=np.float64)
    comparable = np.zeros(values.shape, dtype=bool)
    for i, key in enumerate(targets):
        observed = batch.columns[key]
        if observed is None:
            continue
        if observed.values.size != n:
            raise ValueError(f"Expected one scalar per frame for {key!r}.")
        values[:, i] = observed.values.reshape(n)
        comparable[:, i] = eligible
        if observed.frame_present is not None:
            comparable[:, i] &= observed.frame_present
    return values, comparable


def _context(batch: SampleBatch, width: int, path: Path | None) -> np.ndarray:
    """A model default never substitutes for an observed regression input."""
    context = batch.columns["fparam"]
    if context is None or (
        context.frame_present is not None and not context.frame_present.all()
    ):
        raise DPAConditionError(
            f"A fit with fparam requires measured fparam in {path}."
        )
    expected = (len(batch.selection), width)
    if context.values.shape != expected:
        raise DPAConditionError(
            f"Expected fparam with shape {expected}, got {context.values.shape}."
        )
    check_condition_values(context.values, f"fparam.npy in {path}")
    return context.values


def regression_rows(
    extractor: DescriptorExtractor,
    sources: list[Source],
    dataset: Dataset | None,
    fparam_dim: int,
    targets: tuple[str, ...] = (),
    labels: np.ndarray | None = None,
    include: dict[int, np.ndarray] | None = None,
) -> Iterator[RegressionRows]:
    """Read features, measured conditions and references in the same window."""
    with extractor.open() as extract:
        required = extractor.requirements
        conditions = set(required.conditions)
        columns = {name: QuantitySpec(()) for name in targets}
        if fparam_dim:
            conditions.add("fparam")
            columns["fparam"] = required.conditions.get(
                "fparam", QuantitySpec((fparam_dim,))
            )
        check_target_conditions(list(targets), conditions)
        check_condition_sources(sources, targets, conditions, labels)
        if labels is not None:
            labels = np.asarray(labels)
            count = sum(source.count for source in sources)
            if (
                labels.ndim not in (1, 2)
                or not labels.size
                or len(labels) != count
                or not is_real_dtype(labels.dtype)
            ):
                raise DPADataError(
                    f"Expected real labels for {count} frames, got {labels.shape}."
                )
            labels = labels.reshape(count, -1)
        offset = 0
        for source in sources:
            for batch in source_batches(
                source,
                dataset,
                required,
                extractor.type_map,
                extractor.unnamed_types,
                columns,
                include=None if include is None else include[source.index],
            ):
                rows = batch.selection.frame_indices
                n = len(rows)
                eligible = np.broadcast_to(batch.eligible_frames, (n,))
                supplied = None if labels is None else labels[offset + np.asarray(rows)]
                values, comparable = _target_values(batch, targets, supplied, eligible)
                invalid = ~np.isfinite(values) & comparable
                if invalid.any():
                    i, j = np.argwhere(invalid)[0]
                    key = targets[j] if targets else int(j)
                    raise ValueError(
                        f"Non-finite {key!r} in {source.path} at frame {rows[i]}."
                    )
                features = extract(batch)
                if fparam_dim:
                    features = np.column_stack(
                        (features, _context(batch, fparam_dim, source.path))
                    )
                yield RegressionRows(source.index, rows, features, values, comparable)
            offset += source.count


def selected_arrays(
    blocks: list[RegressionRows], masks: Iterable[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gather aligned features, labels and target masks in source order."""
    x, y, comparable = [], [], []
    for block, keep in zip(blocks, masks, strict=True):
        if not keep.any():
            continue
        rows = slice(None) if keep.all() else keep
        x.append(block.features[rows])
        y.append(block.labels[rows])
        comparable.append(block.comparable[rows])
    if not x:
        raise ValueError("No eligible frames in the selected data.")
    if len(x) == 1:
        return x[0], y[0], comparable[0]
    return np.concatenate(x), np.concatenate(y), np.concatenate(comparable)


def build_regressor(predictor_type: str, seed: int, n_outputs: int = 1) -> Pipeline:
    """Scale pooled features and fit one estimator per output or a joint MLP."""
    from sklearn.pipeline import (
        make_pipeline,
    )
    from sklearn.preprocessing import (
        StandardScaler,
    )

    if predictor_type == "ridge":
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


def member_predictions(
    pipelines: tuple[Pipeline, ...], features: np.ndarray, width: int
) -> np.ndarray:
    """Return predictions with shape (members, rows, targets)."""
    return np.stack(
        [member.predict(features).reshape(-1, width) for member in pipelines]
    )


@dataclass(frozen=True)
class DPARegressor:
    """Fit independent pipelines to features from one selected checkpoint task."""

    pretrained: str | Path
    model_branch: str | None = None
    predictor: str = "rf"
    pooling: str = "mean"
    seed: int = 42
    fparam_dim: int = 0
    type_map: list[str] | None = None
    n_committee: int = 1

    def __post_init__(self) -> None:
        validate_pooling(self.pooling)
        validate_fparam_dim(self.fparam_dim)
        if self.predictor not in REGRESSORS:
            raise ValueError(f"Expected one of {REGRESSORS}, got {self.predictor!r}.")
        if type(self.n_committee) is not int or self.n_committee < 1:
            raise ValueError("n_committee must be a positive integer.")
        if self.n_committee > 1 and self.predictor == "ridge":
            raise ValueError("Ridge regression provides only point estimates.")

    def fit_members(
        self, features: np.ndarray, labels: np.ndarray
    ) -> tuple[Pipeline, ...]:
        """Fit the full transform and estimator on the selected rows only."""
        width = labels.shape[1]
        y = labels[:, 0] if width == 1 else labels
        return tuple(
            build_regressor(self.predictor, self.seed + i, width).fit(features, y)
            for i in range(self.n_committee)
        )

    def fit(
        self,
        data: _DataInput,
        target_key: str | list[str] | None = None,
        labels: np.ndarray | None = None,
        fmt: str | None = None,
    ) -> FittedRegressor:
        """Fit named scalar targets or unnamed arrays in original frame order."""
        if (target_key is None) == (labels is None):
            raise ValueError("Supply exactly one of target_key and labels.")
        targets = target_names(target_key) if target_key is not None else ()
        extractor = DescriptorExtractor(
            self.pretrained, self.model_branch, self.pooling, self.type_map
        )
        with open_sources(data, fmt) as (sources, dataset), ExitStack() as cleanup:
            cleanup.callback(extractor.close)
            units = regression_units(
                sources, (*targets, "fparam") if self.fparam_dim else targets
            )
            blocks = list(
                regression_rows(
                    extractor, sources, dataset, self.fparam_dim, targets, labels
                )
            )
            features, y, _ = selected_arrays(blocks, (b.complete for b in blocks))
            members = self.fit_members(features, y)
            result = FittedRegressor(
                extractor,
                members,
                targets,
                y.shape[1],
                self.predictor,
                self.fparam_dim,
                units,
            )
            cleanup.pop_all()
            return result


@dataclass(frozen=True)
class FittedRegressor:
    """One fitted member set with its feature, condition and target layouts."""

    extractor: DescriptorExtractor
    members: tuple[Pipeline, ...]
    targets: tuple[str, ...]
    width: int
    method: str
    fparam_dim: int
    units: dict[str, str | None]

    def close(self) -> None:
        """Release the descriptor session without discarding the estimators."""
        self.extractor.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        pretrained: str | Path | None = None,
        target_key: str | list[str] | None = None,
    ) -> Self:
        """Reopen a trusted bundle using the original source or an identical copy."""
        import torch

        validate_predictor_path(path)
        bundle = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(bundle, dict) or bundle.get("format_version") != 2:
            raise ValueError("Expected a version 2 dpa_adapt predictor bundle.")
        targets = target_names(bundle["targets"]) if bundle["targets"] else ()
        if target_key is not None and target_names(target_key) != targets:
            raise ValueError(
                f"Expected saved targets in order {targets}, got {target_key}."
            )
        definition = bundle["features"]
        extractor = DescriptorExtractor(
            pretrained if pretrained is not None else bundle["pretrained"],
            definition["task"],
            definition["pooling"],
            definition["unnamed_types"],
            expected=definition,
        )
        with ExitStack() as cleanup:
            cleanup.callback(extractor.close)
            with extractor.open():
                width = extractor.width
            result = cls(
                extractor,
                bundle["members"],
                targets,
                bundle["width"],
                bundle["method"],
                bundle["fparam_dim"],
                bundle["units"],
            )
            if (
                not result.members
                or (targets and len(targets) != result.width)
                or tuple(result.units)
                != ((*targets, "fparam") if result.fparam_dim else targets)
                or any(
                    member.n_features_in_ != width + result.fparam_dim
                    for member in result.members
                )
            ):
                raise ValueError(
                    "Inconsistent feature or target layout in the predictor bundle."
                )
            cleanup.pop_all()
            return result

    def save(self, path: str | Path) -> str | Path:
        """Publish a trusted application bundle tied to the verified source."""
        import torch

        validate_predictor_path(path)
        with self.extractor.open():
            check_output_paths([path], [self.extractor.pretrained])
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "format_version": 2,
            "pretrained": str(self.extractor.pretrained),
            "features": self.extractor.definition,
            "targets": self.targets,
            "width": self.width,
            "members": self.members,
            "method": self.method,
            "fparam_dim": self.fparam_dim,
            "units": self.units,
        }
        with staged_file_path(path) as staged:
            torch.save(bundle, staged)
        return path

    def _predict(self, features: np.ndarray, uncertainty: bool) -> DotDict:
        if len(self.members) > 1:
            samples = member_predictions(self.members, features, self.width)
            result = DotDict(predictions=samples.mean(axis=0))
            if uncertainty:
                result.uncertainty = samples.std(axis=0)
            return result

        (pipeline,) = self.members
        predictions = pipeline.predict(features).reshape(-1, self.width)
        result = DotDict(predictions=predictions)
        if not uncertainty:
            return result
        if self.method != "rf":
            raise ValueError(
                "Ridge regression and a single MLP provide only point estimates. "
                "Use a random forest or a fitted committee."
            )
        scaled = pipeline[:-1].transform(features)
        forests = (pipeline[-1],) if self.width == 1 else pipeline[-1].estimators_
        result.uncertainty = np.column_stack(
            [
                np.std([tree.predict(scaled) for tree in forest.estimators_], axis=0)
                for forest in forests
            ]
        )
        return result

    def _run(
        self,
        data: _DataInput,
        fmt: str | None,
        *,
        uncertainty: bool = False,
        score: bool = False,
        labels: np.ndarray | None = None,
    ) -> DotDict:
        targets = self.targets if score else ()
        with open_sources(data, fmt) as (sources, dataset):
            units = regression_units(sources, tuple(self.units))
            for key, unit in units.items():
                if unit is not None and self.units[key] != unit:
                    raise ValueError(
                        f"Expected {key} in {self.units[key]}, got {unit}."
                    )
            blocks = regression_rows(
                self.extractor, sources, dataset, self.fparam_dim, targets, labels
            )
            predictions, spreads, references, valid = [], [], [], []
            for block in blocks:
                result = self._predict(block.features, uncertainty)
                if not np.isfinite(result.predictions).all():
                    raise ValueError(f"Non-finite prediction in source {block.source}.")
                predictions.append(result.predictions)
                if uncertainty:
                    spreads.append(result.uncertainty)
                if score:
                    references.append(block.labels)
                    valid.append(block.comparable)
        values = np.concatenate(predictions)
        if score:
            return evaluate_regressor(
                values, np.concatenate(references), np.concatenate(valid), targets
            )
        result = DotDict(predictions=values)
        if uncertainty:
            result.uncertainty = np.concatenate(spreads)
        return result

    def predict(
        self,
        data: _DataInput,
        fmt: str | None = None,
        *,
        return_uncertainty: bool = False,
    ) -> DotDict:
        """Predict all original rows, optionally returning population standard deviations.

        The dispersion is over separately fitted members for a committee or
        over trees for a single forest. It has the units of each target.
        """
        return self._run(data, fmt, uncertainty=return_uncertainty)

    def evaluate(
        self,
        data: _DataInput,
        fmt: str | None = None,
        *,
        labels: np.ndarray | None = None,
    ) -> DotDict:
        """Score the same point estimates on comparable rows of each target."""
        if bool(self.targets) == (labels is not None):
            raise ValueError(
                "Supply labels only for a model fitted with unnamed arrays."
            )
        return self._run(data, fmt, score=True, labels=labels)
