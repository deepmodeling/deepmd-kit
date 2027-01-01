# SPDX-License-Identifier: LGPL-3.0-or-later
"""Split systems by group or use a JSON split manifest.

Both splitting functions merge the ``co`` and ``ni`` sections of a manifest.
Each section has a ``parts`` list of lists of group names and a ``test`` list.
Parts at the same index are merged, then empty folds are discarded. The test
set is the union of both test lists. Other keys, including ``meta``, are
ignored. A group cannot occur in different folds or in both a fold and the
test set. Groups outside the manifest are excluded.
"""

from __future__ import (
    annotations,
)

import json
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.metrics.errors import (
    compute_error_stat,
)
from dpa_adapt.data.loader import (
    _get_source,
    frame_parameters,
    load_labels,
)
from dpa_adapt.evaluation import (
    check_regression_values,
    regression_scores,
)
from dpa_adapt.predictor import (
    build_regressor,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from dpa_adapt.finetuner import (
        DPAFineTuner,
    )


def _extract_formula(system: Any) -> str:
    """Group by parent directory name or, without a path, object identity."""
    source = _get_source(system)
    if source is not None:
        return Path(source).resolve().parent.name
    return f"sys_{id(system)}"


def _formula_to_group(systems: list) -> list[str]:
    """Return one group label per system, derived from its path formula."""
    return [_extract_formula(s) for s in systems]


def _group_indices(groups: list[str]) -> dict[str, list[int]]:
    """Map each unique group to the list of system indices belonging to it."""
    mapping: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        mapping.setdefault(g, []).append(i)
    return mapping


def _build_fold_groups(
    manifest_path: str,
) -> tuple[list[set[str]], set[str]]:
    """Parse a split_manifest.json into fold groups and test set.

    Returns
    -------
    folds : list[set[str]]
        One set of formula names per fold.
    test : set[str]
        Held-out test formulas (may be empty).
    """
    m = json.loads(Path(manifest_path).read_text())
    folds: list[set[str]] = []
    test: set[str] = set()

    for tag in ("co", "ni"):
        tag_data = m.get(tag, {})
        test.update(tag_data.get("test", []))
        parts = tag_data.get("parts", [])
        for i, part in enumerate(parts):
            if i >= len(folds):
                folds.append(set())
            folds[i].update(part)

    folds = [f for f in folds if f]
    assigned = test.copy()
    for fold in folds:
        overlap = assigned & fold
        if overlap:
            raise ValueError(f"Formulas assigned to multiple splits: {sorted(overlap)}")
        assigned.update(fold)
    return folds, test


def _resolve_groups(systems: list, group_by: str | list[str] | None) -> list[str]:
    """Keep repeated sources together without comparing geometries or labels."""
    if isinstance(group_by, str) and group_by == "formula":
        return _formula_to_group(systems)
    if group_by is not None and not isinstance(group_by, (list, tuple)):
        raise ValueError(
            f"group_by must be 'formula' or a list of strings; got {group_by!r}."
        )
    if group_by is not None and len(group_by) != len(systems):
        raise ValueError(
            f"group_by list length ({len(group_by)}) must match systems ({len(systems)})."
        )
    assigned = {}
    groups = []
    for index, system in enumerate(systems):
        source = _get_source(system) or id(system)
        label = f"sys_{index}" if group_by is None else group_by[index]
        group = assigned.setdefault(source, label)
        if group_by is not None and group != label:
            raise ValueError(
                f"System {source} belongs to conflicting groups {group!r} and {label!r}."
            )
        groups.append(group)
    return groups


def _fold_reader(
    systems: list,
    groups: list[str],
    label_key: str,
    granularity: str,
    model: DPAFineTuner,
) -> Callable[[set[str]], tuple[np.ndarray, np.ndarray]]:
    """Pool compositions once or read frame descriptors on demand."""
    from contextlib import (
        closing,
    )

    from dpa_adapt._validation import (
        _CONDITION_FIELDS,
        check_target_conditions,
    )
    from dpa_adapt.descriptors import (
        DescriptorExtractor,
        cache_descriptors,
    )

    if model.fparam_dim:
        check_target_conditions(label_key, {"fparam"})
    if label_key.casefold() in _CONDITION_FIELDS:
        with closing(
            DescriptorExtractor(
                model.pretrained, model.model_branch, model.pooling, model.type_map
            )
        ) as extractor:
            check_target_conditions(label_key, extractor.condition_keys())

    targets = []
    for index, system in enumerate(systems):
        if not len(system):
            raise ValueError(f"System {_get_source(system) or index} has no frames.")
        labels = load_labels([system], label_key)
        if labels.ndim != 1:
            raise ValueError(
                f"Cross-validation requires one scalar per frame for {label_key!r}, got {labels.shape}."
            )
        labels = labels.astype(np.float64, copy=False)
        check_regression_values(labels, label_key, [system])
        targets.append(labels)

    paths = cache_descriptors(
        systems,
        pretrained=model.pretrained,
        model_branch=model.model_branch,
        pooling=model.pooling,
        type_map=model.type_map,
    )
    context = (
        [frame_parameters([s], model.fparam_dim) for s in systems]
        if model.fparam_dim
        else []
    )

    def features(index: int) -> np.ndarray:
        x = np.load(paths[index], mmap_mode="r")
        if x.ndim != 2 or len(x) != len(targets[index]):
            raise ValueError(
                f"Expected one descriptor per frame in {paths[index]}, got {x.shape}."
            )
        return np.column_stack((x, context[index])) if context else x

    pooled = {}
    if granularity == "composition":
        for group, indices in _group_indices(groups).items():
            total, target, count = 0, 0, 0
            for index in indices:
                total = total + features(index).sum(axis=0)
                target += targets[index].sum()
                count += len(targets[index])
            pooled[group] = (total / count, target / count)

    def assemble(selected: set[str]) -> tuple[np.ndarray, np.ndarray]:
        if granularity == "composition":
            x, y = zip(*(pooled[group] for group in sorted(selected)), strict=True)
            return np.stack(x), np.asarray(y)

        indices = [i for i, group in enumerate(groups) if group in selected]
        labels = np.concatenate([targets[i] for i in indices])
        # Map one system at a time. All descriptors use the same checkpoint
        # and pooling, but frame conditions can have different precisions.
        start = 0
        for index in indices:
            rows = features(index)
            if not start:
                matrix = np.empty(
                    (len(labels), rows.shape[1]), dtype=np.result_type(rows, *context)
                )
            stop = start + len(rows)
            if rows.shape[1] != matrix.shape[1]:
                raise ValueError(f"Inconsistent feature width in {paths[index]}.")
            np.copyto(matrix[start:stop], rows, casting="safe")
            start = stop
        return matrix, labels

    return assemble


def _match_manifest(
    manifest: str, groups: list[str]
) -> tuple[list[set[str]], set[str]]:
    """Validate the manifest before restricting it to available systems."""
    folds, test = _build_fold_groups(manifest)
    if not folds:
        raise ValueError("Manifest contains no non-empty folds.")
    available = set(groups)
    return [fold & available for fold in folds], test & available


def _require_split(train: list | set, valid: list | set) -> None:
    if not train or not valid:
        raise ValueError(
            "The manifest must select both training and validation systems."
        )


def train_test_split(
    systems: list,
    manifest: str | None = None,
    group_by: str | list[str] | None = None,
    test_size: float = 0.1,
    valid_size: float = 0.1,
    seed: int = 42,
) -> tuple[list, list, list]:
    """Split whole groups and retain the input order within each split.

    Supply a manifest or a grouping rule. Without a manifest, the seed
    shuffles sorted group names before the test and validation groups are
    selected.

    Parameters
    ----------
    systems : list
        dpdata systems (from ``load_data()`` or ``load_dataset()``).
    manifest : str, optional
        JSON split manifest as described in ``dpa_adapt.cv``. Matches parent
        directory names and uses the final fold for validation and the
        preceding folds for training. Ignores ``group_by``, fractions and seed.
    group_by : str or list[str], optional
        ``"formula"`` groups systems by parent directory name, falling back to
        object identity for systems without a source path. Supply one explicit
        label per system for reproducible grouping without paths. Repeated
        sources must have the same label.
    test_size : float
        Fraction of groups held out for test (ignored when *manifest* used).
    valid_size : float
        Fraction of remaining groups held out for validation.
    seed : int
        Random seed.

    Returns
    -------
    train, valid, test : list
        Three disjoint lists of systems.
    """
    n = len(systems)
    if n == 0:
        raise ValueError("At least one system is required.")

    if manifest is not None:
        groups = _formula_to_group(systems)
        folds, test_groups = _match_manifest(manifest, groups)
        valid_groups = folds[-1]
        train_groups = set().union(*folds[:-1])
        _require_split(train_groups, valid_groups)
    else:
        if group_by is None:
            raise ValueError("Either manifest= or group_by= must be provided.")
        groups = _resolve_groups(systems, group_by)
        train_groups, valid_groups, test_groups = _shuffle_groups(
            groups, test_size, valid_size, seed
        )

    def select(names: set[str]) -> list:
        return [s for s, g in zip(systems, groups, strict=True) if g in names]

    return select(train_groups), select(valid_groups), select(test_groups)


def _shuffle_groups(
    groups: list[str], test_size: float, valid_size: float, seed: int
) -> tuple[set[str], set[str], set[str]]:
    unique_groups = sorted(set(groups))
    n_groups = len(unique_groups)
    if n_groups <= 1:
        raise ValueError(f"Only {n_groups} unique group(s) found; cannot split.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_groups)
    shuffled = [unique_groups[i] for i in perm]

    if not (0 < test_size < 1 and 0 < valid_size < 1):
        raise ValueError("test_size and valid_size must be between 0 and 1.")
    n_test = max(1, int(np.ceil(n_groups * test_size)))
    n_valid = max(1, int(np.ceil((n_groups - n_test) * valid_size)))

    if n_test + n_valid >= n_groups:
        raise ValueError("The requested split leaves no training groups.")
    test_groups = set(shuffled[:n_test])
    valid_groups = set(shuffled[n_test : n_test + n_valid])
    train_groups = set(shuffled[n_test + n_valid :])

    return train_groups, valid_groups, test_groups


def _validation_folds(groups: set[str], cv: str | int) -> list[set[str]]:
    """Use contiguous slices of sorted names and put the remainder in the last."""
    names = sorted(groups)
    if cv == "holdout":
        if len(names) < 2:
            raise ValueError(
                f"Need at least 2 groups for cv='holdout', got {len(names)}."
            )
        return [set(names[: max(1, len(names) // 5)])]
    if not isinstance(cv, int) or cv < 2:
        raise ValueError(f"cv must be 'holdout' or an int >= 2, got {cv!r}.")
    if len(names) < cv:
        raise ValueError(f"Need at least {cv} groups for cv={cv}, got {len(names)}.")
    size = len(names) // cv
    ends = [index * size for index in range(1, cv)] + [len(names)]
    return [set(names[i * size : end]) for i, end in enumerate(ends)]


def cross_validate(
    model: DPAFineTuner,
    systems: list,
    label_key: str = "energy",
    cv: str | int = 5,
    group_by: str | list[str] | None = "formula",
    granularity: str = "frame",
    allow_expensive_cv: bool = False,
    min_groups_warn: int = 30,
    seed: int = 42,
    manifest: str | None = None,
) -> dict:
    """Cross-validate a scikit-learn predictor by groups of systems.

    Extract descriptors once, then fit a separate scikit-learn pipeline on
    the training groups of each fold. Only ``frozen_sklearn`` is supported.

    Parameters
    ----------
    model : DPAFineTuner
        A tuner configured with the ``frozen_sklearn`` strategy.
    systems : list[dpdata.System]
        Systems returned by ``load_dataset``.
    label_key : str
        Label filename under ``set.*/`` (default ``"energy"``).
    cv : str or int
        Sort group names and split them into consecutive folds (default
        five). The last fold receives the remainder. ``"holdout"`` uses the
        first fifth of the groups, rounded down to at least one, for validation.
        A manifest overrides this option.
    group_by : str or list[str] or None
        ``"formula"`` groups by parent directory name, falling back to object
        identity without a source path. Supply explicit labels for reproducible
        grouping or use ``None`` for one group per distinct source path or
        in-memory object. Repeated sources must have the same group.
    granularity : str
        ``"frame"`` (default) — one prediction per frame.
        ``"composition"`` — average descriptors and labels over all frames in
        each group selected by ``group_by``, yielding one prediction per group.
    allow_expensive_cv : bool
        Ignored for ``frozen_sklearn``. Retraining DeePMD models is unsupported.
    min_groups_warn : int
        Warn when the number of groups is below this threshold. Set to zero
        to disable the small-group warning.
    seed : int
        Seed for the scikit-learn estimator. The split is deterministic.
    manifest : str, optional
        JSON split manifest as described in ``dpa_adapt.cv``. Match the names
        from ``group_by`` to the manifest folds and exclude the test groups.
        Each merged nonempty fold serves once as validation.

    Returns
    -------
    dict
        Keys: ``train_mae``, ``test_mae``, ``test_rmse``, ``test_r2``,
        ``aggregate`` (mean/std dict), ``n_independent``, ``warnings``
        (list[str]), ``granularity``. The ``n_independent`` field counts the
        participating groups without testing statistical independence.
    """
    if model.strategy != "frozen_sklearn":
        raise ValueError("Cross-validation supports only frozen_sklearn.")

    if granularity not in ("frame", "composition"):
        raise ValueError(
            f"granularity must be 'frame' or 'composition'; got {granularity!r}."
        )

    groups = _resolve_groups(systems, group_by)

    if manifest is not None:
        folds, _ = _match_manifest(manifest, groups)
        participating = set().union(*folds)
        systems = [
            system
            for system, group in zip(systems, groups, strict=True)
            if group in participating
        ]
        groups = [group for group in groups if group in participating]
        for fold in folds:
            _require_split(participating - fold, fold)
    else:
        participating = set(groups)
        folds = _validation_folds(participating, cv)
    n_groups = len(participating)
    assemble = _fold_reader(systems, groups, label_key, granularity, model)
    train_mae_list, test_mae_list = [], []
    test_rmse_list, test_r2_list = [], []

    for val_groups in folds:
        Xtr, ytr = assemble(participating - val_groups)
        Xva, yva = assemble(val_groups)
        head = build_regressor(model.predictor_type, seed)
        head.fit(Xtr, ytr)

        pred_tr = head.predict(Xtr)
        pred_va = head.predict(Xva)
        train_mae_list.append(compute_error_stat(pred_tr, ytr).mae)
        mae, rmse, r2 = regression_scores(pred_va, yva)
        test_mae_list.append(mae)
        test_rmse_list.append(rmse)
        test_r2_list.append(r2 if len(yva) >= 3 else float("nan"))

        # Release fold arrays before loading the next partition.
        del Xtr, ytr, Xva, yva, pred_tr, pred_va

    warnings: list[str] = []
    if min_groups_warn > 0 and n_groups < min_groups_warn:
        warnings.append(
            f"Only {n_groups} groups. Inspect per-fold scores because the "
            "estimated errors may vary substantially between folds."
        )
    if granularity == "frame" and n_groups < 100:
        warnings.append(
            "Frames in a group may be correlated. Inspect per-fold scores "
            "in cross_validate() when comparing models."
        )

    agg = {}
    for name, lst in [
        ("mae", test_mae_list),
        ("rmse", test_rmse_list),
        ("r2", test_r2_list),
    ]:
        vals = [v for v in lst if not np.isnan(v)]
        if vals:
            agg[f"{name}_mean"] = float(np.mean(vals))
            agg[f"{name}_std"] = float(np.std(vals))

    return {
        "train_mae": train_mae_list,
        "test_mae": test_mae_list,
        "test_rmse": test_rmse_list,
        "test_r2": test_r2_list,
        "aggregate": agg,
        "n_independent": n_groups,
        "warnings": warnings,
        "granularity": granularity,
    }
