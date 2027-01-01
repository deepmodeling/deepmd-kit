# SPDX-License-Identifier: LGPL-3.0-or-later
"""Group holdout and cross-validation for fixed descriptor regressors."""

from __future__ import (
    annotations,
)

from contextlib import (
    closing,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from dpa_adapt.data.labels import (
    column_units,
)
from dpa_adapt.data.samples import (
    open_sources,
)
from dpa_adapt.data.split import (
    manifest_groups,
    shuffled_groups,
    source_groups,
)
from dpa_adapt.descriptors.extraction import (
    DescriptorExtractor,
)
from dpa_adapt.evaluation.scoring import (
    regression_scores,
)
from dpa_adapt.regression.estimators import (
    DPARegressor,
    member_predictions,
)
from dpa_adapt.regression.rows import (
    RegressionRows,
    regression_rows,
    selected_arrays,
    target_names,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )
    from pathlib import (
        Path,
    )

    from deepmd.data.reading.dataset import (
        Dataset,
    )
    from dpa_adapt.data.systems import (
        _DataInput,
    )


def _validation_folds(groups: set[str], cv: str | int, seed: int) -> list[set[str]]:
    """Shuffle groups once and spread any remainder across folds."""
    names = shuffled_groups(list(groups), seed)
    if cv == "holdout":
        if len(names) < 2:
            raise ValueError("Need at least 2 groups for a holdout.")
        return [set(names[: max(1, len(names) // 5)])]
    if type(cv) is not int or cv < 2:
        raise ValueError(f"cv must be 'holdout' or an integer >= 2, got {cv!r}.")
    if len(names) < cv:
        raise ValueError(f"Need at least {cv} groups, got {len(names)}.")
    return [set(part.tolist()) for part in np.array_split(names, cv)]


def _group_means(
    blocks: list[RegressionRows], groups: dict[int, np.ndarray], selected: set[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce raw features, context and labels over exactly the same valid rows."""
    if not blocks:
        raise ValueError("No eligible frames in a cross-validation split.")
    names = sorted(selected)
    indices = {name: i for i, name in enumerate(names)}
    width = blocks[0].features.shape[1]
    totals = np.zeros((len(names), width + blocks[0].labels.shape[1]), dtype=np.float64)
    counts = np.zeros(len(names), dtype=np.int64)
    for block in blocks:
        valid = block.complete
        frame_groups = groups[block.source][block.frames][valid]
        rows = np.fromiter((indices[name] for name in frame_groups), dtype=np.int64)
        np.add.at(totals[:, :width], rows, block.features[valid])
        np.add.at(totals[:, width:], rows, block.labels[valid])
        np.add.at(counts, rows, 1)
    if not counts.all():
        missing = [names[i] for i in np.flatnonzero(counts == 0)]
        raise ValueError(f"No eligible frames for groups {missing}.")
    totals /= counts[:, None]
    return totals[:, :width], totals[:, width:]


def _summarize(
    train_mae: list[float], predictions: list[np.ndarray], labels: list[np.ndarray]
) -> dict[str, Any]:
    scores = [
        regression_scores(y, ref) for y, ref in zip(predictions, labels, strict=True)
    ]
    pooled = regression_scores(np.concatenate(predictions), np.concatenate(labels))
    result = {
        "train_mae": train_mae,
        "aggregate": {},
        "pooled": {},
        "n_valid": [len(ref) for ref in labels],
    }
    for index, metric in enumerate(("mae", "rmse", "r2")):
        result["pooled"][metric] = pooled[index]
        values = [score[index] for score in scores]
        result[f"test_{metric}"] = values
        finite = [v for v in values if np.isfinite(v)]
        aggregate = result["aggregate"]
        aggregate[f"{metric}_folds"] = len(finite)
        if finite:
            aggregate[f"{metric}_mean"] = float(np.mean(finite))
            aggregate[f"{metric}_std"] = float(np.std(finite))
    return result


def cross_validate(
    model: DPARegressor,
    systems: _DataInput | Dataset,
    label_key: str | list[str] = "energy",
    cv: str | int = 5,
    group_by: Sequence[str] | None = None,
    granularity: str = "frame",
    min_groups_warn: int = 30,
    split_seed: int = 42,
    manifest: str | Path | None = None,
) -> dict[str, Any]:
    """Fit independent pipelines for each held-out set of study groups.

    A manifest supplies a complete list of group partitions in ``parts``
    and optional ``test`` groups excluded from cross-validation. Otherwise
    shuffle group names with the split seed, independently of the model
    seed. Use group granularity to average raw features and references
    before fitting or scoring. Results distinguish equally weighted fold
    scores from pooled out-of-fold scores for each target.
    """
    if not isinstance(model, DPARegressor):
        raise TypeError("Cross-validation requires a fixed-feature DPARegressor.")
    if granularity not in ("frame", "group"):
        raise ValueError("granularity must be 'frame' or 'group'.")
    targets = target_names(label_key)
    with open_sources(systems) as (sources, dataset):
        groups = source_groups(sources, group_by)
        names = set().union(*(set(values) for values in groups.values()))
        if manifest is not None:
            folds, test = manifest_groups(manifest, names)
            names -= test
        else:
            folds = _validation_folds(names, cv, split_seed)
        include = {
            i: np.fromiter((name in names for name in values), dtype=bool)
            for i, values in groups.items()
        }
        sources = [s for s in sources if include[s.index].any()]
        units = column_units(
            (src.info for src in sources),
            (*targets, "fparam") if model.fparam_dim else targets,
        )
        with closing(
            DescriptorExtractor(
                model.pretrained, model.model_branch, model.pooling, model.type_map
            )
        ) as extractor:
            blocks = list(
                regression_rows(
                    extractor,
                    sources,
                    dataset,
                    model.fparam_dim,
                    targets,
                    include=include,
                )
            )

    if granularity == "group":
        x, y = _group_means(blocks, groups, names)
        group_names = np.asarray(sorted(names))
    else:
        frame_groups = [groups[b.source][b.frames] for b in blocks]

    train_mae = []
    predictions = {name: [] for name in targets}
    labels = {name: [] for name in targets}
    for valid in folds:
        if granularity == "group":
            held_out = np.isin(group_names, list(valid))
            train_x, train_y = x[~held_out], y[~held_out]
            valid_x, valid_y = x[held_out], y[held_out]
            observed = np.ones_like(valid_y, dtype=bool)
        else:
            held_out = [
                np.fromiter((name in valid for name in values), dtype=bool)
                for values in frame_groups
            ]
            # Joint fitting requires every label. A validation frame can
            # contribute to any target independently of the other labels.
            training = (
                b.complete & ~mask for b, mask in zip(blocks, held_out, strict=True)
            )
            train_x, train_y, _ = selected_arrays(blocks, training)
            valid_x, valid_y, observed = selected_arrays(blocks, held_out)

        members = model.fit_members(train_x, train_y)
        fitted = member_predictions(members, train_x, len(targets)).mean(axis=0)
        train_mae.append(np.mean(np.abs(fitted - train_y), axis=0))
        del train_x, train_y, fitted
        predicted = member_predictions(members, valid_x, len(targets)).mean(axis=0)
        for i, name in enumerate(targets):
            mask = observed[:, i]
            predictions[name].append(predicted[mask, i])
            labels[name].append(valid_y[mask, i])

    scores = {
        name: _summarize(
            [float(value[i]) for value in train_mae], predictions[name], labels[name]
        )
        for i, name in enumerate(targets)
    }
    warnings = []
    if len(names) < min_groups_warn:
        warnings.append(
            f"Only {len(names)} groups. Inspect the individual fold scores."
        )
    if granularity == "frame" and len(names) < 100:
        warnings.append("Frames in the same group may be correlated.")
    return {
        "scores": scores,
        "units": units,
        "n_groups": len(names),
        "validation_groups": [sorted(group) for group in folds],
        "warnings": warnings,
        "granularity": granularity,
    }
