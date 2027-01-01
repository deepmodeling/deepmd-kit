# SPDX-License-Identifier: LGPL-3.0-or-later
"""Align observed conditions and scalar targets with pooled descriptor rows."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.atomistic.quantities import (
    QuantitySpec,
)
from deepmd.tensors.dtypes import (
    is_real_dtype,
)
from dpa_adapt.data.errors import (
    DPAConditionError,
    DPADataError,
)
from dpa_adapt.data.labels import (
    check_target_conditions,
    label_name,
)
from dpa_adapt.data.samples import (
    check_condition_sources,
    source_batches,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
        Sequence,
    )
    from pathlib import (
        Path,
    )

    from deepmd.data.reading.batch import (
        SampleBatch,
    )
    from deepmd.data.reading.dataset import (
        Dataset,
    )
    from dpa_adapt.data.samples import (
        Source,
    )
    from dpa_adapt.descriptors.extraction import (
        DescriptorExtractor,
    )


def check_condition_values(values: np.ndarray, name: str) -> None:
    """Require observed scalar conditions before scaling or regression."""
    if not is_real_dtype(values.dtype) or not np.isfinite(values).all():
        raise DPAConditionError(f"Expected finite real values for {name}.")


def target_names(target_key: str | Sequence[str]) -> tuple[str, ...]:
    """Preserve the exact order of the requested scalar columns."""
    names = (target_key,) if isinstance(target_key, str) else tuple(target_key)
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Expected distinct nonempty target names, got {names}.")
    return tuple(label_name(key) for key in names)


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
        if not is_real_dtype(observed.values.dtype):
            raise ValueError(
                f"Expected real values for {key!r}, got {observed.values.dtype}."
            )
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
    *,
    prediction_targets: tuple[str, ...] = (),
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
        keys = targets or prediction_targets
        check_target_conditions(list(keys), conditions)
        check_condition_sources(sources, keys, conditions, labels)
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
