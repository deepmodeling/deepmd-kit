# SPDX-License-Identifier: LGPL-3.0-or-later
"""Specialize the selected task's embeddings on a private deployment model."""

from __future__ import (
    annotations,
)

import logging
import math
from operator import (
    attrgetter,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)

import numpy as np

from deepmd.atomistic.charge_state import (
    validate_charge_state,
)
from deepmd.dpmodel.composition.terms.learned import (
    compress_learned_models,
)
from deepmd.dpmodel.composition.terms.linear import (
    learned_atomic_models,
)
from deepmd.dpmodel.conditions.inputs import (
    frame_default_values,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    CompressionSettings,
    CompressionUnavailable,
)
from deepmd.files.identity import (
    InputFile,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )
    from pathlib import (
        Path,
    )

    from deepmd.data.reading.dataset import (
        Dataset,
    )
    from deepmd.dpmodel.composition.evaluation.selection import (
        BaseModel,
    )
    from deepmd.dpmodel.composition.terms.learned import (
        DPAtomicModel,
    )
    from deepmd.dpmodel.descriptor.representation.backbone import (
        BaseDescriptor,
    )

log = logging.getLogger(__name__)


def _distance_windows(
    model: BaseModel, dataset: Dataset, limit: int | None
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Visit each selected original frame once, independently of training draws."""
    from deepmd.data.reading.batch import (
        FrameSelection,
    )
    from deepmd.execution.geometry.spin import (
        distance_inputs,
    )
    from deepmd.execution.geometry.statistics import (
        minimum_distances,
    )

    read = dataset.reader(type_map=model.get_type_map(), frames=distance_inputs(model))
    for index, source in enumerate(dataset.index):
        copies = source.copy_counts
        for start in range(0, source.nframes, 64):
            rows = np.arange(start, min(start + 64, source.nframes), dtype=np.int64)
            if copies is not None:
                rows = rows[copies[rows] > 0]
            if limit is not None and source.slot_counts is not None:
                widths = dataset.slot_counts(FrameSelection(index, rows))
                rows = rows[widths <= limit]
            if not rows.size:
                continue
            batch = read(FrameSelection(index, rows))
            frames = batch.frames
            assert frames is not None
            keep = np.any(frames.atom_types >= 0, axis=1)
            if source.format == "lmdb":
                keep &= batch.eligible_frames
                # For an unindexed database, the same read supplies the
                # original widths. Never decode records again to size them.
                if limit is not None and source.slot_counts is None:
                    widths = batch.source_slot_counts
                    if widths is None:
                        widths = frames.positions.shape[1]
                    keep &= widths <= limit
            if not keep.all():
                rows = rows[keep]
                if not rows.size:
                    continue
                frames = frames.take(keep)
            distances = minimum_distances(model, frames)
            invalid = (distances == 0) | np.isnan(distances)
            if invalid.any():
                raise ValueError(
                    f"Overlapping or invalid sites in {source.path}, "
                    f"frame {rows[invalid.argmax()]}"
                )
            yield index, rows, distances


def _measure_distance(
    model: BaseModel,
    script: str | Path,
    task: str | None,
    destination: str | Path | None,
    protected: list[InputFile] | None,
) -> dict[str, Any]:
    """Reduce the original-row scan and retain source ordinals without file paths."""
    from deepmd.config.sources import (
        BatchRule,
        training_sources,
    )
    from deepmd.data import (
        open_dataset,
    )
    from deepmd.data.reading.paths import (
        system_files,
    )
    from deepmd.files.identity import (
        check_output_paths,
    )
    from deepmd.files.log_file import (
        log_destinations,
    )

    outputs = list(log_destinations())
    if destination is not None:
        outputs.append(destination)
    check_output_paths(outputs, [script])
    minimum = 10.0
    location = None
    count = 0
    limits = []
    for group_index, group in enumerate(training_sources(script, task)):
        size = group.get("batch_size")
        limit = None
        if isinstance(size, str):
            rule = BatchRule.parse(size)
            if rule.mode == "filter":
                limit = rule.size
        limits.append(limit)
        with open_dataset(
            group["systems"], rglob_patterns=group.get("rglob_patterns")
        ) as dataset:
            check_output_paths(outputs, system_files(dataset.paths, outputs=outputs))
            if protected is not None:
                # A destination created during acceptance may refer to a
                # measured file even after its original name is replaced.
                protected.extend(map(InputFile, system_files(dataset.paths)))
            for index, rows, distances in _distance_windows(model, dataset, limit):
                count += len(rows)
                closest = distances.argmin()
                if distances[closest] < minimum:
                    minimum = float(distances[closest])
                    location = [group_index, index, int(rows[closest])]
    if not count:
        raise ValueError(
            f"No eligible frames for compression in {script} after filtering "
            "by slot count, copy count and frame_mask"
        )
    return {
        "source": "measurement",
        "unit": "Å",
        "value": minimum,
        "eligible_frames": count,
        "slot_limits": limits,
        "group_source_frame": location,
        "capped": location is None,
    }


def _tables(model: BaseModel, leaves: Sequence[BaseDescriptor]) -> list[dict]:
    """Name the table tensors so the generator can verify their use in the trace."""
    names = {id(module): name for name, module in model.named_modules()}
    tables = []
    for leaf in leaves:
        for item in leaf.tabulated_functions():
            buffer = f"{names[id(leaf)]}.{item['buffer']}"
            dtype = str(attrgetter(buffer)(model).dtype).removeprefix("torch.")
            tables.append({**item, "buffer": buffer, "dtype": dtype})
    if not tables:
        raise ValueError("No embedding tables were produced by compression")
    return tables


def _charge_state(
    model: BaseModel, explicit: Sequence[float] | None, dynamic: bool
) -> tuple[list[float] | None, str | None]:
    """Resolve one state for all consumers before any component binds its tables."""
    if not model.has_chg_spin_ebd():
        if explicit is not None:
            raise ValueError("This model does not use charge_spin")
        return None, None
    if explicit is not None and dynamic:
        raise ValueError("Cannot request both fixed and dynamic charge_spin")
    supplied = validate_charge_state(explicit) if explicit is not None else None
    fixed = model.fixed_charge_spin
    if fixed is not None:
        if supplied is not None and tuple(supplied) != fixed:
            raise ValueError(f"Source requires fixed charge_spin {fixed}")
        return validate_charge_state(fixed), "fixed"
    if dynamic:
        raise CompressionUnavailable("the entry requires dynamic charge_spin")
    if supplied is not None:
        return supplied, "explicit"
    default = frame_default_values(model.get_default_chg_spin())
    if default is None:
        raise CompressionUnavailable("no common charge_spin, specify --charge-spin Q M")
    return validate_charge_state(default), "model"


def _select_tables(terms: list[DPAtomicModel]) -> list[BaseDescriptor]:
    """Select independent learned functions, preserving the remaining equations."""
    # An embedding shared between readouts must still provide all the
    # features required by *every* consumer after it is tabulated.
    candidates = {}
    blocked = set()
    reasons = []
    for term in terms:
        descriptor = term.descriptor
        if reason := term.compression_feature_error():
            blocked.update(map(id, descriptor.iter_leaf_descriptors()))
            reasons.append(reason)
            continue
        for component in descriptor.compression_components():
            try:
                component.validate_compression()
            except (NotImplementedError, CompressionUnavailable) as error:
                reasons.append(str(error))
                blocked.update(map(id, component.iter_leaf_descriptors()))
        candidates.update(
            (id(leaf), leaf) for leaf in descriptor.iter_leaf_descriptors()
        )
    selected = [leaf for key, leaf in candidates.items() if key not in blocked]
    if not selected:
        raise CompressionUnavailable(
            " ".join(reasons) or "the model has no tabulatable embeddings"
        )
    return selected


def compress(
    model: BaseModel,
    *,
    mode: Literal["off", "required", "auto"],
    task: str | None = None,
    training_script: str | Path | None = None,
    charge_spin: Sequence[float] | None = None,
    dynamic_charge_spin: bool = False,
    destination: str | Path | None = None,
    protected: list[InputFile] | None = None,
) -> dict[str, Any] | None:
    """Specialize a private evaluation model and describe the bound tables.

    The freezer owns isolation and folds isolated references before this call.
    It discards the working state on failure. Automatic compression leaves the
    model unchanged when a known prerequisite is absent. Invalid conditions,
    corrupted statistics, measurement and construction failures propagate.
    """
    if mode not in ("off", "required", "auto"):
        raise ValueError(f"Unknown compression mode {mode!r}")
    if dynamic_charge_spin and not model.has_chg_spin_ebd():
        raise ValueError("This model does not use charge_spin")
    if dynamic_charge_spin and model.fixed_charge_spin is not None:
        raise ValueError(f"Source requires fixed charge_spin {model.fixed_charge_spin}")
    if mode == "off":
        if charge_spin is not None or training_script is not None:
            raise ValueError("charge_spin and training_script require compression")
        return None

    terms = list(dict.fromkeys(learned_atomic_models(model.atomic_model)))
    conditioned = {
        leaf: leaf.get_default_chg_spin()
        for term in terms
        for leaf in term.descriptor.iter_leaf_descriptors()
        if leaf.has_chg_spin_ebd()
    }
    try:
        state, origin = _charge_state(model, charge_spin, dynamic_charge_spin)
        for leaf in conditioned:
            leaf.default_chg_spin = state
        leaves = _select_tables(terms)
        needs_distance = any(leaf.compression_needs_min_nbor_dist() for leaf in leaves)
        minimum = model.get_min_nbor_dist() if needs_distance else None
        if needs_distance and minimum is None and training_script is None:
            raise CompressionUnavailable(
                "missing minimum neighbor distance, supply --training-script"
            )
    except CompressionUnavailable as error:
        for leaf, default in conditioned.items():
            leaf.default_chg_spin = default
        if mode == "required":
            raise ValueError(f"Cannot compress task {task!r}: {error}") from error
        log.info("Freezing without compression: %s", error)
        return None

    distance = None
    if minimum is not None:
        if not math.isfinite(minimum) or minimum <= 0:
            raise ValueError(f"Invalid minimum neighbor distance {minimum!r} Å")
        distance = {"source": "checkpoint", "unit": "Å", "value": minimum}
    elif needs_distance:
        assert training_script is not None
        distance = _measure_distance(
            model, training_script, task, destination, protected
        )
        minimum = distance["value"]
        model.min_nbor_dist = minimum
    settings = CompressionSettings(minimum if minimum is not None else 0.0)
    compress_learned_models(terms, settings, descriptors=leaves)
    # A hybrid can combine a state-independent spline with a dynamic charge
    # embedding. The fixed condition applies to the entire deployment.
    if state is not None:
        model.fixed_charge_spin = (state[0], state[1])
    return {
        "tables": _tables(model, leaves),
        "charge_spin": state,
        "charge_spin_source": origin,
        "minimum_distance": distance,
    }
