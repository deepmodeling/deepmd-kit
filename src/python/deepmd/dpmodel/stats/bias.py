# SPDX-License-Identifier: LGPL-3.0-or-later
"""Calibrate atomic outputs from frame and site observations."""

import logging
from collections import (
    defaultdict,
)
from collections.abc import (
    Callable,
    Iterable,
)

import numpy as np

from deepmd.atomistic.frames import (
    InvalidFrameError,
)
from deepmd.dpmodel.elements.output_bias import (
    PresetTypeCheck,
    make_preset_out_bias,
    override_assigned_bias,
)
from deepmd.dpmodel.stats.output import (
    broadcast_output_scale,
    check_finite_observations,
    compute_stats_do_not_distinguish_types,
    compute_stats_from_atomic,
    compute_stats_from_redu,
    resolve_stat_exclusions,
    retained_type_mask,
    sampled_fit_rmse,
    sampled_frame_equations,
)
from deepmd.dpmodel.stats.samples import (
    StatBatch,
    StatCache,
    StatSample,
    StatSampler,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)

log = logging.getLogger(__name__)


def collect_observed_types(
    sampled: list[dict],
    type_map: list[str],
    *,
    check_preset: PresetTypeCheck | None = None,
) -> list[str]:
    """Collect observed element types from sampled training data.

    Parameters
    ----------
    sampled : list[dict]
        Systems with ``atype`` of shape (nframes, nsites). When query points
        follow the physical atoms, ``n_sources`` gives the atom column count.
    type_map : list[str]
        Mapping from type index to element symbol.
    check_preset
        Check bias assignments before reducing the physical rows to a set.

    Returns
    -------
    list[str]
        Sorted list of observed element symbols. Negative virtual atom types
        and indices outside ``type_map`` are ignored.
    """
    from deepmd.atomistic.elements import (
        sort_element_type,
    )

    observed_indices: set[int] = set()
    for system in sampled:
        atype = system["atype"]
        if (n_sources := system.get("n_sources")) is not None:
            atype = atype[..., :n_sources]
        types = to_numpy_array(atype)
        if check_preset is not None:
            # Keep frame boundaries while excluding virtual and unmapped sites.
            physical = (types >= 0) & (types < len(type_map))
            indices = np.where(physical, types.astype(np.intp, copy=False), -1)
            _check_sample(system, indices, check_preset)
        observed_indices.update(np.unique(types).tolist())
    observed_types = [
        type_map[i] for i in sorted(observed_indices) if 0 <= i < len(type_map)
    ]
    return sort_element_type(observed_types)


def _check_sample(system: dict, types: np.ndarray, check: PresetTypeCheck) -> None:
    try:
        check(types, None)
    except InvalidFrameError as error:
        location = (
            system.describe_frame(error.frame)
            if isinstance(system, StatBatch)
            else f"sample frame {error.frame}"
        )
        raise ValueError(f"{location}. {error}") from error


def _condition(system: dict, name: str) -> np.ndarray | None:
    """Ignore unresolved placeholders while preserving explicit zero values."""
    return (
        to_numpy_array(system.get(name)) if system.get(f"find_{name}", True) else None
    )


def _predict_samples(
    sampled: list[dict],
    keys: list[str],
    model_forward: Callable,
    check_preset: PresetTypeCheck | None,
) -> list[dict[str, np.ndarray]]:
    """Keep each system's atomic predictions with its site mask."""
    predictions = []
    for system in sampled:
        coord = to_numpy_array(system["coord"])
        atype = to_numpy_array(system["atype"])
        box = to_numpy_array(system.get("box"))
        fparam = _condition(system, "fparam")
        aparam = _condition(system, "aparam")
        charge_spin = _condition(system, "charge_spin")
        # A moment conditions the descriptor or displaces a virtual site.
        # In both cases it belongs to the physical atom carrying the label.
        spin = _condition(system, "spin")

        if check_preset is not None:
            _check_sample(system, atype[..., : system.get("n_sources")], check_preset)
        sample_predict = model_forward(
            coord,
            atype,
            box,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            spin=spin,
        )
        row = {key: sample_predict[key] for key in keys}
        row["mask"] = sample_predict["mask"] if "mask" in sample_predict else atype >= 0
        predictions.append(row)
    return predictions


def _output_samples(
    samples: list[dict],
    keys: list[str],
    labels: frozenset[str] | None,
    retained: np.ndarray,
) -> tuple[list[dict], dict[str, list[int]], dict[str, list[int]]]:
    """Index labeled rows once, preserving the sample of every covered output."""
    rows = []
    atomic = defaultdict(list)
    reduced = defaultdict(list)

    def eligible(row: dict) -> bool:
        if "atype" in row:
            types = to_numpy_array(row["atype"])
            return bool(np.any((types >= 0) & retained[types]))
        counts = to_numpy_array(row["natoms"])[:, 2:]
        return bool(np.any(counts[:, retained]))

    def add(row: dict, fields: Iterable[str]) -> None:
        index = len(rows)
        labeled = False
        for key in fields:
            atomic_reference = (
                labels is None
                or "atom_" + key in labels
                or (key == "energy" and key in labels)
            )
            if atomic_reference and row.get("find_atom_" + key):
                atomic[key].append(index)
                labeled = True
            if (labels is None or key in labels) and row.get("find_" + key):
                reduced[key].append(index)
                labeled = True
        if labeled:
            rows.append(row)

    for row in samples:
        if eligible(row):
            add(row, keys)
    missing = frozenset(keys).difference(atomic, reduced)
    if missing and isinstance(samples, StatSample):
        for row, fields in samples.supplement(missing, eligible):
            add(row, fields)
    for key in keys:
        if key not in atomic and key not in reduced:
            raise RuntimeError(
                f"No available labels for output {key!r} in the statistics sample "
                "(missing labels or no retained frames)."
            )
        # Availability is uniform within a rectangular sample. A missing
        # atomic column in any contributing frame invalidates replacement
        # of the frame equations for the entire output.
        if key in atomic and key in reduced:
            if set(reduced[key]).issubset(atomic[key]):
                del reduced[key]
            else:
                del atomic[key]
    return rows, atomic, reduced


def _fit_settings(
    key: str,
    labels: frozenset[str] | None,
    retained: np.ndarray,
    preset: np.ndarray | None,
    distinguish_types: bool,
    intensive: bool,
    rcond: float | None,
    weighted: bool,
) -> dict[str, np.ndarray]:
    """Identify a fit without sampling data or inspecting unrelated task labels."""
    sources = [] if labels is None else [key in labels, "atom_" + key in labels]
    if weighted:
        # The signed energy fit consumes a third column in addition to the
        # frame and site label declarations.
        sources.append(True)
    threshold = (
        rcond if distinguish_types and (labels is None or key in labels) else None
    )
    return {
        "preset_bias": np.empty(0, dtype=np.float64)
        if preset is None or np.isnan(preset).all()
        else np.asarray(preset, dtype=np.float64).reshape(len(retained), -1),
        "output_type_mask": retained,
        "output_fitting_mode": np.array([distinguish_types, intensive]),
        "output_label_sources": np.array(sources, dtype=bool),
        "output_rcond": np.array(
            [] if threshold is None else [threshold], dtype=np.float64
        ),
    }


def compute_output_stats(
    merged: Callable[[], list[dict]] | list[dict],
    ntypes: int,
    keys: str | list[str],
    stat_file_path: StatCache | None = None,
    rcond: float | None = None,
    preset_bias: dict[str, list[np.ndarray | None]] | None = None,
    model_forward: Callable | None = None,
    stats_distinguish_types: bool = True,
    intensive: bool = False,
    atom_exclude_types: list[int] | None = None,
    check_preset: PresetTypeCheck | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Estimate output offsets and scales from frame and atomic labels.

    Atomic observations replace frame equations only with complete coverage.
    With ``model_forward``, fit residuals without reading or writing cached
    output statistics.

    Parameters
    ----------
    merged
        Sample rows or a callable that loads them. A sampler with declared
        labels restricts cache lookup and fitting to the requested outputs
        with a declared frame or atomic label. An empty declaration skips
        output statistics. Declaring ``atom_ener_coeff`` weights both the
        frame energy and its per-type offsets. Without a declaration,
        fitting uses the union of label columns across the sampled systems
        and the ordinary frame sum.
    ntypes
        Number of atom types.
    keys
        Output names to calibrate.
    stat_file_path
        Cache for absolute statistics. Reuse requires matching constraints,
        retained types, label sources, fitting mode and rank cutoff.
    rcond
        Relative cutoff for small singular values in the least-squares fit.
    preset_bias
        Per-output constraints with one entry per type. A value fixes that
        row in the type-resolved frame fit and takes precedence over atomic
        bias estimates. ``None`` leaves a row free. Values are absolute offsets
        or, with ``model_forward``, shifts of the stored offsets.
    model_forward
        Atomic prediction function used to subtract the model contribution
        from frame and atomic labels.
    stats_distinguish_types
        Fit frame labels by type or use a common per-atom mean and scale.
    intensive
        Whether frame labels represent means over retained atoms.
    atom_exclude_types
        Types excluded from the frame fit. If omitted, use the exclusions
        recorded in the first sample.
    check_preset
        Validate active assignments on each batch before predicting residuals.

    Returns
    -------
    tuple[dict[str, np.ndarray], dict[str, np.ndarray]]
        Offsets and scales keyed by output name, with one row per type.
    """
    keys = [keys] if isinstance(keys, str) else keys
    labels = merged.label_keys if isinstance(merged, StatSampler) else None
    if labels is not None:
        keys = [key for key in keys if key in labels or "atom_" + key in labels]
    if not keys:
        return {}, {}

    weighted_key = (
        "energy"
        if labels is not None and {"energy", "atom_ener_coeff"} <= labels
        else None
    )
    assigned_bias = {
        key: make_preset_out_bias(ntypes, preset_bias[key])
        if preset_bias is not None and key in preset_bias
        else None
        for key in keys
    }
    merged, excluded = resolve_stat_exclusions(merged, atom_exclude_types)
    retained = retained_type_mask(ntypes, excluded)

    # Model parameters are absent from the cache key for absolute statistics.
    if model_forward is not None:
        stat_file_path = None
    if stat_file_path is not None:
        settings = {
            key: _fit_settings(
                key,
                labels,
                retained,
                assigned_bias[key],
                stats_distinguish_types,
                intensive,
                rcond,
                key == weighted_key,
            )
            for key in keys
        }
        cached = stat_file_path.load_output_stats(settings)
        # Undeclared outputs can be absent when no training label exists.
        if cached is not None and (labels is None or cached[0].keys() >= set(keys)):
            return cached

    sampled = merged() if callable(merged) else merged
    if labels is None:
        keys = [
            key
            for key in keys
            if any(key in row or "atom_" + key in row for row in sampled)
        ]
    sampled, atomic_rows, frame_rows = _output_samples(sampled, keys, labels, retained)
    model_pred = (
        _predict_samples(sampled, keys, model_forward, check_preset)
        if model_forward is not None
        else None
    )
    bias, std = _compute_output_stats_global(
        sampled,
        frame_rows,
        assigned_bias,
        retained,
        rcond=rcond,
        distinguish_types=stats_distinguish_types,
        intensive=intensive,
        weighted_key=weighted_key,
        model_pred=model_pred,
    )
    _apply_atomic_stats(
        sampled, atomic_rows, model_pred, assigned_bias, retained, bias, std
    )

    if stat_file_path is not None:
        stat_file_path.save_output_stats(settings, bias, std)
    return bias, std


def _compute_output_stats_global(
    sampled: list[dict],
    frame_rows: dict[str, list[int]],
    assigned_bias: dict[str, np.ndarray | None],
    retained: np.ndarray,
    *,
    rcond: float | None,
    distinguish_types: bool,
    intensive: bool,
    weighted_key: str | None,
    model_pred: list[dict[str, np.ndarray]] | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Fit outputs with frame observations and retain a scale for each type."""
    bias = {}
    std = {}
    for key, rows in frame_rows.items():
        design, values, sizes = sampled_frame_equations(
            sampled,
            key,
            rows,
            retained,
            model_pred,
            weighted=key == weighted_key,
            intensive=intensive,
        )
        if len(sizes) == 0:
            raise RuntimeError(f"Cannot fit {key}: no retained frames")
        if distinguish_types:
            bias[key], scale = compute_stats_from_redu(
                values,
                design,
                assigned_bias=assigned_bias[key],
                rcond=rcond,
                intensive=intensive,
            )
            std[key] = broadcast_output_scale(scale, bias[key])
        else:
            bias[key], std[key] = compute_stats_do_not_distinguish_types(
                values, design, intensive=intensive
            )

        rmse = sampled_fit_rmse(design, values, sizes, bias[key], intensive)
        unit = "" if intensive else " per atom"
        log.info("RMSE of %s%s after the frame fit is %s.", key, unit, rmse)
    return bias, std


def _apply_atomic_stats(
    sampled: list[dict],
    indices: dict[str, list[int]],
    model_pred: list[dict[str, np.ndarray]] | None,
    assigned_bias: dict[str, np.ndarray | None],
    retained: np.ndarray,
    bias: dict[str, np.ndarray],
    std: dict[str, np.ndarray],
) -> None:
    """Fit the outputs with complete atomic coverage.

    A type absent from the sample keeps its neutral offset and scale. In a residual
    fit a zero offset leaves the stored bias unchanged.
    """
    ntypes = len(retained)
    for key, rows in indices.items():
        # Atom counts can differ between systems. Align predictions with
        # labels on each system's own atom axis before joining observations.
        types = []
        values = []
        for idx in rows:
            sample = sampled[idx]
            atype = to_numpy_array(sample["atype"])
            target = to_numpy_array(sample["atom_" + key])
            valid = (atype >= 0) & retained[atype]
            check_finite_observations(sample, "atom_" + key, target, valid)
            atype = np.where(valid, atype, -1).reshape(-1, 1)
            target = target.reshape(len(atype), 1, -1)
            if model_pred is not None:
                target = target - model_pred[idx][key].reshape(target.shape)
            types.append(atype)
            values.append(target)

        atoms = np.concatenate(types)
        means, scales = compute_stats_from_atomic(np.concatenate(values), atoms)
        if key not in bias:
            shape = (ntypes, means.shape[1])
            bias[key] = np.zeros(shape, dtype=means.dtype)
            std[key] = np.ones(shape, dtype=scales.dtype)

        # Padding and noncontributing centers never supply a bias equation.
        bias[key][~retained] = 0.0
        std[key][~retained] = 0.0
        observed = np.unique(atoms[atoms >= 0])
        bias[key].reshape(ntypes, -1)[observed] = means[observed]
        std[key].reshape(ntypes, -1)[observed] = scales[observed]
        bias[key] = override_assigned_bias(bias[key], assigned_bias[key])
