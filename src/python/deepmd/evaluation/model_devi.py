# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ensemble deviation and reference errors for energy models."""

from __future__ import (
    annotations,
)

import math
from itertools import (
    chain,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
)

import numpy as np

from deepmd.data.array.reader import (
    DeepmdData,
)
from deepmd.data.fields import (
    ENERGY_LABELS,
)
from deepmd.evaluation.dataset import (
    staged_results,
)
from deepmd.evaluation.inputs import (
    evaluate_batch,
    evaluation_batches,
    model_conditions,
)
from deepmd.files import (
    append_file,
    check_output_paths,
)
from deepmd.loggers import (
    log_destinations,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Mapping,
        Sequence,
    )

    from deepmd.data.fields import (
        DataRequirementItem,
    )
    from deepmd.infer import (
        DeepPot,
    )


def _component_deviation(
    values: np.ndarray, reference: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the componentwise RMS over models and its reference."""
    if reference is None:
        reference = np.mean(values, axis=0, dtype=np.float64)
    elif reference.shape != values.shape[1:]:
        raise ValueError(
            f"Expected reference shape {values.shape[1:]}, got {reference.shape}."
        )
    reference = np.asarray(reference, dtype=np.float64)
    residual = np.subtract(values, reference, dtype=np.float64)
    np.square(residual, out=residual)
    return np.sqrt(np.mean(residual, axis=0)), reference


def _relative_norm(center: np.ndarray, level: float, name: str) -> np.ndarray:
    """Return a positive denominator in the units of the predicted field."""
    if not math.isfinite(level) or level <= 0:
        raise ValueError(f"{name} must be finite and positive, got {level}.")
    return np.linalg.norm(center, axis=-1) + level


def calc_model_devi_f(
    fs: np.ndarray,
    real_f: np.ndarray | None = None,
    relative: float | None = None,
    atomic: bool = False,
    *,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    """Reduce force deviations over the real atoms of each populated frame.

    Parameters
    ----------
    fs : np.ndarray
        Predicted forces in eV/Å with shape (nmodels, nframes, natoms, 3).
    real_f : np.ndarray, optional
        Reference forces with shape (nframes, natoms, 3). The default is
        the ensemble mean.
    relative : float, optional
        Divide by the reference force norm plus this finite positive level in eV/Å.
    atomic : bool, optional
        Include individual deviations in input atom order.
    mask : np.ndarray, optional
        Boolean selection with shape (nframes, natoms). Padding is excluded
        before evaluating differences or relative norms.

    Returns
    -------
    tuple of np.ndarray
        Maximum, minimum and arithmetic mean per frame, followed by the
        individual deviations when requested. Padded entries contain zero.
    """
    if mask is not None:
        fs = fs[:, mask]
        if real_f is not None:
            real_f = real_f[mask]
    return _force_statistics(*_component_deviation(fs, real_f), relative, atomic, mask)


def _force_statistics(
    components: np.ndarray,
    center: np.ndarray,
    relative: float | None,
    atomic: bool,
    mask: np.ndarray | None,
) -> tuple[np.ndarray, ...]:
    deviation = np.linalg.norm(components, axis=-1)
    if relative is not None:
        deviation /= _relative_norm(center, relative, "relative (eV/Å)")

    if mask is not None:
        # Keep the original atom columns in the detail file.
        detail = np.zeros(mask.shape, dtype=deviation.dtype)
        detail[mask] = deviation
        deviation = detail
    keep = True if mask is None else mask
    stats = (
        deviation.max(axis=-1, where=keep, initial=-np.inf),
        deviation.min(axis=-1, where=keep, initial=np.inf),
        deviation.mean(axis=-1, where=keep),
    )
    return (*stats, deviation) if atomic else stats


def calc_model_devi_e(es: np.ndarray, real_e: np.ndarray | None = None) -> np.ndarray:
    """Return the deviation of energy per real atom in each frame.

    Energies have shape (nmodels, nframes, 1). The reference has shape
    (nframes, 1) and defaults to the ensemble mean. Both inputs use the
    frame total divided by the number of real atoms because decomposition
    into individual atomic contributions is nonunique.
    """
    deviation, _ = _component_deviation(es, real_e)
    return np.squeeze(deviation, axis=-1)


def calc_model_devi_v(
    vs: np.ndarray,
    real_v: np.ndarray | None = None,
    relative: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the maximum, minimum and RMS over nine virial components.

    Virials per real atom have shape (nmodels, nframes, 9). The reference
    has shape (nframes, 9) and defaults to the ensemble mean. For relative
    deviations, divide by each frame's reference norm plus the finite positive
    level ``relative`` in eV per atom.
    """
    return _virial_statistics(*_component_deviation(vs, real_v), relative)


def _virial_statistics(
    vs_devi: np.ndarray, center: np.ndarray, relative: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if relative is not None:
        # All nine components share the norm of their own frame.
        vs_devi /= _relative_norm(center, relative, "relative_v (eV/atom)")[:, None]
    max_devi_v = np.max(vs_devi, axis=-1)
    min_devi_v = np.min(vs_devi, axis=-1)
    avg_devi_v = np.linalg.norm(vs_devi, axis=-1) / 3
    return max_devi_v, min_devi_v, avg_devi_v


def write_model_devi_out(
    devi: np.ndarray, fname: str, header: str | None = "", atomic: bool = False
) -> np.ndarray:
    """Append frame statistics, omitting the heading for continuation chunks."""
    check_output_paths([fname], log_destinations())
    with append_file(Path(fname)) as stream:
        _write_rows(stream, devi, header, atomic)
    return devi


def _write_rows(
    stream: BinaryIO, devi: np.ndarray, header: str | None, atomic: bool
) -> None:
    if devi.ndim != 2 or devi.shape[1] < 8 or (not atomic and devi.shape[1] != 8):
        raise ValueError(
            f"Expected eight columns plus optional atomic deviations, got {devi.shape}."
        )
    if header is not None:
        header = f"{header}\n{'step':10s}"
        for item in "vf":
            header += "{:19s}{:19s}{:19s}".format(
                f"max_devi_{item}",
                f"min_devi_{item}",
                f"avg_devi_{item}",
            )
        header += f"{'devi_e':19s}"
        if atomic:
            header += f"{'atm_devi_f(N)':19s}"
    np.savetxt(
        stream,
        devi,
        fmt=["%12d"] + ["%19.6e" for _ in range(devi.shape[1] - 1)],
        delimiter="",
        header=header or "",
    )


def _ensemble_inputs(
    models: Sequence[DeepPot],
    frequency: int,
) -> tuple[list[str], tuple[DataRequirementItem, ...]]:
    """Bind an agreed element order and the strictest condition requirements."""
    if not isinstance(frequency, (int, np.integer)) or frequency <= 0:
        raise ValueError(f"frequency must be a positive integer, got {frequency}.")
    if not models:
        raise ValueError("Model deviation requires at least one energy model.")
    elements = models[0].get_type_map()
    fields = {item.key: item for item in model_conditions(models[0])}
    for model in models[1:]:
        if model.get_type_map() != elements:
            raise RuntimeError("The models do not have the same type map.")
        conditions = model_conditions(model)
        if len(conditions) != len(fields):
            raise ValueError("Model deviation requires the same condition fields.")
        for item in conditions:
            current = fields.get(item.key)
            if current is None or (current.ndof, current.atomic) != (
                item.ndof,
                item.atomic,
            ):
                raise ValueError(
                    f"Inconsistent condition {item.key!r} in model deviation."
                )
            if item.must:
                fields[item.key] = item
    return elements, tuple(fields.values())


def _reference(name: str, value: np.ndarray, nframes: int, natoms: int) -> np.ndarray:
    """Restore component axes before removing empty frames."""
    shape, alternate = {
        "energy": ((nframes, 1), (nframes,)),
        "virial": ((nframes, 9), (nframes, 3, 3)),
        "force": ((nframes, natoms, 3), (nframes, natoms * 3)),
    }[name]
    array = np.asarray(value)
    if array.shape not in (shape, alternate) and not (
        nframes == 1 and array.shape in (shape[1:], alternate[1:])
    ):
        raise ValueError(
            f"Expected {name} reference shape {shape} or {alternate}, got {array.shape}."
        )
    return array.reshape(shape)


def calc_model_devi(
    coord: np.ndarray,
    box: np.ndarray | None,
    atype: np.ndarray | list[int],
    models: Sequence[DeepPot],
    fname: str | None = None,
    frequency: int = 1,
    mixed_type: bool = False,
    fparam: np.ndarray | None = None,
    aparam: np.ndarray | None = None,
    real_data: Mapping[str, np.ndarray | None] | None = None,
    atomic: bool = False,
    relative: float | None = None,
    relative_v: float | None = None,
    *,
    charge_spin: np.ndarray | None = None,
    spin: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate ensemble deviations or errors against reference data.

    Parameters
    ----------
    coord : np.ndarray
        Cartesian coordinates in Å with shape (nframes, natoms, 3).
    box : np.ndarray or None
        Cell vectors in Å with shape (nframes, 3, 3), or None without PBC.
    atype : np.ndarray or list of int
        Shared types with shape (natoms,) or mixed types with shape
        (nframes, natoms). A type of -1 denotes a padding slot.
    models : sequence of DeepPot
        Open energy models with the same element order and condition fields.
    fname : str, optional
        Append results to this file.
    frequency : int, optional
        Positive number of simulation steps between successive frames.
    mixed_type : bool, optional
        Accepted for compatibility. The shape of ``atype`` determines the layout.
    fparam, aparam : np.ndarray, optional
        Frame and atomic parameters, shared by all models.
    real_data : mapping, optional
        Reference energy and virial per real atom and atomic forces, keyed
        by ``energy``, ``virial`` and ``force``. Each frame contains one energy,
        nine virial components and three force components per atom in input
        order. The component axes may be flattened within each frame.
        Omitted fields yield NaN. A value of None selects the ensemble mean.
    atomic : bool, optional
        Include each atom's force deviation in input order.
    relative, relative_v : float, optional
        Add these finite positive levels to the force and per-atom virial
        norms when computing relative deviations.
    charge_spin : np.ndarray, optional
        Charge and multiplicity with shape (nframes, 2).
    spin : np.ndarray, optional
        Magnetic moments with shape (nframes, natoms, 3).

    Returns
    -------
    np.ndarray
        Rows contain the step, maximum, minimum and RMS virial deviations,
        maximum, minimum and mean force deviations, and energy deviation.
        Frames without real atoms have NaN statistics. Optional force
        columns have zeros at padding slots when forces are evaluated.
        Without a force label in reference mode, these columns contain NaN.

    Examples
    --------
    >>> from deepmd.evaluation.model_devi import calc_model_devi
    >>> from deepmd.infer import DeepPot
    >>> import numpy as np
    >>> coord = np.array([[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]])
    >>> cell = 10 * np.eye(3)[None, ...]
    >>> with DeepPot("model.000.pt2") as first, DeepPot("model.001.pt2") as second:
    ...     elements = first.get_type_map()
    ...     assert elements == second.get_type_map()
    ...     atype = [elements.index(symbol) for symbol in ("O", "H", "H")]
    ...     model_devi = calc_model_devi(coord, cell, atype, [first, second])
    """
    _ensemble_inputs(models, frequency)
    if fname:
        sources = (m.session.source_file for m in models if m.session.source_file)
        check_output_paths([fname], chain(sources, log_destinations()))
    devi = _deviations(
        coord,
        box,
        atype,
        models=models,
        frequency=frequency,
        real_data=real_data,
        atomic=atomic,
        relative=relative,
        relative_v=relative_v,
        fparam=fparam,
        aparam=aparam,
        charge_spin=charge_spin,
        spin=spin,
    )
    if fname:
        write_model_devi_out(devi, fname, atomic=atomic)
    return devi


def _deviations(
    coord: np.ndarray,
    box: np.ndarray | None,
    atype: np.ndarray | list[int],
    *,
    models: Sequence[DeepPot],
    real_data: Mapping[str, np.ndarray | None] | None,
    atomic: bool,
    relative: float | None,
    relative_v: float | None,
    frequency: int = 1,
    **conditions: np.ndarray | None,
) -> np.ndarray:
    """Evaluate a frame batch with a bound model ensemble."""
    atype = np.asarray(atype)
    natoms = atype.shape[-1]
    fields = tuple(
        key
        for key in ("energy", "force", "virial")
        if real_data is None or key in real_data
    )
    predictions = (
        model.predict(coord, box, atype, output=fields, **conditions)
        for model in models
    )
    if fields:
        first = next(predictions)
        nframes = len(first[fields[0]])
        ensemble = chain((first,), predictions)
        del first
    else:
        # No label requests a prediction. Keep a row for each trajectory frame.
        nframes = (
            len(np.asarray(coord).reshape(-1, natoms, 3)) if natoms else len(coord)
        )
    mask = np.broadcast_to(atype >= 0, (nframes, natoms))
    counts = mask.sum(axis=1, keepdims=True)
    valid = slice(None) if counts.all() else counts[:, 0] > 0
    devi = np.full((nframes, 8 + (natoms if atomic else 0)), np.nan, dtype=np.float64)
    devi[:, 0] = np.arange(nframes, dtype=np.int64) * frequency
    if not fields:
        return devi
    # A missing key has no measurement. A present key with value None
    # requests deviation from the ensemble mean.
    reference = {
        key: None
        if real_data is None or real_data[key] is None
        else _reference(key, real_data[key], nframes, natoms)[valid]
        for key in fields
    }
    atom_mask = mask[valid] if np.any(counts != natoms) else None
    if atom_mask is not None and reference.get("force") is not None:
        reference["force"] = reference["force"][atom_mask]
    spread = _ensemble_deviations(ensemble, reference, valid, counts[valid], atom_mask)
    if "virial" in spread:
        devi[valid, 1:4] = np.column_stack(
            _virial_statistics(*spread["virial"], relative_v)
        )
    if "force" in spread and natoms > 0:
        stats = _force_statistics(*spread["force"], relative, atomic, atom_mask)
        devi[valid, 4:7] = np.column_stack(stats[:3])
        if atomic:
            devi[:, 8:] = 0
            devi[valid, 8:] = stats[3]
    if "energy" in spread:
        devi[valid, 7] = spread["energy"][0].squeeze(-1)
    return devi


def _ensemble_deviations(
    predictions: Iterable[dict[str, np.ndarray]],
    reference: Mapping[str, np.ndarray | None],
    valid: slice | np.ndarray,
    counts: np.ndarray,
    mask: np.ndarray | None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Accumulate componentwise RMS and centers without retaining the ensemble."""
    centers: dict[str, np.ndarray] = {}
    squared: dict[str, np.ndarray] = {}
    for count, prediction in enumerate(predictions, 1):
        for name, target in reference.items():
            values = prediction[name][valid]
            if name != "force":
                values = np.divide(values, counts, dtype=np.float64)
            elif mask is not None:
                values = values[mask]
            if count == 1:
                centers[name] = (
                    np.array(values, dtype=np.float64)
                    if target is None
                    else np.asarray(target, dtype=np.float64)
                )
                squared[name] = np.zeros(values.shape, dtype=np.float64)
            center = centers[name]
            if values.shape != center.shape:
                raise ValueError(
                    f"Expected {name} with shape {center.shape}, got {values.shape}."
                )
            delta = np.subtract(values, center, dtype=np.float64)
            if target is None:
                # Welford's increment is (n - 1) / n times the squared
                # difference from the previous mean.
                center += delta / count
                np.square(delta, out=delta)
                delta *= (count - 1) / count
            else:
                np.square(delta, out=delta)
            squared[name] += delta
    return {
        name: (np.sqrt(total / count), centers[name]) for name, total in squared.items()
    }


def _references(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Convert only measured labels to the public per-atom convention."""
    types = data["type"]
    counts = (types >= 0).sum(axis=1, keepdims=True)
    refs = {}
    for key in ("energy", "virial"):
        if data["find_" + key]:
            values = data[key]
            refs[key] = np.divide(
                values,
                counts,
                where=counts > 0,
                out=np.full(values.shape, np.nan, dtype=np.float64),
                dtype=np.float64,
            )
    if data["find_force"]:
        refs["force"] = data["force"]
    return refs


def make_model_devi(
    *,
    models: Sequence[DeepPot],
    systems: Sequence[str],
    output: str,
    frequency: int,
    real_error: bool = False,
    atomic: bool = False,
    relative: float | None = None,
    relative_v: float | None = None,
) -> None:
    """Append one block of deviations per system in trajectory order.

    All models must agree on element order, field names, widths and per-frame
    or per-atom layout. Each model must supply its own default for any
    omitted optional input. Explicit zeros are passed to every model.

    Each system starts at step zero with ``frequency`` steps between frames.
    With ``real_error``, compute RMS errors against available measurements.
    Missing labels yield NaN. Each system must provide at least one energy,
    force or virial label. The remaining options follow :func:`calc_model_devi`.
    """
    tmap, conditions = _ensemble_inputs(models, frequency)
    sources = (m.session.source_file for m in models if m.session.source_file)
    target = Path(output)
    if not systems:
        raise ValueError("At least one system is required for model deviation.")
    uniform_state = any(model.requires_uniform_charge_spin for model in models)
    fields = [*conditions, *ENERGY_LABELS] if real_error else list(conditions)

    with (
        staged_results(
            target.parent, sources, [target], systems=systems, append=True
        ) as directory,
        (directory / target.name).open("wb") as report,
    ):
        for path in systems:
            dataset = DeepmdData(
                path, shuffle_test=False, type_map=tmap, sort_atoms=False
            )
            dataset.add_data_requirements(fields)
            offset = 0
            has_labels = False
            for data in evaluation_batches(dataset, uniform_charge_spin=uniform_state):
                references = _references(data) if real_error else None
                has_labels |= bool(references)
                rows = evaluate_batch(
                    _deviations,
                    dataset,
                    data,
                    models=models,
                    conditions=conditions,
                    real_data=references,
                    frequency=frequency,
                    atomic=atomic,
                    relative=relative,
                    relative_v=relative_v,
                )
                rows[:, 0] += offset * frequency
                _write_rows(report, rows, path if offset == 0 else None, atomic)
                offset += len(rows)
                del rows
            if real_error and not has_labels:
                raise ValueError(
                    f"--real_error requires energy, force or virial labels in {path}."
                )
