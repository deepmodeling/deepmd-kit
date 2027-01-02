# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame and site deviations for an aligned ensemble of potentials."""

from collections.abc import (
    Iterable,
    Mapping,
)
from dataclasses import (
    dataclass,
)
from types import (
    MappingProxyType,
)

import numpy as np

from deepmd.atomistic.quantities import (
    ENERGY,
    FORCE,
    VIRIAL,
    ModelOutputs,
    ObservedValues,
    QuantitySpec,
)
from deepmd.metrics.errors import (
    comparable,
)

POTENTIAL_OUTPUTS = MappingProxyType(
    {"energy": ENERGY, "force": FORCE, "virial": VIRIAL}
)


def _force_statistics(
    values: np.ndarray, valid: np.ndarray, offsets: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduce valid site deviations, leaving empty frames undefined."""
    if offsets is None:
        count = valid.sum(axis=1)
        largest = np.max(values, axis=1, where=valid, initial=-np.inf)
        smallest = np.min(values, axis=1, where=valid, initial=np.inf)
        total = np.sum(values, axis=1, where=valid)
    else:
        frames = np.repeat(
            np.arange(len(offsets) - 1, dtype=np.int64), np.diff(offsets)
        )[valid]
        count = np.bincount(frames, minlength=len(offsets) - 1)
        selected = values[valid]
        largest = np.full(count.shape, -np.inf, dtype=np.float64)
        smallest = np.full(count.shape, np.inf, dtype=np.float64)
        np.maximum.at(largest, frames, selected)
        np.minimum.at(smallest, frames, selected)
        total = np.bincount(frames, weights=selected, minlength=len(count))
    empty = count == 0
    largest[empty] = smallest[empty] = np.nan
    average = np.divide(
        total, count, where=~empty, out=np.full(count.shape, np.nan, dtype=np.float64)
    )
    if not np.isfinite(average[~empty]).all():
        raise ValueError("Non-finite mean force deviation")
    return largest, smallest, average


def _rows(
    name: str,
    values: np.ndarray,
    selected: np.ndarray,
    counts: np.ndarray,
    source: str,
) -> np.ndarray:
    """Flatten only the component axes and normalize each frame total once."""
    components = {"energy": (), "force": (3,), "virial": (3, 3)}[name]
    expected = (*selected.shape, *components)
    if values.shape != expected:
        raise ValueError(
            f"Expected {name} {source} shape {expected}, got {values.shape}"
        )
    width = 3 ** len(components)
    rows = values[selected].reshape(-1, width)
    finite = np.isfinite(rows)
    if not finite.all():
        row, component = np.argwhere(~finite)[0]
        index = tuple(int(i) for i in np.argwhere(selected)[row])
        raise ValueError(
            f"Non-finite {name} in {source} at {index}, component {component}"
        )
    if name != "force":
        return np.divide(rows, counts[selected, None], dtype=np.float64)
    return rows.astype(np.float64, copy=False)


@dataclass
class _Moments:
    """Center and sum of squared distances at common physical positions."""

    selected: np.ndarray
    center: np.ndarray
    squared: np.ndarray

    def add(self, rows: np.ndarray, count: int, *, fixed_center: bool) -> None:
        delta = np.subtract(rows, self.center, dtype=np.float64)
        increment = np.einsum("ij,ij->i", delta, delta)
        if not fixed_center:
            # Welford's update uses the distance to the previous mean.
            self.center += delta / count
            increment *= (count - 1) / count
        self.squared += increment

    def result(self, count: int, level: float | None) -> np.ndarray:
        distance = np.sqrt(self.squared / count)
        if level is not None:
            distance /= np.linalg.norm(self.center, axis=1) + level
        if not np.isfinite(distance).all():
            raise ValueError("Non-finite model deviation")
        values = np.full(self.selected.shape, np.nan, dtype=np.float64)
        values[self.selected] = distance
        return values


def _start(
    prediction: ModelOutputs,
    name: str,
    real: np.ndarray,
    counts: np.ndarray,
    reference: Mapping[str, ObservedValues | np.ndarray | None] | None,
    eligible: np.ndarray | bool,
) -> _Moments:
    physical = real if name == "force" else counts > 0
    if reference is None:
        selected = physical & prediction.valid(name)
        center = _rows(name, prediction[name], selected, counts, "member 1")
        return _Moments(
            selected,
            center,
            np.zeros(len(center), dtype=np.float64),
        )

    observation = reference.get(name)
    if observation is None:
        return _Moments(
            np.zeros_like(physical),
            np.empty((0, 1), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    if not isinstance(observation, ObservedValues):
        observation = ObservedValues(observation)
    selected = physical & comparable(prediction, name, observation, eligible)
    center = _rows(name, observation.values, selected, counts, "reference")
    return _Moments(selected, center, np.zeros(len(center), dtype=np.float64))


def compare(
    predictions: Iterable[ModelOutputs],
    real: np.ndarray,
    *,
    slot_offsets: np.ndarray | None = None,
    reference: Mapping[str, ObservedValues | np.ndarray | None] | None = None,
    eligible_frames: np.ndarray | bool = True,
    relative: float | None = None,
    relative_v: float | None = None,
    atomic: bool = False,
) -> ModelOutputs:
    """Compute per-frame deviations in one pass through the ensemble.

    Members and observations use total energy and total virial in eV, and
    spatial forces in eV/Å. The boolean real-atom mask has shape (F, S) or
    (sum(S),) with slot offsets. Members must agree on each physical domain.
    Missing measurements in reference mode never select the ensemble mean.
    """
    for option, level in (("relative", relative), ("relative_v", relative_v)):
        if level is not None and (not np.isfinite(level) or level <= 0):
            raise ValueError(f"{option} must be finite and positive, got {level}")
    if slot_offsets is None:
        counts = real.sum(axis=1)
    else:
        counts = np.diff(np.r_[0, np.cumsum(real)][slot_offsets])

    domains: dict[str, np.ndarray] = {}
    moments: dict[str, _Moments] = {}
    members = 0
    for members, prediction in enumerate(predictions, 1):
        if not np.array_equal(prediction.slot_offsets, slot_offsets):
            raise ValueError(f"Member {members} has incompatible atom offsets")
        for name, spec in POTENTIAL_OUTPUTS.items():
            if name not in prediction or prediction.specs[name] != spec:
                raise ValueError(f"Member {members} requires {name} with {spec}")
            domain = prediction.valid(name)
            expected = real.shape if name == "force" else counts.shape
            if domain.shape != expected:
                raise ValueError(
                    f"Member {members} {name} domain must have shape {expected}, "
                    f"got {domain.shape}"
                )
            if members == 1:
                domains[name] = domain
                moments[name] = _start(
                    prediction, name, real, counts, reference, eligible_frames
                )
                if reference is None:
                    continue
            elif not np.array_equal(domain, domains[name]):
                row = tuple(int(i) for i in np.argwhere(domain != domains[name])[0])
                raise ValueError(
                    f"Member {members} has incompatible {name} validity at {row}"
                )
            state = moments[name]
            if not len(state.squared):
                continue
            rows = _rows(
                name, prediction[name], state.selected, counts, f"member {members}"
            )
            state.add(rows, members, fixed_center=reference is not None)
        del prediction
    if not members:
        raise ValueError("Model deviation requires at least one member")

    virial = "devi_v" if relative_v is None else "relative_devi_v"
    force = "devi_f" if relative is None else "relative_devi_f"
    force_unit = "eV/Å" if relative is None else "1"
    sites = moments["force"]
    forces = sites.result(members, relative)
    stats = _force_statistics(forces, sites.selected, slot_offsets)
    values = {virial: moments["virial"].result(members, relative_v)}
    specs = {virial: QuantitySpec((), "eV/atom" if relative_v is None else "1")}
    for stat, value in zip(("max", "min", "avg"), stats, strict=True):
        values[f"{stat}_{force}"] = value
        specs[f"{stat}_{force}"] = QuantitySpec((), force_unit)
    values["devi_e"] = moments["energy"].result(members, None)
    specs["devi_e"] = QuantitySpec((), "eV/atom")
    if atomic:
        values[force] = forces
        specs[force] = QuantitySpec(("atom",), force_unit)
    return ModelOutputs(
        values,
        specs,
        {name: np.isfinite(value) for name, value in values.items()},
        slot_offsets=slot_offsets if atomic else None,
    )
