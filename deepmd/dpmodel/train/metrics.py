# SPDX-License-Identifier: LGPL-3.0-or-later
"""Backend-independent accumulation of training display metrics."""

import math
from collections.abc import (
    Callable,
    Mapping,
    Sequence,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np

_LABELS = {
    "e": "energy",
    "e_all": "energy",
    "f": "force",
    "fr": "force",
    "fm": "force_mag",
    "v": "virial",
    "ae": "atom_ener",
    "h": "hessian",
    "d": "density",
}


def metric_validity(
    metrics: Mapping[str, Any], labels: Mapping[str, Any], loss: Any
) -> dict[str, Any]:
    """Return the label flags used by optional display terms."""
    flags = {}
    for name in metrics:
        if name.startswith("l2_"):
            continue
        term = name.partition("_")[2]
        if term in _LABELS:
            flags[name] = labels.get("find_" + _LABELS[term], 1)
        elif term in ("pf", "gf"):
            weight = "find_drdq" if term == "gf" else "find_atom_pref"
            default = term == "pf" and getattr(loss, "use_default_pf", False)
            flags[name] = labels.get("find_force", 1) * (
                1 if default else labels.get(weight, 1)
            )
        elif term.startswith(("local_", "global_")):
            prefix = "find_atom_" if term.startswith("local_") else "find_"
            label = "dos" if term.endswith(("_dos", "_cdf")) else loss.label_name
            flags[name] = labels.get(prefix + label, 1)
    return flags


class TrainingMetricAccumulator:
    """Average per-step metrics independently for each training task.

    Metric names are declared before training so an unsampled task has the
    same columns as a sampled task. Each observed device step has equal weight, matching
    the arithmetic mean of the reported per-step metrics rather than a
    pooled error over atoms. Scalar arrays stay on their original device
    until :meth:`average` converts them to Python floats for display.

    Parameters
    ----------
    metric_names : Mapping[str, Sequence[str]]
        Display metric names for each task, excluding internal loss terms.
    reduce_sum : callable, optional
        Backend reduction of packed totals and counts at display time.
    """

    def __init__(
        self,
        metric_names: Mapping[str, Sequence[str]],
        *,
        reduce_sum: Callable[[list[Any]], list[float]] | None = None,
    ) -> None:
        self._totals: dict[str, dict[str, Any]] = {
            task: dict.fromkeys(sorted(names), 0.0)
            for task, names in sorted(metric_names.items())
        }
        self._reduce_sum = reduce_sum
        self._valid = {
            task: dict.fromkeys(names, 0) for task, names in self._totals.items()
        }
        self._counts = dict.fromkeys(self._totals, 0)

    def add(
        self,
        task_key: str,
        metrics: Mapping[str, Any],
        validity: Mapping[str, Any] | None = None,
    ) -> None:
        """Record detached metrics for one optimizer step, optionally per device.

        Backends detach metrics from their differentiation graph before
        calling this method. Missing observations are skipped independently per metric.
        Out-of-place addition preserves the recorded value
        when a backend reuses an output buffer on its next step.
        """
        totals = self._totals[task_key]
        unknown = metrics.keys() - totals.keys()
        if unknown:
            raise ValueError(
                f"Undeclared display metrics for task {task_key!r}: {sorted(unknown)}"
            )
        for name, value in metrics.items():
            valid = validity.get(name, 1) if validity else 1
            if getattr(value, "ndim", 0) == 1:
                xp = array_api_compat.array_namespace(value)
                mask = xp.broadcast_to(
                    xp.asarray(
                        valid, dtype=xp.bool, device=array_api_compat.device(value)
                    ),
                    value.shape,
                )
                value = xp.sum(xp.where(mask, value, 0.0))
                valid = xp.sum(xp.astype(mask, xp.int32))
            elif isinstance(valid, (np.generic, np.ndarray)):
                if not np.any(valid):
                    continue
                valid = 1
            elif hasattr(valid, "ndim"):
                xp = array_api_compat.array_namespace(value)
                valid = xp.any(
                    xp.asarray(valid, device=array_api_compat.device(value)) != 0
                )
                value = xp.where(valid, value, 0.0)
            elif not valid:
                continue
            totals[name] = totals[name] + value
            self._valid[task_key][name] = self._valid[task_key][name] + valid
        self._counts[task_key] += 1

    def synchronize(self) -> None:
        """Reduce task counts and metric sums and counts once per display window."""
        if self._reduce_sum is not None:
            fields = [self._counts, *self._totals.values(), *self._valid.values()]
            slots = [(field, key) for field in fields for key in field]
            reduced = self._reduce_sum([field[key] for field, key in slots])
            for (field, key), value in zip(slots, reduced, strict=True):
                field[key] = value
        for task, totals in self._totals.items():
            for name, value in totals.items():
                if not math.isfinite(value):
                    kind = "NaN" if math.isnan(value) else "Infinity"
                    raise RuntimeError(
                        f"{kind} detected in training metric {task}/{name}"
                    )

    def count(self, task_key: str) -> int:
        """Return the number of recorded optimizer steps for one task."""
        return self._counts[task_key]

    def average(self, task_key: str) -> dict[str, float]:
        """Return interval averages, or NaN for every unsampled metric."""
        totals = self._totals[task_key]
        counts = self._valid[task_key]
        return {
            name: float(total / counts[name]) if counts[name] else float("nan")
            for name, total in totals.items()
        }

    def reset(self) -> None:
        """Clear interval values and counts while preserving metric names."""
        for task, totals in self._totals.items():
            self._totals[task] = dict.fromkeys(totals, 0.0)
            self._valid[task] = dict.fromkeys(totals, 0)
            self._counts[task] = 0
