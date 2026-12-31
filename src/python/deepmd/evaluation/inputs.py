# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind model conditions and evaluation labels to reader fields."""

from __future__ import (
    annotations,
)

from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.sampling import (
    test_chunk_atoms,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
    )

    from deepmd.data.lmdb.validation import (
        LmdbTestData,
    )
    from deepmd.data.sources import (
        TestSystem,
    )
    from deepmd.infer import (
        DeepEval,
    )


ENERGY_LABEL = DataRequirementItem("energy", 1, high_prec=True)
FORCE_LABEL = DataRequirementItem("force", 3, atomic=True)
VIRIAL_LABEL = DataRequirementItem("virial", 9)
MAGNETIC_FORCE_LABEL = DataRequirementItem("force_mag", 3, atomic=True)
ENERGY_LABELS = (ENERGY_LABEL, FORCE_LABEL, VIRIAL_LABEL)
POPULATION_LABEL = DataRequirementItem(
    "atom_population", 2, atomic=True, must=True, high_prec=True
)
QUERY_GRID = DataRequirementItem(
    "grid", 3, must=True, high_prec=True, special_shape="frame_major"
)
DENSITY_LABEL = DataRequirementItem(
    "density", 1, must=True, high_prec=True, special_shape="frame_major"
)
ATOM_ENER_COEFF = DataRequirementItem(
    "atom_ener_coeff", 1, atomic=True, default=1.0, source_policy="default"
)


def condition_fields(
    *, dim_fparam: int, dim_aparam: int, has_charge_spin: bool, has_spin: bool
) -> tuple[DataRequirementItem, ...]:
    """Describe the model inputs before a workflow applies its missing-data policy."""
    fields = []
    if dim_fparam > 0:
        fields.append(DataRequirementItem("fparam", dim_fparam, must=True))
    if dim_aparam > 0:
        fields.append(DataRequirementItem("aparam", dim_aparam, atomic=True, must=True))
    if has_charge_spin:
        fields.append(DataRequirementItem("charge_spin", 2, must=True, high_prec=True))
    if has_spin:
        fields.append(DataRequirementItem("spin", 3, atomic=True, must=True))
    return tuple(fields)


def model_conditions(model: DeepEval) -> tuple[DataRequirementItem, ...]:
    """Track optional inputs for prediction and require explicit magnetic moments."""
    fields = condition_fields(
        dim_fparam=model.get_dim_fparam(),
        dim_aparam=model.get_dim_aparam(),
        has_charge_spin=model.has_chg_spin_ebd(),
        has_spin=model.has_spin,
    )
    return tuple(
        replace(item, must=False)
        if (item.key == "fparam" and model.has_default_fparam())
        or (item.key == "charge_spin" and model.has_default_chg_spin())
        else item
        for item in fields
    )


def condition_batches(
    columns: dict[str, Any], nframes: int, *, uniform_charge_spin: bool
) -> Iterator[tuple[slice, dict[str, Any]]]:
    """Slice frame-major columns in order when one call shares a charge state."""
    charge = columns.get("charge_spin")
    if (
        uniform_charge_spin
        and charge is not None
        and columns.get("find_charge_spin", True)
    ):
        states = charge.reshape(nframes, -1)
        changes = np.flatnonzero(np.any(states[1:] != states[:-1], axis=1)) + 1
        if changes.size:
            start = 0
            for stop in (*changes, nframes):
                span = slice(start, stop)
                yield (
                    span,
                    {
                        key: value[span]
                        if isinstance(value, np.ndarray) and value.ndim
                        else value
                        for key, value in columns.items()
                    },
                )
                start = stop
            return
    yield slice(0, nframes), columns


def evaluation_batches(
    data: TestSystem | LmdbTestData,
    *,
    uniform_charge_spin: bool,
    **selection: Any,
) -> Iterator[dict[str, Any]]:
    """Apply model constraints to the reader's ordered, memory-bounded chunks."""
    empty = True
    for batch in data.iter_test(chunk_atoms=test_chunk_atoms(), **selection):
        if len(batch["type"]) == 0:
            continue
        empty = False
        for _, chunk in condition_batches(
            batch, len(batch["type"]), uniform_charge_spin=uniform_charge_spin
        ):
            yield chunk
            del chunk
        del batch
    if empty:
        raise RuntimeError(f"No test frames found in system {data.source_name}.")


def evaluate_batch[Result](
    evaluate: Callable[..., Result],
    data: TestSystem | LmdbTestData,
    batch: Mapping[str, Any],
    *,
    conditions: tuple[DataRequirementItem, ...],
    **kwargs: Any,
) -> Result:
    """Evaluate one batch from ``iter_test`` with its actual frame layout.

    Each optional field has uniform availability in the batch. A missing
    field selects the model default, while an explicit zero remains an input.
    """
    types = batch["type"]
    inputs = {
        item.key: batch[item.key] if item.must or batch[f"find_{item.key}"] else None
        for item in conditions
    }
    return evaluate(
        batch["coord"].reshape(len(types), -1),
        batch["box"] if data.pbc else None,
        types if data.mixed_type else types[0],
        **inputs,
        **kwargs,
    )
