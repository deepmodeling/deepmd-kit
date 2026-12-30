# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind the inputs of a selected head to batches of test frames."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
    TypeVar,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )

    from deepmd.data.array.reader import (
        DeepmdData,
    )
    from deepmd.data.lmdb.validation import (
        LmdbTestData,
        LmdbTestDataNlocView,
    )
    from deepmd.infer import (
        DeepEval,
    )


Condition = tuple[str, int, bool, bool]
_Result = TypeVar("_Result")


def model_conditions(model: DeepEval) -> tuple[Condition, ...]:
    """Return the name, width, atomic layout and required status of each input."""
    conditions: list[Condition] = []
    fdim = model.get_dim_fparam()
    if fdim > 0:
        conditions.append(("fparam", fdim, False, not model.has_default_fparam()))
    adim = model.get_dim_aparam()
    if adim > 0:
        conditions.append(("aparam", adim, True, True))
    if model.has_chg_spin_ebd():
        conditions.append(("charge_spin", 2, False, not model.has_default_chg_spin()))
    if model.has_spin:
        conditions.append(("spin", 3, True, True))
    return tuple(conditions)


def add_model_conditions(
    data: DeepmdData | LmdbTestData | LmdbTestDataNlocView,
    conditions: tuple[Condition, ...],
) -> None:
    """Register only conditions the model accepts, preserving its defaults."""
    for key, width, atomic, required in conditions:
        data.add(key, width, atomic=atomic, must=required)


def evaluate_batch(
    evaluate: Callable[..., _Result],
    data: DeepmdData | LmdbTestData | LmdbTestDataNlocView,
    batch: Mapping[str, Any],
    *,
    conditions: tuple[Condition, ...],
    **kwargs: Any,
) -> _Result:
    """Evaluate one batch from ``iter_test`` with its actual frame layout.

    Each optional field has uniform availability in the batch. A missing
    field selects the model default, while an explicit zero remains an input.
    """
    types = batch["type"]
    inputs = {
        key: batch[key] if required or batch[f"find_{key}"] else None
        for key, _, _, required in conditions
    }
    return evaluate(
        batch["coord"].reshape(len(types), -1),
        batch["box"] if data.pbc else None,
        types if data.mixed_type else types[0],
        mixed_type=data.mixed_type,
        **inputs,
        **kwargs,
    )
