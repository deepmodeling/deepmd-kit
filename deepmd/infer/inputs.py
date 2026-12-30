# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model conditions shared by inference on batches of test frames."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
    )

    from deepmd.data.lmdb.validation import (
        LmdbTestData,
        LmdbTestDataNlocView,
    )
    from deepmd.data.reader import (
        DeepmdData,
    )
    from deepmd.infer.deep_eval import (
        DeepEval,
    )


def model_conditions(dp: DeepEval) -> Iterator[tuple[str, int, bool, bool]]:
    """Yield the name, width, atomic layout and required status of each input."""
    fdim = dp.get_dim_fparam()
    if fdim > 0:
        yield "fparam", fdim, False, not dp.has_default_fparam()
    adim = dp.get_dim_aparam()
    if adim > 0:
        yield "aparam", adim, True, True
    if dp.has_chg_spin_ebd():
        yield "charge_spin", 2, False, not dp.has_default_chg_spin()


def add_model_conditions(
    dp: DeepEval, data: DeepmdData | LmdbTestData | LmdbTestDataNlocView
) -> None:
    """Register only conditions the model accepts, preserving its defaults."""
    for key, width, atomic, required in model_conditions(dp):
        data.add(key, width, atomic=atomic, must=required)


def evaluate_batch(
    dp: DeepEval,
    data: DeepmdData | LmdbTestData | LmdbTestDataNlocView,
    batch: Mapping[str, Any],
    evaluate: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Evaluate one batch from ``iter_test`` with its actual frame layout.

    Each optional field has uniform availability in the batch. A missing
    field selects the model default, while an explicit zero remains an input.
    """
    if evaluate is None:
        evaluate = dp.eval
    types = batch["type"]
    conditions = {
        key: batch[key] if required or batch[f"find_{key}"] else None
        for key, _, _, required in model_conditions(dp)
    }
    return evaluate(
        batch["coord"].reshape(len(types), -1),
        batch["box"] if data.pbc else None,
        types if data.mixed_type else types[0],
        mixed_type=data.mixed_type,
        **conditions,
        **kwargs,
    )
