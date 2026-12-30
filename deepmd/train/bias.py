# SPDX-License-Identifier: LGPL-3.0-or-later
"""Calibration of model output biases against sampled training data."""

from __future__ import (
    annotations,
)

import logging
from copy import (
    deepcopy,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.common import (
    to_numpy_array,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
    )

    from .data import (
        TrainingTask,
    )

log = logging.getLogger(__name__)


def change_model_out_bias(
    model: Any,
    sample_func: Callable[[], Any] | list[dict[str, Any]],
    bias_adjust_mode: str = "change-by-statistic",
    *,
    recompute_input_stats: bool | None = None,
    preset_out_bias: dict | None = None,
) -> Any:
    """Refit a model's output bias from samples or a cached sampler.

    Setting a DP model's bias also calibrates its fitting inputs unless
    shared readouts have already been calibrated. An explicit empty preset
    mapping disables fixed element offsets during the fit.
    """
    if recompute_input_stats is None:
        from deepmd.dpmodel.model.dp_model import (
            DPModelBase,
        )

        recompute_input_stats = isinstance(model, DPModelBase)
    old_bias = deepcopy(model.get_out_bias())
    preset_kwargs = (
        {"preset_out_bias": preset_out_bias} if preset_out_bias is not None else {}
    )
    model.change_out_bias(
        sample_func,
        bias_adjust_mode=bias_adjust_mode,
        **preset_kwargs,
    )
    new_bias = deepcopy(model.get_out_bias())

    if recompute_input_stats and bias_adjust_mode == "set-by-statistic":
        model.compute_fitting_input_stats(sample_func)

    model_type_map = model.get_type_map()
    log.info(
        f"Change output bias of {model_type_map!s} "
        f"from {to_numpy_array(old_bias).reshape(-1)[: len(model_type_map)]!s} "
        f"to {to_numpy_array(new_bias).reshape(-1)[: len(model_type_map)]!s}."
    )
    return model


def change_model_out_bias_by_task(tasks: Iterable[TrainingTask]) -> None:
    """Refit each task's output bias against its own training samples."""
    log.info("Changing output bias after training.")
    for task in tasks:
        change_model_out_bias(task.model, task.sample)
