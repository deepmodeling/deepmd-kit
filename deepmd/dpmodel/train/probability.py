# SPDX-License-Identifier: LGPL-3.0-or-later
import logging

import numpy as np

from deepmd.data.sampling import (
    get_training_data_size,
)
from deepmd.loggers import (
    is_node_main_process,
)

log = logging.getLogger(__name__)


def resolve_model_prob(
    model_keys: list[str],
    model_prob_config: dict[str, float] | None,
    model_training_data: dict[str, object],
    rank: int = 0,
) -> np.ndarray:
    """Resolve model training probability for multi-task training.

    Parameters
    ----------
    model_keys : list[str]
        List of model keys.
    model_prob_config : dict[str, float] | None
        User-specified model probabilities. If omitted or empty, use native
        data size: NumPy/HDF5 system counts or retained LMDB frame counts.
    model_training_data : dict[str, object]
        Training data for each model.
    rank : int, optional
        Global rank used for reporting when the launcher supplies no local rank.

    Returns
    -------
    np.ndarray
        Normalized model probabilities.

    Raises
    ------
    ValueError
        If input validation fails.
    """
    model_prob = np.zeros(len(model_keys), dtype=np.float64)
    if model_prob_config:
        missing = [k for k in model_keys if k not in model_prob_config]
        if missing:
            raise ValueError(
                f"training.model_prob must specify all tasks; missing: {missing}"
            )
        for ii, model_key in enumerate(model_keys):
            if model_key in model_prob_config:
                model_prob[ii] = float(model_prob_config[model_key])
    else:
        if is_node_main_process(rank):
            log.info(
                "training.model_prob is not set or empty; defaulting to the "
                "native data size per task (NumPy/HDF5 systems or LMDB frames)."
            )
        for ii, model_key in enumerate(model_keys):
            model_prob[ii] = float(
                get_training_data_size(model_training_data[model_key])
            )
    if not np.all(np.isfinite(model_prob)):
        raise ValueError("Model prob must be finite.")
    if np.any(model_prob < 0.0):
        raise ValueError("Model prob must be non-negative.")
    with np.errstate(over="ignore"):
        sum_prob = float(np.sum(model_prob))
    if not np.isfinite(sum_prob):
        raise ValueError("Sum of model probabilities must be finite.")
    if sum_prob <= 0.0:
        raise ValueError("Sum of model prob must be larger than 0!")
    return model_prob / sum_prob


def resolve_model_prob_from_epochs(
    model_keys: list[str],
    num_epoch_dict_config: dict[str, float],
    per_task_total: np.ndarray,
) -> tuple[np.ndarray, int, dict[str, float]]:
    """Resolve model probability and training steps from epoch configuration.

    Parameters
    ----------
    model_keys : list[str]
        List of model keys.
    num_epoch_dict_config : dict[str, float]
        Target epochs for each task.
    per_task_total : np.ndarray
        Total batches per task.

    Returns
    -------
    tuple[np.ndarray, int, dict[str, float]]
        Model probabilities, total training steps, and per-task steps.

    Raises
    ------
    ValueError
        If input validation fails.
    """
    if not num_epoch_dict_config:
        raise ValueError("training.num_epoch_dict must be set for multi-task epochs.")
    missing = [k for k in model_keys if k not in num_epoch_dict_config]
    if missing:
        raise ValueError(
            f"training.num_epoch_dict must specify all tasks; missing: {missing}"
        )
    epoch_targets = np.zeros(len(model_keys), dtype=np.float64)
    for ii, model_key in enumerate(model_keys):
        epoch_value = num_epoch_dict_config[model_key]
        if epoch_value is None:
            raise ValueError(
                f"training.num_epoch_dict['{model_key}'] must be positive."
            )
        epoch_value = float(epoch_value)
        if not np.isfinite(epoch_value) or epoch_value <= 0.0:
            raise ValueError(
                f"training.num_epoch_dict['{model_key}'] must be positive, got {epoch_value}."
            )
        epoch_targets[ii] = epoch_value
    per_task_total = np.asarray(per_task_total, dtype=np.float64)
    if per_task_total.ndim != 1:
        raise ValueError("Per-task total batches must be 1D.")
    if per_task_total.shape[0] != epoch_targets.shape[0]:
        raise ValueError("Per-task totals and epoch targets must match.")
    if not np.all(np.isfinite(per_task_total)):
        raise ValueError("Per-task total batches must be finite.")
    if np.any(per_task_total <= 0.0):
        raise ValueError("Per-task total batches must be positive.")
    with np.errstate(over="ignore"):
        per_task_steps = per_task_total * epoch_targets
        total_target_steps = float(np.sum(per_task_steps))
    if not np.isfinite(total_target_steps):
        raise ValueError("Sum of target steps must be finite.")
    if total_target_steps <= 0.0:
        raise ValueError("Sum of target steps must be positive.")
    model_prob = per_task_steps / total_target_steps
    num_steps = int(np.ceil(total_target_steps))
    per_task_steps_map = {
        model_key: float(per_task_steps[ii]) for ii, model_key in enumerate(model_keys)
    }
    return model_prob, num_steps, per_task_steps_map
