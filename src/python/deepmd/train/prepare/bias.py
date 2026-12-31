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

from deepmd.data.array.system import (
    DeepmdDataSystem,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.paths import (
    process_systems,
    read_system_list,
    system_files,
)
from deepmd.data.samples import (
    atomic_stat_label,
    make_stat_input,
)
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.serialization import (
    staged_model_path,
)
from deepmd.files import (
    check_output_paths,
)
from deepmd.loggers import (
    log_destinations,
)
from deepmd.pretrained import (
    resolve_model_path,
)
from deepmd.train.progress.storage import (
    check_checkpoint_output,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
    )

    import torch

    from deepmd.execution.bindings.state import (
        ModelState,
    )
    from deepmd.train.tasks import (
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


def _calibration_buffers(
    state: dict[str, Any], task: ModelState
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Pair original task-local calibration tensors with their working copies."""
    import torch

    # A sample for one task cannot replace moments pooled across tasks.
    persistent = task.state_dict(keep_vars=True)
    shared = {
        tensor.data_ptr()
        for key, tensor in state.items()
        if key not in persistent and torch.is_tensor(tensor)
    }
    fields = {
        "out_bias",
        "out_std",
        "fparam_avg",
        "fparam_inv_std",
        "aparam_avg",
        "aparam_inv_std",
    }
    for key, value in persistent.items():
        if key.rpartition(".")[2] in fields:
            target = state.get(key)
            if target is not None and target.data_ptr() not in shared:
                yield target, value


def _bias_labels(atomic_model: Any) -> list[DataRequirementItem]:
    """Register optional frame and atomic observations for fitted outputs."""
    if not atomic_model.uses_output_statistics:
        return []
    labels = []
    outputs = atomic_model.atomic_output_def()
    for key in atomic_model.bias_keys:
        output = outputs[key]
        if output.reducible:
            labels.append(DataRequirementItem(key, output.size, high_prec=True))
        if output.atomic:
            labels.append(
                DataRequirementItem(atomic_stat_label(key), output.size, atomic=True)
            )
    return labels


def bias_output_path(input_file: str, output: str | None) -> str:
    """Name a sibling checkpoint unless the caller specifies a destination."""
    if output is not None:
        return output
    return input_file.removesuffix(".pt") + "_updated.pt"


def change_bias(
    input_file: str,
    mode: str = "change",
    bias_value: list | None = None,
    datafile: str | None = None,
    system: str = ".",
    numb_batch: int = 0,
    model_branch: str | None = None,
    output: str | None = None,
) -> None:
    """Change the output bias of a trained model.

    Parameters
    ----------
    input_file : str
        Path to the model file (.pt training checkpoint).
    mode : str
        ``"change"`` or ``"set"``.
    bias_value : list or None
        User-defined bias values (one per type).
    datafile : str or None
        File listing data system paths.
    system : str
        Data system path (used when *datafile* is None).
    numb_batch : int
        Number of batches for statistics (0 = all).
    model_branch : str or None
        Branch name or alias for multi-task models.
    output : str or None
        Output file path.
    """
    input_file = resolve_model_path(input_file, suffixes=(".pt",))
    if not input_file.endswith(".pt"):
        raise ValueError(
            "Run dp change-bias on the original .pt checkpoint, "
            "then run dp freeze on the adjusted checkpoint."
        )

    output_path = bias_output_path(input_file, output)
    check_checkpoint_output(input_file, output_path)

    from deepmd.execution.bindings.factory import (
        restore_model_state,
    )
    from deepmd.execution.bindings.state import (
        ModelState,
    )
    from deepmd.execution.checkpoint import (
        read_checkpoint,
        select_checkpoint_head,
    )
    from deepmd.execution.runtime import (
        torch,
    )
    from deepmd.train.tasks import (
        get_additional_data_requirement,
    )

    if mode == "change":
        bias_adjust_mode = "change-by-statistic"
    elif mode == "set":
        bias_adjust_mode = "set-by-statistic"
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'change' or 'set'.")

    model_state_dict, run_state = read_checkpoint(input_file)
    selected = select_checkpoint_head(model_state_dict, model_branch, require_head=True)
    branch = selected.head
    if branch is not None:
        log.info("Adjusting the output bias for task %s.", branch)
    model_to_change = restore_model_state(selected.state)
    type_map = model_to_change.get_type_map()
    wrapper = ModelState(
        model_to_change if branch is None else {branch: model_to_change}
    )

    if bias_value is not None:
        if "energy" not in model_to_change.model_output_type():
            raise ValueError("--bias-value requires an energy model.")
        if len(bias_value) != len(type_map):
            raise ValueError(
                f"The number of elements in the bias ({len(bias_value)}) must match "
                f"the number of types in type_map ({len(type_map)}): {type_map}."
            )
        old_bias = model_to_change.get_out_bias()
        # Virtual sites follow the physical species in a DeepSpin table.
        # Only the public element rows of the scalar energy are adjustable.
        row = model_to_change.atomic_model.bias_keys.index("energy")
        bias = next(
            (
                target
                for target, value in _calibration_buffers(model_state_dict, wrapper)
                if value is old_bias
            ),
            None,
        )
        if bias is None:
            raise ValueError(
                "The checkpoint lacks an independent energy bias for this task."
            )
        stored = bias[row, : len(type_map), 0]
        values = stored.new_tensor(bias_value)
        if not torch.isfinite(values).all():
            raise ValueError(
                f"Expected finite energy biases in eV for {type_map}, got {bias_value}."
            )
        log.info(
            "Change output bias of %s from %s to %s.",
            type_map,
            to_numpy_array(stored).copy(),
            bias_value,
        )
        stored.copy_(values)
    else:
        if datafile is not None:
            check_output_paths([output_path], [datafile])
        paths = read_system_list(datafile) if datafile is not None else system
        data_systems = process_systems(paths, formats=("deepmd",))
        if not data_systems:
            raise ValueError(f"No NumPy or HDF5 systems found for {paths!r}.")
        outputs = [output_path, *log_destinations()]
        check_output_paths(outputs, system_files(data_systems, outputs=outputs))
        data = DeepmdDataSystem(systems=data_systems, batch_size=1, type_map=type_map)
        data.add_data_requirements(_bias_labels(model_to_change.atomic_model))
        data.add_data_requirements(
            get_additional_data_requirement(model_to_change, selected.params)
        )
        sampled_data = make_stat_input(
            data, numb_batch, one_pass=True, include_undeclared=False
        )
        if not sampled_data:
            raise ValueError(
                "No frames available for bias fitting. Check --numb-batch "
                "and the numb_copy values in the selected systems."
            )
        model_to_change = change_model_out_bias(
            model_to_change,
            sampled_data,
            bias_adjust_mode=bias_adjust_mode,
            preset_out_bias={},
        )

        # Restoration can cast statistics to the active interface precision.
        # Only write the entries that changed at that precision.
        for target, value in _calibration_buffers(model_state_dict, wrapper):
            value = value.to(target.device)
            changed = value != target.to(value.dtype)
            target[changed] = value[changed].to(target.dtype)

    updated = (
        model_state_dict
        if run_state is None
        else {"model": model_state_dict, **run_state}
    )
    with staged_model_path(output_path) as staged:
        torch.save(updated, staged)
    log.info(f"Saved model to {output_path}")
