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
from deepmd.data.paths import (
    process_systems,
)
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.pretrained import (
    resolve_model_path,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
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


def _update_changed_model_tensors(
    target_state_dict: dict[str, Any],
    source_state_dict: dict[str, Any],
) -> None:
    """Copy changed tensors into an existing state dict without breaking aliases."""
    import torch

    for key, source_value in source_state_dict.items():
        if key == "_extra_state":
            continue
        if key not in target_state_dict:
            target_state_dict[key] = (
                source_value.detach().clone()
                if torch.is_tensor(source_value)
                else source_value
            )
            continue
        target_value = target_state_dict[key]
        if torch.is_tensor(target_value) and torch.is_tensor(source_value):
            # The checkpoint keeps the device it was loaded to.
            source_value = source_value.to(target_value.device)
            if (
                target_value.shape == source_value.shape
                and target_value.dtype == source_value.dtype
            ):
                if not torch.equal(target_value, source_value):
                    target_value.copy_(source_value)
            else:
                target_state_dict[key] = source_value.detach().clone()
        elif target_value != source_value:
            target_state_dict[key] = source_value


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
            "dp change-bias requires a .pt training checkpoint. "
            "Frozen .pte and .pt2 inputs are unsupported. Run dp "
            "change-bias on the original .pt checkpoint, then run "
            "dp freeze on the updated checkpoint."
        )

    if output is not None and output.endswith((".pte", ".pt2")):
        raise ValueError(
            "change-bias writes a training checkpoint. Use a .pt output, "
            "then run dp freeze to create a .pte or .pt2 model."
        )

    import torch

    from deepmd.data.paths import (
        expand_sys_str,
    )
    from deepmd.data.samples import (
        make_stat_input,
    )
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
    from deepmd.train.loss import (
        EnergyLoss,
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
        log.info(f"Changing out bias for model {branch}.")
    model_to_change = restore_model_state(selected.state)
    type_map = model_to_change.get_type_map()

    if bias_value is not None:
        if "energy" not in model_to_change.model_output_type():
            raise ValueError("User-defined bias is only available for energy models!")
        if len(bias_value) != len(type_map):
            raise ValueError(
                f"The number of elements in the bias ({len(bias_value)}) must match "
                f"the number of types in type_map ({len(type_map)}): {type_map}."
            )
        old_bias = model_to_change.get_out_bias()
        bias_to_set = torch.tensor(
            bias_value, dtype=old_bias.dtype, device=old_bias.device
        ).view(old_bias.shape)
        model_to_change.set_out_bias(bias_to_set)
        log.info(
            f"Change output bias of {type_map!s} "
            f"from {to_numpy_array(old_bias).reshape(-1)!s} "
            f"to {to_numpy_array(bias_to_set).reshape(-1)!s}."
        )
    else:
        if datafile is not None:
            with open(datafile) as datalist:
                all_sys = datalist.read().splitlines()
        else:
            all_sys = expand_sys_str(system)
        data_systems = process_systems(all_sys)
        data = DeepmdDataSystem(
            systems=data_systems,
            batch_size=1,
            test_size=1,
            type_map=type_map,
        )
        data.add_data_requirements(
            EnergyLoss(starter_learning_rate=1.0).label_requirement
        )
        data.add_data_requirements(get_additional_data_requirement(model_to_change))
        sampled_data = make_stat_input(data, numb_batch, one_pass=True)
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

    output_path = (
        output if output is not None else input_file.replace(".pt", "_updated.pt")
    )
    # The wrapper names the tensors of the model as the checkpoint does,
    # so the other branches of a multi-task checkpoint stay as they are.
    wrapper = ModelState(
        model_to_change if branch is None else {branch: model_to_change}
    )
    _update_changed_model_tensors(model_state_dict, wrapper.state_dict())
    updated = (
        model_state_dict
        if run_state is None
        else {"model": model_state_dict, **run_state}
    )
    torch.save(updated, output_path)
    log.info(f"Saved model to {output_path}")
