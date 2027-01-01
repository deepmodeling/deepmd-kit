# SPDX-License-Identifier: LGPL-3.0-or-later
"""Calibration of model output biases against sampled training data."""

from __future__ import (
    annotations,
)

import logging
from contextlib import (
    closing,
)
from copy import (
    copy,
)
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.data.batch import (
    frame_label,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.paths import (
    read_system_list,
    system_files,
)
from deepmd.data.samples import (
    atomic_stat_label,
    make_stat_input,
)
from deepmd.data.sources import (
    DataSelection,
)
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.execution.runtime.batching import (
    batch_stat_forward,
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

    from deepmd.checkpoint import (
        Checkpoint,
    )
    from deepmd.dpmodel.tasks import (
        TaskModels,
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
    preset_kwargs = (
        {"preset_out_bias": preset_out_bias} if preset_out_bias is not None else {}
    )
    model.change_out_bias(
        sample_func,
        bias_adjust_mode=bias_adjust_mode,
        batch_forward=partial(batch_stat_forward, device=model.get_out_bias().device),
        **preset_kwargs,
    )

    if recompute_input_stats and bias_adjust_mode == "set-by-statistic":
        model.compute_fitting_input_stats(sample_func)

    log.info("Calibrated output biases for %s.", model.atomic_model.bias_keys)
    return model


def change_model_out_bias_by_task(tasks: Iterable[TrainingTask]) -> None:
    """Refit each task's output bias against its own training samples."""
    log.info("Changing output bias after training.")
    for task in tasks:
        change_model_out_bias(
            task.model, task.sample, preset_out_bias=task.calibration_preset
        )


def _calibration_buffers(
    source: Checkpoint, task: TaskModels
) -> Iterator[tuple[str, torch.Tensor]]:
    """Identify task-local calibration tensors by their original checkpoint paths."""
    persistent = task.state_dict(keep_vars=True)
    references = source.tensor_references
    # A calibration sample cannot replace moments shared with another task.
    # Independent buffers may occupy disjoint views of the same storage.
    shared = {
        owner
        for key, owner in references.items()
        if (key in persistent) != (owner in persistent)
    }
    for path, component in task.named_modules(remove_duplicate=False):
        for name in getattr(component, "calibration_buffers", ()):
            key = f"{path}.{name}"
            if (
                key in source.state
                and key in persistent
                and references.get(key, key) not in shared
            ):
                yield key, persistent[key]


def _bias_labels(atomic_model: Any) -> list[DataRequirementItem]:
    """Register optional frame and atomic observations for fitted outputs."""
    if not atomic_model.uses_output_statistics:
        return []
    labels = []
    outputs = atomic_model.atomic_output_def()
    for key in atomic_model.bias_keys:
        output = outputs[key]
        if output.reducible:
            labels.append(frame_label(key, output.size, must=False))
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
    task: str | None = None,
    output: str | None = None,
) -> None:
    """Save a standalone model with the selected task's calibrated output bias.

    The source weights and training progress remain in the original checkpoint.
    The output retains the task definitions and shared model state.

    Parameters
    ----------
    input_file : str
        Path to the source model (.pt).
    mode : str
        ``"change"`` or ``"set"``.
    bias_value : list or None
        User-defined bias values (one per type).
    datafile : str or None
        File listing data system paths.
    system : str
        NPY or LMDB directory or their common parent when *datafile* is None.
    numb_batch : int
        Frame limit per NPY system or LMDB statistics group (0 = all).
    task : str or None
        Task name or alias for multi-task models.
    output : str or None
        Output file path.
    """
    input_file = resolve_model_path(input_file, suffixes=(".pt",))
    output_path = bias_output_path(input_file, output)
    check_checkpoint_output(input_file, output_path)

    from deepmd import (
        checkpoint,
    )
    from deepmd.dpmodel.tasks import (
        TaskModels,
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

    source = checkpoint.read(input_file)
    name = source.tasks.resolve(task, require_explicit=True)
    if name is not None:
        log.info("Adjusting the output bias for task %s.", name)
    model_to_change = source.restore(name)
    type_map = model_to_change.get_type_map()
    wrapper = TaskModels(model_to_change if name is None else {name: model_to_change})

    # Keep the checkpoint's precision and storage aliases. Only the selected
    # task's modified buffers receive new storage.
    updated = copy(source.state)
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
        # Direct assignment does not recalibrate any pooled input moments.
        # The archive validates every explicit tensor reference on publication.
        key = next(
            (key for key, value in wrapper.named_buffers() if value is old_bias), None
        )
        if key is None or key not in source.state:
            raise ValueError(
                "The checkpoint lacks an independent energy bias for this task."
            )
        updated[key] = source.state[key].clone()
        stored = updated[key][row, : len(type_map), 0]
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
        selection = DataSelection({"systems": paths, "batch_size": 1})
        outputs = [output_path, *log_destinations()]
        check_output_paths(outputs, system_files(selection.systems, outputs=outputs))
        with closing(selection.open(type_map, training=False)) as data:
            data.add_data_requirements(
                [
                    *_bias_labels(model_to_change.atomic_model),
                    *get_additional_data_requirement(
                        model_to_change, model_to_change.definition
                    ),
                ]
            )
            sampled_data = make_stat_input(data, numb_batch or None)
        if not sampled_data:
            raise ValueError(
                "No frames available for bias fitting. Check --numb-batch "
                "and the numb_copy values in the selected systems."
            )
        change_model_out_bias(
            model_to_change,
            sampled_data,
            bias_adjust_mode=bias_adjust_mode,
            preset_out_bias={},
        )

        # Residual calibration changes only the additive offsets. Label fits
        # may also replace private scales and input statistics. Compare at
        # runtime precision to preserve unaffected higher-precision entries.
        for key, value in _calibration_buffers(source, wrapper):
            if mode == "change" and value is not model_to_change.get_out_bias():
                continue
            stored = source.state[key]
            value = value.to(stored.device)
            changed = value != stored.to(value.dtype)
            if changed.any():
                updated[key] = torch.where(changed, value.to(stored.dtype), stored)

    checkpoint.write(output_path, updated)
    log.info(f"Saved model to {output_path}")
