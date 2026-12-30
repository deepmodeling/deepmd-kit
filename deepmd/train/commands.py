# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve training inputs, run training and calibrate checkpoints."""

from __future__ import (
    annotations,
)

import json
import logging
import os
from contextlib import (
    contextmanager,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.common import (
    j_loader,
)
from deepmd.config.compat import (
    drop_inert_checkpoint_options,
    migrate_training_input,
)
from deepmd.config.multi_task import (
    preprocess_shared_params,
)
from deepmd.config.presets import (
    expand_model_preset,
)
from deepmd.data.paths import (
    process_systems,
)
from deepmd.data.system import (
    DeepmdDataSystem,
    get_neighbor_stat_data,
)
from deepmd.loggers import (
    is_node_main_process,
)
from deepmd.loggers.summary import (
    log_training_summary,
)
from deepmd.model.records import (
    apply_pt_checkpoint_defaults,
    normalize_pt_model_params,
)
from deepmd.train.checkpoint import (
    TrainingSource,
)
from deepmd.train.data import (
    iter_training_task_configs,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.train.training import (
        Trainer,
    )

log = logging.getLogger(__name__)


def _checkpoint_path(path: str | None) -> str | None:
    """Append the default checkpoint suffix to initialization and restart prefixes."""
    if path is None or path.endswith((".pt", ".pte", ".pt2")):
        return path
    return f"{path}.pt"


def resolve_training(
    config: dict[str, Any],
    source: TrainingSource | None = None,
    *,
    model_branch: str = "",
    use_pretrain_script: bool = False,
    preserve_descriptor_task: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """Resolve one training script before constructing a trainer.

    Returns the normalized input, shared component links and fine-tuning rules.
    Checkpoint inheritance and explicit overrides precede schema defaults.
    """
    from deepmd.utils.argcheck import (
        normalize,
    )

    inherited = source is not None and source.inherit_model
    shared_links = source.shared_links if inherited else None
    finetune_links = None
    model = config.get("model")
    # Expanded checkpoints without link metadata rely on the original
    # references to identify shared components and their sharing levels.
    if model is not None and (
        not inherited or (shared_links is None and "model_dict" in model)
    ):
        recorded = None
        if source is not None and source.mode == "restart":
            recorded = deepcopy(source.model_params)
            drop_inert_checkpoint_options(recorded)
        model = expand_model_preset(model, recorded=recorded)
        if "model_dict" in model:
            model, shared_links = preprocess_shared_params(model)
        config["model"] = model

    if inherited:
        if not source.model_params:
            raise ValueError(
                f"Cannot use --use-pretrain-script without model parameters "
                f"in '{source.path}'."
            )
        config["model"] = normalize_pt_model_params(deepcopy(source.model_params))
        drop_inert_checkpoint_options(config["model"])
    elif source is not None and source.mode == "finetune":
        from deepmd.train.finetune import (
            get_finetune_rules,
        )

        config["model"], finetune_links = get_finetune_rules(
            source,
            config["model"],
            model_branch=model_branch,
            change_model_params=use_pretrain_script,
            preserve_descriptor_task=preserve_descriptor_task,
        )
    elif source is not None:
        apply_pt_checkpoint_defaults(config["model"], source.model_params)

    if "RANDOM" in config.get("model", {}).get("model_dict", {}):
        raise ValueError("The task name 'RANDOM' is reserved for fine-tuning.")
    config = migrate_training_input(config, warning=True, dump="input_v2_compat.json")
    config = normalize(config, multi_task="model_dict" in config["model"])
    return config, shared_links, finetune_links


def update_neighbor_stat(
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, float | None]]:
    """Update neighbor selections and retain each task's minimum distance."""
    from deepmd.model import (
        BaseModel,
    )

    log.info(
        "Calculate neighbor statistics... (add --skip-neighbor-stat to skip this step)"
    )
    models = {}
    distances = {}
    for task in iter_training_task_configs(config):
        type_map = task.model_params.get("type_map")
        data = get_neighbor_stat_data(task.training_data_params, type_map)
        models[task.key], distances[task.key] = BaseModel.update_sel(
            data, type_map, dict(task.model_params)
        )
    if "model_dict" in config["model"]:
        model = {**config["model"], "model_dict": models}
    else:
        (model,) = models.values()
    return {**config, "model": model}, distances


@contextmanager
def _training_process_group() -> Iterator[None]:
    """Keep externally initialized process groups alive across training runs."""
    import torch.distributed as dist

    from deepmd.execution.runtime import (
        env,
    )

    if "LOCAL_RANK" not in os.environ or dist.is_initialized():
        yield
        return
    backend = "cuda:nccl,cpu:gloo" if env.DEVICE.type == "cuda" else "gloo"
    dist.init_process_group(backend=backend)
    try:
        yield
    finally:
        dist.destroy_process_group()


def get_trainer(
    config: dict[str, Any],
    init_model: str | None = None,
    restart_model: str | None = None,
    finetune_model: str | None = None,
    finetune_links: dict | None = None,
    shared_links: dict | None = None,
    *,
    source: TrainingSource | None = None,
) -> Trainer:
    """Build a trainer from a normalized configuration."""
    from deepmd.train.training import (
        Trainer,
    )

    if any(path is not None for path in (init_model, restart_model, finetune_model)):
        if source is not None:
            raise ValueError("Specify either a training source or a checkpoint path.")
        source = TrainingSource.load(
            init_model=init_model,
            restart_model=restart_model,
            finetune_model=finetune_model,
        )
        if source is not None and source.mode != "finetune":
            apply_pt_checkpoint_defaults(config["model"], source.model_params)
    if source is not None and source.mode == "finetune" and finetune_links is None:
        raise ValueError("Fine-tuning requires finetune_links from get_finetune_rules.")

    return Trainer(
        config,
        source=source,
        finetune_links=finetune_links,
        shared_links=shared_links,
    )


def train(
    input_file: str,
    init_model: str | None = None,
    restart: str | None = None,
    finetune: str | None = None,
    model_branch: str = "",
    use_pretrain_script: bool = False,
    skip_neighbor_stat: bool = False,
    output: str = "out.json",
) -> None:
    """Run training with PyTorch.

    Parameters
    ----------
    input_file : str
        Path to the JSON configuration file.
    init_model : str or None
        Path to a checkpoint to initialise weights from.
    restart : str or None
        Path to a checkpoint to restart training from.
    finetune : str or None
        Path to a pretrained checkpoint to fine-tune from.
    model_branch : str
        Branch to select from a multi-task pretrained model.
    use_pretrain_script : bool
        If True, copy descriptor/fitting params from the pretrained model.
    skip_neighbor_stat : bool
        Skip neighbour statistics calculation.
    output : str
        Where to dump the normalised config.
    """
    if sum(path is not None for path in (init_model, restart, finetune)) > 1:
        raise ValueError("Choose only one of --init-model, --restart and --finetune.")
    if model_branch and finetune is None:
        raise ValueError("--task requires --finetune for training.")
    if use_pretrain_script and init_model is None and finetune is None:
        raise ValueError("--use-pretrain-script requires --init-model or --finetune.")

    log.info("Configuration path: %s", input_file)
    config = j_loader(input_file)
    source = TrainingSource.load(
        init_model=_checkpoint_path(init_model),
        restart_model=_checkpoint_path(restart),
        finetune_model=finetune,
        use_pretrain_script=use_pretrain_script,
    )
    config, shared_links, finetune_links = resolve_training(
        config,
        source,
        model_branch=model_branch,
        use_pretrain_script=use_pretrain_script,
    )
    distances = {}
    if not skip_neighbor_stat:
        config, distances = update_neighbor_stat(config)
    with open(output, "w") as fp:
        json.dump(config, fp, indent=4)
    if is_node_main_process():
        log_training_summary()

    with _training_process_group():
        trainer = get_trainer(
            config,
            source=source,
            finetune_links=finetune_links,
            shared_links=shared_links,
        )
        del source
        trainer.trace_output.check_paths(Path(input_file), Path(output))
        # Compression reads the recorded minimum instead of rescanning the data.
        for key, minimum in distances.items():
            if minimum is not None:
                trainer.tasks[key].model.min_nbor_dist = minimum
        trainer.run()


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

    from deepmd.common import (
        expand_sys_str,
    )
    from deepmd.dpmodel.common import (
        to_numpy_array,
    )
    from deepmd.dpmodel.loss import (
        EnergyLoss,
    )
    from deepmd.dpmodel.stats.samples import (
        make_stat_input,
    )
    from deepmd.model.checkpoint import (
        restore_model_state,
    )
    from deepmd.model.records import (
        read_checkpoint,
        select_checkpoint_head,
    )
    from deepmd.model.state import (
        ModelState,
    )
    from deepmd.train.bias import (
        change_model_out_bias,
    )
    from deepmd.train.data import (
        get_additional_data_requirement,
    )

    if mode == "change":
        bias_adjust_mode = "change-by-statistic"
    elif mode == "set":
        bias_adjust_mode = "set-by-statistic"
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'change' or 'set'.")

    model_state_dict, run_state = read_checkpoint(input_file)
    selected, _, branch = select_checkpoint_head(
        model_state_dict, model_branch, require_head=True
    )
    if branch is not None:
        log.info(f"Changing out bias for model {branch}.")
    model_to_change = restore_model_state(selected)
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
            rcut=model_to_change.get_rcut(),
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
