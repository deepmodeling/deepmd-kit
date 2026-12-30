# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve training inputs and run the selected workflow."""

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

from deepmd.checkpoint import (
    apply_pt_checkpoint_defaults,
    normalize_pt_model_params,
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
from deepmd.loggers import (
    is_node_main_process,
)
from deepmd.loggers.summary import (
    log_training_summary,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.train.run import (
        Trainer,
    )

log = logging.getLogger(__name__)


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
        from deepmd.train.prepare.finetune import (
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
        apply_pt_checkpoint_defaults(
            config["model"], source.model_params, restart=source.mode == "restart"
        )

    if "RANDOM" in config.get("model", {}).get("model_dict", {}):
        raise ValueError("The task name 'RANDOM' is reserved for fine-tuning.")
    config = migrate_training_input(config)
    config = normalize(config, multi_task="model_dict" in config["model"])
    return config, shared_links, finetune_links


@contextmanager
def _training_process_group() -> Iterator[None]:
    """Keep externally initialized process groups alive across training runs."""
    import torch.distributed as dist

    from deepmd.execution.runtime import (
        env,
    )

    if "LOCAL_RANK" not in os.environ or (
        dist.is_available() and dist.is_initialized()
    ):
        yield
        return
    if not dist.is_available() or not dist.is_gloo_available():
        raise RuntimeError("Distributed training requires PyTorch with Gloo support.")
    backend = "gloo"
    if env.DEVICE.type == "cuda":
        if not dist.is_nccl_available():
            raise RuntimeError(
                f"Distributed training on {env.DEVICE} requires a PyTorch "
                "build with the NCCL or RCCL backend."
            )
        backend = "cuda:nccl,cpu:gloo"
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
    compute_neighbor_stats: bool = True,
) -> Trainer:
    """Build a trainer, recording any measured selections in the normalized input."""
    from deepmd.train.run import (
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
            apply_pt_checkpoint_defaults(
                config["model"], source.model_params, restart=source.mode == "restart"
            )
    if source is not None and source.mode == "finetune" and finetune_links is None:
        raise ValueError("Fine-tuning requires finetune_links from get_finetune_rules.")

    return Trainer(
        config,
        source=source,
        finetune_links=finetune_links,
        shared_links=shared_links,
        compute_neighbor_stats=compute_neighbor_stats,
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
        Use explicit neighbor capacities without surveying the dataset.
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
    train_from_config(
        config,
        TrainingSource.load(
            init_model=init_model,
            restart_model=restart,
            finetune_model=finetune,
            use_pretrain_script=use_pretrain_script,
        ),
        model_branch=model_branch,
        use_pretrain_script=use_pretrain_script,
        skip_neighbor_stat=skip_neighbor_stat,
        input_file=input_file,
        output=output,
    )


def train_from_config(
    config: dict[str, Any],
    source: TrainingSource | None = None,
    *,
    model_branch: str = "",
    use_pretrain_script: bool = False,
    preserve_descriptor_task: bool = False,
    skip_neighbor_stat: bool = False,
    input_file: str | None = None,
    output: str | None = None,
) -> None:
    """Train from a script and an optional in-memory checkpoint.

    Parameters
    ----------
    config : dict
        Training input before preset expansion and normalization.
    source : TrainingSource or None
        Loaded weights, optionally restricted to one source task.
    model_branch : str
        Task to inherit from a multi-task fine-tuning source.
    use_pretrain_script : bool
        Inherit the pretrained architecture when resolving fine-tuning rules.
    preserve_descriptor_task : bool
        Retain the selected descriptor's task-specific weights for a frozen
        backbone with a fresh readout.
    skip_neighbor_stat : bool
        Use the supplied neighbor capacities without surveying the dataset.
    input_file : str or None
        Path of the recorded input, protected from profiler output.
    output : str or None
        Destination for the normalized script including measured selections.
    """
    config, shared_links, finetune_links = resolve_training(
        config,
        source,
        model_branch=model_branch,
        use_pretrain_script=use_pretrain_script,
        preserve_descriptor_task=preserve_descriptor_task,
    )
    if is_node_main_process():
        log_training_summary()

    with _training_process_group():
        trainer = get_trainer(
            config,
            source=source,
            finetune_links=finetune_links,
            shared_links=shared_links,
            compute_neighbor_stats=not skip_neighbor_stat,
        )
        del source
        trainer.trace_output.check_paths(
            *(Path(path) for path in (input_file, output) if path is not None)
        )
        if output is not None:
            trainer._run_on_chief(
                lambda: Path(output).write_text(json.dumps(config, indent=4)),
                operation="writing the training configuration",
            )
        trainer.run()
