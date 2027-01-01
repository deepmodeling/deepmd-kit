# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve training inputs and run the selected workflow."""

from __future__ import (
    annotations,
)

import logging
import os
from contextlib import (
    contextmanager,
)
from copy import (
    deepcopy,
)
from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.config.compat import (
    migrate_training_input,
    training_model,
)
from deepmd.config.input import (
    j_loader,
    normalize,
)
from deepmd.config.presets import (
    resolve_model_input,
)
from deepmd.config.training import (
    require_learning_rate,
)
from deepmd.execution.checkpoint import (
    apply_pt_checkpoint_defaults,
    normalize_pt_model_params,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.reporting.summary import (
    log_training_summary,
)
from deepmd.train.tasks import (
    TrainingBindings,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

log = logging.getLogger(__name__)


def _check_transfer_options(
    model_branch: str,
    use_pretrain_script: bool,
    *,
    initializing: bool,
    finetuning: bool,
) -> None:
    """Validate transfer options before opening files or resolving a Python input."""
    if model_branch and not finetuning:
        raise ValueError("--task requires --finetune for training.")
    if use_pretrain_script and not (initializing or finetuning):
        raise ValueError("--use-pretrain-script requires --init-model or --finetune.")


def resolve_training(
    config: dict[str, Any],
    source: TrainingSource | None = None,
    *,
    model_branch: str = "",
    use_pretrain_script: bool = False,
    preserve_descriptor_task: bool = False,
) -> tuple[dict[str, Any], TrainingBindings]:
    """Resolve one training script before constructing a trainer.

    Return an independent normalized input and its source and parameter
    bindings, leaving the caller's input unchanged. Checkpoint inheritance
    and explicit overrides precede schema defaults.
    """
    mode = source.mode if source is not None else None
    _check_transfer_options(
        model_branch,
        use_pretrain_script,
        initializing=mode == "init",
        finetuning=mode == "finetune",
    )
    config = deepcopy(config)
    inherited = mode == "init" and use_pretrain_script
    restarting = mode == "restart"
    recorded = shared_links = finetune_links = None
    if inherited:
        if not source.model_params:
            raise ValueError(
                f"Cannot use --use-pretrain-script without model parameters "
                f"in '{source.path}'."
            )
        shared_links = source.shared_links
        # Expanded checkpoints can depend on the input references for
        # sharing groups and levels omitted from the recorded definition.
        model = config.get("model")
        if shared_links is None and isinstance(model, dict) and "model_dict" in model:
            _, shared_links = resolve_model_input(model)
        config["model"] = normalize_pt_model_params(deepcopy(source.model_params))
    else:
        model = training_model(config)
        if restarting:
            recorded = source.model_defaults(model)
        config["model"], shared_links = resolve_model_input(model, recorded=recorded)
        if mode == "finetune":
            from deepmd.train.prepare.inheritance import (
                get_finetune_rules,
            )

            config["model"], finetune_links = get_finetune_rules(
                source,
                config["model"],
                model_branch=model_branch,
                change_model_params=use_pretrain_script,
                shared_links=shared_links,
                preserve_descriptor_task=preserve_descriptor_task,
            )
        elif source is not None:
            defaults = (
                recorded if restarting else source.model_defaults(config["model"])
            )
            apply_pt_checkpoint_defaults(config["model"], defaults, restart=restarting)
            if restarting and not shared_links:
                shared_links = source.shared_links

    bias_files: set[str] = set()
    config = migrate_training_input(config, recorded=recorded, bias_files=bias_files)
    require_learning_rate(config)
    config = normalize(
        config,
        multi_task="model_dict" in config["model"],
        pretrained=source is not None,
        recorded=recorded,
    )
    return config, TrainingBindings(
        source=source,
        shared_links=shared_links,
        finetune_links=finetune_links,
        inherit_model=inherited,
        bias_files=tuple(sorted(bias_files)),
    )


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
        Path to a JSON or YAML training input.
    init_model : str or None
        Path to a checkpoint used to initialize weights.
    restart : str or None
        Path to a checkpoint to restart training from.
    finetune : str or None
        Path to a pretrained checkpoint to fine-tune from.
    model_branch : str
        Branch to select from a multi-task pretrained model.
    use_pretrain_script : bool
        For initialization, use the source model definition. For fine-tuning,
        inherit the selected branch's network settings according to the
        task's fine-tuning rules.
    skip_neighbor_stat : bool
        Use explicit neighbor capacities without surveying the dataset.
    output : str
        Path for the resolved training input.
    """
    _check_transfer_options(
        model_branch,
        use_pretrain_script,
        initializing=init_model is not None,
        finetuning=finetune is not None,
    )

    log.info("Configuration path: %s", input_file)
    train_from_config(
        source=TrainingSource.load(
            init_model=init_model,
            restart_model=restart,
            finetune_model=finetune,
        ),
        config=j_loader(input_file),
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
        Inherit the source definition for initialization or the selected
        branch's network settings for fine-tuning.
    preserve_descriptor_task : bool
        Retain the selected descriptor's task-specific weights for a frozen
        backbone with a fresh readout.
    skip_neighbor_stat : bool
        Use the supplied neighbor capacities without surveying the dataset.
    input_file : str or None
        Path of the recorded input, protected from training outputs.
    output : str or None
        Destination for the normalized script including measured selections.
    """
    config, bindings = resolve_training(
        config,
        source,
        model_branch=model_branch,
        use_pretrain_script=use_pretrain_script,
        preserve_descriptor_task=preserve_descriptor_task,
    )
    log_training_summary()

    with _training_process_group():
        from deepmd.train.run import (
            Trainer,
        )

        trainer = Trainer(
            config,
            replace(bindings, input_file=input_file, output=output),
            compute_neighbor_stats=not skip_neighbor_stat,
        )
        del bindings, source
        trainer.run()
