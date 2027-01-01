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
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.config.presets import (
    resolve_model_input,
)
from deepmd.config.training import (
    require_learning_rate,
)
from deepmd.options import (
    read_json,
)
from deepmd.train.input import (
    check_model_overrides,
    normalize,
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

    from torch.distributed import (
        ProcessGroup,
    )

    from deepmd.train.progress import (
        TrainingResult,
    )
    from deepmd.train.progress.checkpoint import (
        TrainingSource,
    )

log = logging.getLogger(__name__)


def _check_transfer_options(
    source_task: str | None,
    use_pretrain_script: bool,
    *,
    initializing: bool,
    finetuning: bool,
) -> None:
    """Validate transfer options before opening files or resolving a Python input."""
    if source_task is not None:
        if not finetuning:
            raise ValueError("--task requires --finetune for training.")
        if not isinstance(source_task, str) or not source_task.strip():
            raise ValueError("--task requires a nonempty source task name or alias.")
    if use_pretrain_script and not (initializing or finetuning):
        raise ValueError("--use-pretrain-script requires --init-model or --finetune.")


def resolve_training(
    config: dict[str, Any],
    source: TrainingSource | None = None,
    *,
    source_task: str | None = None,
    use_pretrain_script: bool = False,
    preserve_descriptor_task: bool = False,
    launch_dir: Path = Path("."),
) -> tuple[dict[str, Any], TrainingBindings]:
    """Resolve one training script before constructing a trainer.

    Return an independent normalized input and its source and parameter
    bindings, leaving the caller's input unchanged. Checkpoint inheritance
    and explicit overrides precede schema defaults.
    """
    mode = source.mode if source is not None else None
    _check_transfer_options(
        source_task,
        use_pretrain_script,
        initializing=mode == "init",
        finetuning=mode == "finetune",
    )
    if not isinstance(config, dict):
        raise ValueError("Training requires a JSON object.")
    config = config.copy()
    inherited = mode == "init" and use_pretrain_script
    restarting = mode == "restart"
    model = config.get("model", {} if inherited else None)
    if not isinstance(model, dict):
        raise ValueError(
            "Training requires a model section. Provide model.type_map or a model preset."
        )
    recorded = source.model_defaults(model) if restarting else None
    requested, shared_links = resolve_model_input(model, recorded=recorded)
    finetune_links = None
    if inherited:
        from deepmd.checkpoint.definition import (
            resolve_property_defaults,
        )

        if not source.model_params:
            raise ValueError(
                f"Cannot use --use-pretrain-script without model parameters "
                f"in '{source.path}'."
            )
        # Expanded checkpoints can omit links supplied by the input.
        if source.shared_links is not None:
            shared_links = source.shared_links
        config["model"] = resolve_property_defaults(deepcopy(source.model_params))
    elif mode == "finetune":
        from deepmd.train.prepare.inheritance import (
            get_finetune_rules,
        )

        config["model"], finetune_links = get_finetune_rules(
            source,
            requested,
            source_task=source_task,
            change_model_params=use_pretrain_script,
            shared_links=shared_links,
            preserve_descriptor_task=preserve_descriptor_task,
        )
    elif source is not None:
        from deepmd.checkpoint.definition import (
            apply_checkpoint_defaults,
        )

        defaults = recorded if restarting else source.model_defaults(requested)
        config["model"] = deepcopy(requested)
        apply_checkpoint_defaults(config["model"], defaults, restart=restarting)
        if restarting and not shared_links:
            shared_links = source.shared_links
    else:
        config["model"] = requested
    if use_pretrain_script:
        check_model_overrides(requested, config["model"])

    bias_files: set[str] = set()
    require_learning_rate(config)
    config = normalize(
        config,
        bias_files=bias_files,
        launch_dir=launch_dir,
        pretrained=source is not None,
        recorded=recorded,
    )
    return config, TrainingBindings(
        source=source,
        shared_links=shared_links,
        finetune_links=finetune_links,
        inherit_model=inherited,
        bias_files=tuple(sorted(bias_files)),
        launch_dir=launch_dir,
    )


@contextmanager
def _training_process_group(
    process_group: ProcessGroup | None = None,
) -> Iterator[None]:
    """Keep externally initialized process groups alive across training runs."""
    import torch.distributed as dist

    from deepmd.execution.runtime import (
        env,
    )

    if process_group is not None and process_group is not dist.group.WORLD:
        raise ValueError("Training requires the initialized default process group.")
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


def run(
    config: str | Path | dict[str, Any],
    *,
    init_model: str | Path | TrainingSource | None = None,
    finetune: str | Path | TrainingSource | None = None,
    restart: str | Path | TrainingSource | None = None,
    launch_dir: str | Path = ".",
    process_group: ProcessGroup | None = None,
    source_task: str | None = None,
    use_pretrain_script: bool = False,
    preserve_descriptor_task: bool = False,
    skip_neighbor_stat: bool = False,
    input_file: str | None = None,
    output: str | None = None,
) -> TrainingResult:
    """Train from a JSON file or an in-memory configuration.

    Parameters
    ----------
    config : str, Path or dict
        Training input before preset expansion and normalization.
    init_model, finetune, restart : str, Path or TrainingSource, optional
        Mutually exclusive sources for initialization, transfer or continuation.
    launch_dir : str or Path
        Base directory for relative paths. The caller's working directory
        remains unchanged.
    process_group : ProcessGroup, optional
        Borrow the caller's initialized default process group.
    source_task : str, optional
        Source task name or alias for fine-tuning a single target.
        Overrides the target's ``finetune_head``. Named targets specify
        ``finetune_head`` separately for each task.
    use_pretrain_script : bool
        Inherit the full model definition for initialization. For fine-tuning,
        inherit the descriptor and any retained readout with its long-range term.
    preserve_descriptor_task : bool
        Retain the selected task's backbone state with a fresh readout.
    skip_neighbor_stat : bool
        Use explicit capacities without a neighbor survey.
    input_file : str, optional
        Protect this file when the caller supplies its contents in memory.
    output : str, optional
        Destination for the normalized input including measured selections.

    Returns
    -------
    TrainingResult
        Cumulative progress, the last online checkpoint published by this
        call and the ordered target tasks.
    """
    from deepmd.train.progress.checkpoint import (
        TrainingSource,
    )

    _check_transfer_options(
        source_task,
        use_pretrain_script,
        initializing=init_model is not None,
        finetuning=finetune is not None,
    )
    base = Path(launch_dir).absolute()
    if not base.is_dir():
        raise NotADirectoryError(f"Training launch directory does not exist: {base}")

    def source_path(
        source: str | Path | TrainingSource | None,
    ) -> Path | TrainingSource | None:
        return base / source if isinstance(source, (str, Path)) else source

    source = TrainingSource.load(
        init_model=source_path(init_model),
        restart_model=source_path(restart),
        finetune_model=source_path(finetune),
    )
    if isinstance(config, (str, Path)):
        input_file = str(base / config)
        log.info("Configuration path: %s", input_file)
        config = read_json(input_file)
    elif input_file is not None:
        input_file = str(base / input_file)
    config, bindings = resolve_training(
        config,
        source,
        source_task=source_task,
        use_pretrain_script=use_pretrain_script,
        preserve_descriptor_task=preserve_descriptor_task,
        launch_dir=base,
    )
    with _training_process_group(process_group):
        from deepmd.train.loop import (
            Trainer,
        )

        log_training_summary()
        trainer = Trainer(
            config,
            replace(
                bindings,
                input_file=input_file,
                output=str(base / output) if output is not None else None,
            ),
            compute_neighbor_stats=not skip_neighbor_stat,
        )
        del bindings, source, init_model, finetune, restart
        return trainer.run()
