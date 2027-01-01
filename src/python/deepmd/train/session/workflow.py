# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve training inputs and run the selected workflow."""

from __future__ import (
    annotations,
)

import logging
from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
    replace,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.config.input import (
    read_json,
)
from deepmd.dpmodel.definition.presets import (
    resolve_model_input,
)
from deepmd.train.options.learning_rate import (
    require_learning_rate,
)
from deepmd.train.reporting.summary import (
    log_training_summary,
)
from deepmd.train.session.input import (
    bind_tasks,
    check_model_overrides,
    normalize,
)
from deepmd.train.session.tasks import (
    TrainingBindings,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Mapping,
    )

    from torch.distributed import (
        ProcessGroup,
    )

    from deepmd.train.progress.checkpoint import (
        TrainingSource,
    )
    from deepmd.train.progress.result import (
        TrainingResult,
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
    descriptor_tasks: Mapping[str, str] | None = None,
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
            descriptor_tasks=descriptor_tasks,
            preserve_descriptor_task=preserve_descriptor_task,
        )
    elif source is not None:
        from deepmd.train.prepare.inheritance import (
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
    if mode in ("init", "restart"):
        from deepmd.train.prepare.inheritance import (
            validate_initialization,
        )

        validate_initialization(source, requested if inherited else config["model"])
    return config, TrainingBindings(
        source=source,
        shared_links=shared_links,
        finetune_links=finetune_links,
        inherit_model=inherited,
        bias_files=tuple(sorted(bias_files)),
        launch_dir=launch_dir,
    )


@dataclass(frozen=True)
class ResolvedTraining:
    """Normalized input and selections bound to a launch directory."""

    _config: dict[str, Any]
    _bindings: TrainingBindings

    @property
    def config(self) -> dict[str, Any]:
        """Return a copy of the normalized input before the neighbor survey."""
        return deepcopy(self._config)

    @property
    def systems(self) -> dict[str, dict[str, tuple[str, ...]]]:
        """List ordered training and validation sources, retaining repetitions."""
        return {
            task.key: {
                "training_data": tuple(task.training_data.systems),
                "validation_data": tuple(task.validation_data.systems)
                if task.validation_data is not None
                else (),
            }
            for task in self._bindings.tasks
        }


def resolve(
    config: str | Path | dict[str, Any],
    *,
    init_model: str | Path | TrainingSource | None = None,
    finetune: str | Path | TrainingSource | None = None,
    restart: str | Path | TrainingSource | None = None,
    launch_dir: str | Path = ".",
    source_task: str | None = None,
    use_pretrain_script: bool = False,
    descriptor_tasks: Mapping[str, str] | None = None,
    preserve_descriptor_task: bool = False,
    input_file: str | None = None,
) -> ResolvedTraining:
    """Resolve a training input and bind its ordered data and source tasks.

    Parameters
    ----------
    config : str, Path or dict
        JSON file or in-memory input before expansion. The input is left intact.
    init_model, finetune, restart : str, Path or TrainingSource, optional
        Mutually exclusive sources for initialization, transfer or continuation.
    launch_dir : str or Path
        Base directory for relative paths, including the input and its datasets.
    source_task : str, optional
        Fine-tuning source for an ordinary target, overriding its finetune_head.
    use_pretrain_script : bool
        Inherit the source model on initialization, or retained components
        on fine-tuning.
    descriptor_tasks : mapping of str to str, optional
        Source task for each target backbone when fitting a fresh readout.
        Use Default as the target key for ordinary training.
    preserve_descriptor_task : bool
        Retain the selected backbone's task state with a fresh readout.
    input_file : str, optional
        Original file to protect when passing its contents in memory.

    Returns
    -------
    ResolvedTraining
        Settings and bindings for a subsequent run.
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
    if finetune is None and (descriptor_tasks is not None or preserve_descriptor_task):
        raise ValueError("Descriptor transfer options require finetune.")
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
        descriptor_tasks=descriptor_tasks,
        preserve_descriptor_task=preserve_descriptor_task,
        launch_dir=base,
    )
    tasks = tuple(bind_tasks(config, launch_dir=base))
    return ResolvedTraining(
        config, replace(bindings, input_file=input_file, tasks=tasks)
    )


def run(
    config: str | Path | dict[str, Any] | ResolvedTraining,
    *,
    init_model: str | Path | TrainingSource | None = None,
    finetune: str | Path | TrainingSource | None = None,
    restart: str | Path | TrainingSource | None = None,
    launch_dir: str | Path | None = None,
    source_task: str | None = None,
    use_pretrain_script: bool = False,
    descriptor_tasks: Mapping[str, str] | None = None,
    preserve_descriptor_task: bool = False,
    input_file: str | None = None,
    process_group: ProcessGroup | None = None,
    skip_neighbor_stat: bool = False,
    output: str | Path | None = None,
    extra_inputs: Iterable[str | Path] = (),
    extra_outputs: Iterable[str | Path] = (),
) -> TrainingResult:
    """Train from raw input or a previously resolved selection.

    CUDA training restores the calling thread's current device on exit,
    including when initialization or training fails.

    Parameters
    ----------
    config : str, Path, dict or ResolvedTraining
        Raw input or a resolved input with its own launch directory and source.
    init_model, finetune, restart, launch_dir, source_task, use_pretrain_script, descriptor_tasks, preserve_descriptor_task, input_file
        Resolution options for raw input. See resolve.
    process_group : ProcessGroup, optional
        Borrow the caller's initialized default process group.
    skip_neighbor_stat : bool
        Use explicit capacities without a neighbor survey.
    output : str or Path, optional
        Destination for the normalized input including measured selections.
    extra_inputs, extra_outputs : iterable of str or Path
        Caller-owned paths to include in the joint conflict checks. Relative
        paths use the same launch directory as the training input.

    Returns
    -------
    TrainingResult
        Cumulative progress, the last online checkpoint published by this
        call and the ordered target tasks.
    """
    from deepmd.train.session.parallel import (
        _check_launch,
        _training_process_group,
    )

    with _training_process_group(process_group):
        with _check_launch() as launch:
            from deepmd.train.session.loop import (
                Trainer,
            )

            log_training_summary()
            if isinstance(config, ResolvedTraining):
                options = (
                    init_model,
                    finetune,
                    restart,
                    launch_dir,
                    source_task,
                    descriptor_tasks,
                    input_file,
                )
                if any(value is not None for value in options) or (
                    use_pretrain_script or preserve_descriptor_task
                ):
                    raise ValueError("Cannot override a resolved training input.")
                resolved = config
            else:
                resolved = resolve(
                    config,
                    init_model=init_model,
                    finetune=finetune,
                    restart=restart,
                    launch_dir=launch_dir if launch_dir is not None else ".",
                    source_task=source_task,
                    use_pretrain_script=use_pretrain_script,
                    descriptor_tasks=descriptor_tasks,
                    preserve_descriptor_task=preserve_descriptor_task,
                    input_file=input_file,
                )
            base = resolved._bindings.launch_dir
            bindings = replace(
                resolved._bindings,
                output=str(base / output) if output is not None else None,
                extra_inputs=tuple(base / path for path in extra_inputs),
                extra_outputs=tuple(base / path for path in extra_outputs),
            )
            if launch is not None:
                from deepmd.train.progress.checkpoint import (
                    progress_digest,
                )

                if bindings.source is not None and bindings.source.sha256 is None:
                    raise ValueError("Resolve distributed training from a source file.")
                launch.update(
                    source=(bindings.source.mode, bindings.source.sha256)
                    if bindings.source is not None
                    else None,
                    inherit_model=bindings.inherit_model,
                    finetune=bindings.finetune_links,
                    shared=bindings.shared_links,
                    systems=progress_digest(resolved.systems),
                    skip_neighbor_stat=skip_neighbor_stat,
                )
        trainer = Trainer(
            resolved.config,
            bindings,
            compute_neighbor_stats=not skip_neighbor_stat,
        )
        del bindings, resolved, config, init_model, finetune, restart
        return trainer.run()
