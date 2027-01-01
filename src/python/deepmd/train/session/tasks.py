# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training task data, label requirements and batch selection."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    field,
    replace,
)
from functools import (
    cached_property,
    partial,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)

from deepmd.atomistic.frames import (
    InvalidFrameError,
)
from deepmd.data.reading.paths import (
    source_snapshot,
)
from deepmd.dpmodel.definition.constraints import (
    DEFAULT_STAT_NBATCH,
)
from deepmd.dpmodel.options.model.spin import (
    DEFAULT_SPIN_SCHEME,
    parse_spin_scheme,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)
from deepmd.train.prepare.samples import (
    make_stat_sampler,
)
from deepmd.train.sampling.delivery.fields import (
    QUERY_GRID,
    condition_fields,
    is_reserved_label,
)
from deepmd.train.sampling.plan.group import (
    iter_data_sources,
)
from deepmd.train.sampling.plan.sources import (
    bind_batches,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Mapping,
    )

    import numpy as np
    import torch

    from deepmd.data.reading.batch import (
        FrameSelection,
    )
    from deepmd.data.reading.fields import (
        DataRequirementItem,
    )
    from deepmd.dpmodel.assembly.sharing import (
        SharedGroup,
    )
    from deepmd.dpmodel.elements.output_bias import (
        PresetTypeCheck,
    )
    from deepmd.dpmodel.stats.samples import (
        StatSampler,
    )
    from deepmd.execution.binding.evaluator import (
        Evaluator,
    )
    from deepmd.execution.binding.executor import (
        ModelExecutor,
    )
    from deepmd.execution.runtime.policy import (
        ValidationPolicy,
    )
    from deepmd.train.loss.supervision.definition import (
        Loss,
    )
    from deepmd.train.prepare.inheritance import (
        FinetuneRuleItem,
    )
    from deepmd.train.progress.checkpoint import (
        TrainingSource,
    )
    from deepmd.train.session.input import (
        TrainingTaskConfig,
    )


@dataclass(frozen=True)
class TrainingBindings:
    """Resolved source and parameter relationships for one training input."""

    source: TrainingSource | None = None
    shared_links: dict[str, SharedGroup] | None = None
    finetune_links: dict[str, FinetuneRuleItem] | None = None
    inherit_model: bool = False
    tasks: tuple[TrainingTaskConfig, ...] | None = None
    extra_inputs: tuple[Path, ...] = ()
    extra_outputs: tuple[Path, ...] = ()
    input_file: str | None = None
    output: str | None = None
    bias_files: tuple[str, ...] = ()
    launch_dir: Path = Path(".")

    @property
    def reference_state(self) -> Mapping[str, Any] | None:
        """Supply spline tables and tensor shapes for direct checkpoint restoration."""
        if self.source is not None and self.source.mode in ("restart", "init"):
            return self.source.model_state
        return None

    def __post_init__(self) -> None:
        if (
            self.source is not None
            and self.source.mode == "finetune"
            and self.finetune_links is None
        ):
            raise ValueError(
                "Fine-tuning requires transfer rules from resolve_training."
            )


def _validation_defaults() -> ValidationPolicy:
    from deepmd.execution.runtime.policy import (
        ValidationPolicy,
    )

    return ValidationPolicy.from_config({}, enable_compile=False)


@dataclass(eq=False)
class TrainingTask:
    """One model and objective with its sampling and execution resources.

    The registered module and the executor refer to the same parameters.
    Statistics, validation and warmup read through the task's own readers.
    """

    key: str
    model: torch.nn.Module
    loss: Loss
    training_data: Any = None
    validation_data: Any = None
    validation_rng: np.random.RandomState = field(init=False, repr=False)
    valid_numb_batch: int = 1
    filter_enabled: bool = False
    probability: float = 1.0
    training_evaluator: Evaluator | None = None
    validation_evaluator: Evaluator | None = None
    validation_policy: ValidationPolicy = field(default_factory=_validation_defaults)
    sample: StatSampler = field(init=False, repr=False)
    conditions: tuple[DataRequirementItem, ...] = field(init=False, default=())
    calibration_preset: dict | None = field(init=False, default_factory=dict)
    check_preset: PresetTypeCheck | None = field(init=False, default=None)

    @property
    def executor(self) -> ModelExecutor | None:
        """The training compiler owns the graphs discarded at precision changes."""
        return self.training_evaluator.executor if self.training_evaluator else None

    def frame_layout(self, *, training: bool) -> Literal["packed", "padded"]:
        """Require packed support if any source in this split delivers flat rows."""
        data = self.training_data if training else self.validation_data
        for source in iter_data_sources(data):
            if getattr(source, "ragged_batches", False):
                return "packed"
        return "padded"

    @cached_property
    def validation_snapshot(self) -> str:
        """Identify the sampler's retained sources without opening evaluation views."""
        return source_snapshot(
            path
            for source in iter_data_sources(self.validation_data)
            for path in source.iter_source_paths()
        )

    def frame_location(
        self, selection: FrameSelection | None, row: int | None, *, training: bool
    ) -> str:
        """Identify the original source occurrence and frame of a failed comparison."""
        data = self.training_data if training else self.validation_data
        return _frame_location(self.key, data, selection, row)

    def validate_preset(
        self, batch: dict[str, Any], atype: np.ndarray, *, training: bool
    ) -> None:
        """Check the host types before evaluating the requested outputs."""
        if self.check_preset is None:
            return
        try:
            self.check_preset(atype, batch.get("n_node"))
        except InvalidFrameError as error:
            raise self._frame_error(batch, error, training) from error

    def validate_batch(self, batch: dict[str, Any], *, training: bool = True) -> None:
        """Check the host data against this task before any device transfer."""
        self.validate_preset(batch, batch["atype"], training=training)
        try:
            self.loss.validate_batch(batch)
        except InvalidFrameError as error:
            raise self._frame_error(batch, error, training) from error

    def _frame_error(
        self, batch: dict[str, Any], error: InvalidFrameError, training: bool
    ) -> ValueError:
        location = self.frame_location(
            getattr(batch, "selection", None), error.frame, training=training
        )
        return ValueError(f"{location}. {error}")


def _frame_location(
    task: str, data: Any, selection: FrameSelection | None, row: int | None
) -> str:
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    context = f"Rank {rank}, task {task!r}"
    if row is None:
        return f"{context}, batch reduction"
    if selection is None:
        return f"{context}, batch frame {row}"
    dataset = getattr(data, "owned_dataset", None)
    paths = dataset.paths if dataset is not None else ()
    return f"{context}, {selection.describe(row, paths)}"


def failing_frame(nframes: int, fails: Callable[[int, int], bool]) -> int | None:
    """Bisect a failed comparison, retaining its original masks and predictions.

    A nonfinite sum can originate in a single frame or in the reduction
    itself. Report a frame only when its individual comparison also fails.
    """
    if nframes == 1:
        return 0
    start, end = 0, nframes
    while start < end:
        stop = start + (end - start + 1) // 2
        if not fails(start, stop):
            start = stop
        elif stop == start + 1:
            return start
        else:
            end = stop
    return None


def training_readers(tasks: Mapping[str, TrainingTask]) -> dict[str, Any]:
    """Expose the current reader identities at a data-progress boundary."""
    return {key: task.training_data for key, task in tasks.items()}


def load_readers(
    configs: Iterable[TrainingTaskConfig],
    *,
    seed: int | None,
    lmdb_seed: int | None,
    rank: int,
    world_size: int,
    distributed: bool,
    register_reader: Callable[[Any], None],
) -> dict[str, tuple[Any, Any | None]]:
    """Open readers in task order before initializing model parameters."""
    from deepmd.train.sampling.plan import rng as sampling_rng

    if seed is not None:
        seed32 = seed % (2**32)
        sampling_rng.seed([rank, seed32] if distributed else seed32)
    readers = {}
    for config in configs:
        type_map = list(config.model_params["type_map"])
        split = config.training_data
        try:
            training = split.open(
                type_map,
                seed=seed,
                lmdb_seed=lmdb_seed,
                rank=rank,
                world_size=world_size,
            )
            register_reader(training)
            validation = None
            if config.validation_data is not None:
                split = config.validation_data
                validation = split.open(type_map, seed=seed, training=False)
                register_reader(validation)
        except (OSError, ValueError, RuntimeError) as error:
            error.add_note(
                f"Rank {rank}, task {config.key!r}, opening {split.config!r}."
            )
            raise
        readers[config.key] = training, validation

    for key, (training, validation) in readers.items():
        suffix = f" data({key})" if len(readers) > 1 else ""
        training.print_summary(f"training{suffix}")
        if validation is not None:
            validation.print_summary(f"validation{suffix}")
    return readers


def get_additional_data_requirement(
    model: Any, model_params: Mapping[str, Any] | None = None
) -> list[DataRequirementItem]:
    """Resolve model conditions and their missing-data policy for one task.

    Native spin training can explicitly admit frames without moments. This
    reader option belongs to the selected task, independent of the weights.
    """
    fields = condition_fields(
        dim_fparam=model.get_dim_fparam(),
        dim_aparam=model.get_dim_aparam(),
        has_charge_spin=model.has_chg_spin_ebd(),
        has_spin=model.has_spin(),
    )
    spin = (model_params or {}).get("spin") or {}
    requirements = []
    for item in fields:
        default = None
        if item.key == "fparam" and model.has_default_fparam():
            default = to_numpy_array(model.get_default_fparam())
        elif item.key == "charge_spin":
            default = to_numpy_array(model.get_default_chg_spin())
        elif (
            item.key == "spin"
            and spin.get("allow_missing_label")
            and parse_spin_scheme(spin.get("scheme", DEFAULT_SPIN_SCHEME)) is not None
        ):
            default = 0.0
        if default is not None:
            item = replace(item, must=False, default=default, source_policy="default")
        requirements.append(item)
    if model.has_grid():
        requirements.append(QUERY_GRID)
    return requirements


def bind_task_data(task: TrainingTask, config: TrainingTaskConfig) -> None:
    """Attach required labels, frame transforms and batch layout to both splits.

    Hessians must be present on every frame requesting curvature supervision.
    Model conditions and labels must have distinct fields in the batch.
    Generalized forces and full Hessians require rectangular batches. Under
    mix:N the batch layout also determines the nominal step count of an epoch.
    """
    from deepmd.execution.binding.evaluator import (
        supports_ragged_batches,
    )

    # Retain the readout axes until the reader projects labels onto the
    # training channels. A width of nine alone does not imply a matrix.
    quantities = {
        column: task.model.output_specs[name]
        for name, column in getattr(task.model, "reference_columns", {}).items()
    }
    labels = [
        replace(item, quantity=quantities.get(item.source or item.key, item.quantity))
        for item in task.loss.label_requirement
    ]
    task.conditions = tuple(
        get_additional_data_requirement(task.model, config.model_params)
    )
    inputs = {item.key for item in task.conditions}
    for label in labels:
        if label.key in inputs or is_reserved_label(label.key):
            raise ValueError(
                f"Task {task.key!r} label {label.key!r} conflicts with a model "
                "input or batch metadata. Choose a different label name."
            )
    requirements = [*labels, *task.conditions]
    # The budget precedes calibration and parameter sharing. Only promise
    # layouts that execution can guarantee before binding the live weights.
    ragged = task.loss.supports_ragged_batches and supports_ragged_batches(task.model)
    for split, data in (
        ("training", task.training_data),
        ("validation", task.validation_data),
    ):
        if data is None:
            continue
        # Distinct streams keep validation and sibling tasks from advancing
        # the random draws of a training objective.
        transform = task.loss.frame_transform(
            task.model.get_type_map(),
            stream=f"{task.key}/{split}",
            validation=split == "validation",
        )
        filtered = bind_batches(
            data,
            requirements,
            ragged=ragged,
            transform=transform,
        )
        if split == "training":
            task.filter_enabled = filtered
    task.sample = make_stat_sampler(
        task.training_data,
        config.model_params.get("data_stat_nbatch", DEFAULT_STAT_NBATCH),
        filter_enabled=task.filter_enabled,
        labels=labels,
        describe_frame=partial(_frame_location, task.key, task.training_data),
    )
