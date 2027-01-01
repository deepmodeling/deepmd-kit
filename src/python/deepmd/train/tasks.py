# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training task data, label requirements and batch selection."""

from __future__ import (
    annotations,
)

from collections.abc import (
    Mapping,
)
from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
    field,
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.config.arguments.loss import (
    default_loss_config,
)
from deepmd.config.branches import (
    DEFAULT_TASK_KEY,
)
from deepmd.config.model import (
    DEFAULT_STAT_NBATCH,
)
from deepmd.config.training import (
    check_task_names,
)
from deepmd.data.batch import (
    is_reserved_label,
)
from deepmd.data.fields import (
    QUERY_GRID,
    condition_fields,
)
from deepmd.data.group import (
    bind_batches,
)
from deepmd.data.samples import (
    make_stat_sampler,
)
from deepmd.data.sources import (
    DataSelection,
)
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    learned_atomic_models,
)
from deepmd.dpmodel.elements.output_bias import (
    preset_type_check,
)
from deepmd.dpmodel.spin import (
    DEFAULT_SPIN_SCHEME,
    parse_spin_scheme,
)
from deepmd.dpmodel.stats.cache import (
    StatFileSpec,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
    )

    import numpy as np
    import torch

    from deepmd.config.multi_task import (
        SharedGroup,
    )
    from deepmd.data.fields import (
        DataRequirementItem,
    )
    from deepmd.dpmodel.stats.samples import (
        StatSampler,
    )
    from deepmd.execution.programs.executor import (
        ModelExecutor,
    )
    from deepmd.execution.programs.training import (
        TrainingPlan,
    )
    from deepmd.train.loss import (
        Loss,
    )
    from deepmd.train.prepare.inheritance import (
        FinetuneRuleItem,
    )
    from deepmd.train.progress.checkpoint import (
        TrainingSource,
    )


@dataclass(frozen=True)
class TrainingBindings:
    """Resolved source and parameter relationships for one training input."""

    source: TrainingSource | None = None
    shared_links: dict[str, SharedGroup] | None = None
    finetune_links: dict[str, FinetuneRuleItem] | None = None
    inherit_model: bool = False
    input_file: str | None = None
    output: str | None = None
    bias_files: tuple[str, ...] = ()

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


@dataclass(frozen=True)
class TrainingTaskConfig:
    """Normalized config view for one training task."""

    key: str
    model_params: Mapping[str, Any]
    loss_params: Mapping[str, Any]
    training_data: DataSelection
    validation_data: DataSelection | None
    stat_file_spec: StatFileSpec
    valid_numb_batch: int
    min_nbor_dist: float | None = None

    def pair_tables(self) -> Iterator[str]:
        """Yield files used to construct a switching or linear pair potential."""
        if "use_srtab" in self.model_params:
            yield self.model_params["use_srtab"]
        for term in self.model_params.get("models", ()):
            if term.get("type") == "pairtab":
                yield term["tab_file"]


def _resolve_task_losses(
    config: Mapping[str, Any],
    tasks: Mapping[str, Any],
    *,
    named: bool,
) -> Mapping[str, Mapping[str, Any]]:
    if named:
        if "loss_dict" not in config:
            default = default_loss_config()
            return {key: deepcopy(default) for key in tasks}
        losses = config["loss_dict"]
        check_task_names(tasks, "loss_dict", losses)
        return losses
    if "loss" not in config:
        return {DEFAULT_TASK_KEY: default_loss_config()}
    loss = config["loss"]
    if not isinstance(loss, Mapping):
        raise ValueError("loss must be a mapping.")
    return {DEFAULT_TASK_KEY: loss}


def iter_training_task_configs(
    config: Mapping[str, Any],
) -> Iterator[TrainingTaskConfig]:
    """Yield task configs, treating single-task input as one ``Default`` task."""
    model_params = config["model"]
    training_params = config["training"]
    named = "model_dict" in model_params
    models = model_params["model_dict"] if named else {DEFAULT_TASK_KEY: model_params}
    if named:
        check_task_names(models, "training.data_dict", training_params.get("data_dict"))
    losses = _resolve_task_losses(config, models, named=named)
    for task_key, task_model_params in models.items():
        task_data_params = (
            training_params["data_dict"][task_key] if named else training_params
        )
        scope = f"training.data_dict[{task_key!r}]" if named else "training"
        if not isinstance(task_data_params, Mapping):
            raise ValueError(f"{scope} must be a mapping.")
        training_data_params = task_data_params.get("training_data")
        if training_data_params is None:
            raise ValueError(f"{scope}.training_data is required.")
        loss_params = losses[task_key]
        if not isinstance(loss_params, Mapping):
            loss_scope = f"loss_dict[{task_key!r}]" if named else "loss"
            raise ValueError(f"{loss_scope} must be a mapping.")
        validation_data_params = task_data_params.get("validation_data")
        cache = StatFileSpec(
            task_data_params.get("stat_file"),
            task_data_params.get("stat_file_mode", StatFileSpec.mode),
        )
        yield TrainingTaskConfig(
            key=task_key,
            model_params=task_model_params,
            loss_params=loss_params,
            training_data=DataSelection(training_data_params),
            validation_data=(
                DataSelection(validation_data_params)
                if validation_data_params is not None
                else None
            ),
            stat_file_spec=cache,
            valid_numb_batch=_valid_numb_batch(validation_data_params),
        )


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
    valid_numb_batch: int = 1
    filter_enabled: bool = False
    probability: float = 1.0
    executor: ModelExecutor | None = None
    training_plan: TrainingPlan | None = None
    sample: StatSampler = field(init=False, repr=False)
    conditions: tuple[DataRequirementItem, ...] = field(init=False, default=())
    check_preset: Callable[[np.ndarray], None] | None = field(init=False, default=None)

    def validate_batch(self, batch: dict[str, Any]) -> None:
        """Check the host data against this task before any device transfer."""
        if self.check_preset is not None:
            self.check_preset(batch["atype"])
        self.loss.validate_batch(batch)

    @property
    def may_have_unused_parameters(self) -> bool:
        """Whether the objective can leave trainable model parameters unused."""
        return self.loss.may_have_unused_parameters or any(
            part.has_unused_additive_energy()
            or any(
                leaf.may_have_unused_parameters(part.fitting_net)
                for leaf in part.descriptor.iter_leaf_descriptors()
            )
            for part in learned_atomic_models(self.model.atomic_model)
        )


def training_readers(tasks: Mapping[str, TrainingTask]) -> dict[str, Any]:
    """Expose the current reader identities at a data-progress boundary."""
    return {key: task.training_data for key, task in tasks.items()}


def load_readers(
    configs: Iterable[TrainingTaskConfig],
    *,
    seed: int | None,
    rank: int,
    world_size: int,
    distributed: bool,
    register_reader: Callable[[Any], None],
) -> dict[str, tuple[Any, Any | None]]:
    """Open readers in task order before initializing model parameters."""
    from deepmd import (
        sampling_rng,
    )

    if seed is not None:
        seed32 = seed % (2**32)
        sampling_rng.seed([rank, seed32] if distributed else seed32)
    readers = {}
    for config in configs:
        type_map = list(config.model_params["type_map"])
        training = config.training_data.open(
            type_map,
            seed=seed,
            rank=rank,
            world_size=world_size,
        )
        register_reader(training)
        validation = None
        if config.validation_data is not None:
            validation = config.validation_data.open(
                type_map, seed=seed, training=False
            )
            register_reader(validation)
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
    from deepmd.execution.contract import (
        model_supports_ragged_batches,
    )

    labels = task.loss.label_requirement
    atomic = task.model.atomic_model
    task.check_preset = preset_type_check(
        atomic.preset_out_bias,
        atomic.type_map,
        atomic.bias_keys,
        atomic.atom_exclude_types,
    )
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
    ragged = (
        model_supports_ragged_batches(task.model) and task.loss.supports_ragged_batches
    )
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
    )


def _valid_numb_batch(validation_data_params: Mapping[str, Any] | None) -> int:
    if validation_data_params is None:
        return 1
    return int(validation_data_params.get("numb_btch", 1))
