# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training task data, label requirements and batch selection."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.config.model import (
    DEFAULT_STAT_NBATCH,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.group import (
    bind_batches,
)
from deepmd.data.samples import (
    make_stat_sampler,
)
from deepmd.data.stat_file import (
    StatFileMode,
    StatFileSpec,
)
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
        Mapping,
    )

    import numpy as np
    import torch

    from deepmd.data.config import (
        DataConfig,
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

DEFAULT_TASK_KEY = "Default"


@dataclass(frozen=True)
class TrainingTaskConfig:
    """Normalized config view for one training task."""

    key: str
    model_params: Mapping[str, Any]
    loss_params: Mapping[str, Any]
    training_data_params: DataConfig
    validation_data_params: Mapping[str, Any] | None
    stat_file: str | None
    valid_numb_batch: int
    stat_file_mode: StatFileMode = "update"
    min_nbor_dist: float | None = None

    @property
    def stat_file_spec(self) -> StatFileSpec:
        """Return the unopened statistics-cache configuration.

        Returns
        -------
        StatFileSpec
            Validated cache path and access mode for this task.

        Raises
        ------
        ValueError
            If the cache configuration is invalid.
        """
        return StatFileSpec(self.stat_file, self.stat_file_mode)


def iter_training_task_configs(
    config: Mapping[str, Any],
) -> Iterator[TrainingTaskConfig]:
    """Yield task configs, treating single-task input as one ``Default`` task."""
    model_params = config["model"]
    training_params = config["training"]
    models = model_params.get("model_dict", {DEFAULT_TASK_KEY: model_params})
    losses = config.get("loss_dict", {DEFAULT_TASK_KEY: config.get("loss", {})})
    for task_key, task_model_params in models.items():
        task_data_params = _task_data_params(training_params, task_key)
        validation_data_params = task_data_params.get("validation_data")
        yield TrainingTaskConfig(
            key=task_key,
            model_params=task_model_params,
            loss_params=losses[task_key],
            training_data_params=task_data_params["training_data"],
            validation_data_params=validation_data_params,
            stat_file=task_data_params.get("stat_file"),
            valid_numb_batch=_valid_numb_batch(validation_data_params),
            stat_file_mode=task_data_params.get("stat_file_mode", "update"),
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
    request: frozenset[str] | None = field(init=False)
    hessian_method: str | None = field(init=False)
    sample: Callable[[], list[dict[str, np.ndarray]]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.request = getattr(self.loss, "required_outputs", None)
        self.hessian_method = getattr(self.loss, "hessian_method", None)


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
) -> dict[str, tuple[Any, Any | None]]:
    """Open readers in task order before initializing model parameters."""
    from deepmd.data import random as dp_random
    from deepmd.data.sources import (
        get_data,
    )

    if seed is not None:
        seed32 = seed % (2**32)
        dp_random.seed([rank, seed32] if distributed else seed32)
    readers = {}
    for config in configs:
        type_map = list(config.model_params["type_map"])
        training = get_data(
            config.training_data_params,
            type_map,
            seed=seed,
            rank=rank,
            world_size=world_size,
        )
        validation = None
        if config.validation_data_params is not None:
            validation = get_data(
                dict(config.validation_data_params), type_map, seed=seed
            )
        readers[config.key] = training, validation
    return readers


def get_additional_data_requirement(model: Any) -> list[DataRequirementItem]:
    """Return model inputs with the same defaults as a direct model call."""
    requirements: list[DataRequirementItem] = []

    def add(key: str, width: int, *, atomic: bool = False, default: Any = None) -> None:
        requirements.append(
            DataRequirementItem(
                key,
                width,
                atomic=atomic,
                must=default is None,
                default=0.0 if default is None else default,
                source_policy="tracked" if default is None else "default",
            )
        )

    fdim = model.get_dim_fparam()
    if fdim > 0:
        default = model.get_default_fparam() if model.has_default_fparam() else None
        add("fparam", fdim, default=to_numpy_array(default))
    adim = model.get_dim_aparam()
    if adim > 0:
        add("aparam", adim, atomic=True)
    if model.has_spin():
        add(
            "spin",
            3,
            atomic=True,
            default=0.0 if model.spin.allow_missing_label else None,
        )
    if model.has_grid():
        requirements.append(
            DataRequirementItem(
                "grid", 3, must=True, high_prec=True, special_shape="frame_major"
            )
        )
    if model.has_chg_spin_ebd():
        add("charge_spin", 2, default=to_numpy_array(model.get_default_chg_spin()))
    return requirements


def _task_data_params(
    training_params: Mapping[str, Any], key: str
) -> Mapping[str, Any]:
    data_dict = training_params.get("data_dict")
    return training_params if data_dict is None else data_dict[key]


def bind_task_data(task: TrainingTask, config: TrainingTaskConfig) -> None:
    """Attach required labels, frame transforms and batch layout to both splits.

    Hessians must be present on every frame requesting curvature supervision.
    Model inputs preserve any stricter label policy of the objective. Generalized
    forces and full Hessians require rectangular batches. Under mix:N the batch
    layout also determines the nominal step count of an epoch.
    """
    from deepmd.execution.programs.contract import (
        model_supports_ragged_batches,
    )

    labels = task.loss.label_requirement
    fields = {item.key: item for item in labels}
    for item in get_additional_data_requirement(task.model):
        fields.setdefault(item.key, item)
    requirements = list(fields.values())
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
            task.model.get_type_map(), stream=f"{task.key}/{split}"
        )
        filtered = bind_batches(
            data,
            requirements,
            ragged=ragged,
            transform=transform,
            training=config.training_data_params if split == "training" else None,
        )
        if split == "training":
            task.filter_enabled = filtered
    task.sample = make_stat_sampler(
        task.training_data,
        config.model_params.get("data_stat_nbatch", DEFAULT_STAT_NBATCH),
        task.filter_enabled,
        labels=labels,
    )


def print_data_summaries(readers: Mapping[str, tuple[Any, Any | None]]) -> None:
    """Print both reader summaries in task order."""
    for key, (training, validation) in readers.items():
        suffix = f" data({key})" if len(readers) > 1 else ""
        training.print_summary(f"training{suffix}")
        if validation is not None:
            validation.print_summary(f"validation{suffix}")


def _valid_numb_batch(validation_data_params: Mapping[str, Any] | None) -> int:
    if validation_data_params is None:
        return 1
    return max(int(validation_data_params.get("numb_btch", 1)), 1)
