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

import numpy as np

from deepmd.data.batch import (
    normalize_training_batch,
)
from deepmd.data.config import (
    DataConfig,
    data_group_configs,
)
from deepmd.data.fields import (
    DataRequirementItem,
    min_pair_dist_requirement,
)
from deepmd.data.stat_file import (
    StatFileMode,
    StatFileSpec,
)
from deepmd.dpmodel.common import (
    to_numpy_array,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
        Mapping,
    )

    import torch

    from deepmd.dpmodel.loss.loss import (
        Loss,
    )
    from deepmd.execution.model import (
        ModelExecutor,
    )
    from deepmd.execution.training import (
        TrainingPlan,
    )

DEFAULT_TASK_KEY = "Default"


@dataclass(frozen=True)
class TrainingTaskConfig:
    """Normalized config view for one training task."""

    key: str
    model_params: Mapping[str, Any]
    training_data_params: DataConfig
    validation_data_params: Mapping[str, Any] | None
    stat_file: str | None
    valid_numb_batch: int
    stat_file_mode: StatFileMode = "update"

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
    for task_key, task_model_params in models.items():
        task_data_params = _task_data_params(training_params, task_key)
        validation_data_params = task_data_params.get("validation_data")
        yield TrainingTaskConfig(
            key=task_key,
            model_params=task_model_params,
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
    sample: Callable[[], list[dict[str, np.ndarray]]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.request = getattr(self.loss, "required_outputs", None)


class TaskSampler:
    """Bind the schedule's probabilities in the optimizer's task order."""

    def __init__(
        self, tasks: Mapping[str, TrainingTask], probabilities: np.ndarray | None
    ) -> None:
        self._choices = tuple(tasks.values())
        if not self._choices:
            raise ValueError("At least one training task is required.")
        if probabilities is None:
            probabilities = np.ones(len(tasks), dtype=np.float64)
        for task, probability in zip(self._choices, probabilities, strict=True):
            task.probability = float(probability)
        self._probabilities = probabilities / probabilities.sum()

    def select(self, rng: np.random.Generator) -> TrainingTask:
        """Choose a task without consuming random draws for a single task."""
        if len(self._choices) == 1:
            return self._choices[0]
        index = rng.choice(len(self._choices), p=self._probabilities)
        return self._choices[index]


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
    from deepmd.data.system import (
        get_data,
    )
    from deepmd.utils import random as dp_random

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


def add_training_data_requirements(
    data: Any,
    config: DataConfig,
    requirements: list[DataRequirementItem],
) -> bool:
    """Register each group's labels and its own derived pair-clearance margin.

    The returned flag enables margin filtering in the trainer and statistics
    collector. Distances belong to individual groups' requirements, not to
    that task-wide enable flag.
    """
    groups = data_group_configs(config)
    datasets = data.children if len(groups) > 1 else (data,)
    filter_enabled = []
    for dataset, group in zip(datasets, groups, strict=True):
        pair_filter = min_pair_dist_requirement(float(group.get("min_pair_dist", 0.0)))
        fields = requirements if pair_filter is None else [*requirements, pair_filter]
        dataset.add_data_requirements(fields)
        filter_enabled.append(pair_filter is not None)
    if len(groups) > 1:
        data.set_filter_enabled(filter_enabled)
    return any(filter_enabled)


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
    from deepmd.dpmodel.stats.samples import (
        make_stat_sampler,
    )
    from deepmd.model.graph_lower import (
        model_supports_ragged_batches,
    )

    fields = {item.key: item for item in task.loss.label_requirement}
    if "hessian" in fields:
        fields["hessian"] = DataRequirementItem(
            **(fields["hessian"].dict | {"must": True})
        )
    for item in get_additional_data_requirement(task.model):
        fields.setdefault(item.key, item)
    requirements = list(fields.values())
    task.filter_enabled = add_training_data_requirements(
        task.training_data, config.training_data_params, requirements
    )
    if task.validation_data is not None:
        task.validation_data.add_data_requirements(requirements)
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
        if transform is not None:
            if not hasattr(data, "set_frame_transform"):
                raise ValueError(
                    f"The {type(task.loss).__name__} objective requires per-frame "
                    "transforms. Use LMDB data."
                )
            data.set_frame_transform(transform)
        if hasattr(data, "use_ragged_batches"):
            data.use_ragged_batches(ragged)
    task.sample = make_stat_sampler(
        task.training_data,
        config.model_params.get("data_stat_nbatch", 10),
        task.filter_enabled,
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


def next_training_batch(
    data: Any, *, filter_enabled: bool = False, task_key: str = DEFAULT_TASK_KEY
) -> dict[str, Any]:
    """Read the next nonempty batch after the configured pair-clearance filter.

    Frames holding an atom pair closer than the filter allows are dropped,
    partial batches retain every aligned frame and node field, and a batch
    left empty is replaced by the next one. The retry is local to the reader
    and involves no collective. Validation callers read their data directly
    and do not apply this filter.

    Parameters
    ----------
    data : Any
        Reader exposing ``get_batch`` and ``get_batch_pass_length``.
    filter_enabled : bool
        Whether the reader carries the derived pair-margin requirement of a
        ``training_data.min_pair_dist`` filter. A grouped reader overrides it
        per batch through ``pair_filter_enabled``.
    task_key : str
        Task identifier used in failure diagnostics.

    Returns
    -------
    dict[str, Any]
        Normalized batch containing at least one accepted frame.

    Raises
    ------
    RuntimeError
        If an enabled filter has no derived margins, or one reader pass yields
        no accepted frame.
    """
    discarded = 0
    while True:
        batch = normalize_training_batch(
            data.get_batch(), filter_enabled=filter_enabled
        )
        if batch is not None:
            return batch
        discarded += 1
        if discarded >= data.get_batch_pass_length():
            raise RuntimeError(
                f"No training frame of task {task_key!r} keeps every atom "
                "pair beyond the frame-filter radius within "
                f"{discarded} consecutive batches; lower "
                "`training_data.min_pair_dist` or clean the dataset."
            )
