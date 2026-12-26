# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared training-data helpers for backend entrypoints."""

from __future__ import (
    annotations,
)

import inspect
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.utils.batch import (
    normalize_batch,
)
from deepmd.dpmodel.utils.dist_check import (
    pair_margin_frame_mask,
    select_frames,
)
from deepmd.utils.data import (
    DataRequirementItem,
    min_pair_dist_requirement,
)
from deepmd.utils.data_config import (
    DataConfig,
    data_group_configs,
)
from deepmd.utils.stat_file import (
    StatFileMode,
    StatFileSpec,
)

from .trainer import (
    DEFAULT_TASK_KEY,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
        Mapping,
    )

    from deepmd.dpmodel.loss.loss import (
        Loss,
    )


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
    if "model_dict" not in model_params:
        validation_data_params = training_params.get("validation_data")
        yield TrainingTaskConfig(
            key=DEFAULT_TASK_KEY,
            model_params=model_params,
            training_data_params=training_params["training_data"],
            validation_data_params=validation_data_params,
            stat_file=training_params.get("stat_file"),
            valid_numb_batch=_valid_numb_batch(validation_data_params),
            stat_file_mode=training_params.get("stat_file_mode", "update"),
        )
        return

    data_dict = training_params["data_dict"]
    for task_key, task_model_params in model_params["model_dict"].items():
        task_data_params = data_dict[task_key]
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


def make_task_maps(
    config: Mapping[str, Any],
    factory: Callable[[TrainingTaskConfig], tuple[Any, Any | None, Any | None]],
) -> tuple[dict[str, Any], dict[str, Any | None], dict[str, Any | None]]:
    """Build training, validation, and stat maps from normalized task configs."""
    training_data: dict[str, Any] = {}
    validation_data: dict[str, Any | None] = {}
    stat_data: dict[str, Any | None] = {}
    for task_config in iter_training_task_configs(config):
        train_item, valid_item, stat_item = factory(task_config)
        training_data[task_config.key] = train_item
        validation_data[task_config.key] = valid_item
        stat_data[task_config.key] = stat_item
    return training_data, validation_data, stat_data


def add_training_data_requirements(
    data: Any,
    config: DataConfig,
    requirements: list[DataRequirementItem],
    register: Callable[[Any, list[DataRequirementItem]], None],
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
        register(dataset, requirements + ([] if pair_filter is None else [pair_filter]))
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
    if model.has_chg_spin_ebd():
        add("charge_spin", 2, default=to_numpy_array(model.get_default_chg_spin()))
    return requirements


def _task_data_params(
    training_params: Mapping[str, Any], key: str
) -> Mapping[str, Any]:
    data_dict = training_params.get("data_dict")
    return training_params if data_dict is None else data_dict[key]


def validation_batch_counts(
    training_params: Mapping[str, Any], model_keys: Iterable[str]
) -> dict[str, int]:
    """Return each task's number of validation batches per display interval."""
    return {
        key: _valid_numb_batch(
            _task_data_params(training_params, key).get("validation_data")
        )
        for key in model_keys
    }


def register_task_data(
    training_params: Mapping[str, Any],
    models: Mapping[str, Any],
    losses: Mapping[str, Loss],
    training_data: Mapping[str, Any],
    validation_data: Mapping[str, Any | None],
    *,
    requirements: Mapping[str, list[DataRequirementItem]] | None = None,
    mandatory_labels: frozenset[str] = frozenset(),
) -> dict[str, bool]:
    """Bind each task's model inputs, labels and transforms to its data.

    A trainer that resolves labels before model setup can supply those lists
    in ``requirements``. Model inputs extend them in place without replacing
    label policies. Labels in ``mandatory_labels`` must exist on every frame
    of tasks requesting them. Only training groups receive pair-clearance filters.
    The return value records which tasks use such a filter.
    """
    filters: dict[str, bool] = {}
    for key, model in models.items():
        loss = losses[key]
        items = (
            list(loss.label_requirement) if requirements is None else requirements[key]
        )
        by_key = {field.key: field for field in items}
        for name in mandatory_labels.intersection(by_key):
            by_key[name] = DataRequirementItem(**(by_key[name].dict | {"must": True}))
        for field in get_additional_data_requirement(model):
            by_key.setdefault(field.key, field)
        items[:] = by_key.values()
        params = _task_data_params(training_params, key)
        train, valid = training_data[key], validation_data[key]
        filters[key] = add_training_data_requirements(
            train,
            params.get("training_data", {}),
            items,
            lambda data, fields: data.add_data_requirements(fields),
        )
        if valid is not None:
            valid.add_data_requirements(items)
        # Independent streams keep validation and sibling tasks from
        # advancing the random draws of a training objective.
        type_map = model.get_type_map()
        for split, dataset in (("training", train), ("validation", valid)):
            if dataset is None:
                continue
            transform = loss.frame_transform(type_map, stream=f"{key}/{split}")
            if transform is None:
                continue
            if not hasattr(dataset, "set_frame_transform"):
                raise ValueError(
                    f"The {type(loss).__name__} objective requires per-frame "
                    "transforms. Use LMDB data."
                )
            dataset.set_frame_transform(transform)
    return filters


def print_data_summaries(
    training_data: Mapping[str, Any],
    validation_data: Mapping[str, Any | None],
    *,
    probabilities: Mapping[str, float] | None = None,
) -> None:
    """Print train/validation data summaries for one or more tasks."""
    multi_task = len(training_data) > 1
    for task_key, data in training_data.items():
        name = f"training data({task_key})" if multi_task else "training"
        _print_summary(data, name, _task_probability(probabilities, task_key))
        valid_data = validation_data.get(task_key)
        if valid_data is not None:
            name = f"validation data({task_key})" if multi_task else "validation"
            _print_summary(valid_data, name, None)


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
        raw_batch = data.get_batch()
        batch = normalize_batch(raw_batch)
        frame_mask = pair_margin_frame_mask(
            batch, getattr(raw_batch, "pair_filter_enabled", filter_enabled)
        )
        if frame_mask is None or frame_mask.all():
            return batch
        if frame_mask.any():
            return select_frames(batch, frame_mask)
        discarded += 1
        if discarded >= data.get_batch_pass_length():
            raise RuntimeError(
                f"No training frame of task {task_key!r} keeps every atom "
                "pair beyond the frame-filter radius within "
                f"{discarded} consecutive batches; lower "
                "`training_data.min_pair_dist` or clean the dataset."
            )


def _task_probability(
    probabilities: Mapping[str, float] | None,
    task_key: str,
) -> list[float] | None:
    if probabilities is None or task_key not in probabilities:
        return None
    return [float(probabilities[task_key])]


def _print_summary(data: Any, name: str, prob: list[float] | None) -> None:
    printer = data.print_summary
    try:
        signature = inspect.signature(printer)
    except (TypeError, ValueError):
        printer(name, prob)
        return
    try:
        signature.bind(name, prob)
    except TypeError as exc:
        try:
            signature.bind(name)
        except TypeError:
            raise exc from None
        printer(name)
    else:
        printer(name, prob)
