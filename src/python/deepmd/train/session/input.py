# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training input sections, defaults and task associations."""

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
    replace,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from dargs import (
    Argument,
    Variant,
)

from deepmd.config.input import (
    normalize_choice,
    normalize_field,
)
from deepmd.config.task_names import (
    DEFAULT_TASK_KEY,
    task_aliases,
    validate_tasks,
)
from deepmd.dpmodel.definition.constraints import (
    check_branch,
    resolve_spin_protection,
    resolve_task_options,
    validate_model_input,
)
from deepmd.dpmodel.options.layers.variants import (
    argument_scope,
)
from deepmd.dpmodel.options.model.composition import (
    model_args,
)
from deepmd.dpmodel.options.model.spin import (
    normalize_spin_scheme,
)
from deepmd.train.options.data import (
    validate_training_groups,
)
from deepmd.train.options.learning_rate import (
    learning_rate_args,
    training_stop_lr,
)
from deepmd.train.options.loss import (
    loss_args,
)
from deepmd.train.options.optimizer import (
    optimizer_args,
)
from deepmd.train.options.training import (
    check_task_names,
    training_args,
)
from deepmd.train.options.validation import (
    validate_full_validation_config,
    validating_args,
)
from deepmd.train.prepare.stat_cache import (
    StatFileSpec,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.dpmodel.assembly.sharing import (
        SharedGroup,
    )
    from deepmd.train.sampling.plan.sources import (
        DataSelection,
    )


def _training_model_args(multi_task: bool) -> Argument:
    if not multi_task:
        return model_args()
    model_dict = model_args(multi_task=True)
    model_dict.name = "model_dict"
    model_dict.repeat = True
    model_dict.fold_subdoc = True
    model_dict.doc = (
        "Model definitions keyed by task name. Use nonempty names without dots. "
        "The name ``RANDOM`` is reserved in every capitalization."
    )
    doc_shared_dict = (
        "Named components and settings referenced by the tasks in `model_dict`."
    )
    return Argument(
        "model",
        dict,
        [
            model_dict,
            Argument(
                "shared_dict", dict, optional=True, default={}, doc=doc_shared_dict
            ),
        ],
    )


@argument_scope()
def training_arguments(
    multi_task: bool = False, *, raw: bool = False
) -> list[Argument]:
    """Declare training inputs in the same order for validation and documentation."""
    model = _training_model_args(multi_task)
    if raw:
        # These options are consumed before checking the expanded definition.
        task = model.sub_fields["model_dict"] if multi_task else model
        preset = Argument(
            "preset",
            str,
            optional=True,
            doc="Architecture preset name, case-insensitive. Explicit fields override "
            "preset values. A task preset takes precedence over the parent preset.",
        )
        task.add_subfield(preset)
        if multi_task:
            model.add_subfield(deepcopy(preset))
        standard = task.sub_variants["type"].choice_dict["standard"]
        descriptors = standard.sub_fields["descriptor"].sub_variants["type"]
        descriptors.choice_dict["hybrid"].add_subfield(
            "env_protection",
            float,
            optional=True,
            doc="Nonnegative DeepSpin distance offset in Å inherited by descriptors "
            "that use it. Explicit child values, including zero, take precedence.",
        )
    return [
        model,
        learning_rate_args(fold_subdoc=multi_task),
        optimizer_args(fold_subdoc=multi_task),
        loss_args(multi_task=multi_task),
        training_args(multi_task=multi_task),
        validating_args(),
    ]


def _copy_default(argument: Argument, record: dict[str, Any], path: list[str]) -> None:
    """Give repeated tasks and hybrid components independent mutable defaults."""
    value = record.get(argument.name)
    if value is argument.default and isinstance(value, (list, dict)):
        record[argument.name] = deepcopy(value)


def _copy_input(value: Any) -> Any:
    """Give each occurrence of a reused Python container its own defaults."""
    if isinstance(value, dict):
        return {key: _copy_input(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_input(item) for item in value]
    return value


def check_model_config(data: dict[str, Any], *, pretrained: bool) -> None:
    """Check each task independently, including the children of a composition."""
    model = data.get("model", {})
    for task, branch in model.get("model_dict", {"": model}).items():
        validate_model_input(branch)
        path = f"model.model_dict.{task}" if task else "model"
        check_branch(branch, path, pretrained=pretrained)


def check_model_overrides(requested: dict[str, Any], effective: dict[str, Any]) -> None:
    """Check explicit model fields that checkpoint inheritance can replace.

    The source can supply required fields, including the component type
    that determines which settings a partial descriptor accepts.
    """

    def explicit(field: Argument, values: dict[str, Any], path: list[str]) -> None:
        field.optional = True
        normalize_field(field, values, path)

    def component(variant: Variant, values: dict[str, Any], path: list[str]) -> None:
        flag = variant.flag_name
        if flag not in values:
            inherited: Any = effective
            for key in path[1:]:
                if isinstance(inherited, list) and int(key) < len(inherited):
                    inherited = inherited[int(key)]
                elif isinstance(inherited, dict):
                    inherited = inherited.get(key)
                else:
                    break
            if isinstance(inherited, dict) and flag in inherited:
                values[flag] = inherited[flag]
        normalize_choice(variant, values, path)

    model = _copy_input(requested)
    tasks = model.get("model_dict", {DEFAULT_TASK_KEY: model})
    for task in tasks.values():
        resolve_task_options(task)
    schema = _training_model_args("model_dict" in model)
    data = {"model": model}
    schema.traverse(data, key_hook=explicit, variant_hook=component)
    # Partial overrides acquire their component types during traversal.
    inherited = effective.get("model_dict", {DEFAULT_TASK_KEY: effective})
    for name, task in tasks.items():
        spin = task.get("spin", inherited.get(name, {}).get("spin"))
        resolve_spin_protection({"spin": spin, "descriptor": task.get("descriptor")})
    schema.normalize(
        data, inplace=True, do_alias=False, do_default=False, trim_pattern="_*"
    )
    schema.check(data, strict=True)


@argument_scope()
def normalize(
    data: dict[str, Any],
    *,
    pretrained: bool = False,
    bias_files: set[str] | None = None,
    launch_dir: Path = Path("."),
    recorded: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize training options, preserving pretrained expert slots on transfer."""
    data = _copy_input(data)
    model = data.get("model")
    multi_task = isinstance(model, dict) and "model_dict" in model
    if multi_task:
        validate_tasks(model["model_dict"])
    if isinstance(model, dict):
        from deepmd.dpmodel.definition.records import (
            resolve_preset_out_bias_tables,
        )

        if recorded is not None:
            from deepmd.train.prepare.inheritance import (
                apply_checkpoint_defaults,
            )

            apply_checkpoint_defaults(model, recorded, restart=True)
        model = resolve_preset_out_bias_tables(
            model, recorded=recorded, files=bias_files, base=launch_dir
        )
        data["model"] = model
        tasks = model.get("model_dict", {"": model})
        for task in tasks.values():
            resolve_task_options(task)
            normalize_spin_scheme(task)
            resolve_spin_protection(task)
    if multi_task:
        training = data.get("training")
        data.setdefault("loss_dict", {key: {} for key in tasks})
        check_task_names(tasks, "loss_dict", data["loss_dict"])
        if isinstance(training, Mapping):
            check_task_names(tasks, "training.data_dict", training.get("data_dict", {}))
    else:
        data.setdefault("loss", {})

    base = Argument("base", dict, training_arguments(multi_task))
    # Component checks can run without a schedule. A training run requires
    # its starting rate before opening any datasets.
    base.sub_fields["learning_rate"].optional = True
    base.traverse_value(data, key_hook=normalize_field, variant_hook=normalize_choice)
    base.normalize_value(data, inplace=True, do_alias=False, trim_pattern="_*")
    base.traverse_value(data, key_hook=_copy_default)
    learning_rate = data.get("learning_rate")
    if isinstance(learning_rate, dict):
        learning_rate["stop_lr"] = training_stop_lr(learning_rate)
    base.check_value(data, strict=True)
    if multi_task:
        task_aliases(tasks)
    validate_training_groups(data["training"], multi_task=multi_task)
    validate_full_validation_config(data, multi_task=multi_task)
    check_model_config(data, pretrained=pretrained)
    return data


def _bind_files(options: Mapping[str, Any], base: Path, *keys: str) -> dict[str, Any]:
    """Resolve only declared path fields, preserving omitted and empty options."""
    return {
        **options,
        **{key: str(base / options[key]) for key in keys if options.get(key)},
    }


def output_options(
    config: Mapping[str, Any], base: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bind output paths without changing the normalized script written to disk."""
    training = _bind_files(
        config["training"],
        base,
        "save_ckpt",
        "save_dir",
        "disp_file",
        "profiling_file",
        "tensorboard_log_dir",
    )
    validating = _bind_files(
        config.get("validating") or {}, base, "full_val_file", "save_best_dir"
    )
    return training, validating


def _data_paths(
    split: dict[str, Any] | list[dict[str, Any]], base: Path
) -> dict[str, Any] | list[dict[str, Any]]:
    """Keep repeated roots and search patterns in their original group order."""

    def group_paths(group: dict[str, Any]) -> dict[str, Any]:
        roots = group["systems"]
        systems = (
            str(base / roots)
            if isinstance(roots, str)
            else [str(base / path) for path in roots]
        )
        return {**group, "systems": systems}

    if isinstance(split, list):
        return [group_paths(group) for group in split]
    return group_paths(split)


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
    pair_tables: tuple[str, ...] = ()

    def bind_pair_tables(self, base: Path) -> TrainingTaskConfig:
        """Use the same paths for model construction and input protection."""
        tables = []

        def bind(model: Mapping[str, Any], key: str) -> dict[str, Any]:
            path = str(base / model[key])
            tables.append(path)
            return {**model, key: path}

        model = self.model_params
        if "use_srtab" in model:
            model = bind(model, "use_srtab")
        if "models" in model:
            terms = [
                bind(term, "tab_file") if term.get("type") == "pairtab" else term
                for term in model["models"]
            ]
            model = {**model, "models": terms}
        if not tables:
            return self
        return replace(self, model_params=model, pair_tables=tuple(tables))


def bind_tasks(
    config: Mapping[str, Any],
    *,
    launch_dir: Path = Path("."),
) -> Iterator[TrainingTaskConfig]:
    """Pair normalized models with their losses and data in model order."""
    from deepmd.train.sampling.plan.sources import (
        DataSelection,
    )

    model = config["model"]
    training = config["training"]
    if "model_dict" in model:
        models = model["model_dict"]
        data = training["data_dict"]
        losses = config["loss_dict"]
    else:
        models = {DEFAULT_TASK_KEY: model}
        data = {DEFAULT_TASK_KEY: training}
        losses = {DEFAULT_TASK_KEY: config["loss"]}

    for name, definition in models.items():
        task = data[name]
        validation = task.get("validation_data")
        cache = task.get("stat_file")
        yield TrainingTaskConfig(
            key=name,
            model_params=definition,
            loss_params=losses[name],
            training_data=DataSelection(_data_paths(task["training_data"], launch_dir)),
            validation_data=DataSelection(_data_paths(validation, launch_dir))
            if validation is not None
            else None,
            stat_file_spec=StatFileSpec(
                str(launch_dir / Path(cache).expanduser())
                if cache is not None
                else None,
                task["stat_file_mode"],
            ),
            valid_numb_batch=validation["numb_btch"] if validation is not None else 1,
        )


def resolved_input(
    config: dict[str, Any], shared_links: Mapping[str, SharedGroup] | None
) -> dict[str, Any]:
    """Represent effective shared parameters by references in the training JSON.

    Equal inline definitions are independent. Only an explicit parameter
    group identifies a common component. Context-dependent defaults that
    differ between tasks must remain implicit in a shared declaration.
    """
    model = config["model"]
    if "model_dict" not in model:
        return config
    tasks = deepcopy(model["model_dict"])
    shared = {}
    for name, group in (shared_links or {}).items():
        parts = [ref.recorded_value(tasks) for ref in group.links]
        declared = model.get("shared_dict", {}).get(name, {})
        component = {}
        for key, value in parts[0].items():
            if all(key in part and part[key] == value for part in parts[1:]):
                component[key] = value
            elif key in declared:
                component[key] = declared[key]
        shared[name] = component
        for ref in group.links:
            ref.assign(tasks, f"{name}:{ref.level}" if ref.level else name)
    return {**config, "model": {"model_dict": tasks, "shared_dict": shared}}
