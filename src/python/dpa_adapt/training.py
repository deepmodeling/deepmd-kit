# SPDX-License-Identifier: LGPL-3.0-or-later
"""Configure the training source, adaptation networks, schedule and outputs."""

from __future__ import (
    annotations,
)

import copy
import json
import tempfile
from dataclasses import (
    dataclass,
)
from itertools import (
    chain,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd import (
    train,
)
from deepmd.config.bridging import (
    BRIDGING_OPTIONS,
    bridge_index,
    resolve_bridging_options,
    route_canonical_learned_options,
)
from deepmd.data.config import (
    BatchRule,
)
from deepmd.data.paths import (
    system_files,
)
from deepmd.dpmodel.elements.type_map import (
    map_pair_exclude_types,
    source_rows_for_target_types,
)
from deepmd.dpmodel.options.common import (
    canonical_fields,
)
from deepmd.dpmodel.options.composition import (
    TASK_OPTIONS,
    descriptor_leaves,
)
from deepmd.dpmodel.options.fitting import (
    FITTING_FIELD_ALIASES,
)
from deepmd.files import (
    check_output_paths,
    publish_dataset,
)
from deepmd.train.prepare.inheritance import (
    project_network,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.progress.storage import (
    CheckpointStore,
    check_checkpoint_conflicts,
)
from dpa_adapt._validation import (
    validate_property,
)
from dpa_adapt.data.loader import (
    training_selection,
)
from dpa_adapt.data.samples import (
    check_condition_sources,
)
from dpa_adapt.neural import (
    RESULT_FILE,
    NeuralModel,
    is_writer,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

    from torch.distributed import (
        ProcessGroup,
    )

    from deepmd.data.sources import (
        DataSelection,
    )

DEFAULT_FITTING_NET = {
    "type": "property",
    "neuron": [240, 240, 240],
    "activation_function": "tanh",
    "resnet_dt": True,
    "precision": "float32",
}

TRAINING_INPUT = "input.json"
_JOINT_INPUT = "mft_input.json"
_SYSTEM_MANIFESTS = {
    "manifest_train.txt": "training_data",
    "manifest_valid.txt": "validation_data",
}
_LEARNING_CURVE = "lcurve.out"


def _checkpoint_store(output_dir: str | Path) -> CheckpointStore:
    """Locate the checkpoint family shared by single-task and joint training."""
    return CheckpointStore(Path(output_dir) / "model.ckpt")


def check_training_log(log_path: str, output_dir: str, *, joint: bool) -> None:
    """Reserve adaptation records and training outputs before opening a log."""
    store = _checkpoint_store(output_dir)
    check_checkpoint_conflicts([Path(log_path)], [store])
    records = [_JOINT_INPUT] if joint else [TRAINING_INPUT, *_SYSTEM_MANIFESTS]
    records.extend([RESULT_FILE, _LEARNING_CURVE, "checkpoint"])
    outputs = [store.directory / name for name in records]
    check_output_paths([log_path], [store.alias, *outputs])


def prepare_data_split(
    spec: str | Sequence[str | Path] | DataSelection,
    label: str,
    *,
    batch_size: str | int,
    fparam_dim: int = 0,
) -> tuple[dict[str, Any], list[str]]:
    """Validate batch rules and bind root paths and discovered systems once.

    Keep root paths in the training configuration so nested parent and child
    systems are not duplicated when the configuration is expanded again.
    """
    BatchRule.parse(batch_size)
    selection = training_selection(spec, label, fparam_dim)
    return {**selection.config, "batch_size": batch_size}, list(selection.systems)


def _adaptation_model(params: dict) -> dict:
    """Express a supported bridge in the same form as a single DPA task.

    A shared descriptor requires a single learned component. Child-specific
    exclusions cannot be transferred to the whole model without changing
    the interactions of the other component.
    """
    if params.get("type") != "linear_ener":
        if "descriptor" not in params:
            raise ValueError("Adaptation requires a DPA descriptor.")
        return params

    children = params["models"]
    index = bridge_index(params)
    if index is None:
        raise ValueError("Adapting a linear_ener model requires a bridged potential.")
    if any(
        child.get("pair_exclude_types") or child.get("atom_exclude_types")
        for child in children
    ):
        raise ValueError(
            "Adapting a bridged model requires model-level exclusions on the composition."
        )
    inner = children[index]
    model = dict(children[1 - index])
    route_canonical_learned_options(params, model)
    for key in (
        "type_map",
        "pair_exclude_types",
        "atom_exclude_types",
        "spin",
        *TASK_OPTIONS,
    ):
        if key in params:
            model[key] = params[key]
    model["bridging_method"] = inner.get("mode", "zbl")
    options = resolve_bridging_options(inner)
    model.update({f"bridging_{key}": value for key, value in options.items()})
    return model


def load_pretrained(path: str, branch: str | None) -> tuple[TrainingSource, dict, str]:
    """Select an adaptation source from a resolved fine-tuning path."""
    source = TrainingSource.from_path(path, mode="finetune")
    selected, params, name = source.select_finetune_head(branch)
    return selected, _adaptation_model(params), name


def adaptation_inputs(
    params: dict, type_map: list[str], *, trainable: bool, seed: int | None = None
) -> tuple[dict, list[int] | None]:
    """Project shared geometry without inheriting a source task's output options."""
    source_types = params["type_map"]
    indices = None
    if source_types != type_map:
        indices = source_rows_for_target_types(source_types, type_map)
    descriptor = project_network(
        "descriptor",
        copy.deepcopy(params["descriptor"]),
        {},
        source_types,
        type_map,
        indices,
    )
    for component in descriptor_leaves(descriptor):
        component["trainable"] = trainable
        if seed is not None:
            component["seed"] = seed
    shared = {"descriptor": descriptor}
    if params.get("pair_exclude_types"):
        pairs = params["pair_exclude_types"]
        if indices is not None:
            pairs = map_pair_exclude_types(pairs, indices)
        shared["pair_exclude_types"] = [list(pair) for pair in pairs]
    shared.update({key: params[key] for key in BRIDGING_OPTIONS if key in params})
    return shared, indices


def property_fitting_net(
    name: str,
    width: int,
    *,
    intensive: bool,
    seed: int,
    fparam_dim: int,
    overrides: dict | None = None,
) -> dict:
    """Build a fresh property head and validate the effective target layout."""
    fitting = copy.deepcopy(DEFAULT_FITTING_NET)
    fitting.update(property_name=name, task_dim=width, intensive=intensive, seed=seed)
    if fparam_dim:
        fitting["numb_fparam"] = fparam_dim
    if overrides:
        fitting.update(canonical_fields(overrides, FITTING_FIELD_ALIASES["property"]))
    validate_property(fitting["property_name"], fitting["task_dim"])
    return fitting


def property_loss(loss_function: str = "mse") -> dict:
    """Supervise the reduced property without introducing any derivative targets."""
    return {"type": "property", "loss_func": loss_function, "metric": ["mae", "rmse"]}


@dataclass(eq=False, repr=False)
class TrainingSchedule:
    """Learning rate and output settings for one neural training run."""

    learning_rate: float
    stop_lr: float
    decay_steps: int | None
    warmup_steps: int
    max_steps: int
    seed: int
    output_dir: str
    save_freq: int
    disp_freq: int

    def training_options(self, *, property_task: bool) -> dict:
        """Set the schedule and output paths shared by single and joint training."""
        interval = self.decay_steps
        if interval is None:
            interval = 1000 if property_task else 5000
        schedule = {
            "type": "exp",
            "start_lr": self.learning_rate,
            "stop_lr": self.stop_lr,
            "decay_steps": interval,
        }
        if self.warmup_steps > 0:
            schedule["warmup_steps"] = self.warmup_steps
        training = {
            "numb_steps": self.max_steps,
            "seed": self.seed,
            "disp_freq": self.disp_freq,
            "save_freq": self.save_freq,
            "save_ckpt": str(_checkpoint_store(self.output_dir).prefix),
            "disp_file": str(Path(self.output_dir) / _LEARNING_CURVE),
        }
        if property_task:
            training["gradient_max_norm"] = 5.0
        return {"learning_rate": schedule, "training": training}


def _input_records(
    input_path: Path,
    config: dict,
    source: TrainingSource | None,
    systems: dict[str, list[str]],
) -> dict[Path, str]:
    """Protect all experiment inputs before training creates any output."""
    directory = input_path.parent
    records = {input_path: json.dumps(config, indent=2)}
    if "data_dict" not in config["training"]:
        for name, group in _SYSTEM_MANIFESTS.items():
            records[directory / name] = "\n".join(systems[group]) + "\n"
    result_path = directory / RESULT_FILE
    outputs = [*records, result_path]
    store = _checkpoint_store(directory)
    check_checkpoint_conflicts(outputs, [store])
    protected = [
        store.alias,
        directory / "checkpoint",
        Path(config["training"]["disp_file"]),
    ]
    if source is not None:
        protected.append(Path(source.path))
    inputs = system_files(chain.from_iterable(systems.values()), outputs=outputs)
    check_output_paths(outputs, chain(protected, inputs))
    for path in outputs:
        if path.exists() and not path.is_file():
            raise ValueError(f"Expected a file destination for {path}.")
    return records


def _publish_records(
    records: dict[Path, str],
    directory: Path,
    result: NeuralModel,
    run: train.TrainingResult,
    weights: dict[str, float] | None,
) -> None:
    """Publish the input and the verified result in one transaction."""
    checkpoint = result.checkpoint
    record = {
        "checkpoint": str(
            checkpoint.path.name
            if checkpoint.path.parent == directory
            else checkpoint.path
        ),
        "sha256": checkpoint.sha256,
        "task": result.task,
        "output": result.output,
        "width": result.width,
        "batches_consumed": run.batches_consumed,
        "updates_applied": run.updates_applied,
    }
    if weights is not None:
        total = sum(weights.values())
        record["probabilities"] = {
            name: weight / total for name, weight in weights.items()
        }
    records[directory / RESULT_FILE] = json.dumps(record, indent=2)
    try:
        with tempfile.TemporaryDirectory(dir=directory) as workspace:
            staged = {path: Path(workspace) / path.name for path in records}
            for path, text in records.items():
                staged[path].write_text(text)
            with checkpoint.open():
                publish_dataset(staged, directory)
    except OSError as exc:
        raise OSError(
            f"Training published {checkpoint.path}, but failed to publish "
            f"experiment records in {directory}: {exc}"
        ) from exc


def _check_training_columns(
    model: dict, systems: dict[str, list[str]], task: str | None
) -> None:
    """Check the active input and supervision files for each fitted task."""
    branches = model["model_dict"] if task is not None else {None: model}
    for name, branch in branches.items():
        fitting = branch["fitting_net"]
        conditions = {key for key in ("fparam", "aparam") if fitting.get(f"numb_{key}")}
        descriptor = branch["descriptor"]
        if isinstance(descriptor, str):
            descriptor = model["shared_dict"][descriptor]
        if any(d.get("add_chg_spin_ebd") for d in descriptor_leaves(descriptor)):
            conditions.add("charge_spin")
        if branch.get("spin"):
            conditions.add("spin")
        if not conditions:
            continue
        targets = (
            (fitting["property_name"],)
            if "property_name" in fitting
            else ("energy", "force", "virial")
        )
        if name == task:
            paths = chain(systems["training_data"], systems.get("validation_data", ()))
        else:
            paths = systems["aux_data"]
        check_condition_sources([Path(path) for path in paths], targets, conditions)


def train_model(
    config: dict,
    source: TrainingSource | None,
    systems: dict[str, list[str]],
    *,
    task: str | None = None,
    preserve_descriptor_task: bool = False,
    process_group: ProcessGroup | None = None,
) -> NeuralModel:
    """Train and publish the downstream identity supplied by this invocation."""
    training = config["training"]
    directory = Path(training["save_ckpt"]).parent.resolve()
    model = config["model"]
    _check_training_columns(model, systems, task)
    if task is None:
        tasks = (None,)
        input_path = directory / TRAINING_INPUT
    else:
        tasks = tuple(model["model_dict"])
        model = model["model_dict"][task]
        input_path = directory / _JOINT_INPUT
    fitting = model["fitting_net"]
    records = _input_records(input_path, config, source, systems)
    run = train.run(
        config,
        launch_dir=Path.cwd(),
        finetune=source,
        preserve_descriptor_task=preserve_descriptor_task,
        process_group=process_group,
        input_file=str(input_path),
    )
    if run.final_checkpoint is None:
        raise RuntimeError("Training published no new checkpoint for this experiment.")
    if run.tasks != tasks:
        raise ValueError(f"Expected training tasks {tasks}, got {run.tasks}.")
    checkpoint = run.final_checkpoint
    result = NeuralModel(
        checkpoint,
        task,
        fitting.get("property_name", "energy"),
        fitting.get("task_dim", 1),
    )
    if is_writer():
        _publish_records(records, directory, result, run, training.get("model_prob"))
    return result
