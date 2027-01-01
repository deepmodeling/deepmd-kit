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

import numpy as np

from deepmd import (
    train,
)
from deepmd.config.sources import (
    BatchRule,
)
from deepmd.data.npy.sets import (
    frame_count,
)
from deepmd.data.reading.paths import (
    is_lmdb,
)
from deepmd.dpmodel.definition.constraints import (
    descriptor_leaves,
)
from deepmd.dpmodel.definition.names import (
    FITTING_FIELD_ALIASES,
    canonical_fields,
)
from deepmd.files.identity import (
    check_output_paths,
)
from deepmd.files.publication import (
    publish_dataset,
)
from deepmd.train.prepare.transfer import (
    TrainingSource,
    learned_model,
)
from deepmd.train.sampling.plan.sources import (
    DataSelection,
)
from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.data.labels import (
    METADATA,
    column_units,
    metadata,
    validate_property,
)
from dpa_adapt.data.samples import (
    check_condition_sources,
)
from dpa_adapt.data.systems import (
    _set_directories,
    data_selection,
)
from dpa_adapt.neural.result import (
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


def check_training_log(log_path: str, output_dir: str, *, joint: bool) -> None:
    """Reserve adaptation records and training outputs before opening a log."""
    directory = Path(output_dir)
    records = [_JOINT_INPUT] if joint else [TRAINING_INPUT, *_SYSTEM_MANIFESTS]
    records.extend([RESULT_FILE, _LEARNING_CURVE, "checkpoint"])
    outputs = [directory / name for name in records]
    check_output_paths([log_path], outputs)


def _check_frame_parameters(
    shape: tuple[int, ...],
    count: int,
    width: int,
    source: str,
) -> None:
    if len(shape) != 2 or (width and shape[1] != width):
        raise DPADataError(
            f"{source} has shape {shape}, expected a 2-D array "
            f"with shape ({count}, {width or 'fparam_dim'})."
        )
    if shape[0] != count:
        raise DPADataError(f"{source} has {shape[0]} rows for {count} frames.")


def training_selection(
    spec: str | Sequence[str | Path] | DataSelection, label: str, fparam_dim: int = 0
) -> DataSelection:
    """Use training discovery for log protection and condition checks."""
    selection = spec if isinstance(spec, DataSelection) else data_selection(spec, label)
    if not fparam_dim:
        return selection
    for system in selection.systems:
        # LMDB stores parameters per record. The bound task validates those
        # on decode, without opening a second cursor over all frames.
        if is_lmdb(system):
            continue
        directories = _set_directories(Path(system))
        if not directories:
            raise DPADataError(f"No set.* directories in {system}.")
        for folder in directories:
            path = folder / "fparam.npy"
            if not path.is_file():
                raise DPADataError(
                    f"fparam_dim={fparam_dim} but {folder}/fparam.npy is missing."
                )
            values = np.load(path, mmap_mode="r")
            _check_frame_parameters(
                values.shape,
                frame_count(folder),
                fparam_dim,
                str(path),
            )
    return selection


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
        if self.warmup_steps != 0:
            schedule["warmup_steps"] = self.warmup_steps
        training = {
            "numb_steps": self.max_steps,
            "seed": self.seed,
            "disp_freq": self.disp_freq,
            "save_freq": self.save_freq,
            "save_ckpt": str(Path(self.output_dir) / "model.ckpt"),
            "disp_file": str(Path(self.output_dir) / _LEARNING_CURVE),
        }
        if property_task:
            training["gradient_max_norm"] = 5.0
        return {"learning_rate": schedule, "training": training}


def _input_records(
    input_path: Path,
    config: dict,
    systems: dict[str, list[str]],
) -> dict[Path, str]:
    """Serialize the submitted recipe and the selected sources in read order."""
    directory = input_path.parent
    records = {input_path: json.dumps(config, indent=2)}
    if "data_dict" not in config["training"]:
        for name, group in _SYSTEM_MANIFESTS.items():
            records[directory / name] = "\n".join(systems[group]) + "\n"
    result_path = directory / RESULT_FILE
    outputs = [*records, result_path]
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
        "units": result.units,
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
) -> dict[str, str | None]:
    """Check the active input and supervision files for each fitted task."""
    branches = model["model_dict"] if task is not None else {None: model}
    downstream = {}
    for name, branch in branches.items():
        branch = learned_model(branch)
        fitting = branch["fitting_net"]
        conditions = {key for key in ("fparam", "aparam") if fitting.get(f"numb_{key}")}
        descriptor = branch["descriptor"]
        if isinstance(descriptor, str):
            descriptor = model["shared_dict"][descriptor]
        if any(d.get("add_chg_spin_ebd") for d in descriptor_leaves(descriptor)):
            conditions.add("charge_spin")
        if branch.get("spin"):
            conditions.add("spin")
        targets = (
            (fitting["property_name"],)
            if "property_name" in fitting
            else ("energy", "force", "virial")
        )
        if name == task:
            paths = chain(systems["training_data"], systems.get("validation_data", ()))
        else:
            paths = systems["aux_data"]
        roots = [Path(path) for path in paths]
        check_condition_sources(roots, targets, conditions)
        units = column_units(
            (metadata(root) for root in roots), (*targets, *sorted(conditions))
        )
        if name == task:
            downstream = units
    return downstream


def train_model(
    config: dict,
    source: TrainingSource | None,
    *,
    task: str | None = None,
    source_task: str | None = None,
    preserve_descriptor_task: bool = False,
    process_group: ProcessGroup | None = None,
) -> NeuralModel:
    """Train and publish the downstream identity supplied by this invocation."""
    training = config["training"]
    directory = Path(training["save_ckpt"]).parent.resolve()
    model = config["model"]
    if task is None:
        tasks = (None,)
        input_path = directory / TRAINING_INPUT
    else:
        tasks = tuple(model["model_dict"])
        model = model["model_dict"][task]
        input_path = directory / _JOINT_INPUT
    fitting = model["fitting_net"]
    target = task or "Default"
    resolved = train.resolve(
        config,
        launch_dir=Path.cwd(),
        finetune=source,
        descriptor_tasks={target: source_task} if source_task is not None else None,
        preserve_descriptor_task=preserve_descriptor_task,
    )
    selected = resolved.systems
    systems = {key: list(paths) for key, paths in selected[target].items()}
    if task is not None:
        systems["aux_data"] = list(selected["auxiliary"]["training_data"])
    units = _check_training_columns(resolved.config["model"], systems, task)
    records = _input_records(input_path, config, systems)
    run = train.run(
        resolved,
        extra_inputs=[
            Path(root) / METADATA for root in chain.from_iterable(systems.values())
        ],
        extra_outputs=[*records, directory / RESULT_FILE],
        process_group=process_group,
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
        units,
    )
    if is_writer():
        _publish_records(records, directory, result, run, training.get("model_prob"))
    return result
