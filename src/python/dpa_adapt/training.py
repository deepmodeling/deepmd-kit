# SPDX-License-Identifier: LGPL-3.0-or-later
"""Configure the training source, adaptation networks, schedule and outputs."""

from __future__ import (
    annotations,
)

import copy
import hashlib
import json
import tempfile
from contextlib import (
    ExitStack,
)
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

from deepmd.config.bridging import (
    BRIDGING_OPTIONS,
    bridge_index,
    resolve_bridging_options,
    route_canonical_learned_options,
)
from deepmd.config.model import (
    FITTING_FIELD_ALIASES,
    TASK_OPTIONS,
    canonical_fields,
    descriptor_leaves,
    fitting_output_kind,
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
from deepmd.execution.checkpoint import (
    load_model_state,
    select_checkpoint_head,
)
from deepmd.files import (
    check_output_paths,
    publish_dataset,
)
from deepmd.pretrained import (
    TORCH_MODEL_SUFFIXES,
    resolve_model_path,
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

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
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


def checkpoint_store(output_dir: str) -> CheckpointStore:
    """Locate the checkpoint family shared by single-task and joint training."""
    return CheckpointStore(Path(output_dir) / "model.ckpt")


def check_training_log(log_path: str, output_dir: str, *, joint: bool) -> None:
    """Reserve adaptation records and training outputs before opening a log."""
    store = checkpoint_store(output_dir)
    check_checkpoint_conflicts([Path(log_path)], [store])
    records = [_JOINT_INPUT] if joint else [TRAINING_INPUT, *_SYSTEM_MANIFESTS]
    records.extend([_LEARNING_CURVE, "checkpoint"])
    outputs = [store.directory / name for name in records]
    check_output_paths([log_path], [store.alias, *outputs])


def checkpoint_digest(path: str) -> str:
    """Return the SHA-256 content digest of a resolved checkpoint file."""
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def completed_model(
    path: Path,
    step: int,
    expected: dict,
    *,
    head: str | None = None,
) -> dict:
    """Check the recorded step and select the intended task of a numbered file."""
    state = load_model_state(str(path))
    selected = select_checkpoint_head(state, head, require_head=True)
    recorded = (state["_extra_state"].get("train_infos") or {}).get("step")
    model = selected.params
    planned = (model.get("info") or {}).get("adaptation_steps")
    if (
        not any(key.startswith("model.") for key in selected.state)
        or type(recorded) is not int
        or recorded != step
        or type(planned) is not int
        or planned != step
    ):
        raise ValueError(
            f"Checkpoint {path} does not match completed step {step}. "
            f"Recorded step {recorded}, planned steps {planned}. Choose a fresh output_dir."
        )
    fitting = _adaptation_model(model)["fitting_net"]
    kind = expected["type"]
    fields = ("numb_fparam",)
    if kind == "property":
        fields += ("property_name", "task_dim", "intensive")
    if fitting_output_kind(fitting.get("type")) != kind or any(
        expected.get(key) is not None and fitting.get(key, 0) != expected[key]
        for key in fields
    ):
        raise ValueError(
            f"Checkpoint {path} does not match the requested {kind} head. "
            "Choose a fresh output_dir."
        )
    if kind == "property":
        validate_property(fitting.get("property_name"), fitting.get("task_dim"))
    return model


def training_checkpoint(
    output_dir: str,
    *,
    step: int | None,
    expected: dict,
    head: str | None = None,
) -> str:
    """Open a completed task without requiring its training data or source model."""
    store = checkpoint_store(output_dir)
    if step is None:
        path, step = store.latest()
        if path is None:
            raise RuntimeError(
                f"No checkpoint found in {output_dir}. Call fit() first."
            )
    else:
        path = store.path_for(step)
        if not path.is_file():
            raise RuntimeError(
                f"Expected checkpoint {path} not found. Call fit() first."
            )

    completed_model(path, step, expected, head=head)
    return str(path)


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


def resolve_pretrained(path: str | Path) -> str:
    """Resolve registered names and prefixes within the training input formats."""
    return resolve_model_path(path, suffixes=TORCH_MODEL_SUFFIXES)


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
    max_steps: int | None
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
            "numb_steps": 100_000 if self.max_steps is None else self.max_steps,
            "seed": self.seed,
            "disp_freq": self.disp_freq,
            "save_freq": self.save_freq,
            "save_ckpt": str(checkpoint_store(self.output_dir).prefix),
            "disp_file": str(Path(self.output_dir) / _LEARNING_CURVE),
        }
        if property_task:
            training["gradient_max_norm"] = 5.0
        return {"learning_rate": schedule, "training": training}


def train_model(
    config: dict,
    source: TrainingSource | None,
    systems: dict[str, list[str]],
    *,
    preserve_descriptor_task: bool = False,
) -> str:
    """Record the input, train on the selected source and return the final checkpoint."""
    import torch.distributed as dist

    from deepmd.execution.runtime import (
        env,
    )
    from deepmd.train.update.distributed import (
        run_on_chief,
    )
    from deepmd.train.workflow import (
        _training_process_group,
        train_from_config,
    )

    training = config["training"]
    directory = Path(training["save_ckpt"]).parent
    steps = training["numb_steps"]
    checkpoint = checkpoint_store(str(directory)).path_for(steps)
    joint = "data_dict" in training
    input_path = directory / (_JOINT_INPUT if joint else TRAINING_INPUT)
    staged = {}

    def prepare_records() -> None:
        records = {input_path: json.dumps(config, indent=2)}
        if not joint:
            for name, group in _SYSTEM_MANIFESTS.items():
                records[directory / name] = "\n".join(systems[group]) + "\n"

        store = checkpoint_store(str(directory))
        check_checkpoint_conflicts(list(records), [store])
        protected = [store.alias, directory / "checkpoint", Path(training["disp_file"])]
        if source is not None:
            protected.append(Path(source.path))
        inputs = system_files(chain.from_iterable(systems.values()), outputs=records)
        check_output_paths(records, chain(protected, inputs))
        directory.mkdir(parents=True, exist_ok=True)
        workspace = stack.enter_context(tempfile.TemporaryDirectory(dir=directory))
        for path, text in records.items():
            if path.exists() and not path.is_file():
                raise ValueError(f"Expected a file destination for {path}.")
            target = Path(workspace) / path.name
            target.write_text(text)
            staged[path] = target

    def publish_records() -> None:
        if not checkpoint.is_file():
            raise RuntimeError(f"Expected training checkpoint {checkpoint} not found.")
        publish_dataset(staged, directory)

    def broadcast_failure(failed: bool) -> bool:
        status = [failed]
        dist.broadcast_object_list(status, src=0, device=env.DEVICE)
        return status[0]

    with _training_process_group(), ExitStack() as stack:
        distributed = dist.is_available() and dist.is_initialized()
        chief = not distributed or dist.get_rank() == 0
        synchronize = broadcast_failure if distributed else None
        run_on_chief(
            prepare_records,
            is_chief=chief,
            synchronize_failure=synchronize,
            operation="staging adaptation records",
        )
        train_from_config(
            config,
            source,
            preserve_descriptor_task=preserve_descriptor_task,
            input_file=str(input_path),
        )
        run_on_chief(
            publish_records,
            is_chief=chief,
            synchronize_failure=synchronize,
            operation="publishing adaptation records",
        )
    return str(checkpoint)
