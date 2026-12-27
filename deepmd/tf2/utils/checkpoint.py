# SPDX-License-Identifier: LGPL-3.0-or-later
"""TensorFlow 2 task identity and checkpoint restoration."""

from __future__ import (
    annotations,
)

import json
from collections.abc import (
    Mapping,
)
from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.train import (
    DEFAULT_TASK_KEY,
)
from deepmd.tf2.common import (
    track_array,
)
from deepmd.tf2.env import (
    tf,
    xp,
)
from deepmd.tf2.model.model import (
    get_model,
)
from deepmd.tf2.utils.multi_task import (
    apply_shared_links,
)

if TYPE_CHECKING:
    from deepmd.tf2.model.base_model import (
        BaseModel,
    )

TF2_TRAINING_STATE_FILE = "training_state.json"


def task_models(model: dict[str, Any]) -> dict[str, Any]:
    """Index model definitions or portable model records by task name."""
    if "model_dict" in model:
        return model["model_dict"]
    return {DEFAULT_TASK_KEY: model}


def build_models(model_def_script: dict[str, Any]) -> dict[str, BaseModel]:
    """Instantiate the branches in their checkpoint order."""
    return {
        key: get_model(deepcopy(params))
        for key, params in task_models(model_def_script).items()
    }


def set_min_nbor_dist(
    models: Mapping[str, BaseModel],
    min_nbor_dist: float | Mapping[str, float | None] | None,
) -> None:
    """Bind neighbor statistics to their corresponding model branches."""
    if isinstance(min_nbor_dist, Mapping):
        for key, value in min_nbor_dist.items():
            if value is not None and key in models:
                models[key].min_nbor_dist = float(value)
    elif min_nbor_dist is not None:
        models[DEFAULT_TASK_KEY].min_nbor_dist = float(min_nbor_dist)


class TaskModelContainer(tf.Module):
    """Track models in task order under stable TensorFlow checkpoint keys."""

    def __init__(self, models: Mapping[str, tf.Module]) -> None:
        super().__init__(name="models")
        for index, model in enumerate(models.values()):
            setattr(self, f"task_{index}", model)

    def track_statistics(self) -> None:
        """Persist normalization and output statistics once per owning module.

        TensorFlow checkpoints only track variables. Statistics produced by
        the array API are immutable tensors until bound here. Delayed binding
        lets TensorFlow restore them when present without requiring them in
        checkpoints that only contain learned weights.
        """
        names = (
            "davg",
            "dstd",
            "mean",
            "stddev",
            "fparam_avg",
            "fparam_inv_std",
            "aparam_avg",
            "aparam_inv_std",
            "bias_atom_e",
            "case_embd",
            "out_bias",
            "out_std",
        )
        for module in self.submodules:
            for name in names:
                value = vars(module).get(name)
                if isinstance(value, xp.Array):
                    track_array(module, name, value, trainable=False)


def resolve_checkpoint_path(path: Path) -> str:
    """Resolve an explicit prefix before looking for a manager directory."""
    if path.suffix.lower() == ".savedmodeltf" or (path / "saved_model.pb").is_file():
        raise ValueError(
            "TF2 SavedModel is an inference artifact. Use a .tf2 training "
            "checkpoint directory or checkpoint prefix."
        )
    if Path(f"{path}.index").is_file():
        return str(path)
    candidates = [path] if path.suffix == ".tf2" else [path, Path(f"{path}.tf2")]
    for candidate in candidates:
        if candidate.is_dir():
            latest = tf.train.latest_checkpoint(str(candidate))
            if latest is not None:
                return latest
    if path.is_file() and not any(candidate.is_dir() for candidate in candidates):
        return str(path)
    raise FileNotFoundError(
        f"Cannot find TF2 checkpoint {str(path)!r}. Expected a CheckpointManager "
        "directory ending with .tf2 or a checkpoint prefix."
    )


@dataclass(frozen=True)
class CheckpointSource:
    """A selected prefix and the metadata needed to reconstruct its models."""

    prefix: str
    metadata: dict[str, Any]

    @classmethod
    def resolve(cls, source: str | CheckpointSource) -> CheckpointSource:
        """Select a prefix once for configuration, weights and training state."""
        if isinstance(source, cls):
            return source
        prefix = resolve_checkpoint_path(Path(source))
        # The model graph must be built before its variables can be restored.
        # Only legacy checkpoints require the directory-wide metadata.
        state = tf.Variable("", dtype=tf.string, trainable=False)
        tf.train.Checkpoint(training_state=state).read(prefix).expect_partial()
        encoded = state.numpy()
        if encoded:
            metadata = json.loads(encoded)
            path = Path(prefix)
        else:
            path = Path(prefix).parent / TF2_TRAINING_STATE_FILE
            if not path.is_file():
                return cls(prefix, {})
            with path.open() as stream:
                metadata = json.load(stream)
        if metadata.get("backend") != "TensorFlow2":
            raise ValueError(f"{path} is not a TensorFlow2 training state file.")
        if "model_def_script" not in metadata:
            raise ValueError(f"{path} does not contain model_def_script.")
        return cls(prefix, metadata)

    @property
    def model_def_script(self) -> dict[str, Any]:
        """Return the model definition required to reconstruct a training model."""
        if not self.metadata:
            path = Path(self.prefix).parent / TF2_TRAINING_STATE_FILE
            raise FileNotFoundError(f"Cannot find TF2 checkpoint metadata {path}.")
        return self.metadata["model_def_script"]

    def restore(self, checkpoint: tf.train.Checkpoint) -> None:
        """Match all requested variables while allowing unused checkpoint state."""
        status = checkpoint.restore(self.prefix).expect_partial()
        status.assert_existing_objects_matched()
        checkpoint.model.track_statistics()

    def validation_history(
        self, checkpoint: tf.train.Checkpoint, *, required: bool = False
    ) -> dict[str, Any]:
        """Read this prefix's history, falling back to matching legacy metadata."""
        encoded = checkpoint.full_validation.numpy()
        if encoded:
            return json.loads(encoded)
        step = int(checkpoint.step.numpy())
        if self.metadata.get("current_step") == step:
            return self.metadata.get("full_validation", {})
        if required and self.metadata.get("full_validation"):
            raise ValueError(
                f"No full-validation history for checkpoint {self.prefix} at step {step}."
            )
        return {}

    def restore_models(self) -> tuple[dict[str, BaseModel], tf.train.Checkpoint]:
        """Restore the tracked model graph without constructing an optimizer."""
        models = build_models(self.model_def_script)
        set_min_nbor_dist(models, self.metadata.get("min_nbor_dist"))
        apply_shared_links(models, self.metadata.get("shared_links"), resume=True)
        checkpoint = tf.train.Checkpoint(
            model=TaskModelContainer(models),
            step=tf.Variable(0, dtype=tf.int64, trainable=False, name="step"),
        )
        self.restore(checkpoint)
        # TensorFlow defers restoration of optional fields until they are
        # attached. Mandatory variables have already been matched above.
        checkpoint.full_validation = tf.Variable("", dtype=tf.string, trainable=False)
        return models, checkpoint
