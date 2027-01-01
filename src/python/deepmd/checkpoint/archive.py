# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read, restore and publish source model checkpoints."""

from __future__ import (
    annotations,
)

from contextlib import (
    nullcontext,
)
from copy import (
    copy,
    deepcopy,
)
from dataclasses import (
    dataclass,
)
from functools import (
    cached_property,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
)

from deepmd.checkpoint.tasks import (
    TaskDirectory,
    project_state,
    restore_task,
    shared_links,
    task_state,
)
from deepmd.config.task_names import (
    DEFAULT_TASK_KEY,
    validate_tasks,
)
from deepmd.files.identity import (
    InputFile,
    check_output_paths,
)
from deepmd.files.publication import (
    staged_file_path,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
    )

    import torch

    from deepmd.dpmodel.assembly.sharing import (
        SharedGroup,
    )
    from deepmd.dpmodel.assembly.tasks import (
        TaskModels,
    )


@dataclass(frozen=True)
class Checkpoint:
    """One host snapshot. Its tensors and definitions are borrowed read-only."""

    state: dict[str, Any]
    version: int
    progress: dict[str, Any] | None
    source_file: InputFile | None = None

    @cached_property
    def tensor_references(self) -> dict[str, str]:
        """Return the owner of each repeated parameter or persistent buffer.

        Only shared v3 sources need reconstruction. Their component declarations
        determine which tensors share a value, independently of storage layout.
        """
        state = (
            _validated_snapshot(self.state)
            if self.version == 3 and self.shared_links
            else self.state
        )
        return state["_extra_state"].get("references", {})

    @cached_property
    def definition(self) -> dict[str, Any]:
        """The effective definition, leaving omission information available to init."""
        from deepmd.checkpoint.definition import (
            resolve_property_defaults,
        )

        return resolve_property_defaults(
            deepcopy(self.state["_extra_state"]["model_params"])
        )

    @cached_property
    def tasks(self) -> TaskDirectory:
        """The ordered task names, aliases and individual definitions."""
        return TaskDirectory(self.definition)

    @cached_property
    def shared_links(self) -> dict[str, SharedGroup] | None:
        """The recorded sharing topology, or None when it was never recorded."""
        return shared_links(self.state)

    def restore(self, name: str | None = None) -> torch.nn.Module:
        """Restore the ordinary model or one explicitly resolved formal task."""
        from deepmd.dpmodel.assembly.tasks import (
            TaskModels,
        )

        model = restore_task(task_state(self.state, self.definition, name))
        if name is not None:
            self._bind_selected(TaskModels({name: model}))
        else:
            model.source_file = self.source_file
        return model

    def restore_tasks(self, names: Iterable[str] | None = None) -> TaskModels:
        """Restore an ordered collection with its own sharing declarations."""
        from deepmd.dpmodel.assembly.tasks import (
            TaskModels,
        )

        if not self.tasks.named:
            if names is not None and tuple(names) != (DEFAULT_TASK_KEY,):
                raise ValueError("An ordinary checkpoint has no named tasks.")
            result = TaskModels(self.restore(), self.definition)
        else:
            selected = self.tasks.names if names is None else tuple(names)
            branches = {key: self.tasks.branch(key) for key in selected}
            validate_tasks(branches)
            models = {
                key: restore_task(task_state(self.state, self.definition, key))
                for key in selected
            }
            result = TaskModels(models, {**self.definition, "model_dict": branches})
            self._bind_selected(result)
        result.source_file = self.source_file
        return result

    def _bind_selected(self, result: TaskModels) -> None:
        """Resolve aliases among the selected positions, including a single task."""
        for model in result.values():
            model.source_file = self.source_file
        result.bind_shared_components(self.shared_links)
        if self.version == 3:
            # Compare the stored copies at their original precision, using
            # the components' bindings to distinguish task-local tensors.
            _check_shared_tensors(self.state, result.tensor_references())
        else:
            result.restore_references(self.state["_extra_state"].get("references", {}))


def _definition(state: dict[str, Any]) -> dict[str, Any]:
    extra = state.get("_extra_state")
    params = extra.get("model_params") if isinstance(extra, dict) else None
    if not isinstance(params, dict) or not params:
        raise ValueError(
            "Unsupported checkpoint format: missing '_extra_state.model_params' "
            "in the model state dictionary."
        )
    if "model_dict" in params:
        tasks = params["model_dict"]
        validate_tasks(tasks)
        for key in state:
            if not isinstance(key, str):
                raise ValueError(f"Expected a string model state key, got {key!r}.")
            if key == "_extra_state":
                continue
            scope, _, path = key.partition(".")
            if scope != "model" or path.partition(".")[0] not in tasks:
                raise ValueError(f"Checkpoint entry {key!r} has no declared task.")
    return params


def _expand_references(state: dict[str, Any]) -> None:
    """Reinstate each explicit tensor binding without copying its storage."""
    import torch

    references = state["_extra_state"].get("references", {})
    if not isinstance(references, dict):
        raise ValueError("Checkpoint references must map model paths to tensor paths.")
    tasks = state["_extra_state"]["model_params"].get("model_dict", (DEFAULT_TASK_KEY,))

    def valid_path(path: object) -> bool:
        if not isinstance(path, str):
            return False
        parts = path.split(".", 2)
        return (
            len(parts) == 3
            and parts[0] == "model"
            and parts[1] in tasks
            and bool(parts[2])
        )

    for name, source in references.items():
        if (
            not valid_path(name)
            or not valid_path(source)
            or source in references
            or not isinstance(state.get(source), torch.Tensor)
            or (name in state and not _matches_snapshot(state[name], state[source]))
        ):
            raise ValueError(
                f"Invalid checkpoint tensor reference {name!r} to {source!r}."
            )
        state[name] = state[source]


def _read_payload(
    path: str | Path | BinaryIO, *, metadata_only: bool = False
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Separate a bare state or a wrapped state and its optional run record."""
    import torch

    if metadata_only:
        payload = torch.load(path, map_location="meta", weights_only=True, mmap=True)
    else:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a checkpoint dictionary in '{path}'.")
    if "model" not in payload:
        return payload, None
    state = payload.pop("model")
    if not isinstance(state, dict):
        raise ValueError(f"Expected a model state dictionary in '{path}'.")
    return state, payload


def read_training_info(path: Path) -> dict[str, Any]:
    """Read publication and step metadata without materializing tensor contents."""
    state, _ = _read_payload(path, metadata_only=True)
    return state.get("_extra_state", {}).get("train_infos", {})


def read(path: str | Path | BinaryIO, *, include_progress: bool = False) -> Checkpoint:
    """Open a .pt source without constructing a model or initializing a device.

    Parameters
    ----------
    path
        Source checkpoint or a verified open binary stream.
    include_progress
        Retain the accompanying training record for restart.

    Returns
    -------
    Checkpoint
        Host tensors, effective definitions and an ordered task directory.
    """
    from deepmd.checkpoint import (
        v3,
    )
    from deepmd.checkpoint.definition import (
        decode_definitions,
        resolve_precisions,
    )

    if isinstance(path, (str, Path)):
        if Path(path).suffix != ".pt":
            raise ValueError(f"Expected a .pt checkpoint, got {path!r}.")
        source = Path(path).open("rb")
    else:
        source = nullcontext(path)
    with source as stream:
        stream.seek(0)
        source_file = InputFile.from_stream(stream)
        state, progress = _read_payload(stream)
    if not include_progress:
        progress = None
    definition = _definition(state)
    version = state["_extra_state"].get("model_version", 3)
    decode_definitions(definition, version)
    if version == 3:
        state = project_state(state, v3.model_key)
        v3.decode_weights(state)
    else:
        _expand_references(state)
        shared_links(state)
    resolve_precisions(definition, state)
    return Checkpoint(state, version, progress, source_file)


def _snapshot(models: torch.nn.Module | dict[str, Any]) -> dict[str, Any]:
    """Obtain a wrapper snapshot for a task, a live collection or a prepared save."""
    if isinstance(models, dict) and "_extra_state" in models:
        return copy(models)

    from deepmd.dpmodel.assembly.tasks import (
        TaskModels,
    )

    if not isinstance(models, TaskModels):
        models = TaskModels(models)
    return models.state_dict()


def _matches_snapshot(saved: Any, expected: Any) -> bool:
    """Check the entire staged snapshot against the state supplied to the writer."""
    import torch

    if type(saved) is not type(expected):
        return False
    if isinstance(saved, torch.Tensor):
        return saved.dtype == expected.dtype and (
            saved.is_set_to(expected) or torch.equal(saved, expected.to(saved.device))
        )
    if isinstance(saved, dict):
        return tuple(saved) == tuple(expected) and all(
            _matches_snapshot(value, expected[key]) for key, value in saved.items()
        )
    if isinstance(saved, (list, tuple)):
        return len(saved) == len(expected) and all(
            _matches_snapshot(a, b) for a, b in zip(saved, expected, strict=True)
        )
    return saved == expected


def _check_shared_tensors(state: dict[str, Any], references: dict[str, str]) -> None:
    """Require all archived uses of a shared parameter or buffer to agree."""
    for name, source in references.items():
        if not _matches_snapshot(state.get(name), state.get(source)):
            raise ValueError(f"Conflicting shared tensors at {name!r} and {source!r}.")


def write(
    path: str | Path,
    models: torch.nn.Module | dict[str, Any],
    *,
    progress: dict[str, Any] | None = None,
) -> None:
    """Publish a validated source snapshot without changing its model or progress.

    Parameters
    ----------
    path
        Destination .pt file. The current file remains intact until publication.
    models
        A constructed model, named models, a bound TaskModels or a captured
        wrapper state for the current training step.
    progress
        Training record captured at the same step. Omit for standalone weights.
    """
    target = Path(path)
    if target.suffix != ".pt":
        raise ValueError(f"Expected a .pt checkpoint destination, got {path!r}.")
    if not isinstance(models, dict) or "_extra_state" not in models:
        members = models.values() if isinstance(models, dict) else (models,)
        inputs = [
            model.source_file
            for model in members
            if getattr(model, "source_file", None) is not None
        ]
        if inputs:
            check_output_paths([target], inputs)
    state = _validated_snapshot(_snapshot(models))
    target.parent.mkdir(parents=True, exist_ok=True)
    with staged_file_path(target) as staged:
        write_snapshot(Path(staged), state, progress=progress)


def _validated_snapshot(state: dict[str, Any]) -> dict[str, Any]:
    """Restore each task under its source version before publishing a current record."""
    import torch

    from deepmd.checkpoint.definition import (
        decode_definitions,
        resolve_precisions,
    )
    from deepmd.dpmodel.nn.state.parameters import (
        parameter_placement,
    )

    _definition(state)
    extra = state["_extra_state"]
    saved = Checkpoint(state, extra.get("model_version", 3), None)
    decode_definitions(saved.definition, saved.version)
    resolve_precisions(saved.definition, state)
    with torch.random.fork_rng(devices=[]), parameter_placement(torch.device("cpu")):
        if saved.version == 3:
            # Components resolve v3 requests into effective options and
            # supply any migrated buffers. Preserve the original precision
            # and storage of tensors already present under their current keys.
            snapshot = saved.restore_tasks().state_dict()
            for name, tensor in state.items():
                if name in snapshot and isinstance(tensor, torch.Tensor):
                    snapshot[name] = tensor
            return snapshot
        _expand_references(state)
        if saved.shared_links or extra.get("references"):
            saved.restore_tasks()
        else:
            for task in saved.tasks.names or (None,):
                saved.restore(task)
    return state


def write_snapshot(
    path: Path,
    state: dict[str, Any],
    *,
    progress: dict[str, Any] | None = None,
) -> None:
    """Write and verify a private file owned by the caller's publication transaction.

    The caller owns the file's lifetime and publishes it only on success.
    Writing directly keeps the inode reserved for the ranked validation entry.
    """
    import torch

    from deepmd.checkpoint.definition import (
        resolve_precisions,
    )

    state = copy(state)
    definition = deepcopy(_definition(state))
    resolve_precisions(definition, state)
    extra = {**state["_extra_state"], "model_params": definition}
    if progress is None:
        extra.pop("train_infos", None)
    state["_extra_state"] = extra
    references = extra.get("references", {})
    _check_shared_tensors(state, references)
    for name in references:
        del state[name]
    payload = {"model": state}
    if progress is not None:
        if "model" in progress:
            raise ValueError("Training progress cannot replace the model snapshot.")
        payload.update(progress)

    torch.save(payload, path)
    # Mapping avoids allocating another complete copy of the optimizer.
    stored = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if not _matches_snapshot(stored, payload):
        step = extra.get("train_infos", {}).get("step")
        position = "" if step is None else f" at batch {step}"
        raise ValueError(
            f"Checkpoint at {path} differs from the supplied snapshot{position}."
        )
