# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read checkpoint payloads, select model branches and restore recorded defaults."""

import logging
from collections import (
    OrderedDict,
)
from collections.abc import (
    Callable,
    Mapping,
    MutableMapping,
)
from copy import (
    copy,
    deepcopy,
)
from typing import (
    Any,
    NamedTuple,
)

from deepmd.config.branches import (
    DEFAULT_TASK_KEY,
    CheckpointHead,
    resolve_checkpoint_head,
)
from deepmd.config.compat import (
    drop_inert_checkpoint_options,
)
from deepmd.config.model import (
    fitting_output_kind,
    resolve_spin_protection,
)
from deepmd.config.multi_task import (
    split_shared_reference,
)

log = logging.getLogger(__name__)


class SelectedHead(NamedTuple):
    """One model state and its identity in the complete checkpoint script."""

    state: dict[str, Any]
    script: dict[str, Any]
    head: str | None

    @property
    def params(self) -> dict[str, Any]:
        """Keep the canonical task identity when exporting a standalone model."""
        branch = self.state["_extra_state"]["model_params"]
        return branch if self.head is None else {**branch, "task": self.head}


def _checkpoint_model_key(key: str, frozen: set[str]) -> str | None:
    """Map a task weight to its model key, excluding compiled graph artifacts.

    The wrapper owns only the level directly below the task. A task or a
    submodule of its underlying model can independently use the same names.
    """
    if not key.startswith("model."):
        return key
    task, _, name = key.removeprefix("model.").partition(".")
    if name.startswith(("compiled_forward_lower.", "_task_")):
        return None
    if task not in frozen and not name.startswith("original_model."):
        return key
    name = name.removeprefix("original_model.")
    # Archived frozen components can wrap an already frozen model. Ordinary
    # components may have a genuine child named "model".
    if task in frozen:
        while name.startswith("model."):
            name = name.removeprefix("model.")
    return f"model.{task}.{name}"


def project_checkpoint_state(
    state: Mapping[str, Any], project: Callable[[str], str | None]
) -> dict[str, Any]:
    """Apply one path mapping to parameters, buffers and module metadata.

    A module path ends in a dot except for the root, whose path is empty.
    A path mapped to None is omitted. Tensor storage stays with the source.
    """
    weights = OrderedDict()
    for key, value in state.items():
        if not isinstance(key, str):
            raise ValueError(f"Expected a string model state key, got {key!r}.")
        target = project(key)
        if target is None:
            continue
        if target in weights:
            raise ValueError(f"Duplicate checkpoint weights for {target!r}.")
        weights[target] = value
    metadata = getattr(state, "_metadata", None)
    if metadata is not None:
        # PyTorch records module paths without a trailing dot. Descendants
        # follow their parents, so the inner module supplies the metadata
        # when removing a wrapper maps both modules to one path.
        weights._metadata = {
            target.removesuffix("."): values
            for path, values in metadata.items()
            if (target := project(path + "." if path else "")) is not None
        }
    return weights


def read_checkpoint(filename: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Read the model and any accompanying run state once, on the host.

    A bare state dictionary has no enclosing record. A wrapped weight file
    has an empty run state. Keeping these distinct lets a weight edit retain
    the input layout without retaining a second copy of the model.
    """
    from deepmd.checkpoint.definition import (
        decode_definitions,
    )
    from deepmd.execution.runtime import (
        torch,
    )

    payload = torch.load(str(filename), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a checkpoint dictionary in '{filename}'.")
    if "model" in payload:
        state, run = payload.pop("model"), payload
    else:
        state, run = payload, None
    if not isinstance(state, dict):
        raise ValueError(f"Expected a model state dictionary in '{filename}'.")

    extra = state.get("_extra_state")
    params = extra.get("model_params") if isinstance(extra, dict) else None
    frozen = set()
    if isinstance(params, dict):
        branches = params.get("model_dict", {DEFAULT_TASK_KEY: params})
        if not isinstance(branches, dict) or not all(
            isinstance(cfg, dict) for cfg in branches.values()
        ):
            raise ValueError(
                f"Expected a dictionary of model branches in '{filename}'."
            )
        drop_inert_checkpoint_options(params)
        decode_definitions(branches, extra.get("model_version", 3))
        frozen = {name for name, cfg in branches.items() if cfg.get("type") == "frozen"}

    return project_checkpoint_state(
        state, lambda key: _checkpoint_model_key(key, frozen)
    ), run


def load_model_state(filename: str) -> dict[str, Any]:
    """Read model weights on the host and release any training state."""
    return read_checkpoint(filename)[0]


def checkpoint_model_params(state: dict[str, Any]) -> dict[str, Any]:
    """Read the complete model definition without mutating archived defaults."""
    extra = state.get("_extra_state")
    if not isinstance(extra, dict) or not isinstance(extra.get("model_params"), dict):
        raise ValueError(
            "Unsupported checkpoint format: missing '_extra_state.model_params' "
            "in the model state dictionary."
        )
    return deepcopy(extra["model_params"])


def select_checkpoint_head(
    state: dict[str, Any],
    head: CheckpointHead = None,
    *,
    require_head: bool = False,
) -> SelectedHead:
    """Return one wrapper state, the complete normalized script and the selected head.

    Each branch stores its full weights. The single-task view reuses their
    storage, drops cross-task sharing links and preserves the original script
    for inspection.
    """
    script = normalize_pt_model_params(checkpoint_model_params(state))
    name = resolve_checkpoint_head(
        script.get("model_dict"), head, require_head=require_head
    )
    return SelectedHead(checkpoint_head_state(state, script, name), script, name)


def checkpoint_head_state(
    state: dict[str, Any],
    script: dict[str, Any],
    name: str | None,
    *,
    preserve_name: bool = False,
) -> dict[str, Any]:
    """Select one branch, retaining its name for task-specific transfer rules."""
    extra = state["_extra_state"]
    if name is None:
        weights = copy(state)
        weights["_extra_state"] = {**extra, "model_params": script}
        return weights

    selected = {
        key: value
        for key, value in extra.items()
        if key not in ("shared_links", "srtab_vacuum_ref")
    }
    references = extra.get("srtab_vacuum_ref", {})
    if name in references:
        selected["srtab_vacuum_ref"] = {
            name if preserve_name else DEFAULT_TASK_KEY: references[name]
        }
    branch = script["model_dict"][name]
    selected["model_params"] = (
        {**script, "model_dict": {name: branch}} if preserve_name else branch
    )
    prefix = f"model.{name}."
    target = prefix if preserve_name else f"model.{DEFAULT_TASK_KEY}."

    def select(key: str) -> str | None:
        if key in ("", "model."):
            return key
        return target + key[len(prefix) :] if key.startswith(prefix) else None

    weights = project_checkpoint_state(state, select)
    weights["_extra_state"] = selected
    return weights


def _property_defaults(
    model: dict[str, Any], recorded: Mapping[str, Any], *, restart: bool = False
) -> None:
    """Resolve property statistics and warn once if an unrecorded mode is used.

    Resolve inline heads and ``name:level`` references in each script's own
    sharing scope. Restart inherits the recorded mode across repeated saves.
    Weight initialization uses the fresh training default for modern records.
    An explicit input setting always wins.
    """
    from deepmd.execution.heads import (
        BaseFitting,
    )

    legacy = False

    def fitting(
        config: Mapping[str, Any], shared: Mapping[str, Any]
    ) -> Mapping[str, Any] | None:
        head = config.get("fitting_net")
        if isinstance(head, str):
            head = shared.get(split_shared_reference(head)[0])
        if (
            isinstance(head, Mapping)
            and fitting_output_kind(head.get("type"), fitting_base=BaseFitting)
            == "property"
        ):
            return head
        return None

    def visit(
        config: Mapping[str, Any],
        source: Mapping[str, Any],
        shared: Mapping[str, Any],
        archived: Mapping[str, Any],
    ) -> None:
        nonlocal legacy
        shared = config.get("shared_dict", shared)
        archived = source.get("shared_dict", archived)
        head = fitting(config, shared)
        saved_head = fitting(source, archived)
        if (
            isinstance(head, MutableMapping)
            and "distinguish_types" not in head
            and saved_head is not None
        ):
            if "distinguish_types" not in saved_head:
                head["distinguish_types"] = False
                legacy = True
            elif restart:
                head["distinguish_types"] = saved_head["distinguish_types"]
        # Tasks correspond by name, while a composition records its terms in
        # model order. User metadata can contain arbitrary keys and values.
        tasks = source.get("model_dict", {})
        for name, task in config.get("model_dict", {}).items():
            if name in tasks:
                visit(task, tasks[name], shared, archived)
        for child, saved in zip(
            config.get("models", ()), source.get("models", ()), strict=False
        ):
            visit(child, saved, shared, archived)

    visit(model, recorded, {}, {})
    if legacy:
        log.warning(
            "For property heads without a recorded distinguish_types setting, "
            "the default is False. These heads share output statistics across "
            "atom types."
        )


def normalize_pt_model_params(model_params: dict[str, Any]) -> dict[str, Any]:
    """Resolve the defaults of a stored model definition in place.

    Property heads without a recorded statistics mode use a common distribution
    across all types. Fresh training scripts have their own constructor default.
    """
    _property_defaults(model_params, model_params)
    return model_params


def apply_pt_checkpoint_defaults(
    model_params: dict[str, Any],
    checkpoint_model_params: Mapping[str, Any],
    *,
    restart: bool = False,
) -> dict[str, Any]:
    """Resolve omitted input settings before applying fresh training defaults.

    Restart retains the recorded property statistics mode. Initialization
    transfers weights and only needs the default for an unrecorded mode.
    """
    _property_defaults(model_params, checkpoint_model_params, restart=restart)
    if restart:
        branches = model_params.get("model_dict", {DEFAULT_TASK_KEY: model_params})
        saved = checkpoint_model_params.get(
            "model_dict", {DEFAULT_TASK_KEY: checkpoint_model_params}
        )
        for key, branch in branches.items():
            resolve_spin_protection(branch, saved.get(key))
    return model_params
