# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read checkpoint payloads, select model branches and restore recorded defaults."""

import logging
from collections.abc import (
    Mapping,
    MutableMapping,
)
from copy import (
    deepcopy,
)
from typing import (
    Any,
)

from deepmd.config.branches import (
    CheckpointHead,
    resolve_checkpoint_head,
)

log = logging.getLogger(__name__)


def _checkpoint_model_key(key: str) -> str | None:
    """Map a task weight to its model key, excluding compiled graph artifacts.

    The wrapper owns only the level directly below the task. A task or a
    submodule of its underlying model can independently use the same names.
    """
    if not key.startswith("model."):
        return key
    task, _, name = key.removeprefix("model.").partition(".")
    if name.startswith(("compiled_forward_lower.", "_task_")):
        return None
    if name.startswith("original_model."):
        return f"model.{task}.{name.removeprefix('original_model.')}"
    return key


def read_checkpoint(filename: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Read the model and any accompanying run state once, on the host.

    A bare state dictionary has no enclosing record. A wrapped weight file
    has an empty run state. Keeping these distinct lets a weight edit retain
    the input layout without retaining a second copy of the model.
    """
    import torch

    payload = torch.load(str(filename), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a checkpoint dictionary in '{filename}'.")
    if "model" in payload:
        state, run = payload.pop("model"), payload
    else:
        state, run = payload, None
    if not isinstance(state, dict):
        raise ValueError(f"Expected a model state dictionary in '{filename}'.")

    # Preserve the serialized parameter order when removing a compiled wrapper.
    weights = {}
    for key, value in state.items():
        if not isinstance(key, str):
            raise ValueError(f"Expected a string model state key, got {key!r}.")
        target = _checkpoint_model_key(key)
        if target is None:
            continue
        if target in weights:
            raise ValueError(f"Duplicate checkpoint weights for {target!r}.")
        weights[target] = value
    return weights, run


def load_model_state(filename: str) -> dict[str, Any]:
    """Read model weights on the host and release any training state."""
    return read_checkpoint(filename)[0]


def select_checkpoint_head(
    state: dict[str, Any],
    head: CheckpointHead,
    *,
    require_head: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    """Return one wrapper state, the complete normalized script and the selected head.

    Each branch stores its full weights. The single-task view reuses their
    storage, drops cross-task sharing links and preserves the original script
    for inspection.
    """
    extra = state.get("_extra_state")
    if not isinstance(extra, dict) or not isinstance(extra.get("model_params"), dict):
        raise ValueError(
            "Unsupported checkpoint format: missing '_extra_state.model_params' "
            "in the model state dictionary."
        )
    script = normalize_pt_model_params(deepcopy(extra["model_params"]))
    name = resolve_checkpoint_head(
        script.get("model_dict"), head, require_head=require_head
    )
    return checkpoint_head_state(state, script, name), script, name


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
        weights = state.copy()
        weights["_extra_state"] = {**extra, "model_params": script}
        return weights

    selected = {key: value for key, value in extra.items() if key != "shared_links"}
    branch = script["model_dict"][name]
    selected["model_params"] = (
        {**script, "model_dict": {name: branch}} if preserve_name else branch
    )
    prefix = f"model.{name}."
    target = prefix if preserve_name else "model.Default."
    weights = {
        target + key.removeprefix(prefix): value
        for key, value in state.items()
        if key.startswith(prefix)
    }
    weights["_extra_state"] = selected
    return weights


def _property_defaults(model: dict[str, Any], recorded: Mapping[str, Any]) -> bool:
    """Resolve omitted property defaults along corresponding configuration paths.

    A fitting network can be an inline object or a reference of the form
    ``name:level``. Resolve it in each script's own sharing scope. An explicit
    value on either side prevents the historical default from being applied.
    """
    seen: set[tuple[int, int]] = set()
    changed = False

    def fitting(
        config: Mapping[str, Any], shared: Mapping[str, Any]
    ) -> Mapping[str, Any] | None:
        head = config.get("fitting_net")
        if isinstance(head, str):
            head = shared.get(head.split(":", 1)[0])
        if (
            isinstance(head, Mapping)
            and str(head.get("type", "")).lower() == "property"
            and "distinguish_types" not in head
        ):
            return head
        return None

    def visit(
        config: Any,
        source: Any,
        shared: Mapping[str, Any],
        archived: Mapping[str, Any],
    ) -> None:
        nonlocal changed
        if isinstance(config, (list, tuple)) and isinstance(source, (list, tuple)):
            for child, saved in zip(config, source, strict=False):
                visit(child, saved, shared, archived)
            return
        if not isinstance(config, Mapping) or not isinstance(source, Mapping):
            return
        pair = (id(config), id(source))
        if pair in seen:
            return
        seen.add(pair)
        if isinstance(config.get("shared_dict"), Mapping):
            shared = config["shared_dict"]
        if isinstance(source.get("shared_dict"), Mapping):
            archived = source["shared_dict"]
        head = fitting(config, shared)
        if isinstance(head, MutableMapping) and fitting(source, archived) is not None:
            head["distinguish_types"] = False
            changed = True
        for key, child in config.items():
            if key in source:
                visit(child, source[key], shared, archived)

    visit(model, recorded, {}, {})
    return changed


def normalize_pt_model_params(model_params: dict[str, Any]) -> dict[str, Any]:
    """Resolve the defaults of a stored model definition in place.

    Property heads without a recorded statistics mode use a common distribution
    across all types. Fresh training scripts have their own constructor default.
    """
    if _property_defaults(model_params, model_params):
        log.warning(
            "The `distinguish_types` option is missing from a property fitting "
            "network in a PyTorch checkpoint. Defaulting to False for backward "
            "compatibility."
        )
    return model_params


def apply_pt_checkpoint_defaults(
    model_params: dict[str, Any],
    checkpoint_model_params: Mapping[str, Any],
) -> dict[str, Any]:
    """Fill defaults omitted by both the training input and the checkpoint."""
    if _property_defaults(model_params, checkpoint_model_params):
        log.warning(
            "The `distinguish_types` option is missing from a property fitting "
            "network in the model config and checkpoint. Defaulting to False "
            "for backward compatibility."
        )
    return model_params
