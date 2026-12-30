# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model ownership, parameter sharing and checkpoint state."""

import logging
from copy import (
    deepcopy,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.nn.network import (
    NativeLayer,
)
from deepmd.dpmodel.sharing import (
    get_atomic_model_attr,
)
from deepmd.dpmodel.stats import (
    DEFAULT_STAT_PROTECT,
)
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.neighbor.contact_clamp import (
    require_checkpoint_contact_records,
)

log = logging.getLogger(__name__)


def _weights(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Include frozen affine coefficients, stored as buffers without optimizer slots."""
    weights = dict(module.named_parameters(remove_duplicate=False))
    for path, layer in module.named_modules(remove_duplicate=False):
        if isinstance(layer, NativeLayer) and not layer.trainable:
            weights.update(layer.named_buffers(prefix=path, recurse=False))
    return weights


def share_parameters(target: torch.nn.Module, source: torch.nn.Module) -> None:
    """Bind the registered weights of matching modules, preserving local state.

    Each parameter slot keeps its position in the target. Replacing a module
    instead would also replace its buffers, training mode and execution caches.
    """
    weights = _weights(source)
    local = _weights(target)
    if weights.keys() != local.keys():
        raise ValueError(
            "Shared modules require matching parameter names. "
            f"Unmatched slots: {sorted(weights.keys() ^ local.keys())}."
        )
    for name, value in weights.items():
        current = local[name]
        if (
            type(current) is not type(value)
            or current.shape != value.shape
            or current.dtype != value.dtype
            or current.requires_grad != value.requires_grad
        ):
            raise ValueError(
                f"Shared parameter {name!r} requires matching shape, "
                f"precision and trainability. Expected {tuple(value.shape)}, "
                f"{value.dtype}, requires_grad={value.requires_grad}, got "
                f"{tuple(current.shape)}, {current.dtype}, "
                f"requires_grad={current.requires_grad}."
            )
    for module in target.modules():
        if isinstance(module, Module):
            module._clear_inference_weights()
    for name, value in weights.items():
        path, _, slot = name.rpartition(".")
        setattr(target.get_submodule(path), slot, value)


def _shared_component(model: torch.nn.Module, name: str) -> tuple[str, Any]:
    """Resolve the component whose parameters participate in one link."""
    if name == "descriptor":
        return name, model.get_descriptor()
    if name.startswith("descriptor_hybrid_"):
        index = int(name.removeprefix("descriptor_hybrid_"))
        return "descriptor", model.get_descriptor().descrpt_list[index]
    if name in ("fitting_net", "long_range"):
        return name, get_atomic_model_attr(model, name)
    raise ValueError(f"Unknown shared component {name!r}.")


def _bind_group(
    models: torch.nn.ModuleDict,
    links: list[dict[str, Any]],
    probabilities: dict[str, float],
    protection: float,
    resume: bool,
) -> str | None:
    """Bind a group to its first task and return its component type on disk."""
    owner = links[0]
    key = owner["model_key"]
    kind, base = _shared_component(models[key], owner["shared_type"])
    if base is None:
        return None
    options = {} if kind == "descriptor" else {"protection": protection}
    scale = float(probabilities[key])
    for link in links[1:]:
        target = link["model_key"]
        level = int(link["shared_level"])
        target_kind, component = _shared_component(models[target], link["shared_type"])
        if target_kind != kind or level < int(owner["shared_level"]):
            raise ValueError(
                f"Incompatible sharing links for {key!r} and {target!r}: "
                "expected the same component and a nondecreasing sharing level."
            )
        if component is None:
            continue
        # Parameters belong to the first task even when it is unsampled.
        # Only full sharing contributes statistics. A group with no sampled
        # tasks averages its observations with equal weights.
        probability = float(probabilities[target])
        if scale:
            ratio = probability / scale
        elif probability and level == 0:
            ratio = None
            scale = probability
        else:
            ratio = 1.0
        component.share_params(base, level, model_prob=ratio, resume=resume, **options)
        log.info(
            "Shared parameters of %s.%s and %s.%s.",
            key,
            owner["shared_type"],
            target,
            link["shared_type"],
        )
    return type(base).__name__


def _checkpoint_branch(
    model: torch.nn.Module, params: dict[str, Any]
) -> dict[str, Any]:
    """Record the effective property statistics mode for programmatic inputs."""
    head = params.get("fitting_net")
    if isinstance(head, dict) and head.get("type") == "property":
        head = {
            **head,
            "distinguish_types": model.get_fitting_net().get_distinguish_types(),
        }
        return {**params, "fitting_net": head}
    return params


class ModelState(torch.nn.Module):
    """Registered model branches and their persistent checkpoint metadata."""

    def __init__(
        self,
        model: torch.nn.Module | dict[str, torch.nn.Module],
        model_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.register_load_state_dict_pre_hook(require_checkpoint_contact_records)
        self.shared_links: dict[str, Any] | None = None
        self.model_params = model_params if model_params is not None else {}
        self.train_infos: dict[str, Any] = {"lr": 0, "step": 0}
        self.multi_task = isinstance(model, dict)
        self.model = torch.nn.ModuleDict(
            model if self.multi_task else {"Default": model}
        )

    @property
    def branches(self) -> torch.nn.Module | dict[str, torch.nn.Module]:
        """Present model parameters with task names only for a named script.

        An unnamed model and a named task called ``Default`` share a wrapper
        path but have distinct parameter names in a moving-average record.
        """
        return dict(self.model.items()) if self.multi_task else self.model["Default"]

    def bind_calibration_parameters(self, shared_links: dict[str, Any]) -> None:
        """Bind learned feature maps before measuring task-local output scales.

        Each task samples its own systems. Descriptors that calibrate their
        outputs from the initialized network must evaluate those systems
        with the weights that will participate in training.
        """
        for group in shared_links.values():
            links = group["links"]
            if len(links) < 2 or not links[0]["shared_type"].startswith("descriptor"):
                continue
            owner, *targets = links
            _, base = _shared_component(
                self.model[owner["model_key"]], owner["shared_type"]
            )
            for link in targets:
                if link["shared_level"] != 0:
                    continue
                _, descriptor = _shared_component(
                    self.model[link["model_key"]], link["shared_type"]
                )
                for replica, source in zip(
                    descriptor.iter_leaf_descriptors(),
                    base.iter_leaf_descriptors(),
                    strict=True,
                ):
                    replica.bind_calibration_parameters(source)

    def share_params(
        self,
        shared_links: dict[str, Any],
        model_key_prob_map: dict[str, float],
        data_stat_protect: float = DEFAULT_STAT_PROTECT,
        resume: bool = False,
    ) -> None:
        """Share parameters between models following rules in shared_links.

        Parameters
        ----------
        shared_links : dict
            Sharing rules from ``preprocess_shared_params``.
        model_key_prob_map : dict
            Probability map for each model key (for fitting_net stat weighting).
        data_stat_protect : float
            Protection value for standard deviation computation.
        resume : bool
            Whether resuming from checkpoint.
        """
        # The expanded script retains the branch configurations but loses
        # the references that determine parameter identity and optimizer order.
        groups = {}
        for name, group in shared_links.items():
            links = group["links"]
            if len(links) < 2:
                continue
            component = _bind_group(
                self.model, links, model_key_prob_map, data_stat_protect, resume
            )
            if component is None:
                continue
            # The configuration only resolves references. The bound owner
            # supplies the type unless a checkpoint already records its name.
            recorded = group.get("type")
            groups[name] = {
                "type": recorded if isinstance(recorded, str) else component,
                "links": deepcopy(links),
            }
        self.shared_links = groups

    def set_extra_state(self, state: dict) -> None:
        self.model_params = state.get("model_params", {})
        self.train_infos = state.get("train_infos", {"lr": 0, "step": 0})

    def get_extra_state(self) -> dict:
        params = self.model_params
        if "model_dict" in params:
            branches = {
                key: _checkpoint_branch(self.model[key], branch)
                for key, branch in params["model_dict"].items()
            }
            params = {**params, "model_dict": branches}
        elif not self.multi_task:
            params = _checkpoint_branch(self.model["Default"], params)
        state = {"model_params": params, "train_infos": self.train_infos}
        if self.multi_task:
            state["shared_links"] = self.shared_links or {}
        return state
