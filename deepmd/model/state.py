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

from deepmd.dpmodel.sharing import (
    get_atomic_model_attr,
)
from deepmd.execution.neighbor.contact_clamp import (
    require_checkpoint_contact_records,
)

log = logging.getLogger(__name__)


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
    base_prob = float(probabilities[key])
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
        # An unsampled owner still supplies the parameters. Without its own
        # sampling scale, the target contributes statistics at unit weight.
        ratio = float(probabilities[target]) / base_prob if base_prob else 1.0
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

    def share_params(
        self,
        shared_links: dict[str, Any],
        model_key_prob_map: dict[str, float],
        data_stat_protect: float = 1e-2,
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
