# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model ownership, parameter sharing and checkpoint state."""

import logging
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.sharing import (
    apply_shared_links,
    sanitize_shared_links,
)
from deepmd.pt_expt.neighbor.contact_clamp import (
    require_checkpoint_contact_records,
)

log = logging.getLogger(__name__)


def _share_descriptor(
    link_model: torch.nn.Module,
    link_type: str,
    link_class: Any,
    base_class: Any,
    shared_level: int,
    model_prob: float,
    *,
    resume: bool,
) -> None:
    del link_model, link_type
    link_class.share_params(
        base_class,
        shared_level,
        model_prob=model_prob,
        resume=resume,
    )


def _share_fitting(
    link_class: Any,
    base_class: Any,
    shared_level: int,
    model_prob: float,
    *,
    protection: float,
    resume: bool,
) -> None:
    link_class.share_params(
        base_class,
        shared_level,
        model_prob=model_prob,
        protection=protection,
        resume=resume,
    )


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

    def share_params(
        self,
        shared_links: dict[str, Any],
        model_key_prob_map: dict,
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
        self.shared_links = sanitize_shared_links(
            {key: info for key, info in shared_links.items() if len(info["links"]) > 1}
        )
        apply_shared_links(
            self.model,
            shared_links,
            share_descriptor=_share_descriptor,
            share_fitting=_share_fitting,
            model_key_prob_map=model_key_prob_map,
            data_stat_protect=data_stat_protect,
            resume=resume,
            logger=log,
        )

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
