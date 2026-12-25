# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from collections.abc import (
    Generator,
)
from contextlib import (
    contextmanager,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.utils.multi_task import (
    apply_shared_links,
)
from deepmd.pt_expt.model.graph_lower import (
    requested_outputs,
    select_outputs,
)
from deepmd.pt_expt.train.graph import (
    forward_hvp,
)
from deepmd.pt_expt.train.utils import (
    MatmulPrecisionPolicy,
)
from deepmd.pt_expt.utils.contact_clamp import (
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


class ModelWrapper(torch.nn.Module):
    """Model wrapper that bundles model(s) and loss(es).

    Supports both single-task and multi-task training.

    Parameters
    ----------
    model : torch.nn.Module or dict
        Single model or dict of models keyed by task name.
    loss : torch.nn.Module or dict or None
        Single loss or dict of losses keyed by task name.
    model_params : dict, optional
        Model parameters to store as extra state.
    matmul_precision : MatmulPrecisionPolicy, optional
        The fp32 matmul precision each forward mode runs at. Defaults to full
        precision for training, which leaves a wrapper built outside a trainer
        (to hold pre-trained weights, say) at the conservative setting.
    """

    def __init__(
        self,
        model: torch.nn.Module | dict,
        loss: torch.nn.Module | dict | None = None,
        model_params: dict[str, Any] | None = None,
        matmul_precision: MatmulPrecisionPolicy | None = None,
    ) -> None:
        super().__init__()
        self.register_load_state_dict_pre_hook(require_checkpoint_contact_records)
        self.model_params = model_params if model_params is not None else {}
        self.matmul_precision = (
            matmul_precision
            if matmul_precision is not None
            else MatmulPrecisionPolicy(enable_tf32=False)
        )
        self.train_infos: dict[str, Any] = {
            "lr": 0,
            "step": 0,
        }
        self.multi_task = False
        self.model = torch.nn.ModuleDict()
        # Model
        if isinstance(model, torch.nn.Module):
            self.model["Default"] = model
        elif isinstance(model, dict):
            self.multi_task = True
            for task_key in model:
                assert isinstance(model[task_key], torch.nn.Module), (
                    f"{task_key} in model_dict is not a torch.nn.Module!"
                )
                self.model[task_key] = model[task_key]
        # Loss — dpmodel losses are not nn.Module, so store in a plain dict.
        self.loss: dict[str, Any] | None = None
        if loss is not None:
            if isinstance(loss, dict):
                self.loss = dict(loss)
            else:
                self.loss = {"Default": loss}
        self.inference_only = self.loss is None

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

    def forward(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        spin: torch.Tensor | None = None,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        cur_lr: float | torch.Tensor | None = None,
        label: dict[str, torch.Tensor] | None = None,
        task_key: str | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        n_node: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None, dict | None]:
        if not self.multi_task:
            task_key = "Default"
        else:
            assert task_key is not None, (
                f"Multitask model must specify the inference task! "
                f"Supported tasks are {list(self.model.keys())}."
            )
        # The forces are derivatives with respect to the coordinates. They are
        # marked here rather than on the batch: a parameter-sharding wrapper
        # ties its resharding to the backward of every input of this module
        # that requires gradients, and the engine may run that backward before
        # the nodes of the force graph, which still read the parameters.
        input_dict = {
            "coord": coord.requires_grad_(True),
            "atype": atype,
            "box": box,
            "do_atomic_virial": do_atomic_virial,
            "fparam": fparam,
            "aparam": aparam,
            "charge_spin": charge_spin,
            "n_node": n_node,
        }
        # ``spin`` (native or virtual-atom magnetic moment) is only accepted
        # by spin-capable model forward()s; mirrors
        # ``deepmd.pt.train.wrapper.ModelWrapper.forward``'s ``has_spin`` gate
        # so non-spin models (whose forward() has no ``spin`` parameter) are
        # never called with an unexpected keyword argument.
        if self.model[task_key].has_spin():
            input_dict["spin"] = spin

        # The module flag distinguishes a training step from the evaluation the
        # trainer interleaves with it, which is exactly the split the precision
        # policy is defined over. A compiled model is traced inside this block
        # on its first call, so its kernels are selected at the same precision
        # they later run at.
        objective = (
            self.loss[task_key] if self.loss is not None and label is not None else None
        )
        hvp = getattr(objective, "hvp", None)
        precision = (
            self.matmul_precision.projected(hvp.method)
            if hvp is not None
            else self.matmul_precision.applied(training=self.training)
        )
        with precision:
            if self.inference_only:
                with self._frozen_parameter_context():
                    model_pred = self._forward_without_loss(task_key, input_dict)
                return model_pred, None, None

            if hvp is None:
                model_pred = self._forward_without_loss(task_key, input_dict)
            else:
                with torch.enable_grad():
                    model_pred = forward_hvp(
                        self.model[task_key], input_dict, label["hvp_probe"], hvp
                    )
            if label is None:
                return model_pred, None, None

            # DDP follows the tensors returned by the wrapper. Exposing a
            # dormant output would make its unused parameters appear active.
            if self.training:
                model_pred = select_outputs(model_pred, requested_outputs())

            # The width a rectangular batch pads its frames to. A ragged batch
            # has none, so this is its whole atom count and the loss reads each
            # frame's own from ``model_pred["n_node"]``; terms that cannot
            # express themselves per frame refuse such a batch instead.
            natoms = atype.shape[-1]
            prediction = model_pred if spin is None else {**model_pred, "spin": spin}
            loss, more_loss = objective(cur_lr, natoms, prediction, label)
            return model_pred, loss, more_loss

    @contextmanager
    def _frozen_parameter_context(self) -> Generator[None, None, None]:
        """
        Freeze model parameters during pure inference.

        Inference still differentiates model outputs with respect to
        coordinates for force and virial evaluation. Parameter gradients are not
        needed in that path, so disabling them keeps the autograd graph smaller
        without changing coordinate derivatives.
        """
        params = tuple(self.parameters())
        requires_grad = tuple(param.requires_grad for param in params)
        if not any(requires_grad):
            yield
            return
        for param in params:
            param.requires_grad_(False)
        try:
            yield
        finally:
            for param, flag in zip(params, requires_grad, strict=True):
                param.requires_grad_(flag)

    def _forward_without_loss(
        self,
        task_key: str,
        input_dict: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        """Return model predictions without constructing a loss.

        ``n_node`` marks a batch whose frames are concatenated rather than
        padded to a common atom count. Its node axis is already the one the
        graph lower works on, so it takes the entry that skips the padding
        round trip; ``forward`` accepts only the rectangular shape.
        """
        model = self.model[task_key]
        if input_dict.get("n_node") is None:
            return model(**{k: v for k, v in input_dict.items() if k != "n_node"})
        return model.forward_ragged(**input_dict)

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
        return {"model_params": params, "train_infos": self.train_infos}
