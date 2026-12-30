# SPDX-License-Identifier: LGPL-3.0-or-later
"""Coordinate derivatives and the task loss within the distributed module."""

import json
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.loss.loss import (
    Loss,
)
from deepmd.dpmodel.train import (
    DEFAULT_TASK_KEY,
    ValidationMetricAccumulator,
)
from deepmd.pt_expt.execution.model import (
    ModelExecutor,
    forward_eager,
)
from deepmd.pt_expt.model.state import (
    ModelState,
)
from deepmd.pt_expt.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.pt_expt.train.graph import (
    forward_hessian_objective,
)


class ModelWrapper(ModelState):
    """Compute the objective of a registered branch without exporting its graph."""

    def __init__(
        self,
        model: torch.nn.Module | dict[str, torch.nn.Module],
        loss: Loss | dict[str, Loss],
        model_params: dict[str, Any] | None = None,
        matmul_precision: MatmulPrecisionPolicy | None = None,
    ) -> None:
        super().__init__(model, model_params)
        self.loss = loss if isinstance(loss, dict) else {"Default": loss}
        self.requests = {
            k: getattr(o, "required_outputs", None) for k, o in self.loss.items()
        }
        self.matmul_precision = matmul_precision or MatmulPrecisionPolicy(
            enable_tf32=False
        )
        self.executors: dict[str, ModelExecutor] = {}

    def record_observed_types(self, observed: dict[str, list[str] | None]) -> None:
        """Keep the live model definitions and checkpoint metadata in agreement.

        Zero output bias does not imply an absent species. Only an explicit
        declaration, a statistics result or a restart record identifies the
        observed elements. Virtual spin sites are internal to the backbone.
        """
        params = self.get_extra_state()["model_params"]
        branches = params.get("model_dict", {DEFAULT_TASK_KEY: params})
        for key, branch in branches.items():
            info = branch.get("info", {})
            names = info.get("observed_type")
            if names is None:
                names = observed.get(key)
            if names is None:
                continue
            model = self.model[key]
            physical = set(model.get_type_map())
            elements = [name for name in names if name in physical]
            info = {**info, "observed_type": elements}
            branches[key] = {**branch, "info": info}
            model.model_def_script = json.dumps(branches[key])
        self.model_params = params if self.multi_task else branches[DEFAULT_TASK_KEY]

    def forward(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        *,
        label: dict[str, torch.Tensor | bool],
        cur_lr: float | torch.Tensor,
        task_key: str = "Default",
        spin: torch.Tensor | None = None,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        grid: torch.Tensor | None = None,
        n_node: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor | None]:
        model = self.model[task_key]
        objective = self.loss[task_key]
        executor = self.executors.get(task_key)
        request = self.requests[task_key]
        # Geometry leaves belong to the model evaluation. The batch remains
        # detached so that FSDP can reshard after the force-loss backward.
        input_dict = {
            "coord": coord,
            "atype": atype,
            "box": box,
            "do_atomic_virial": do_atomic_virial,
            "fparam": fparam,
            "aparam": aparam,
            "charge_spin": charge_spin,
            "n_node": n_node,
        }
        if model.has_spin():
            input_dict["spin"] = spin
        if grid is not None:
            input_dict["grid"] = grid
        method = getattr(objective, "hessian_method", None)
        precision = (
            self.matmul_precision.projected(method)
            if method is not None
            else self.matmul_precision.applied(training=model.training)
        )
        with precision:
            if method is not None:
                prediction = forward_hessian_objective(
                    model,
                    input_dict,
                    label,
                    objective.hvp,
                    executor=executor,
                    request=request,
                )
            elif executor is not None:
                prediction = executor(**input_dict, request=request)
            else:
                prediction = forward_eager(model, **input_dict, request=request)
            if spin is not None:
                prediction["spin"] = spin
            loss, metrics = objective(cur_lr, atype.shape[-1], prediction, label)
        # Only the loss participates in DDP's traversal of the backward graph.
        metrics = {
            key: value.detach() if torch.is_tensor(value) else value
            for key, value in metrics.items()
        }
        mask = None
        if not self.training:
            mask = (
                prediction.get("mask")
                if "rmse_h" in metrics
                else ValidationMetricAccumulator.magnetic_mask(metrics, prediction)
            )
        return loss, metrics, mask
