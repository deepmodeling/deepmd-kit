# SPDX-License-Identifier: LGPL-3.0-or-later
"""Coordinate derivatives and the task loss within the distributed module."""

import json
from typing import (
    Any,
)

import torch

from deepmd.execution.graph import (
    forward_graph,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.model.batch_graph import (
    BatchGraph,
)
from deepmd.model.state import (
    ModelState,
)
from deepmd.train.data import (
    DEFAULT_TASK_KEY,
    TrainingTask,
)
from deepmd.train.graph import (
    forward_hessian_objective,
)


class ModelWrapper(ModelState):
    """Compute the objective of a registered branch without exporting its graph."""

    def __init__(
        self,
        tasks: dict[str, TrainingTask],
        model_params: dict[str, Any] | None = None,
        matmul_precision: MatmulPrecisionPolicy | None = None,
    ) -> None:
        models = {key: task.model for key, task in tasks.items()}
        # A single unnamed model uses unprefixed EMA keys and omits the
        # shared-link record. Named branches retain their checkpoint identity.
        named = "model_dict" in (model_params or {}) or list(tasks) != [
            DEFAULT_TASK_KEY
        ]
        super().__init__(models if named else models[DEFAULT_TASK_KEY], model_params)
        self.tasks = tasks
        self.matmul_precision = matmul_precision or MatmulPrecisionPolicy(
            enable_tf32=False
        )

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
        task_key: str = DEFAULT_TASK_KEY,
        spin: torch.Tensor | None = None,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        grid: torch.Tensor | None = None,
        n_node: torch.Tensor | None = None,
        prepared_batch: BatchGraph | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
        task = self.tasks[task_key]
        model, objective = task.model, task.loss
        executor, request = task.executor, task.request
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
            "prepared_batch": prepared_batch,
            "training_plan": task.training_plan,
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
            else:
                prediction = forward_graph(
                    model, **input_dict, request=request, executor=executor
                )
            if spin is not None:
                prediction["spin"] = spin
            loss, metrics = objective(cur_lr, atype.shape[-1], prediction, label)
        # Only the loss participates in DDP's traversal of the backward graph.
        metrics = {
            key: value.detach() if torch.is_tensor(value) else value
            for key, value in metrics.items()
        }
        masks = None
        if not self.training:
            masks = {
                key: prediction[key]
                for key in ("mask", "mask_mag")
                if key in prediction
            }
        return loss, metrics, masks
