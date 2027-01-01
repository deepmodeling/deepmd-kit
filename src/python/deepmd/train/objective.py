# SPDX-License-Identifier: LGPL-3.0-or-later
"""Coordinate derivatives and the task loss within the distributed module."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)

import torch

from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.programs.graph import (
    finite_difference_hvp,
    forward_graph,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.options import (
    DEFAULT_TASK_KEY,
)
from deepmd.train.loss.reduction import (
    BatchMetrics,
)

if TYPE_CHECKING:
    from deepmd.config.loss import (
        HVPConfig,
    )
    from deepmd.execution.geometry.batch import (
        BatchGraph,
    )
    from deepmd.execution.programs.executor import (
        ModelExecutor,
    )
    from deepmd.execution.programs.training import (
        TrainingPlan,
    )
    from deepmd.train.tasks import (
        TrainingTask,
    )


@torch.enable_grad()
def forward_hessian_objective(
    model: torch.nn.Module,
    inputs: dict[str, Any],
    labels: dict[str, torch.Tensor],
    config: HVPConfig | None,
    *,
    executor: ModelExecutor | None = None,
    request: frozenset[str] | None = None,
    training_plan: TrainingPlan | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate the center targets and either a full Hessian or its projections."""
    if request is None and training_plan is not None:
        request = training_plan.request
    if config is None:
        if "hessian" not in labels:
            raise ValueError("Full Hessian training requires a hessian label")
        return forward_graph(
            model,
            executor=executor,
            request=request,
            training_plan=training_plan,
            compute_hessian=True,
            **inputs,
        )

    probes = labels["hvp_probe"]
    if inputs.get("do_atomic_virial", False):
        raise ValueError("HVP training supports frame virials only")
    tensors = {**inputs, "executor": executor, "training_plan": training_plan}
    coord = tensors.pop("coord").detach()
    if probes.shape != (*inputs["atype"].shape, 3, config.num_probes):
        raise ValueError("loss.hvp expects one (3, num_probes) tensor per atom")
    if config.method == "exact":
        return forward_graph(model, coord, probes=probes, request=request, **tensors)

    assert config.displacement is not None
    return finite_difference_hvp(
        model,
        coord,
        probes=probes,
        displacement=config.displacement,
        request=request,
        **tensors,
    )


class TrainingObjective(ModelState):
    """Evaluate a task and retain the positions supervised by each prediction."""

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
            enable_tf32=False, device=env.DEVICE, eval_precision="highest"
        )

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
        collect_metrics: Literal["step", "totals"] | None = None,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor],
        BatchMetrics | None,
        dict[str, torch.Tensor | bool],
    ]:
        task = self.tasks[task_key]
        model, objective = task.model, task.loss
        executor, request = task.executor, objective.required_outputs
        atomic_virial = do_atomic_virial or (
            request is not None and "atom_virial" in request
        )
        # Geometry leaves belong to the evaluation. The input batch stays detached.
        input_dict = {
            "coord": coord,
            "atype": atype,
            "box": box,
            "do_atomic_virial": atomic_virial,
            "fparam": fparam,
            "aparam": aparam,
            "charge_spin": charge_spin,
            "n_node": n_node,
            "prepared_batch": prepared_batch,
        }
        if model.has_spin():
            input_dict["spin"] = spin
        if grid is not None:
            input_dict["grid"] = grid
        method = objective.hessian_method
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
                    training_plan=task.training_plan,
                )
            else:
                prediction = forward_graph(
                    model,
                    **input_dict,
                    request=request,
                    executor=executor,
                    training_plan=task.training_plan,
                )
            if spin is not None:
                # Custom objectives receive the input moments alongside the
                # predicted magnetic forces and their site mask.
                prediction["spin"] = spin
            supervised_positions: dict[str, torch.Tensor | bool] = {}
            report = (
                BatchMetrics(atype, n_node, per_step=collect_metrics == "step")
                if collect_metrics is not None
                else None
            )
            loss, metrics = objective(
                cur_lr,
                atype.shape[-1],
                prediction,
                label,
                supervised_positions=supervised_positions if self.training else None,
                report=report,
            )
        metrics = {
            key: value.detach() if torch.is_tensor(value) else value
            for key, value in metrics.items()
        }
        return loss, metrics, report, supervised_positions
