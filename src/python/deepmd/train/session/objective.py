# SPDX-License-Identifier: LGPL-3.0-or-later
"""Coordinate derivatives and the task loss within the distributed module."""

from __future__ import (
    annotations,
)

from copy import (
    deepcopy,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)

import torch

from deepmd import (
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.config.task_names import (
    DEFAULT_TASK_KEY,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
    validation_policy,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.loss.supervision.definition import (
    LossInputs,
)
from deepmd.train.loss.supervision.reduction import (
    BatchMetrics,
    NonFiniteLoss,
    label_frames,
)
from deepmd.train.session.tasks import (
    failing_frame,
)

if TYPE_CHECKING:
    from deepmd.execution.binding.evaluator import (
        Evaluator,
    )
    from deepmd.execution.geometry.batch import (
        BatchGraph,
        PreparedGraph,
    )
    from deepmd.train.session.tasks import (
        TrainingTask,
    )


def bind_objective(
    task: TrainingTask,
    device: torch.device,
    *,
    training: bool,
    compile: bool,
) -> Evaluator:
    """Bind all physical outputs that can receive supervision in this schedule."""
    objective = task.loss
    requested = objective.required_outputs
    if requested is None:
        requested = set(task.model.output_specs) - set(task.model.responses)
    outputs = tuple(
        sorted(
            requested.difference({"mask", "mask_mag"} - task.model.output_specs.keys())
        )
    )
    hvp = objective.hvp if objective.hessian_method is not None else None
    request = execution.Request(
        outputs=outputs,
        parameter_gradients=outputs if training else (),
        hvp_method=hvp.method if hvp is not None else "exact",
        step=hvp.displacement
        if hvp is not None and hvp.method == "finite_difference"
        else None,
    )
    with validation_policy(task.validation_policy):
        return execution.bind(
            task.model,
            request,
            execution.Target(device, geometry_dtype=get_xp_precision(torch, "default")),
            graph_method=getattr(task.model, "neighbor_graph_method", "dense"),
            compile=compile,
            frame_layout=task.frame_layout(training=training),
        )


def training_frames(
    model: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    *,
    spin: torch.Tensor | None = None,
    box: torch.Tensor | None = None,
    fparam: torch.Tensor | None = None,
    aparam: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
    grid: torch.Tensor | None = None,
    n_node: torch.Tensor | None = None,
) -> AtomicFrames:
    """Align one training batch for both graph preparation and evaluation."""
    conditions = {}
    if spin is not None:
        conditions["spin"] = spin.reshape(*atype.shape, 3)
    if aparam is not None:
        conditions["aparam"] = aparam.reshape(*atype.shape, model.get_dim_aparam())
    if grid is not None:
        conditions["grid"] = grid.reshape(atype.shape[0], -1, 3)
    if fparam is not None:
        conditions["fparam"] = fparam
    if charge_spin is not None:
        conditions["charge_spin"] = charge_spin
    return AtomicFrames(
        coord.detach().reshape(*atype.shape, 3),
        atype,
        pbc=box is not None,
        cell=box.detach().reshape(-1, 3, 3) if box is not None else None,
        conditions=conditions,
        slot_offsets=torch.cat((n_node.new_zeros(1), n_node.cumsum(0)))
        if n_node is not None
        else None,
    )


def predict(
    evaluate: Evaluator,
    frames: AtomicFrames,
    *,
    probe: torch.Tensor | None = None,
    prepared_batch: PreparedGraph | None = None,
    geometries: list[BatchGraph] | None = None,
    mat_draws: tuple[torch.Tensor | None, ...] | None = None,
) -> LossInputs:
    """Align execution results to the objective's supervised atom and frame axes."""
    types = frames.atom_types
    if probe is not None:
        rows = torch.nonzero(types.reshape(-1) >= 0, as_tuple=True)[0]
        compact = probe.reshape(types.numel(), 3, probe.shape[-1])[rows].to(
            frames.positions.dtype
        )
    result = evaluate(
        frames,
        hvp_probe=compact if probe is not None else None,
        prepared_batch=prepared_batch,
        mat_draws=mat_draws,
        geometries=geometries,
    )
    prediction = LossInputs(result, types)
    if (name := evaluate.responses.hessian) is not None:
        matrix = result[name]
        if isinstance(matrix, tuple) or matrix.shape[-1] != 3 * types.shape[1]:
            # Hessian labels retain both original slot axes, including holes.
            components = (types >= 0).repeat_interleave(3, dim=1)
            valid = components[:, :, None] & components[:, None, :]
            values = torch.cat([block.flatten() for block in matrix])
            prediction[name] = values.new_zeros(valid.shape).masked_scatter(
                valid, values
            )
    if probe is not None:
        products = result["hvp"]
        expanded = products.new_zeros((types.numel(), 3, probe.shape[-1]))
        prediction["hvp"] = expanded.index_copy(0, rows, products).reshape_as(probe)
    if frames.slot_offsets is not None:
        prediction["n_node"] = frames.slot_offsets.diff()
    if evaluate.responses.force_mag is not None:
        prediction["mask_mag"] = result.valid(evaluate.responses.force_mag)
    if (spin := frames.conditions.get("spin")) is not None:
        prediction["spin"] = spin.values
    # Only sites participating in the selected task enter its objective.
    # The physical coordinate response can also be nonzero on other sites.
    for name in result:
        mask = result.contributions(name)
        if mask is not None:
            prediction["mask"] = mask
            break
        spec = result.specs[name]
        if name not in evaluate.model.responses and spec.row_axis == 0:
            prediction["mask"] = result.valid(name)
            break
    else:
        real = types >= 0
        prediction["mask"] = evaluate.model.atomic_model._exclude_atoms(
            real, types.clamp_min(0)
        )
    return prediction


@torch.no_grad()
def _nonfinite_frame(
    task: TrainingTask,
    learning_rate: float | torch.Tensor,
    frames: AtomicFrames,
    prediction: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor | bool],
) -> int | None:
    """Isolate an invalid frame with the objective's own observation masks.

    A loss can depend on several reference columns, site exclusions or both
    axes of a matrix. Bisecting the eligible frames reuses those exact rules
    without rerunning the model, reading more data or advancing any streams.
    An overflow confined to the batch reduction has no individual culprit.
    """
    rows = torch.arange(
        frames.nframes, dtype=torch.int64, device=frames.atom_types.device
    )
    eligible = label_frames(labels)

    def fails(start: int, stop: int) -> bool:
        selected = eligible & (rows >= start) & (rows < stop)
        value, _ = task.loss(
            learning_rate,
            frames.atom_types.shape[-1],
            prediction,
            {**labels, "frame_mask": selected},
        )
        return not torch.isfinite(value)

    return failing_frame(frames.nframes, fails)


class TrainingObjective(TaskModels):
    """Evaluate a task and retain the positions supervised by each prediction."""

    def __init__(
        self,
        tasks: dict[str, TrainingTask],
        model_params: dict[str, Any] | None = None,
        matmul_precision: MatmulPrecisionPolicy | None = None,
        train_infos: dict[str, Any] | None = None,
    ) -> None:
        models = {key: task.model for key, task in tasks.items()}
        # A single unnamed model uses unprefixed EMA keys and omits the
        # shared-link record. Named branches retain their checkpoint identity.
        named = "model_dict" in (model_params or {}) or list(tasks) != [
            DEFAULT_TASK_KEY
        ]
        super().__init__(models if named else models[DEFAULT_TASK_KEY], model_params)
        self.tasks = tasks
        self.train_infos = deepcopy(train_infos) if train_infos is not None else {}
        self.matmul_precision = matmul_precision or MatmulPrecisionPolicy(
            enable_tf32=False, device=default_device(), eval_precision="highest"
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
        mat_draws: tuple[torch.Tensor | None, ...] | None = None,
        charge_spin: torch.Tensor | None = None,
        grid: torch.Tensor | None = None,
        n_node: torch.Tensor | None = None,
        prepared_batch: PreparedGraph | None = None,
        geometries: list[BatchGraph] | None = None,
        collect_metrics: Literal["step", "totals"] | None = None,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor],
        BatchMetrics | None,
        dict[str, torch.Tensor | bool],
    ]:
        task = self.tasks[task_key]
        model, objective = task.model, task.loss
        evaluate = (
            task.training_evaluator if self.training else task.validation_evaluator
        )
        if evaluate is None:
            evaluate = bind_objective(
                task,
                coord.device,
                training=self.training,
                compile=not self.training and task.validation_policy.compiled_infer,
            )
            if self.training:
                task.training_evaluator = evaluate
            else:
                task.validation_evaluator = evaluate
        frames = training_frames(
            model,
            coord,
            atype,
            spin=spin,
            box=box,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            grid=grid,
            n_node=n_node,
        )
        if evaluate.responses.hvp is not None:
            probe = label["hvp_probe"]
            if probe.shape != (*atype.shape, 3, objective.hvp.num_probes):
                raise ValueError("loss.hvp expects one (3, num_probes) tensor per atom")
        else:
            probe = None
        if evaluate.responses.hessian is not None and "hessian" not in label:
            raise ValueError("Full Hessian training requires a hessian label")
        method = objective.hessian_method
        precision = (
            self.matmul_precision.projected(method)
            if method is not None
            else self.matmul_precision.applied(training=model.training)
        )
        with precision:
            prediction = predict(
                evaluate,
                frames,
                probe=probe,
                prepared_batch=prepared_batch,
                mat_draws=mat_draws,
                geometries=geometries,
            )
            supervised_positions: dict[str, torch.Tensor | bool] = {}
            report = (
                BatchMetrics(
                    atype,
                    n_node,
                    per_step=collect_metrics == "step",
                    selection=getattr(label, "selection", None)
                    if not self.training
                    else None,
                )
                if collect_metrics is not None
                else None
            )
            try:
                loss, metrics = objective(
                    cur_lr,
                    atype.shape[-1],
                    prediction,
                    label,
                    supervised_positions=supervised_positions
                    if self.training
                    else None,
                    report=report,
                )
            except NonFiniteLoss as error:
                row = _nonfinite_frame(task, cur_lr, frames, prediction, label)
                location = task.frame_location(
                    getattr(label, "selection", None), row, training=self.training
                )
                raise RuntimeError(f"{error}. {location}.") from error
        metrics = {
            key: value.detach() if torch.is_tensor(value) else value
            for key, value in metrics.items()
        }
        return loss, metrics, report, supervised_positions
