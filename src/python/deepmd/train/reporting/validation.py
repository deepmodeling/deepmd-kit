# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full-dataset validation with the live task and its optional EMA weights."""

from __future__ import (
    annotations,
)

import math
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
import torch.distributed as dist

from deepmd import (
    execution,
)
from deepmd.config.training import (
    DEFAULT_FULL_VAL_START,
    full_validation_modes,
    resolve_full_validation_start_step,
    validate_full_validation_task,
)
from deepmd.data.fields import (
    ATOM_ENER_COEFF,
    ENERGY_LABELS,
    MAGNETIC_FORCE_LABEL,
)
from deepmd.data.sampling import (
    test_chunk_atoms,
)
from deepmd.device import (
    to_torch_tensor,
)
from deepmd.dpmodel.charge_state import (
    validate_charge_states,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.batch_size import (
    AutoBatchSize,
)
from deepmd.execution.runtime.env import (
    GLOBAL_PT_FLOAT_PRECISION,
)
from deepmd.metrics.errors import (
    energy_outputs,
    observed_frames,
)
from deepmd.structures import (
    AtomicFrames,
)
from deepmd.train.loss.ener import (
    EnergyLoss,
    weighted_energy,
)
from deepmd.train.progress.storage import (
    BEST_CKPT_PREFIX,
    EMA_BEST_CKPT_PREFIX,
    ema_path,
)
from deepmd.train.reporting.metrics import (
    metric_failure,
)
from deepmd.train.reporting.selection import (
    FullValidator,
    ValidationStage,
)
from deepmd.train.tasks import (
    failing_frame,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import numpy as np

    from deepmd.data.sources import (
        TestSystem,
    )
    from deepmd.execution.runtime.precision import (
        MatmulPrecisionPolicy,
    )
    from deepmd.metrics.reduction import (
        MetricTotal,
    )
    from deepmd.train.objective import (
        TrainingObjective,
    )
    from deepmd.train.tasks import (
        TrainingTask,
    )
    from deepmd.train.update.ema import (
        ModelEMA,
    )


class _DistributedStage(ValidationStage):
    """Broadcast the chief's proposed ranking or evaluation failure."""

    def synchronize(self, error: str | None) -> str | None:
        payload: list[Any] = [error, self.records, self.path]
        dist.broadcast_object_list(payload, src=0, device=env.DEVICE)
        error, self.records, self.path = payload
        return error


@dataclass(frozen=True)
class _Window:
    """One bounded set of reference rows and the corresponding model inputs."""

    reference: dict[str, Any]
    request: frozenset[str]
    inputs: dict[str, np.ndarray]
    has_pbc: bool


class _ValidationBatches:
    """Bind reference columns and prepare inputs once for every set of weights."""

    def __init__(
        self, task: TrainingTask, matmul_precision: MatmulPrecisionPolicy
    ) -> None:
        self.validation_data = task.validation_data
        self.auto_batch_size = AutoBatchSize(silent=True, device=env.DEVICE)
        self.model = task.model
        self.check_preset = task.check_preset
        self.matmul_precision = matmul_precision
        self.conditions = [field for field in task.conditions if field.key != "grid"]
        self.needs_spin = task.loss.validation_profile.needs_spin
        self.enable_atom_ener_coeff = task.loss.enable_atom_ener_coeff
        # Full reports observe labels independently of their loss prefactors.
        self.requirements = [*self.conditions, *ENERGY_LABELS]
        if self.needs_spin and self.model.has_spin():
            self.requirements.append(MAGNETIC_FORCE_LABEL)
        if self.enable_atom_ener_coeff:
            self.requirements.append(ATOM_ENER_COEFF)

    def __iter__(self) -> Iterator[_Window]:
        """Keep only one host window live across the independent predictions."""
        was_training = self.model.training
        self.model.eval()
        try:
            with self.matmul_precision.applied(training=False):
                for system in self.validation_data.data_systems:
                    yield from self._windows(system)
        finally:
            self.model.train(was_training)

    def _windows(self, system: TestSystem) -> Iterator[_Window]:
        data = system.for_evaluation(self.requirements)
        budget = min(test_chunk_atoms(), self.auto_batch_size.current_batch_size)
        for batch in data.iter_test(chunk_atoms=budget):
            request = energy_outputs(batch, has_pbc=data.pbc, has_spin=self.needs_spin)
            if request:
                yield self._prepare(batch, frozenset(request), data.pbc)

    def _prepare(
        self, test_data: dict[str, Any], request: frozenset[str], has_pbc: bool
    ) -> _Window:
        nframes, natoms = test_data["type"].shape
        if self.check_preset is not None:
            self.check_preset(test_data["type"])

        # The reader groups frames by condition availability. A missing
        # optional condition selects the model default, including for spin.
        inputs = {
            "coord": test_data["coord"].reshape(nframes, natoms, 3),
            "atype": test_data["type"],
        }
        if self.enable_atom_ener_coeff and "energy" in request:
            inputs["atom_ener_coeff"] = test_data["atom_ener_coeff"].reshape(
                nframes, natoms
            )
        if has_pbc:
            inputs["box"] = test_data["box"].reshape(nframes, 3, 3)
        for field in self.conditions:
            if not field.must and not test_data.get(f"find_{field.key}"):
                continue
            values = test_data[field.key]
            if field.key == "charge_spin":
                inputs[field.key] = validate_charge_states(values, nframes=nframes)
            else:
                axes = (nframes, natoms) if field.atomic else (nframes,)
                inputs[field.key] = values.reshape(*axes, field.ndof)
        return _Window(test_data, request, inputs, has_pbc)


class _ValidationModel:
    """Own the execution resources for one live or averaged model."""

    def __init__(
        self,
        task: TrainingTask,
        model_ema: ModelEMA | None,
        included_types: set[int] | None,
        auto_batch_size: AutoBatchSize,
    ) -> None:
        self.task = task
        self.model = task.model
        self.compile_validation = task.compile_validation
        self._evaluators = {}
        if model_ema is not None:
            self.model = model_ema.model_for_validation(task.model)
        self.auto_batch_size = auto_batch_size
        self.profile = task.loss.validation_profile
        self.included_types = included_types
        self.symm_virial = task.loss.symm_virial

    def compare(self, window: _Window) -> dict[str, MetricTotal]:
        prediction = self._predict_outputs(request=window.request, **window.inputs)

        def compare(reference: dict[str, Any]) -> dict[str, MetricTotal]:
            return self.profile.compute_system_metrics(
                prediction,
                reference,
                window.has_pbc,
                symm_virial=self.symm_virial,
                energy_counts=prediction.get("energy_counts"),
            )

        reference = window.reference
        totals = compare(reference)
        for name, metric in totals.items():
            if not metric.weight or math.isfinite(metric.total):
                continue
            eligible = observed_frames(reference)

            def fails(start: int, stop: int) -> bool:
                selected = eligible.copy()
                selected[:start] = False
                selected[stop:] = False
                item = compare({**reference, "frame_mask": selected}).get(name)
                return item is not None and not math.isfinite(item.total)

            row = failing_frame(len(eligible), fails)
            location = self.task.frame_location(
                getattr(reference, "selection", None), row, training=False
            )
            field = next(
                family.observable
                for family in self.profile.families
                if name in (family.mae_key, family.rmse_key)
            )
            raise metric_failure(
                name,
                metric.total,
                phase="full validation",
                location=f"{location}, {field}",
                symm_virial=self.symm_virial,
            )
        return totals

    def _predict_outputs(
        self,
        *,
        request: frozenset[str],
        coord: np.ndarray,
        atype: np.ndarray,
        **conditions: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Apply the task executor and transfer only the requested observations."""
        nframes, natoms = atype.shape

        fields = request.difference(("mask", "mask_mag"))
        count_included = "energy" in request and self.included_types is not None
        if "atom_ener_coeff" in conditions:
            fields = fields.difference(("energy",)).union(("atom_energy",))
        if fields not in self._evaluators:
            self._evaluators[fields] = execution.bind(
                self.model,
                execution.Request(tuple(sorted(fields))),
                execution.Target(env.DEVICE),
                graph_method=getattr(self.model, "neighbor_graph_method", "dense"),
                compile=self.compile_validation,
            )
        evaluate = self._evaluators[fields]

        def predict_batch(
            positions: np.ndarray,
            types: np.ndarray,
            atom_ener_coeff: np.ndarray | None = None,
            **batch: np.ndarray,
        ) -> dict[str, np.ndarray]:
            cell = batch.pop("box", None)
            frames = AtomicFrames(
                torch.as_tensor(
                    positions, dtype=GLOBAL_PT_FLOAT_PRECISION, device=env.DEVICE
                ),
                torch.as_tensor(types, dtype=torch.long, device=env.DEVICE),
                pbc=cell is not None,
                cell=to_torch_tensor(cell) if cell is not None else None,
                conditions={
                    name: to_torch_tensor(value) for name, value in batch.items()
                },
            )
            result = evaluate(frames)
            output = dict(result)
            if "atom_energy" in fields:
                output["mask"] = result.valid("atom_energy")
            elif count_included:
                output["mask"] = result.contributions("energy")
            if "force_mag" in fields:
                output["mask_mag"] = result.valid("force_mag")
            # Sum on the execution device. Only the frame energies and,
            # for restricted heads, their denominators cross to the host.
            predicted = {key: output[key].detach() for key in request if key in output}
            if atom_ener_coeff is not None:
                predicted["energy"] = weighted_energy(
                    output, to_torch_tensor(atom_ener_coeff), natoms
                ).detach()
            if count_included:
                mask = output["mask"].reshape(types.shape)
                predicted["energy_counts"] = mask.sum(dim=1)
            return {key: value.cpu().numpy() for key, value in predicted.items()}

        return self.auto_batch_size.execute_all(
            predict_batch, nframes, natoms, coord, atype, **conditions
        )


def full_validation_schedule(
    validating_params: dict[str, Any], num_steps: int, *, enable_ema: bool
) -> tuple[int, Path | None, Path | None]:
    """Resolve the first validation step and both output paths before calibration."""
    live, ema = full_validation_modes(validating_params, enable_ema=enable_ema)
    start = resolve_full_validation_start_step(
        validating_params.get("full_val_start", DEFAULT_FULL_VAL_START), num_steps
    )
    if start > num_steps:
        return start, None, None
    path = Path(validating_params.get("full_val_file", "val.log"))
    return start, path if live else None, ema_path(path) if ema else None


def build_full_validators(
    *,
    validating_params: dict[str, Any],
    wrapper: TrainingObjective,
    num_steps: int,
    rank: int,
    restart_training: bool,
    checkpoint_dir: Path,
    model_ema: ModelEMA | None = None,
) -> tuple[FullValidator | None, FullValidator | None]:
    """Bind both validation flows to the same model and execution resources."""
    start_step, live, ema = full_validation_schedule(
        validating_params, num_steps, enable_ema=model_ema is not None
    )
    if live is None and ema is None:
        return None, None
    validate_full_validation_task(multi_task=wrapper.multi_task)
    (task,) = wrapper.tasks.values()
    if not isinstance(task.loss, EnergyLoss):
        raise ValueError(
            "Full validation only supports single-task energy or spin-energy training."
        )
    if task.validation_data is None:
        raise ValueError(
            "Full validation requires `training.validation_data` to be configured."
        )
    distributed = dist.is_available() and dist.is_initialized()
    sources = tuple(system.source_name for system in task.validation_data.data_systems)
    included_types = task.model.atomic_model.contributing_types()
    report = task.loss.validation_profile.report(
        str(validating_params.get("validation_metric", "E:MAE")),
        symm_virial=task.loss.symm_virial,
    )
    save_best = bool(validating_params.get("save_best", True))
    ranking_id = report.ranking_id(
        sources,
        snapshot=task.validation_snapshot if save_best else None,
        energy_coefficients=task.loss.enable_atom_ener_coeff,
        included_types=included_types,
        amp_infer=validating_params.get("amp_infer", False),
        matmul_precision=wrapper.matmul_precision.eval_precision,
    )
    validation_freq = int(validating_params.get("validation_freq", 5000))
    max_best_ckpt = int(validating_params.get("max_best_ckpt", 1))

    batches = _ValidationBatches(task, wrapper.matmul_precision)

    def make(log_file: Path, *, averaged: bool) -> FullValidator:
        model = _ValidationModel(
            task,
            model_ema if averaged and rank == 0 else None,
            included_types,
            batches.auto_batch_size,
        )
        return FullValidator(
            batches=batches,
            compare=model.compare,
            report=report,
            ranking_id=ranking_id,
            validation_freq=validation_freq,
            save_best=save_best,
            max_best_ckpt=max_best_ckpt,
            state_store=model_ema.validation_state if averaged else wrapper.train_infos,
            num_steps=num_steps,
            start_step=start_step,
            rank=rank,
            restart_training=restart_training,
            checkpoint_dir=checkpoint_dir,
            full_val_file=log_file,
            best_checkpoint_prefix=(
                EMA_BEST_CKPT_PREFIX if averaged else BEST_CKPT_PREFIX
            ),
            emit_best_save_log=not averaged,
            stage=_DistributedStage if distributed else ValidationStage,
        )

    return (
        make(live, averaged=False) if live is not None else None,
        make(ema, averaged=True) if ema is not None else None,
    )
