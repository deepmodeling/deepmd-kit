# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full-dataset validation with the live task and its optional EMA weights."""

from __future__ import (
    annotations,
)

from contextlib import (
    nullcontext,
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
from deepmd.data.sources import (
    iter_test_systems,
)
from deepmd.dpmodel.charge_state import (
    validate_charge_states,
)
from deepmd.execution.programs.graph import (
    forward_graph,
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
from deepmd.execution.runtime.tensor import (
    to_torch_tensor,
)
from deepmd.metrics.errors import (
    energy_outputs,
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
from deepmd.train.reporting.selection import (
    FullValidator,
    ValidationStage,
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
    """Broadcast chief-only decisions and agree on collective failures."""

    def synchronize(self, error: str | None) -> str | None:
        if self.collective:
            errors: list[str | None] = [None] * dist.get_world_size()
            dist.all_gather_object(errors, error)
            return next((message for message in errors if message is not None), None)
        payload: list[Any] = [error, self.records, self.path]
        dist.broadcast_object_list(payload, src=0, device=env.DEVICE)
        error, self.records, self.path = payload
        return error


class _ValidationBatches:
    """Evaluate a fresh pass over the validation data with live or EMA weights."""

    def __init__(
        self,
        task: TrainingTask,
        matmul_precision: MatmulPrecisionPolicy,
        model_ema: ModelEMA | None,
        *,
        included_types: set[int] | None,
    ) -> None:
        self.validation_data = task.validation_data
        self.model = task.model
        self.check_preset = task.check_preset
        self.matmul_precision = matmul_precision
        self.executor = task.executor
        self.model_ema = model_ema
        self.auto_batch_size = AutoBatchSize(silent=True, device=env.DEVICE)
        self.profile = task.loss.validation_profile
        self.included_types = included_types
        self.conditions = [field for field in task.conditions if field.key != "grid"]
        self.symm_virial = task.loss.symm_virial
        self.enable_atom_ener_coeff = task.loss.enable_atom_ener_coeff
        # Full reports observe labels independently of their loss prefactors.
        self.requirements = [*self.conditions, *ENERGY_LABELS]
        if self.profile.needs_spin and self.model.has_spin():
            self.requirements.append(MAGNETIC_FORCE_LABEL)
        if self.enable_atom_ener_coeff:
            self.requirements.append(ATOM_ENER_COEFF)

    def __iter__(self) -> Iterator[dict[str, MetricTotal]]:
        """Yield each bounded batch and restore live weights before serialization."""
        was_training = self.model.training
        self.model.eval()
        try:
            with (
                self.matmul_precision.applied(training=False),
                self.model_ema.apply_shadow()
                if self.model_ema is not None
                else nullcontext(),
            ):
                if env.DEVICE.type == "cuda":
                    torch.cuda.empty_cache()
                for system, _ in iter_test_systems(self.validation_data):
                    yield from self._evaluate_system(system)
        finally:
            self.model.train(was_training)
            if env.DEVICE.type == "cuda":
                # Release validation workspace before assembling a checkpoint.
                torch.cuda.empty_cache()

    def _evaluate_system(
        self, data_system: TestSystem
    ) -> Iterator[dict[str, MetricTotal]]:
        """Respect both the reader work budget and the current device capacity."""
        budget = min(test_chunk_atoms(), self.auto_batch_size.current_batch_size)
        data = data_system.for_evaluation(self.requirements)
        for batch in data.iter_test(chunk_atoms=budget):
            yield self._evaluate_test_data(batch, has_pbc=data.pbc)

    def _evaluate_test_data(
        self, test_data: dict[str, Any], *, has_pbc: bool
    ) -> dict[str, MetricTotal]:
        """Select only quantities with a valid reference in this reader batch."""
        nframes, natoms = test_data["type"].shape
        request = energy_outputs(
            test_data, has_pbc=has_pbc, has_spin=self.profile.needs_spin
        )
        if not request:
            return {}
        if self.check_preset is not None:
            self.check_preset(test_data["type"])

        # The reader groups frames by condition availability. A missing
        # optional condition selects the model default, including for spin.
        inputs = {}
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
        prediction = self._predict_outputs(
            request=frozenset(request),
            coord=test_data["coord"].reshape(nframes, natoms, 3),
            atype=test_data["type"],
            **inputs,
        )
        return self.profile.compute_system_metrics(
            prediction,
            test_data,
            has_pbc,
            symm_virial=self.symm_virial,
            energy_counts=prediction.get("energy_counts"),
        )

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

        fields = request
        count_included = "energy" in request and self.included_types is not None
        if "atom_ener_coeff" in conditions:
            fields = request.difference(("energy",)).union(("atom_energy", "mask"))
        elif count_included:
            fields = request.union(("mask",))

        def predict_batch(
            positions: np.ndarray,
            types: np.ndarray,
            atom_ener_coeff: np.ndarray | None = None,
            **batch: np.ndarray,
        ) -> dict[str, np.ndarray]:
            # Force and virial evaluation differentiates the energy internally.
            output = forward_graph(
                self.model,
                torch.as_tensor(
                    positions, dtype=GLOBAL_PT_FLOAT_PRECISION, device=env.DEVICE
                ),
                torch.as_tensor(types, dtype=torch.long, device=env.DEVICE),
                request=fields,
                executor=self.executor,
                **{name: to_torch_tensor(value) for name, value in batch.items()},
            )
            # Sum on the execution device. Only the frame energies and,
            # for restricted heads, their denominators cross to the host.
            predicted = {key: output[key].detach() for key in request if key in fields}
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
    shard_optimizer: bool = False,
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
    sources = tuple(name for _, name in iter_test_systems(task.validation_data))
    included_types = task.model.atomic_model.contributing_types()
    report = task.loss.validation_profile.report(
        str(validating_params.get("validation_metric", "E:MAE")),
        symm_virial=task.loss.symm_virial,
    )
    ranking_id = report.ranking_id(
        sources,
        energy_coefficients=task.loss.enable_atom_ener_coeff,
        included_types=included_types,
    )
    validation_freq = int(validating_params.get("validation_freq", 5000))
    save_best = bool(validating_params.get("save_best", True))
    max_best_ckpt = int(validating_params.get("max_best_ckpt", 1))

    def make(log_file: Path, *, averaged: bool) -> FullValidator:
        batches = _ValidationBatches(
            task,
            wrapper.matmul_precision,
            model_ema if averaged else None,
            included_types=included_types,
        )
        return FullValidator(
            batches=batches,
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
            collective_checkpoint=shard_optimizer and not averaged,
        )

    return (
        make(live, averaged=False) if live is not None else None,
        make(ema, averaged=True) if ema is not None else None,
    )
