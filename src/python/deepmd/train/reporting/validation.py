# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full-dataset validation with the live task and its optional EMA weights."""

from __future__ import (
    annotations,
)

from contextlib import (
    nullcontext,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
import torch.distributed as dist

from deepmd.data.sampling import (
    test_chunk_atoms,
)
from deepmd.data.sources import (
    iter_test_systems,
)
from deepmd.evaluation.metrics import (
    ENERGY_FULL_VALIDATION_PROFILE,
    SPIN_FULL_VALIDATION_PROFILE,
    energy_outputs,
    resolve_full_validation_start_step,
)
from deepmd.evaluation.reduction import (
    label_frames,
)
from deepmd.execution.graph import (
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
from deepmd.train.loss.ener import (
    EnergyLoss,
    weighted_energy,
)
from deepmd.train.progress.storage import (
    get_ema_validation_log_path,
)
from deepmd.train.reporting.selection import (
    BEST_CKPT_PREFIX,
    EMA_BEST_CKPT_PREFIX,
    FullValidator,
    ValidationStage,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )
    from pathlib import (
        Path,
    )

    import numpy as np

    from deepmd.execution.runtime.precision import (
        MatmulPrecisionPolicy,
    )
    from deepmd.train.objective import (
        ModelWrapper,
    )
    from deepmd.train.tasks import (
        TrainingTask,
    )
    from deepmd.train.update.distributed import (
        ShardingPolicy,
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
    ) -> None:
        self.validation_data = task.validation_data
        self.model = task.model
        self.matmul_precision = matmul_precision
        self.executor = task.executor
        self.model_ema = model_ema
        self.auto_batch_size = AutoBatchSize(silent=True, device=env.DEVICE)
        self.profile = (
            SPIN_FULL_VALIDATION_PROFILE
            if task.model.has_spin()
            else ENERGY_FULL_VALIDATION_PROFILE
        )
        self.fdim = task.model.get_dim_fparam()
        self.adim = task.model.get_dim_aparam()
        self.symm_virial = task.loss.symm_virial
        self.enable_atom_ener_coeff = task.loss.enable_atom_ener_coeff

    def __iter__(self) -> Iterator[dict[str, tuple[float, float]]]:
        """Yield each bounded batch and restore live weights before serialization."""
        was_training = self.model.training
        self.model.eval()
        try:
            with (
                self.matmul_precision.applied(training=False),
                self.model_ema.apply_shadow(self.model)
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
        self, data_system: Any
    ) -> Iterator[dict[str, tuple[float, float]]]:
        """Respect both the reader work budget and the current device capacity."""
        budget = min(test_chunk_atoms(), self.auto_batch_size.current_batch_size)
        for batch in data_system.iter_test(chunk_atoms=budget):
            yield self._evaluate_test_data(batch, has_pbc=data_system.pbc)

    def _evaluate_test_data(
        self, test_data: dict[str, Any], *, has_pbc: bool
    ) -> dict[str, tuple[float, float]]:
        """Select only quantities with a valid reference in this reader batch."""
        nframes, natoms = test_data["type"].shape
        request = energy_outputs(
            test_data, has_pbc=has_pbc, has_spin=self.profile.needs_spin
        )
        if self.enable_atom_ener_coeff and "energy" in request:
            request.remove("energy")
            request.update(("atom_energy", "mask"))
        if not request:
            return {}

        # The reader groups frames by condition availability. A missing
        # optional condition selects the model default, including for spin.
        inputs = {}
        if has_pbc:
            inputs["box"] = test_data["box"].reshape(nframes, 3, 3)
        if self.fdim and test_data.get("find_fparam"):
            inputs["fparam"] = test_data["fparam"].reshape(nframes, self.fdim)
        if self.adim:
            inputs["aparam"] = test_data["aparam"].reshape(nframes, natoms, self.adim)
        if test_data.get("find_charge_spin") and self.model.has_chg_spin_ebd():
            inputs["charge_spin"] = test_data["charge_spin"].reshape(nframes, 2)
        if self.profile.needs_spin:
            inputs["spin"] = test_data["spin"].reshape(nframes, natoms, 3)
        prediction = self._predict_outputs(
            request=frozenset(request),
            coord=test_data["coord"].reshape(nframes, natoms, 3),
            atype=test_data["type"],
            **inputs,
        )
        if "atom_energy" in request:
            prediction["energy"] = weighted_energy(
                prediction,
                test_data["atom_ener_coeff"],
                natoms,
                frames=label_frames(test_data, "energy"),
            )
        return self.profile.compute_system_metrics(
            prediction, test_data, natoms, has_pbc, symm_virial=self.symm_virial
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

        def predict_batch(
            positions: np.ndarray, types: np.ndarray, **batch: np.ndarray
        ) -> dict[str, np.ndarray]:
            # Force and virial evaluation differentiates the energy internally.
            output = forward_graph(
                self.model,
                torch.as_tensor(
                    positions, dtype=GLOBAL_PT_FLOAT_PRECISION, device=env.DEVICE
                ),
                torch.as_tensor(types, dtype=torch.long, device=env.DEVICE),
                request=request,
                executor=self.executor,
                **{name: to_torch_tensor(value) for name, value in batch.items()},
            )
            return {key: output[key].detach().cpu().numpy() for key in request}

        return self.auto_batch_size.execute_all(
            predict_batch, nframes, natoms, coord, atype, **conditions
        )


def build_full_validators(
    *,
    validating_params: dict[str, Any],
    wrapper: ModelWrapper,
    num_steps: int,
    rank: int,
    restart_training: bool,
    checkpoint_dir: Path,
    model_ema: ModelEMA | None = None,
    sharding: ShardingPolicy | None = None,
) -> tuple[FullValidator | None, FullValidator | None]:
    """Bind both validation flows to the same model and execution resources."""
    live = validating_params.get("full_validation", False)
    ema = model_ema is not None and validating_params.get("ema_full_validation", False)
    if not (live or ema):
        return None, None
    start_step = resolve_full_validation_start_step(
        validating_params.get("full_val_start", 0.5), num_steps
    )
    if start_step is None or start_step > num_steps:
        return None, None
    if wrapper.multi_task:
        raise ValueError(
            "validating.full_validation only supports single-task energy "
            "training. Multi-task training is not supported."
        )
    if sharding is not None and sharding.shards_parameters:
        raise ValueError(
            "validating.full_validation only supports single-task energy "
            "training with training.zero_stage < 2."
        )
    (task,) = wrapper.tasks.values()
    if not isinstance(task.loss, EnergyLoss):
        raise ValueError(
            "validating.full_validation only supports single-task energy "
            "or spin-energy training."
        )
    if task.validation_data is None:
        raise ValueError(
            "validating.full_validation requires `training.validation_data` "
            "to be configured."
        )
    distributed = dist.is_available() and dist.is_initialized()
    log_file = validating_params.get("full_val_file", "val.log")

    def make(*, averaged: bool) -> FullValidator:
        batches = _ValidationBatches(
            task, wrapper.matmul_precision, model_ema if averaged else None
        )
        return FullValidator(
            batches=batches,
            profile=batches.profile,
            symm_virial=batches.symm_virial,
            validating_params=validating_params,
            state_store=model_ema.validation_state if averaged else wrapper.train_infos,
            num_steps=num_steps,
            start_step=start_step,
            rank=rank,
            restart_training=restart_training,
            checkpoint_dir=checkpoint_dir,
            full_val_file=get_ema_validation_log_path(log_file)
            if averaged
            else log_file,
            best_checkpoint_prefix=(
                EMA_BEST_CKPT_PREFIX if averaged else BEST_CKPT_PREFIX
            ),
            emit_best_save_log=not averaged,
            stage=_DistributedStage if distributed else ValidationStage,
            collective_checkpoint=(
                distributed and sharding is not None and sharding.enabled
            ),
        )

    return (
        make(averaged=False) if live else None,
        make(averaged=True) if ema else None,
    )
