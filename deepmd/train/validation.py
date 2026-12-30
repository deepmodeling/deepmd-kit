# SPDX-License-Identifier: LGPL-3.0-or-later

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

from deepmd.data.group import (
    iter_data_sources,
)
from deepmd.data.sampling import (
    test_chunk_atoms,
)
from deepmd.dpmodel.loss.ener import (
    weighted_energy,
)
from deepmd.evaluation.metrics import (
    ENERGY_FULL_VALIDATION_PROFILE,
    SPIN_FULL_VALIDATION_PROFILE,
    FullValidationMetricProfile,
    resolve_full_validation_start_step,
)
from deepmd.evaluation.reduction import (
    has_labels,
    label_frames,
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
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.execution.runtime.tensor import (
    to_torch_tensor,
)
from deepmd.train.ema_paths import (
    get_ema_validation_log_path,
)
from deepmd.train.selection import (
    BEST_CKPT_PREFIX,
    EMA_BEST_CKPT_PREFIX,
    FullValidator,
    ValidationStage,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )
    from pathlib import (
        Path,
    )

    import numpy as np

    from deepmd.train import (
        ShardingPolicy,
    )


class _DistributedStage(ValidationStage):
    """Broadcast chief-only decisions and agree on collective failures."""

    def synchronize(self, error: str | None) -> str | None:
        if self.collective:
            errors: list[str | None] = [None] * dist.get_world_size()
            dist.all_gather_object(errors, error)
            return next((message for message in errors if message is not None), None)
        payload: list[Any] = [error, self.records, self.path]
        dist.broadcast_object_list(payload, src=0)
        error, self.records, self.path = payload
        return error


def select_metric_profile(model: torch.nn.Module) -> FullValidationMetricProfile:
    """Select the metric profile for a model based on its spin capability."""
    has_spin = getattr(model, "has_spin", False)
    if callable(has_spin):
        has_spin = has_spin()
    return SPIN_FULL_VALIDATION_PROFILE if has_spin else ENERGY_FULL_VALIDATION_PROFILE


class _ValidationBatches:
    """Evaluate a fresh pass over the validation data with live or EMA weights."""

    def __init__(
        self,
        *,
        validation_data: Any,
        model: torch.nn.Module,
        loss: Any,
        model_eval_context: Callable[[], Any] | None = None,
        matmul_precision: MatmulPrecisionPolicy | None = None,
        executor: Callable[..., Any] | None = None,
    ) -> None:
        self.validation_data = validation_data
        self.model = model
        self.matmul_precision = (
            matmul_precision
            if matmul_precision is not None
            else MatmulPrecisionPolicy(enable_tf32=False)
        )
        self.executor = executor if executor is not None else model
        self.model_eval_context = model_eval_context or nullcontext
        self.auto_batch_size = AutoBatchSize(silent=True)
        self.profile = select_metric_profile(model)
        self.symm_virial = getattr(loss, "symm_virial", False)
        self.enable_atom_ener_coeff = getattr(loss, "enable_atom_ener_coeff", False)

    def __iter__(self) -> Iterator[dict[str, tuple[float, float]]]:
        """Yield each bounded batch and restore live weights before serialization."""
        was_training = self.model.training
        self.model.eval()
        try:
            with (
                self.matmul_precision.applied(training=False),
                self.model_eval_context(),
            ):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                for system in self._iter_validation_data_systems():
                    yield from self._evaluate_system(system)
        finally:
            self.model.train(was_training)
            if torch.cuda.is_available():
                # Release validation workspace before assembling a checkpoint.
                torch.cuda.empty_cache()

    def _iter_validation_data_systems(self) -> Iterator[Any]:
        """Visit each underlying system in a composite validation dataset."""
        for source in iter_data_sources(self.validation_data):
            systems = getattr(source, "data_systems", None)
            if systems is not None:
                yield from systems
            elif hasattr(source, "iter_test"):
                yield source
            else:
                raise TypeError(
                    f"Unsupported full validation data source: {type(source)!r}."
                )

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
        natoms = int(test_data["type"].shape[1])
        nframes = int(test_data["coord"].shape[0])
        spin_inputs = {"spin": test_data["spin"]} if self.profile.needs_spin else {}
        energy_frames = label_frames(test_data, "energy")
        weighted = self.enable_atom_ener_coeff and bool(has_labels(energy_frames))
        virial = has_pbc and bool(has_labels(label_frames(test_data, "virial")))
        prediction = self._predict_outputs(
            coord=test_data["coord"].reshape(nframes, -1),
            atom_types=test_data["type"],
            box=test_data["box"] if has_pbc else None,
            fparam=test_data["fparam"]
            if self.model.get_dim_fparam() and test_data.get("find_fparam")
            else None,
            aparam=test_data["aparam"] if self.model.get_dim_aparam() else None,
            charge_spin=test_data["charge_spin"].reshape(nframes, 2)
            if test_data.get("find_charge_spin") and self.model.has_chg_spin_ebd()
            else None,
            include_atom_energy=weighted,
            include_virial=virial,
            natoms=natoms,
            nframes=nframes,
            **spin_inputs,
        )
        if weighted:
            prediction["energy"] = weighted_energy(
                prediction, test_data["atom_ener_coeff"], natoms, frames=energy_frames
            )
        return self.profile.compute_system_metrics(
            prediction, test_data, natoms, has_pbc, symm_virial=self.symm_virial
        )

    def _prediction_widths(
        self, natoms: int, *, include_atom_energy: bool, include_virial: bool
    ) -> dict[str, int]:
        """Select per-frame fields before transferring predictions to the host."""
        widths = {"force": natoms * 3}
        if include_atom_energy:
            widths.update(atom_energy=natoms, mask=natoms)
        else:
            widths["energy"] = 1
        if self.profile.needs_spin:
            widths.update(force_mag=natoms * 3, mask_mag=natoms)
        if include_virial:
            widths["virial"] = 9
        return widths

    def _predict_outputs(
        self,
        *,
        coord: np.ndarray,
        atom_types: np.ndarray,
        box: np.ndarray | None,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        spin: np.ndarray | None = None,
        include_atom_energy: bool = False,
        include_virial: bool,
        natoms: int,
        nframes: int,
    ) -> dict[str, np.ndarray]:
        """Collect frame outputs or the atomic contributions for weighted energy."""
        widths = self._prediction_widths(
            natoms,
            include_atom_energy=include_atom_energy,
            include_virial=include_virial,
        )

        def predict_batch(
            coord_batch: np.ndarray,
            atom_types_batch: np.ndarray,
            box_batch: np.ndarray | None,
            fparam_batch: np.ndarray | None,
            aparam_batch: np.ndarray | None,
            charge_spin_batch: np.ndarray | None,
            spin_batch: np.ndarray | None,
        ) -> dict[str, np.ndarray]:
            coord_input = torch.tensor(
                coord_batch.reshape(-1, natoms, 3),
                dtype=GLOBAL_PT_FLOAT_PRECISION,
                device=env.DEVICE,
            )
            type_input = torch.as_tensor(
                atom_types_batch, dtype=torch.long, device=env.DEVICE
            )
            box_input = (
                torch.as_tensor(
                    box_batch.reshape(-1, 3, 3),
                    dtype=GLOBAL_PT_FLOAT_PRECISION,
                    device=env.DEVICE,
                )
                if box_batch is not None
                else None
            )
            fparam_input = (
                to_torch_tensor(fparam_batch.reshape(-1, self.model.get_dim_fparam()))
                if fparam_batch is not None
                else None
            )
            aparam_input = (
                to_torch_tensor(
                    aparam_batch.reshape(-1, natoms, self.model.get_dim_aparam())
                )
                if aparam_batch is not None
                else None
            )
            optional_inputs = {}
            if charge_spin_batch is not None:
                optional_inputs["charge_spin"] = to_torch_tensor(
                    charge_spin_batch.reshape(-1, 2)
                )
            if spin_batch is not None:
                optional_inputs["spin"] = torch.tensor(
                    spin_batch.reshape(-1, natoms, 3),
                    dtype=GLOBAL_PT_FLOAT_PRECISION,
                    device=env.DEVICE,
                )

            # Force and virial evaluation differentiates the energy internally.
            batch_output = self.executor(
                coord_input,
                type_input,
                box=box_input,
                fparam=fparam_input,
                aparam=aparam_input,
                **optional_inputs,
            )
            if isinstance(batch_output, tuple):
                batch_output = batch_output[0]

            if include_atom_energy and "mask" not in batch_output:
                batch_output["mask"] = type_input >= 0
            if include_virial and "virial" not in batch_output:
                raise KeyError(
                    "Full validation requested virial metrics, but model "
                    "output does not contain `virial`."
                )
            return {
                key: batch_output[key].detach().cpu().numpy().reshape(-1, width)
                for key, width in widths.items()
            }

        return self.auto_batch_size.execute_all(
            predict_batch,
            nframes,
            natoms,
            coord,
            atom_types,
            box,
            fparam,
            aparam,
            charge_spin,
            spin,
        )


def build_full_validators(
    *,
    validating_params: dict[str, Any],
    validation_data: Any,
    model: torch.nn.Module,
    state_store: dict[str, Any],
    num_steps: int,
    rank: int,
    restart_training: bool,
    checkpoint_dir: Path,
    ensure_supported: Callable[[], None],
    loss: Any = None,
    model_ema: Any | None = None,
    executor: Callable[..., Any] | None = None,
    sharding: ShardingPolicy | None = None,
    matmul_precision: MatmulPrecisionPolicy | None = None,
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
    ensure_supported()
    distributed = dist.is_available() and dist.is_initialized()
    log_file = validating_params.get("full_val_file", "val.log")

    def make(*, averaged: bool) -> FullValidator:
        batches = _ValidationBatches(
            validation_data=validation_data,
            model=model,
            executor=executor,
            loss=loss,
            matmul_precision=matmul_precision,
            model_eval_context=(
                (lambda: model_ema.apply_shadow(model)) if averaged else None
            ),
        )
        return FullValidator(
            batches=batches,
            profile=batches.profile,
            symm_virial=batches.symm_virial,
            validating_params=validating_params,
            state_store=model_ema.validation_state if averaged else state_store,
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
