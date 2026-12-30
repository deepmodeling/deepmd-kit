# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import (
    annotations,
)

from contextlib import (
    contextmanager,
    nullcontext,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
import torch.distributed as dist

from deepmd.dpmodel.train.validation import (
    BEST_CKPT_PREFIX,
    FullValidatorBase,
    ValidationStage,
)
from deepmd.dpmodel.train.validation import (
    build_full_validators as build_validation_flows,
)
from deepmd.evaluation.metrics import (
    ENERGY_FULL_VALIDATION_PROFILE,
    SPIN_FULL_VALIDATION_PROFILE,
    FullValidationMetricProfile,
)
from deepmd.pt_expt.infer.auto_batch_size import (
    AutoBatchSize,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.runtime.env import (
    GLOBAL_PT_FLOAT_PRECISION,
)
from deepmd.pt_expt.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.pt_expt.runtime.tensor import (
    to_torch_tensor,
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

    from deepmd.dpmodel.train import (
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


class FullValidator(FullValidatorBase):
    """Run full validation using live or temporarily substituted Torch weights."""

    column_width = 10
    column_gap = " "

    def __init__(
        self,
        *,
        validating_params: dict[str, Any],
        validation_data: Any,
        model: torch.nn.Module,
        state_store: dict[str, Any],
        num_steps: int,
        rank: int,
        restart_training: bool,
        loss: Any = None,
        sharding: ShardingPolicy | None = None,
        checkpoint_dir: Path | None = None,
        full_val_file: str | Path | None = None,
        best_checkpoint_prefix: str = BEST_CKPT_PREFIX,
        best_checkpoint_suffix: str = ".pt",
        emit_best_save_log: bool = True,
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
        if dist.is_available() and dist.is_initialized():
            self.stage = _DistributedStage
            self.collective_checkpoint = sharding is not None and sharding.enabled
        super().__init__(
            validating_params=validating_params,
            state_store=state_store,
            num_steps=num_steps,
            rank=rank,
            restart_training=restart_training,
            loss=loss,
            checkpoint_dir=checkpoint_dir,
            full_val_file=full_val_file,
            best_checkpoint_prefix=best_checkpoint_prefix,
            best_checkpoint_suffix=best_checkpoint_suffix,
            emit_best_save_log=emit_best_save_log,
            profile=select_metric_profile(model),
        )

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        """Restore the training mode and the live weights before serialization."""
        was_training = self.model.training
        self.model.eval()
        try:
            with (
                self.matmul_precision.applied(training=False),
                self.model_eval_context(),
            ):
                yield
        finally:
            self.model.train(was_training)
            if torch.cuda.is_available():
                # Release validation workspace before assembling a checkpoint.
                torch.cuda.empty_cache()

    def evaluate_all_systems(self) -> dict[str, float]:
        """Release idle training workspace before validation batches."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return super().evaluate_all_systems()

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
                requires_grad=True,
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

    def make(*, ema: bool, **kwargs: Any) -> FullValidator:
        return FullValidator(
            validation_data=validation_data,
            model=model,
            executor=executor,
            loss=loss,
            num_steps=num_steps,
            rank=rank,
            sharding=sharding,
            restart_training=restart_training,
            checkpoint_dir=checkpoint_dir,
            matmul_precision=matmul_precision,
            model_eval_context=(lambda: model_ema.apply_shadow(model)) if ema else None,
            emit_best_save_log=not ema,
            **kwargs,
        )

    return build_validation_flows(
        validating_params=validating_params,
        num_steps=num_steps,
        state_store=state_store,
        ema_state_store=model_ema.validation_state if model_ema is not None else None,
        ensure_supported=ensure_supported,
        make_validator=make,
    )
