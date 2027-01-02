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

import numpy as np
import torch
import torch.distributed as dist

from deepmd import (
    execution,
)
from deepmd.atomistic.charge_state import (
    validate_charge_states,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.atomistic.virial import (
    stress_from_virial,
    symmetric_part,
)
from deepmd.data.reading.fields import (
    ATOM_ENER_COEFF,
)
from deepmd.data.reading.windows import (
    test_chunk_atoms,
)
from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.execution.runtime.batching import (
    AutoBatchSize,
)
from deepmd.execution.runtime.precision import (
    validation_policy,
)
from deepmd.metrics.errors import (
    compute_error_stat,
)
from deepmd.metrics.reduction import (
    WeightedMetrics,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from deepmd.train.loss.potential.energy import (
    EnergyLoss,
    weighted_energy,
)
from deepmd.train.loss.potential.spin import (
    EnergySpinLoss,
)
from deepmd.train.loss.supervision.reduction import (
    has_labels,
    label_frames,
)
from deepmd.train.options.validation import (
    DEFAULT_FULL_VAL_START,
    ENERGY_FULL_VALIDATION_PROFILE,
    SPIN_FULL_VALIDATION_PROFILE,
    FullValidationMetricProfile,
    full_validation_modes,
    resolve_full_validation_start_step,
    validate_full_validation_task,
)
from deepmd.train.progress.storage import (
    BEST_CKPT_PREFIX,
    EMA_BEST_CKPT_PREFIX,
    ema_path,
)
from deepmd.train.reporting.metrics import (
    MetricResults,
    check_sampled_metrics,
    metric_failure,
)
from deepmd.train.reporting.selection import (
    FullValidator,
    ValidationStage,
    validation_ranking_id,
)
from deepmd.train.reporting.validation_log import (
    validation_report,
)
from deepmd.train.sampling.delivery.fields import (
    ENERGY_LABELS,
    MAGNETIC_FORCE_LABEL,
)
from deepmd.train.session.tasks import (
    failing_frame,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
    )

    from deepmd.execution.runtime.precision import (
        MatmulPrecisionPolicy,
    )
    from deepmd.metrics.reduction import (
        MetricTotal,
    )
    from deepmd.train.sampling.delivery.batch import (
        Batch,
    )
    from deepmd.train.sampling.plan.sources import (
        TestSystem,
    )
    from deepmd.train.session.ema import (
        ModelEMA,
    )
    from deepmd.train.session.objective import (
        TrainingObjective,
    )
    from deepmd.train.session.tasks import (
        TrainingTask,
    )


def observed_frames(data: Mapping[str, Any], *labels: str) -> np.ndarray:
    """Select valid frames carrying all requested optional observations."""
    return np.broadcast_to(label_frames(data, *labels), (len(data["type"]),))


def energy_outputs(
    labels: Mapping[str, Any], *, has_pbc: bool, has_spin: bool
) -> set[str]:
    """Select the energy outputs with observed labels in this batch."""
    fields = {
        key for key in ("energy", "force") if has_labels(label_frames(labels, key))
    }
    if has_spin and has_labels(label_frames(labels, "force_mag")):
        fields.update(("force_mag", "mask_mag"))
    if has_pbc and has_labels(label_frames(labels, "virial")):
        fields.add("virial")
    return fields


def compute_system_metrics(
    profile: FullValidationMetricProfile,
    prediction: Mapping[str, np.ndarray],
    test_data: Mapping[str, Any],
    has_pbc: bool,
    *,
    symm_virial: bool = False,
) -> dict[str, MetricTotal]:
    """Accumulate full validation errors with independent component counts.

    Energies use the contributing sites of the configured energy sum.
    Virials use all real atoms, as do the spatial force components.
    Nonfinite sums retain their metric identity for frame diagnostics.
    """
    real = test_data["type"] >= 0
    nframes, natoms = real.shape
    counts = real.sum(axis=1)
    errors: dict[str, MetricTotal] = {}
    families = {family.observable: family for family in profile.families}

    def record(
        name: str,
        pred: np.ndarray,
        ref: np.ndarray,
        selected: np.ndarray,
        divisor: np.ndarray | None = None,
    ) -> None:
        stat = compute_error_stat(pred, ref, selected=selected, divisor=divisor)
        if stat.weight:
            family = families[name]
            errors.update(stat.totals(family.mae_key, family.rmse_key))

    selected = observed_frames(test_data, "energy")
    if selected.any():
        record(
            "energy_per_atom",
            prediction["energy"].reshape(nframes),
            test_data["energy"].reshape(nframes),
            selected,
            prediction.get("energy_counts", counts),
        )

    selected = observed_frames(test_data, "force")
    if selected.any():
        record(
            "force",
            prediction["force"].reshape(nframes, natoms, 3),
            test_data["force"].reshape(nframes, natoms, 3),
            real & selected[:, None],
        )

    selected = observed_frames(test_data, "force_mag")
    if profile.needs_spin and selected.any():
        if (
            prediction.get("force_mag") is None
            or prediction.get("mask_mag") is None
            or test_data.get("force_mag") is None
        ):
            raise RuntimeError(
                "Spin magnetic force metrics require magnetic force arrays and mask."
            )
        magnetic = prediction["mask_mag"].reshape(real.shape).astype(bool, copy=False)
        record(
            "force_magnetic",
            prediction["force_mag"].reshape(nframes, natoms, 3),
            test_data["force_mag"].reshape(nframes, natoms, 3),
            real & magnetic & selected[:, None],
        )

    selected = observed_frames(test_data, "virial")
    if has_pbc and selected.any():
        pred = np.asarray(prediction["virial"], dtype=np.float64).reshape(nframes, 3, 3)
        ref = np.asarray(test_data["virial"], dtype=np.float64).reshape(nframes, 3, 3)
        if symm_virial:
            pred, ref = symmetric_part(pred), symmetric_part(ref)
        record("virial_per_atom", pred, ref, selected, counts)
        if "box" in test_data:
            cell = np.asarray(test_data["box"], dtype=np.float64).reshape(nframes, 3, 3)
            volume = np.abs(np.linalg.det(cell))
            valid = selected & np.isfinite(volume) & (volume > 0)
            volume = np.where(valid, volume, 1.0)
            record(
                "stress",
                stress_from_virial(pred, volume),
                stress_from_virial(ref, volume),
                valid,
            )

    return errors


class _DistributedStage(ValidationStage):
    """Broadcast the chief's proposed ranking or evaluation failure."""

    def synchronize(self, error: str | None) -> str | None:
        payload: list[Any] = [error, self.records, self.path]
        dist.broadcast_object_list(payload, src=0, device=default_device())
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
        self,
        task: TrainingTask,
        matmul_precision: MatmulPrecisionPolicy,
        profile: FullValidationMetricProfile,
    ) -> None:
        self.validation_data = task.validation_data
        self.auto_batch_size = AutoBatchSize(silent=True)
        self.model = task.model
        self.validate_preset = task.validate_preset
        self.matmul_precision = matmul_precision
        self.conditions = [field for field in task.conditions if field.key != "grid"]
        self.needs_spin = profile.needs_spin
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
        self.validate_preset(test_data, test_data["type"], training=False)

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
        profile: FullValidationMetricProfile,
        model_ema: ModelEMA | None,
        included_types: set[int] | None,
        auto_batch_size: AutoBatchSize,
        dtype: torch.dtype,
    ) -> None:
        self.task = task
        self.device = default_device()
        self.dtype = dtype
        self.model = task.model
        self._evaluators = {}
        if model_ema is not None:
            self.model = model_ema.model_for_validation(task.model)
        self.auto_batch_size = auto_batch_size
        self.profile = profile
        self.included_types = included_types
        self.symm_virial = task.loss.symm_virial

    def compare(self, window: _Window) -> dict[str, MetricTotal]:
        prediction = self._predict_outputs(request=window.request, **window.inputs)

        def compare(reference: dict[str, Any]) -> dict[str, MetricTotal]:
            return compute_system_metrics(
                self.profile,
                prediction,
                reference,
                window.has_pbc,
                symm_virial=self.symm_virial,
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
            with validation_policy(self.task.validation_policy):
                self._evaluators[fields] = execution.bind(
                    self.model,
                    execution.Request(tuple(sorted(fields))),
                    execution.Target(self.device, geometry_dtype=self.dtype),
                    graph_method=getattr(self.model, "neighbor_graph_method", "dense"),
                    compile=self.task.validation_policy.compiled_infer,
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
                torch.as_tensor(positions, dtype=self.dtype, device=self.device),
                torch.as_tensor(types, dtype=torch.long, device=self.device),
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
    ema_validation_state: dict[str, Any] | None = None,
) -> tuple[FullValidator | None, FullValidator | None]:
    """Bind both validation flows to the same model and execution resources."""
    if ema_validation_state is None:
        ema_validation_state = {}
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
    profile = (
        SPIN_FULL_VALIDATION_PROFILE
        if isinstance(task.loss, EnergySpinLoss)
        else ENERGY_FULL_VALIDATION_PROFILE
    )
    report = validation_report(
        profile,
        str(validating_params.get("validation_metric", "E:MAE")),
        symm_virial=task.loss.symm_virial,
    )
    save_best = bool(validating_params.get("save_best", True))
    dtype = get_xp_precision(torch, "default")
    ranking_id = validation_ranking_id(
        report,
        sources,
        snapshot=task.validation_snapshot if save_best else None,
        energy_coefficients=task.loss.enable_atom_ener_coeff,
        included_types=included_types,
        interface_dtype=str(dtype),
        amp_infer=task.validation_policy.amp_infer,
        matmul_precision=wrapper.matmul_precision.eval_precision,
    )
    validation_freq = int(validating_params.get("validation_freq", 5000))
    max_best_ckpt = int(validating_params.get("max_best_ckpt", 1))

    batches = _ValidationBatches(task, wrapper.matmul_precision, profile)

    def make(log_file: Path, *, averaged: bool) -> FullValidator:
        model = _ValidationModel(
            task,
            profile,
            model_ema if averaged and rank == 0 else None,
            included_types,
            batches.auto_batch_size,
            dtype,
        )
        return FullValidator(
            batches=batches,
            compare=model.compare,
            report=report,
            ranking_id=ranking_id,
            validation_freq=validation_freq,
            save_best=save_best,
            max_best_ckpt=max_best_ckpt,
            state_store=ema_validation_state if averaged else wrapper.train_infos,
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


def sampled_metrics(
    task: TrainingTask,
    objective: TrainingObjective,
    batches: Iterator[Batch],
    learning_rate: float,
    step: int | None,
) -> MetricResults:
    """Merge observed counts across all windows before computing diagnostics."""
    metrics = WeightedMetrics()
    windows = []
    for val_input, val_label in batches:
        loss, _, diagnostics, _ = objective(
            **val_input,
            cur_lr=learning_rate,
            label=val_label,
            task_key=task.key,
            collect_metrics="totals",
        )
        assert diagnostics is not None
        metrics.merge(diagnostics.totals)
        if diagnostics.peaks:
            windows.append((diagnostics.selection, diagnostics.peaks))
        del loss, diagnostics, val_input, val_label
    valid_results = metrics.result()
    task.loss.finish_validation(valid_results)
    check_sampled_metrics(task, valid_results, windows, step=step)
    return valid_results
