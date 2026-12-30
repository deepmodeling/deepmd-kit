# SPDX-License-Identifier: LGPL-3.0-or-later
"""Backend-independent helpers for full validation during training."""

from __future__ import (
    annotations,
)

import logging
import re
import traceback
from abc import (
    ABC,
    abstractmethod,
)
from contextlib import (
    ExitStack,
    nullcontext,
)
from dataclasses import (
    dataclass,
    replace,
)
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)
from typing import (
    TYPE_CHECKING,
    Any,
    TypeVar,
)

import numpy as np

from deepmd.data.group import (
    iter_data_sources,
)
from deepmd.data.progress import (
    preserve_training_data_progress,
)
from deepmd.data.sampling import (
    test_chunk_atoms,
)
from deepmd.dpmodel.loss.ener import (
    weighted_energy,
)
from deepmd.dpmodel.train.checkpoint import (
    _DIRECTORY_CHECKPOINTS,
    _check_destination,
    _checkpoint_transaction,
    _CheckpointTransaction,
    _is_checkpoint,
    publish_checkpoint,
)
from deepmd.dpmodel.train.ema import (
    get_ema_validation_log_path,
)
from deepmd.evaluation.metrics import (
    ENERGY_FULL_VALIDATION_PROFILE,
    FullValidationMetricProfile,
    metric_family_label,
    normalize_full_validation_metric,
    resolve_full_validation_start_step,
)
from deepmd.evaluation.reduction import (
    merge_weighted_errors,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )
    from types import (
        TracebackType,
    )

    from typing_extensions import (
        Self,
    )

    from deepmd.infer.batch_size import (
        AutoBatchSize,
    )

log = logging.getLogger(__name__)

TOPK_RECORDS_INFO_KEY = "full_validation_topk_records"
BEST_METRIC_NAME_INFO_KEY = "full_validation_metric"
STALE_FULL_VALIDATION_INFO_KEYS = (
    "full_validation_best_metric",
    "full_validation_best_step",
    "full_validation_best_path",
    "full_validation_best_records",
)
BEST_CKPT_PREFIX = "best.ckpt"
EMA_BEST_CKPT_PREFIX = "best_ema.ckpt"
VAL_LOG_SIGNIFICANT_DIGITS = 5
VAL_LOG_HEADER_PREFIX = "# "
VAL_LOG_DATA_PREFIX = "  "


@dataclass(frozen=True)
class FullValidationResult:
    """Result of one full validation run."""

    display_step: int
    metrics: dict[str, float]
    selected_metric_key: str
    selected_metric_value: float
    saved_best_path: str | None


@dataclass(order=True, frozen=True)
class BestCheckpointRecord:
    """One best-checkpoint record ordered by metric then step."""

    metric: float
    step: int


@dataclass
class ValidationStage:
    """Exchange a chief decision or collect failures before the next operation.

    The chief shares the restored ranking at startup and the proposed ranking
    and staging path after evaluation. A failed rank must still participate in
    the exchange before any peer enters the next collective.
    """

    action: str
    collective: bool = False
    records: list[BestCheckpointRecord] | None = None
    path: Path | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        message = None
        if isinstance(exc, Exception):
            message = f"Full validation failed {self.action}:\n{traceback.format_exc()}"
        message = self.synchronize(message)
        if message is not None:
            raise RuntimeError(message) from exc

    def synchronize(self, error: str | None) -> str | None:
        """Return the first failure across participating processes."""
        return error


def build_best_checkpoint_pattern(
    best_checkpoint_prefix: str,
    best_checkpoint_suffix: str,
) -> re.Pattern[str]:
    """Build the regex pattern for managed best checkpoints."""
    return re.compile(
        rf"^{re.escape(best_checkpoint_prefix)}-(\d+)\.t-(\d+)"
        rf"{re.escape(best_checkpoint_suffix)}$"
    )


def resolve_best_checkpoint_dir(
    validating_params: dict[str, Any],
    save_ckpt: str,
) -> Path:
    """Resolve the directory for full-validation best checkpoints."""
    save_best_dir = validating_params.get("save_best_dir")
    if save_best_dir:
        return Path(save_best_dir)
    return Path(save_ckpt).parent


def parse_validation_metric(
    metric: str,
    profile: FullValidationMetricProfile = ENERGY_FULL_VALIDATION_PROFILE,
) -> tuple[str, str]:
    """Parse the configured full validation metric."""
    normalized_metric = normalize_full_validation_metric(metric)
    metric_key_map = profile.metric_key_map
    if normalized_metric not in metric_key_map:
        supported_metrics = ", ".join(item.upper() for item in metric_key_map)
        raise ValueError(
            "validating.validation_metric must be one of "
            f"{supported_metrics}, got {metric!r}."
        )
    return normalized_metric, metric_key_map[normalized_metric]


def format_metric_for_log(
    metric_name: str,
    metric_value: float,
    profile: FullValidationMetricProfile = ENERGY_FULL_VALIDATION_PROFILE,
    *,
    symm_virial: bool = False,
) -> tuple[str, float, str]:
    """Format a full validation metric for user-facing logging."""
    metric_family, metric_kind = metric_name.split(":")
    metric_unit, metric_scale = profile.unit_by_family[metric_family]
    family_label = metric_family_label(metric_family, symm_virial=symm_virial)
    metric_label = f"{family_label}:{metric_kind.upper()}"
    return metric_label, metric_value * metric_scale, metric_unit


def format_metric_value_for_table(
    metric_key: str,
    metric_value: float,
    profile: FullValidationMetricProfile = ENERGY_FULL_VALIDATION_PROFILE,
) -> tuple[float, str]:
    """Format one table metric value and its unit for `val.log`."""
    metric_family = profile.metric_family_by_key.get(metric_key)
    if metric_family is None:
        raise ValueError(f"Unknown full validation metric key: {metric_key}")
    metric_unit, metric_scale = profile.unit_by_family[metric_family]
    return metric_value * metric_scale, metric_unit


def format_metric_number_for_log(metric_value: float) -> str:
    """Format one metric value for `val.log` and best-save messages."""
    if np.isnan(metric_value):
        return "nan"
    if np.isposinf(metric_value):
        return "inf"
    if np.isneginf(metric_value):
        return "-inf"
    if metric_value == 0.0:
        return "0"
    abs_value = abs(metric_value)
    if abs_value < np.finfo(float).tiny:
        return "0"
    decimals = VAL_LOG_SIGNIFICANT_DIGITS - int(np.floor(np.log10(abs_value))) - 1
    if decimals > 16:
        return f"{metric_value:.{VAL_LOG_SIGNIFICANT_DIGITS - 1}e}"
    rounded_value = round(metric_value, decimals)
    if rounded_value == 0.0:
        rounded_value = 0.0
    if decimals > 0:
        return f"{rounded_value:.{decimals}f}"
    return f"{rounded_value:.0f}"


def validation_checkpoint_prefix(state: dict[str, Any], prefix: str) -> str:
    """Keep rankings based on padded atom counts separate from real-atom rankings."""
    version_key = f"{TOPK_RECORDS_INFO_KEY}_normalization"
    if (
        version_key not in state
        and state.get(BEST_METRIC_NAME_INFO_KEY, "").split(":")[0].lower() in ("e", "v")
        and state.get(TOPK_RECORDS_INFO_KEY)
    ):
        state.pop(TOPK_RECORDS_INFO_KEY)
        state[version_key] = "real_atoms"
    if state.get(version_key) == "real_atoms":
        return f"{prefix}.real_atoms"
    state[version_key] = "current"
    return prefix


def record_virial_convention(
    state: dict[str, Any],
    symmetric: bool,
    restarting: bool,
) -> None:
    """Check that restored validation scores use the current virial convention."""
    key = "full_validation_symm_virial"
    history_keys = (
        BEST_METRIC_NAME_INFO_KEY,
        TOPK_RECORDS_INFO_KEY,
        *STALE_FULL_VALIDATION_INFO_KEYS,
    )
    previous = state.get(key, False)
    if (
        restarting
        and (key in state or any(k in state for k in history_keys))
        and previous != symmetric
    ):
        raise ValueError(
            "Cannot resume full validation with a different symm_virial: "
            f"checkpoint={previous}, loss={symmetric}. "
            "Start a new training run to compare scores under a new convention."
        )
    if symmetric or key in state:
        state[key] = symmetric


class FullValidatorBase(ABC):
    """Run independent full validation during backend-specific training."""

    stage = ValidationStage
    collective_checkpoint = False
    column_width = 18
    column_gap = "   "

    auto_batch_size: AutoBatchSize
    model: Any
    validation_data: Any
    profile: FullValidationMetricProfile
    symm_virial: bool
    table_column_specs: list[tuple[str, str, int]]

    def __init__(
        self,
        *,
        validating_params: dict[str, Any],
        state_store: dict[str, Any],
        num_steps: int,
        rank: int,
        restart_training: bool,
        loss: Any = None,
        checkpoint_dir: Path | None = None,
        full_val_file: str | Path | None = None,
        best_checkpoint_prefix: str = BEST_CKPT_PREFIX,
        best_checkpoint_suffix: str,
        emit_best_save_log: bool = True,
        profile: FullValidationMetricProfile = ENERGY_FULL_VALIDATION_PROFILE,
    ) -> None:
        self.profile = profile
        self.symm_virial = getattr(loss, "symm_virial", False)
        self.enable_atom_ener_coeff = loss is not None and loss.enable_atom_ener_coeff
        record_virial_convention(state_store, self.symm_virial, restart_training)
        self.state_store = state_store
        self.rank = rank
        self.checkpoint_dir = (
            Path(checkpoint_dir) if checkpoint_dir is not None else Path(".")
        )
        self.best_checkpoint_prefix = validation_checkpoint_prefix(
            state_store, best_checkpoint_prefix
        )
        self.best_checkpoint_suffix = best_checkpoint_suffix
        self.best_checkpoint_pattern = build_best_checkpoint_pattern(
            self.best_checkpoint_prefix, best_checkpoint_suffix
        )
        self.emit_best_save_log = emit_best_save_log

        self.validation_freq = int(validating_params.get("validation_freq", 5000))
        self.save_best = bool(validating_params.get("save_best", True))
        self.max_best_ckpt = int(validating_params.get("max_best_ckpt", 1))
        self.metric_name, self.metric_key = parse_validation_metric(
            str(validating_params.get("validation_metric", "E:MAE")), self.profile
        )
        resolved_log_file = (
            full_val_file
            if full_val_file is not None
            else validating_params.get("full_val_file", "val.log")
        )
        self.full_val_file = Path(resolved_log_file)
        self.start_step = _validation_start(
            validating_params, num_steps, "full_validation"
        )
        self.step_column_width = max(len("step"), len(str(num_steps)))
        self._write_mode = "a" if restart_training else "w"
        self._should_write_header = True
        self.table_column_specs = []
        for column_name, metric_key in self.profile.columns(
            self.metric_name, symm_virial=self.symm_virial
        ):
            _, metric_unit = format_metric_value_for_table(
                metric_key, 1.0, self.profile
            )
            header_label = f"{column_name}({metric_unit})"
            self.table_column_specs.append(
                (metric_key, header_label, max(len(header_label), self.column_width))
            )

        history = self._load_topk_records() if restart_training else []
        with self.stage("while restoring best checkpoints") as restored:
            restored.records = history[: self.max_best_ckpt]
            if self.rank == 0:
                self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                if self.save_best and history:
                    restored.records = self._restore_best_checkpoints(history)
        self.topk_records = restored.records or []
        for key in STALE_FULL_VALIDATION_INFO_KEYS:
            self.state_store.pop(key, None)
        self.state_store.update(self._ranking_state(self.topk_records))

    def should_run(self, display_step: int) -> bool:
        """Check whether the current step should trigger full validation."""
        if self.start_step is None or display_step < self.start_step:
            return False
        return (display_step - self.start_step) % self.validation_freq == 0

    def run(
        self,
        *,
        step_id: int,
        display_step: int,
        lr: float,
        save_checkpoint: Callable[..., None],
        prepare_checkpoint: Callable[[], dict[str, Any] | None] | None = None,
    ) -> FullValidationResult | None:
        """Evaluate on the chief, then publish only a successfully written candidate.

        Every rank prepares a selected checkpoint. The callback may return
        rank-local keyword arguments for the writer, such as sampler progress.
        The writer receives proposed ranking metadata separately from the live
        state and writes a file or a directory with the final basename.
        """
        if not self.should_run(display_step):
            return None

        result = None
        with ExitStack() as workspace:
            with self.stage("during evaluation") as selection:
                if self.rank == 0:
                    result = self._evaluate(display_step)
                    self._select_checkpoint(result, selection, workspace)
                    if selection.path is None:
                        self._log_result(result)

            if selection.records is None:
                return result

            proposed = self._ranking_state(selection.records)
            if selection.path is not None:
                result = self._save_selected_checkpoint(
                    selection.path,
                    result=result,
                    step_id=step_id,
                    lr=lr,
                    validation_state=proposed,
                    records=selection.records,
                    prepare_checkpoint=prepare_checkpoint,
                    save_checkpoint=save_checkpoint,
                )
            self.topk_records = selection.records
            self.state_store.update(proposed)
            return result

    def _save_selected_checkpoint(
        self,
        staged: Path,
        *,
        step_id: int,
        lr: float,
        validation_state: dict[str, Any],
        result: FullValidationResult | None,
        records: list[BestCheckpointRecord],
        prepare_checkpoint: Callable[[], dict[str, Any] | None] | None,
        save_checkpoint: Callable[..., None],
    ) -> FullValidationResult | None:
        """Check all ranks before serialization, then publish on the chief."""
        prepared = None
        if prepare_checkpoint is not None:
            with self.stage("while preparing the best checkpoint", collective=True):
                prepared = prepare_checkpoint()
        with self.stage(
            "while saving the best checkpoint", collective=self.collective_checkpoint
        ):
            if self.rank == 0 or self.collective_checkpoint:
                save_checkpoint(
                    staged,
                    lr=lr,
                    step=step_id,
                    validation_state=validation_state,
                    **(prepared or {}),
                )
        with self.stage("while publishing the best checkpoint"):
            if result is not None:
                destination = self.checkpoint_dir / staged.name
                with _checkpoint_transaction() as transaction:
                    publish_checkpoint(staged, destination, transaction=transaction)
                    self._reconcile_best_checkpoints(
                        records, self._best_checkpoint_paths(), transaction
                    )
                    result = replace(result, saved_best_path=str(destination))
                    self._log_result(result)
        return result

    def _evaluate(self, display_step: int) -> FullValidationResult:
        """Isolate validation-data draws from the checkpointed training RNG."""
        with preserve_training_data_progress({}), self.evaluation_context():
            metrics = self.evaluate_all_systems()
        if self.metric_key not in metrics or np.isnan(metrics[self.metric_key]):
            raise RuntimeError(
                "The selected full validation metric is unavailable on the "
                f"validation dataset: {self.metric_name.upper()}."
            )
        return FullValidationResult(
            display_step=display_step,
            metrics=metrics,
            selected_metric_key=self.metric_key,
            selected_metric_value=float(metrics[self.metric_key]),
            saved_best_path=None,
        )

    def evaluation_context(self) -> Any:
        """Return a context manager active during model evaluation."""
        return nullcontext()

    def evaluate_all_systems(self) -> dict[str, float]:
        """Aggregate the selected metrics across all validation systems."""
        metrics = merge_weighted_errors(
            self._evaluate_system(system)
            for system in self._iter_validation_data_systems()
        )
        return {
            key: float(metrics[key][0])
            for key, _, _ in self.table_column_specs
            if key in metrics
        }

    def _iter_validation_data_systems(self) -> Iterator[Any]:
        """Visit each underlying system in a composite validation dataset."""
        for source in iter_data_sources(self.validation_data):
            yield from self._iter_source_systems(source)

    def _iter_source_systems(self, data: Any) -> Iterator[Any]:
        systems = getattr(data, "data_systems", None)
        if systems is not None:
            yield from systems
        elif hasattr(data, "iter_test"):
            yield data
        elif hasattr(data, "systems"):
            for dataset in data.systems:
                yield getattr(dataset, "data_system", dataset)
        else:
            raise TypeError(f"Unsupported full validation data source: {type(data)!r}.")

    def _evaluate_system(self, data_system: Any) -> dict[str, tuple[float, float]]:
        """Keep scalar availability flags local to each bounded batch."""
        budget = min(test_chunk_atoms(), self.auto_batch_size.current_batch_size)
        return merge_weighted_errors(
            self._evaluate_test_data(batch, has_pbc=data_system.pbc)
            for batch in data_system.iter_test(chunk_atoms=budget)
        )

    def _evaluate_test_data(
        self, test_data: dict[str, Any], *, has_pbc: bool
    ) -> dict[str, tuple[float, float]]:
        natoms = int(test_data["type"].shape[1])
        nframes = int(test_data["coord"].shape[0])
        spin_inputs = {"spin": test_data["spin"]} if self.profile.needs_spin else {}
        weighted = self.enable_atom_ener_coeff and bool(test_data.get("find_energy"))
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
            include_virial=has_pbc and bool(test_data.get("find_virial")),
            natoms=natoms,
            nframes=nframes,
            **spin_inputs,
        )
        if weighted:
            prediction["energy"] = weighted_energy(
                prediction, test_data["atom_ener_coeff"], natoms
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

    @abstractmethod
    def _predict_outputs(self, **inputs: Any) -> dict[str, np.ndarray]:
        """Predict one validation chunk with the backend's device batch limit."""

    def _select_checkpoint(
        self,
        result: FullValidationResult,
        selection: ValidationStage,
        workspace: ExitStack,
    ) -> None:
        """Propose a ranking without publishing it or touching retained checkpoints."""
        candidate = BestCheckpointRecord(
            result.selected_metric_value, result.display_step
        )
        records = [
            record for record in self.topk_records if record.step != candidate.step
        ]
        records.append(candidate)
        records.sort()
        records = records[: self.max_best_ckpt]
        if candidate not in records:
            return
        selection.records = records
        if self.save_best:
            ranked = self._ranked_paths(records)
            is_directory = self.best_checkpoint_suffix in _DIRECTORY_CHECKPOINTS
            for destination in ranked.values():
                _check_destination(destination, directory=is_directory)
            directory = workspace.enter_context(
                TemporaryDirectory(dir=self.checkpoint_dir, prefix=".validation-")
            )
            selection.path = Path(directory) / ranked[candidate.step].name

    def _ranking_state(self, records: list[BestCheckpointRecord]) -> dict[str, Any]:
        """Encode the ranking fields shared by the writer and the live state."""
        return {
            BEST_METRIC_NAME_INFO_KEY: self.metric_name,
            TOPK_RECORDS_INFO_KEY: [
                {"metric": record.metric, "step": record.step} for record in records
            ],
        }

    def _load_topk_records(self) -> list[BestCheckpointRecord]:
        """Load top-K records from the configured state store."""
        if self.state_store.get(BEST_METRIC_NAME_INFO_KEY) != self.metric_name:
            return []
        raw_records = self.state_store.get(TOPK_RECORDS_INFO_KEY, [])
        if not isinstance(raw_records, list):
            return []
        records = []
        for raw_record in raw_records:
            if not isinstance(raw_record, dict):
                continue
            if "metric" not in raw_record or "step" not in raw_record:
                continue
            records.append(
                BestCheckpointRecord(
                    metric=float(raw_record["metric"]),
                    step=int(raw_record["step"]),
                )
            )
        records.sort()
        return records

    def _best_checkpoint_name(self, step: int, rank: int) -> str:
        """Build the best-checkpoint filename for one step."""
        stem = f"{self.best_checkpoint_prefix}-{step}.t-{rank}"
        return stem + self.best_checkpoint_suffix

    def _best_checkpoint_paths(self) -> dict[Path, int]:
        """Index managed files and directories by their step, independent of rank."""
        paths = {}
        for path in sorted(self.checkpoint_dir.iterdir()):
            match = self.best_checkpoint_pattern.fullmatch(path.name)
            if match is not None and _is_checkpoint(path):
                paths[path] = int(match.group(1))
        return paths

    def _restore_best_checkpoints(
        self, history: list[BestCheckpointRecord]
    ) -> list[BestCheckpointRecord]:
        """Rank only recorded steps that still have a checkpoint on disk."""
        paths = self._best_checkpoint_paths()
        available = set(paths.values())
        records = [record for record in history if record.step in available]
        records = records[: self.max_best_ckpt]
        # An older snapshot may predate every retained checkpoint. Their scores
        # are unknown, so leave them intact until a replacement is published.
        if records:
            with _checkpoint_transaction() as transaction:
                self._reconcile_best_checkpoints(records, paths, transaction)
        return records

    def _ranked_paths(self, records: list[BestCheckpointRecord]) -> dict[int, Path]:
        return {
            record.step: self.checkpoint_dir.joinpath(
                self._best_checkpoint_name(record.step, rank)
            )
            for rank, record in enumerate(records, start=1)
        }

    def _reconcile_best_checkpoints(
        self,
        records: list[BestCheckpointRecord],
        paths: dict[Path, int],
        transaction: _CheckpointTransaction,
    ) -> None:
        """Restore ranked names and remove only this validator's managed paths."""
        expected = self._ranked_paths(records)
        # Each name includes the step, so a rank change never collides with
        # another retained step. A matching destination takes precedence over
        # stale duplicates of that same step.
        for path, step in paths.items():
            destination = expected.get(step)
            if destination == path:
                continue
            if destination is None or _is_checkpoint(destination):
                transaction.remove(path)
            elif destination.is_symlink() or destination.exists():
                raise FileExistsError(f"Cannot rank checkpoint at {destination}")
            else:
                transaction.move(path, destination)

    def _log_result(self, result: FullValidationResult) -> None:
        """Append one validation entry and announce successfully saved models."""
        with self.full_val_file.open(self._write_mode, buffering=1) as fout:
            if self._should_write_header:
                header = VAL_LOG_HEADER_PREFIX + f"{'step':^{self.step_column_width}s}"
                for _, header_label, column_width in self.table_column_specs:
                    header += self.column_gap + f"{header_label:^{column_width}s}"
                header += "\n"
                header += self.profile.log_header_note
                fout.write(header)
                self._should_write_header = False
                self._write_mode = "a"

            line = (
                VAL_LOG_DATA_PREFIX
                + f"{result.display_step:^{self.step_column_width}d}"
            )
            for metric_key, _, column_width in self.table_column_specs:
                metric_value = result.metrics.get(metric_key, float("nan"))
                if not np.isnan(metric_value):
                    metric_value, _ = format_metric_value_for_table(
                        metric_key, metric_value, self.profile
                    )
                metric_text = format_metric_number_for_log(metric_value)
                line += self.column_gap + f"{metric_text:^{column_width}s}"
            line += "\n"
            fout.write(line)
            if result.saved_best_path is not None:
                metric_label, metric_value, metric_unit = format_metric_for_log(
                    self.metric_name,
                    result.selected_metric_value,
                    self.profile,
                    symm_virial=self.symm_virial,
                )
                score = (
                    f"{metric_label} = {format_metric_number_for_log(metric_value)} "
                    f"{metric_unit}"
                )
                fout.write(
                    f"# saved best checkpoint: {result.saved_best_path} ({score})\n"
                )
                if self.emit_best_save_log:
                    log.info(
                        "Saved best model to %s with %s", result.saved_best_path, score
                    )


_Validator = TypeVar("_Validator", bound=FullValidatorBase)


def _validation_start(
    validating_params: dict[str, Any], num_steps: int, flag: str
) -> int | None:
    """Resolve the first active validation step within the run."""
    if not validating_params.get(flag, False):
        return None
    start = resolve_full_validation_start_step(
        validating_params.get("full_val_start", 0.5), num_steps
    )
    return start if start is not None and start <= num_steps else None


def validation_requested(
    validating_params: dict[str, Any],
    num_steps: int,
    flag: str = "full_validation",
) -> bool:
    """Whether a validation flow starts within the run."""
    return _validation_start(validating_params, num_steps, flag) is not None


def build_full_validators(
    *,
    validating_params: dict[str, Any],
    num_steps: int,
    state_store: dict[str, Any],
    ema_state_store: dict[str, Any] | None,
    ensure_supported: Callable[[], None],
    make_validator: Callable[..., _Validator],
) -> tuple[_Validator | None, _Validator | None]:
    """Configure independent live and EMA rankings on a common schedule."""
    live = validation_requested(validating_params, num_steps)
    ema = ema_state_store is not None and validation_requested(
        validating_params, num_steps, "ema_full_validation"
    )
    if not (live or ema):
        return None, None
    ensure_supported()
    log_file = validating_params.get("full_val_file", "val.log")
    live_validator = (
        make_validator(
            ema=False,
            validating_params=validating_params,
            state_store=state_store,
            full_val_file=log_file,
            best_checkpoint_prefix=BEST_CKPT_PREFIX,
        )
        if live
        else None
    )
    ema_validator = (
        make_validator(
            ema=True,
            validating_params=dict(validating_params, full_validation=True),
            state_store=ema_state_store,
            full_val_file=get_ema_validation_log_path(log_file),
            best_checkpoint_prefix=EMA_BEST_CKPT_PREFIX,
        )
        if ema
        else None
    )
    return live_validator, ema_validator
