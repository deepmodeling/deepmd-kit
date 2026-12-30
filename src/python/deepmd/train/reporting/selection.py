# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full validation during training and retention of the best checkpoints."""

from __future__ import (
    annotations,
)

import hashlib
import json
import logging
import traceback
from contextlib import (
    ExitStack,
)
from dataclasses import (
    dataclass,
    replace,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Self,
)

import numpy as np

from deepmd.data.progress import (
    preserve_training_data_progress,
)
from deepmd.evaluation.metrics import (
    ENERGY_FULL_VALIDATION_PROFILE,
    FullValidationMetricProfile,
)
from deepmd.evaluation.reduction import (
    weighted_average,
)
from deepmd.train.progress.storage import (
    BEST_CKPT_PREFIX,
    BestCheckpointStore,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
    )
    from types import (
        TracebackType,
    )

    PrepareCheckpoint = Callable[[dict[str, Any]], Callable[[Path], None]]

log = logging.getLogger(__name__)

TOPK_RECORDS_INFO_KEY = "full_validation_topk_records"
BEST_METRIC_NAME_INFO_KEY = "full_validation_metric"
RANKING_ID_INFO_KEY = "full_validation_ranking_id"
STALE_FULL_VALIDATION_INFO_KEYS = (
    "full_validation_topk_records_normalization",
    "full_validation_best_metric",
    "full_validation_best_step",
    "full_validation_best_path",
    "full_validation_best_records",
)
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


def _ranking_id(
    sources: tuple[str, ...],
    metric: str,
    energy_coefficients: bool,
    included_types: set[int] | None,
) -> str:
    """Identify comparable scores without storing local dataset paths.

    The selected systems and their multiplicities define a full pass.
    Reader batch sizes, sampling weights and display intervals do not.
    """
    identity: dict[str, Any] = {
        "sources": sorted(str(Path(name).resolve()) for name in sources),
        "metric": metric,
    }
    if metric.startswith("e:"):
        identity["energy_coefficients"] = energy_coefficients
        identity["included_types"] = (
            sorted(included_types) if included_types is not None else None
        )
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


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


class FullValidator:
    """Rank checkpoints at validation intervals.

    Each iteration of ``batches`` must start a fresh evaluation with the
    current weights and yield the absolute or squared error sums and their
    effective counts per batch.
    """

    column_width = 10
    column_gap = " "

    def __init__(
        self,
        *,
        validating_params: dict[str, Any],
        state_store: dict[str, Any],
        num_steps: int,
        rank: int,
        restart_training: bool,
        batches: Iterable[dict[str, tuple[float, float]]],
        start_step: int,
        full_val_file: str | Path,
        symm_virial: bool = False,
        validation_sources: tuple[str, ...] = (),
        energy_coefficients: bool = False,
        included_types: set[int] | None = None,
        stage: type[ValidationStage] = ValidationStage,
        collective_checkpoint: bool = False,
        checkpoint_dir: Path | None = None,
        best_checkpoint_prefix: str = BEST_CKPT_PREFIX,
        best_checkpoint_suffix: str = ".pt",
        emit_best_save_log: bool = True,
        profile: FullValidationMetricProfile = ENERGY_FULL_VALIDATION_PROFILE,
    ) -> None:
        self.stage = stage
        self.collective_checkpoint = collective_checkpoint
        self.batches = batches
        record_virial_convention(state_store, symm_virial, restart_training)
        self.state_store = state_store
        self.rank = rank
        self.emit_best_save_log = emit_best_save_log

        self.validation_freq = int(validating_params.get("validation_freq", 5000))
        self.save_best = bool(validating_params.get("save_best", True))
        self.max_best_ckpt = int(validating_params.get("max_best_ckpt", 1))
        self.metric_name = profile.resolve_metric(
            str(validating_params.get("validation_metric", "E:MAE"))
        )
        self.metric_key = profile.metric_key_map[self.metric_name]
        self.ranking_id = _ranking_id(
            validation_sources, self.metric_name, energy_coefficients, included_types
        )
        previous = state_store.get(RANKING_ID_INFO_KEY)
        self._resume_ranking = restart_training and previous == self.ranking_id
        # A new ranking must never prune the old ranking's checkpoint files.
        # A checkpoint without a source identity cannot establish comparability.
        self._separate = restart_training and (
            state_store.get("full_validation_separate", False)
            or (
                not self._resume_ranking
                and (
                    previous is not None or bool(state_store.get(TOPK_RECORDS_INFO_KEY))
                )
            )
        )
        prefix = best_checkpoint_prefix
        if self._separate:
            prefix += f".{self.ranking_id[:16]}"
        self.store = BestCheckpointStore(
            Path(checkpoint_dir) if checkpoint_dir is not None else Path("."),
            prefix,
            best_checkpoint_suffix,
        )
        self.full_val_file = Path(full_val_file)
        self.start_step = start_step
        self.step_column_width = max(len("step"), len(str(num_steps)))
        self._write_mode = "a" if restart_training else "w"
        columns = profile.columns(self.metric_name, symm_virial=symm_virial)
        self._selected = next(c for c in columns if c.key == self.metric_key)
        self._columns = []
        header = VAL_LOG_HEADER_PREFIX + f"{'step':^{self.step_column_width}s}"
        for column in columns:
            label = f"{column.label}_{column.kind}({column.unit})"
            width = max(len(label), self.column_width)
            self._columns.append((column, width))
            header += self.column_gap + f"{label:^{width}s}"
        self._header = header + "\n" + profile.log_header_note(columns)

    def restore(self) -> None:
        """Reconcile retained files only after all training paths are validated."""
        with self.stage("while restoring best checkpoints") as restored:
            if self.rank == 0:
                history = self._load_topk_records() if self._resume_ranking else []
                restored.records = history[: self.max_best_ckpt]
                self.store.prepare()
                if self.save_best and history:
                    kept = self.store.restore(
                        (record.step for record in history), self.max_best_ckpt
                    )
                    restored.records = [r for r in history if r.step in kept]
        self.topk_records = restored.records or []
        for key in STALE_FULL_VALIDATION_INFO_KEYS:
            self.state_store.pop(key, None)
        self.state_store.update(self._ranking_state(self.topk_records))

    def should_run(self, display_step: int) -> bool:
        """Check whether the current step should trigger full validation."""
        if display_step < self.start_step:
            return False
        return (display_step - self.start_step) % self.validation_freq == 0

    def run(
        self,
        *,
        display_step: int,
        prepare_checkpoint: PrepareCheckpoint | None = None,
    ) -> FullValidationResult | None:
        """Evaluate on the chief and publish only a successfully written candidate.

        For a selected checkpoint, each rank prepares a writer bound to the
        proposed ranking. Live ranking state advances only after publication.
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
                    validation_state=proposed,
                    records=selection.records,
                    prepare_checkpoint=prepare_checkpoint,
                )
            self.topk_records = selection.records
            self.state_store.update(proposed)
            return result

    def _save_selected_checkpoint(
        self,
        staged: Path,
        *,
        validation_state: dict[str, Any],
        result: FullValidationResult | None,
        records: list[BestCheckpointRecord],
        prepare_checkpoint: PrepareCheckpoint | None,
    ) -> FullValidationResult | None:
        """Synchronize preparation, shard collection and publication separately."""
        with self.stage("while preparing the best checkpoint", collective=True):
            if prepare_checkpoint is None:
                raise ValueError("Saving a best checkpoint requires a writer.")
            write = prepare_checkpoint(validation_state)
        with self.stage(
            "while saving the best checkpoint", collective=self.collective_checkpoint
        ):
            if self.rank == 0 or self.collective_checkpoint:
                write(staged)
        with self.stage("while publishing the best checkpoint"):
            if result is not None:
                steps = (record.step for record in records)
                with self.store.publish(staged, steps) as destination:
                    result = replace(result, saved_best_path=str(destination))
                    self._log_result(result)
        return result

    def _evaluate(self, display_step: int) -> FullValidationResult:
        """Rank a model only by a finite score from observed validation labels."""
        # Validation readers can consume the same RNG as the training sampler.
        with preserve_training_data_progress({}):
            metrics = weighted_average(self.batches)
        if self.metric_key not in metrics:
            raise RuntimeError(
                "The selected full validation metric is unavailable on the "
                f"validation dataset: {self.metric_name.upper()}."
            )
        value = float(metrics[self.metric_key])
        if not np.isfinite(value):
            raise RuntimeError(
                f"Non-finite full validation metric at batch {display_step}: "
                f"{self.metric_name.upper()} = {value}."
            )
        return FullValidationResult(
            display_step=display_step,
            metrics=metrics,
            selected_metric_key=self.metric_key,
            selected_metric_value=value,
            saved_best_path=None,
        )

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
            selection.path = workspace.enter_context(
                self.store.stage(candidate.step, (record.step for record in records))
            )

    def _ranking_state(self, records: list[BestCheckpointRecord]) -> dict[str, Any]:
        """Encode the ranking fields shared by the writer and the live state."""
        return {
            BEST_METRIC_NAME_INFO_KEY: self.metric_name,
            RANKING_ID_INFO_KEY: self.ranking_id,
            "full_validation_separate": self._separate,
            TOPK_RECORDS_INFO_KEY: [
                {"metric": record.metric, "step": record.step} for record in records
            ],
        }

    def _load_topk_records(self) -> list[BestCheckpointRecord]:
        """Load top-K records from the configured state store."""
        raw_records = self.state_store[TOPK_RECORDS_INFO_KEY]
        if not isinstance(raw_records, list):
            raise ValueError("Expected a list of ranked validation checkpoints.")
        records = []
        steps = set()
        for raw_record in raw_records:
            record = BestCheckpointRecord(
                metric=float(raw_record["metric"]), step=int(raw_record["step"])
            )
            if not np.isfinite(record.metric):
                raise ValueError(f"Non-finite validation score at step {record.step}.")
            if record.step in steps:
                raise ValueError(f"Duplicate validation score for step {record.step}.")
            steps.add(record.step)
            records.append(record)
        records.sort()
        return records

    def _log_result(self, result: FullValidationResult) -> None:
        """Append one validation entry and announce successfully saved models."""
        line = VAL_LOG_DATA_PREFIX + f"{result.display_step:^{self.step_column_width}d}"
        for column, width in self._columns:
            value = result.metrics.get(column.key, float("nan")) * column.scale
            text = format_metric_number_for_log(value)
            line += self.column_gap + f"{text:^{width}s}"
        line += "\n"
        score = None
        if result.saved_best_path is not None:
            metric = self._selected
            value = result.selected_metric_value * metric.scale
            score = (
                f"{metric.label}:{metric.kind} = "
                f"{format_metric_number_for_log(value)} {metric.unit}"
            )
            line += f"# saved best checkpoint: {result.saved_best_path} ({score})\n"
        with self.full_val_file.open(self._write_mode, buffering=1) as fout:
            fout.write(self._header + line)
        self._header = ""
        self._write_mode = "a"
        if score is not None and self.emit_best_save_log:
            log.info("Saved best model to %s with %s", result.saved_best_path, score)
