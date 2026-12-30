# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stream predictions, detail rows and error totals over labeled systems."""

import logging
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import (
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import (
    dataclass,
    field,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
    ClassVar,
)

import numpy as np

from deepmd.data.array.reader import (
    DeepmdData,
)
from deepmd.data.sampling import (
    test_chunk_atoms,
)
from deepmd.data.sources import (
    iter_test_systems,
)
from deepmd.evaluation.inputs import (
    Condition,
    add_model_conditions,
)
from deepmd.evaluation.reduction import (
    WeightedMetrics,
)

log = logging.getLogger(__name__)


@dataclass
class ChunkContext:
    """Frame position and detail files shared across a dataset pass."""

    system: str
    detail_file: str | None
    frame_offset: int = 0
    detail_group: int = 0
    written_paths: set[Path] = field(default_factory=set)

    def write_detail(
        self,
        path: Path,
        data: np.ndarray | Iterator[np.ndarray],
        header: str,
    ) -> None:
        """Write a header at the first available observation of each quantity."""
        append = path in self.written_paths
        blocks = (data,) if isinstance(data, np.ndarray) else data
        with path.open("a" if append else "w", encoding="utf-8") as stream:
            for block in blocks:
                np.savetxt(stream, block, header="" if append else header)
                append = True
        self.written_paths.add(path)

    @property
    def detail_path(self) -> Path | None:
        return None if self.detail_file is None else Path(self.detail_file)

    def group_path(self, suffix: str, frame: int | None = None) -> Path:
        """Separate variable-width outputs by dataset and optionally by frame."""
        assert self.detail_path is not None
        group = f".{self.detail_group}" if self.detail_group else ""
        index = f".{frame}" if frame is not None else ""
        return self.detail_path.with_suffix(f"{suffix}{group}{index}")

    def write_frames(
        self,
        suffix: str,
        reference: np.ndarray,
        prediction: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> None:
        """Write one file per frame, preserving the order of included rows."""
        for index in range(len(reference)):
            frame = self.frame_offset + index
            ref, pred = reference[index], prediction[index]
            if mask is not None:
                valid = mask[index]
                if not valid.any():
                    continue
                ref, pred = ref[valid], pred[valid]
            np.savetxt(
                self.group_path(f".{suffix}.out", frame),
                np.column_stack((ref.ravel(), pred.ravel())),
                header=f"{self.system} - {frame}: data_{suffix} pred_{suffix}",
            )


@dataclass(kw_only=True)
class ModelTester(ABC):
    """Compare named predictions against a sequence of labeled frame batches.

    The client supplies the prediction function and the condition fields
    accepted by the model. The reader groups consecutive frames by label
    availability. Every chunk contributes unnormalized sums and counts.
    """

    predict: Callable[..., dict[str, np.ndarray]]
    conditions: tuple[Condition, ...] = ()
    atomic: bool = False
    has_hessian: bool = False

    report: ClassVar[tuple[tuple[str, str], ...]]
    report_footer: ClassVar[str | None] = None
    per_system_only: ClassVar[tuple[str, ...]] = ()

    def add_data_requirements(self, data: DeepmdData) -> None:
        """Register the model conditions before reading any frame."""
        add_model_conditions(data, self.conditions)

    @abstractmethod
    def evaluate_chunk(
        self,
        data: DeepmdData,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """Return absolute or squared error sums with their valid weights."""

    def run(
        self,
        data: DeepmdData,
        system: str,
        numb_test: float,
        detail_file: str | None,
        *,
        detail_group: int = 0,
        written_paths: set[Path] | None = None,
        totals: WeightedMetrics | None = None,
    ) -> dict[str, tuple[float, float]]:
        """Evaluate a system once, optionally adding each batch to a run total."""
        self.add_data_requirements(data)
        context = ChunkContext(
            system,
            detail_file,
            detail_group=detail_group,
            written_paths=written_paths if written_paths is not None else set(),
        )
        metrics = WeightedMetrics()
        for chunk in data.iter_test(
            chunk_atoms=test_chunk_atoms(),
            numb_test=numb_test,
            hessian_output=self.has_hessian,
        ):
            batch = self.evaluate_chunk(data, chunk, context)
            metrics.merge(batch)
            if totals is not None:
                totals.merge(batch)
            context.frame_offset += len(chunk["type"])
            del chunk

        if not context.frame_offset:
            raise RuntimeError(f"No test frames found in system {system}.")
        log.info("# number of test data : %d ", context.frame_offset)
        errors = metrics.result()
        self.log_errors(errors)
        return errors

    def evaluate_systems(
        self,
        systems: Sequence[str],
        *,
        type_map: list[str] | None,
        shuffle_test: bool,
        numb_test: int,
        detail_file: str | None,
    ) -> dict[str, tuple[float, float]]:
        """Pool each observation once across readers, groups and systems."""
        limit = numb_test or float("inf")
        totals = WeightedMetrics()
        written: set[Path] = set()
        group = 0
        for system in systems:
            log.info("# ---------------output of dp test--------------- ")
            log.info("# testing system : %s", system)
            for reader, label in iter_test_systems(
                system, type_map=type_map, shuffle_test=shuffle_test, numb_test=limit
            ):
                if label != system:
                    log.info("# testing sub-group : %s", label)
                self.run(
                    reader,
                    label,
                    limit,
                    detail_file,
                    detail_group=group,
                    written_paths=written,
                    totals=totals,
                )
                log.info("# ----------------------------------------------- ")
                group += 1
        return {
            name: value
            for name, value in totals.result().items()
            if name not in self.per_system_only
        }

    @classmethod
    def log_errors(cls, errors: Mapping[str, tuple[float, float]]) -> None:
        """Report each observed quantity in its display unit."""
        for key, template in cls.report:
            if key in errors:
                log.info(template.format(f"{errors[key][0]:e}"))
        if cls.report_footer is not None:
            log.info(cls.report_footer)
