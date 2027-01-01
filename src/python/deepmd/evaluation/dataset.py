# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stream predictions, detail rows and error totals over labeled systems."""

from __future__ import (
    annotations,
)

import logging
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import (
    Iterable,
)
from contextlib import (
    contextmanager,
    nullcontext,
)
from dataclasses import (
    dataclass,
    field,
)
from itertools import (
    chain,
)
from os import (
    PathLike,
    fspath,
)
from pathlib import (
    Path,
)
from shutil import (
    copyfileobj,
)
from tempfile import (
    TemporaryDirectory,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
)

import numpy as np

from deepmd.data.paths import (
    SystemPath,
    system_files,
)
from deepmd.data.sources import (
    iter_test_systems,
)
from deepmd.evaluation.inputs import (
    evaluate_batch,
    evaluation_batches,
)
from deepmd.files import (
    InputFile,
    append_file,
    check_output_paths,
    publish_dataset,
)
from deepmd.loggers import (
    log_destinations,
)
from deepmd.metrics.reduction import (
    WeightedMetrics,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
    )

    from deepmd.data.array.system import (
        DeepmdDataSystem,
    )
    from deepmd.data.fields import (
        DataRequirementItem,
    )
    from deepmd.data.group import (
        GroupedDataSystem,
    )
    from deepmd.data.lmdb.system import (
        LmdbDataSystem,
    )
    from deepmd.data.sources import (
        TestSystem,
    )
    from deepmd.metrics.reduction import (
        MetricTotal,
    )

    type EvaluationSource = (
        str
        | PathLike[str]
        | DeepmdDataSystem
        | GroupedDataSystem
        | LmdbDataSystem
        | TestSystem
    )


log = logging.getLogger(__name__)

REFERENCE_UNITS = "Errors use the units of the reference labels."


@contextmanager
def staged_results(
    directory: Path,
    inputs: Iterable[str | Path | InputFile],
    targets: Iterable[Path] | None = None,
    *,
    systems: Iterable[str | SystemPath] = (),
    append: bool = False,
) -> Iterator[Path]:
    """Publish result files only after every system has been evaluated.

    Feature filenames are known before reading the data. Detail filenames
    depend on the observed labels and frame groups. Validate the whole set
    of destinations before replacing any file or appending the new rows.
    """
    if targets is not None:
        outputs = [*targets, *log_destinations()]
        check_output_paths(
            outputs, chain(inputs, system_files(systems, outputs=outputs))
        )
    elif not directory.exists():
        check_output_paths([directory], system_files(systems, outputs=[directory]))
    directory.mkdir(parents=True, exist_ok=True)
    # Resolve directory links before tempfile normalizes the path.
    directory = directory.resolve()
    with TemporaryDirectory(dir=directory) as workspace:
        staged = Path(workspace)
        yield staged
        files = {directory / path.name: path for path in staged.iterdir()}
        if not files:
            return
        if targets is None:
            check_output_paths(
                files,
                chain(inputs, log_destinations(), system_files(systems, outputs=files)),
            )
        for target in files:
            if target.exists() and not target.is_file():
                raise ValueError(f"Expected a regular output file, got {target}.")
        if len(files) > 1:
            publish_dataset(files, directory)
            return
        target, path = files.popitem()
        if append and target.exists():
            with path.open("rb") as source, append_file(target) as output:
                copyfileobj(source, output)
        else:
            path.replace(target)


@dataclass(frozen=True)
class EvaluationMetric:
    """One observed error metric with its effective denominator and unit."""

    value: float
    weight: float
    unit: str | None = None


@dataclass(frozen=True)
class SourceEvaluation:
    """Observed metrics and evaluated frame count for one data source."""

    source: str
    frames: int
    metrics: dict[str, EvaluationMetric]


@dataclass(frozen=True)
class DatasetEvaluation:
    """Pooled and per-source metrics for one evaluated model head."""

    model: str | None
    head: str | None
    output_kind: str | None
    readout: str | None
    metrics: dict[str, EvaluationMetric]
    sources: tuple[SourceEvaluation, ...]


@dataclass(frozen=True)
class DetailFiles:
    """A detail prefix and additional files reserved by the calling workflow."""

    prefix: Path
    reserved: tuple[Path, ...] = ()

    @contextmanager
    def stage(
        self, model: str | InputFile | None, systems: Iterable[EvaluationSource]
    ) -> Iterator[Path]:
        """Reserve the model, data and log paths for the full evaluation."""
        if not self.prefix.name:
            raise ValueError("Expected a detail filename prefix.")
        paths: list[str | SystemPath] = []
        for source in systems:
            if isinstance(source, (str, PathLike)):
                paths.append(fspath(source))
                continue
            paths.extend(reader.system_path for reader, _ in iter_test_systems(source))
        inputs = chain(self.reserved, (model,) if model else ())
        with staged_results(self.prefix.parent, inputs, systems=paths) as directory:
            yield directory / self.prefix.name


@dataclass
class ChunkContext:
    """Frame position and detail files shared across a dataset pass."""

    system: str
    detail_path: Path | None
    frame_offset: int = 0
    detail_group: int = 0
    _written: set[Path] = field(default_factory=set, init=False)

    def write_detail(
        self,
        path: Path,
        data: np.ndarray | Iterator[np.ndarray],
        header: str,
    ) -> None:
        """Write a header at the first available observation of each quantity."""
        blocks = (data,) if isinstance(data, np.ndarray) else data
        with path.open("a", encoding="utf-8") as stream:
            if path in self._written:
                header = ""
            self._written.add(path)
            for block in blocks:
                np.savetxt(stream, block, header=header)
                header = ""

    def path(
        self, suffix: str, *, grouped: bool = True, frame: int | None = None
    ) -> Path:
        """Share fixed-width energy files and separate variable-width groups."""
        assert self.detail_path is not None
        group = f".{self.detail_group}" if grouped and self.detail_group else ""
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
                self.path(f".{suffix}.out", frame=frame),
                np.column_stack((ref.ravel(), pred.ravel())),
                header=f"{self.system} - {frame}: data_{suffix} pred_{suffix}",
                encoding="utf-8",
            )


@dataclass(kw_only=True)
class ModelTester(ABC):
    """Compare named predictions against a sequence of labeled frame batches.

    The client supplies the prediction function and the condition fields
    accepted by the model. The reader groups consecutive frames by label
    availability. Every chunk contributes additive error totals and counts.
    """

    predict: Callable[..., dict[str, np.ndarray]]
    conditions: tuple[DataRequirementItem, ...] = ()

    report: tuple[tuple[str, str, str | None], ...] = field(init=False, repr=False)
    report_footer: ClassVar[str | None] = None
    per_system_only: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def label_requirements(self) -> list[DataRequirementItem]:
        """Return the reference fields needed for this set of metrics."""

    def _build_metrics(
        self,
        errors: Mapping[str, tuple[float, float]],
        *,
        include_per_system: bool,
    ) -> dict[str, EvaluationMetric]:
        """Attach display units in report order and omit unobserved metrics."""
        units = {key: unit for key, _, unit in self.report}
        excluded = () if include_per_system else self.per_system_only
        metrics: dict[str, EvaluationMetric] = {}
        for key in dict.fromkeys((*units, *errors)):
            if key not in errors or key in excluded:
                continue
            value, weight = errors[key]
            if weight:
                metrics[key] = EvaluationMetric(value, weight, units.get(key))
        return metrics

    def predict_batch(
        self, data: TestSystem, batch: dict[str, Any], **kwargs: Any
    ) -> dict[str, np.ndarray]:
        """Bind the registered model conditions to the batch's frame layout."""
        return evaluate_batch(
            self.predict, data, batch, conditions=self.conditions, **kwargs
        )

    @abstractmethod
    def evaluate_chunk(
        self,
        data: TestSystem,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, MetricTotal]:
        """Return additive error totals with their effective weights."""

    def _run_source(
        self,
        data: TestSystem,
        context: ChunkContext,
        numb_test: float,
        totals: WeightedMetrics,
        *,
        uniform_charge_spin: bool = False,
        hessian_output: bool = False,
    ) -> SourceEvaluation:
        """Stream one reader, recording per-source totals without retaining frames."""
        data = data.for_evaluation([*self.conditions, *self.label_requirements()])
        system = context.system
        metrics = WeightedMetrics()
        for chunk in evaluation_batches(
            data,
            uniform_charge_spin=uniform_charge_spin,
            numb_test=numb_test,
            hessian_output=hessian_output,
        ):
            batch = self.evaluate_chunk(data, chunk, context)
            metrics.merge(batch)
            totals.merge(batch)
            context.frame_offset += len(chunk["type"])
            del chunk

        log.info("Evaluated %d frames in %s.", context.frame_offset, system)
        errors = self._build_metrics(metrics.result(), include_per_system=True)
        self.log_errors(errors)
        return SourceEvaluation(
            source=system,
            frames=context.frame_offset,
            metrics=errors,
        )

    def evaluate(
        self,
        systems: EvaluationSource | Iterable[EvaluationSource],
        *,
        type_map: list[str] | None = None,
        shuffle_test: bool = False,
        numb_test: int = 0,
        detail_file: str | PathLike[str] | DetailFiles | None = None,
        uniform_charge_spin: bool = False,
        hessian_output: bool = False,
        model_input: str | InputFile | None = None,
    ) -> DatasetEvaluation:
        """Stream one or more data sources and return pooled and per-source results."""
        if numb_test < 0:
            raise ValueError(f"numb_test must be nonnegative, got {numb_test}.")
        limit = numb_test or float("inf")
        items = (
            (systems,)
            if isinstance(systems, (str, PathLike)) or not isinstance(systems, Iterable)
            else systems
        )
        totals = WeightedMetrics()
        if detail_file is not None:
            if not isinstance(detail_file, DetailFiles):
                detail_file = DetailFiles(Path(detail_file))
            items = tuple(items)
            outputs = detail_file.stage(model_input, items)
        else:
            outputs = nullcontext()
        sources: list[SourceEvaluation] = []
        with outputs as prefix:
            for system in items:
                target = fspath(system) if isinstance(system, PathLike) else system
                for reader, label in iter_test_systems(
                    target,
                    type_map=type_map,
                    shuffle_test=shuffle_test,
                    numb_test=limit,
                ):
                    context = ChunkContext(label, prefix, detail_group=len(sources))
                    sources.append(
                        self._run_source(
                            reader,
                            context,
                            limit,
                            totals,
                            uniform_charge_spin=uniform_charge_spin,
                            hessian_output=hessian_output,
                        )
                    )
            if not sources:
                raise ValueError("At least one system is required for evaluation.")
            metrics = self._build_metrics(totals.result(), include_per_system=False)
        if self.report:
            log.info(
                "Weighted errors across %d system%s",
                len(sources),
                "" if len(sources) == 1 else "s",
            )
            self.log_errors(metrics)
        return DatasetEvaluation(
            model=None,
            head=None,
            output_kind=None,
            readout=None,
            metrics=metrics,
            sources=tuple(sources),
        )

    def log_errors(self, errors: Mapping[str, EvaluationMetric]) -> None:
        """Report each observed quantity in its display unit."""
        for key, label, _ in self.report:
            if key in errors:
                metric = errors[key]
                suffix = f" {metric.unit}" if metric.unit else ""
                log.info("%-22s: %e%s", label, metric.value, suffix)
        if self.report_footer is not None:
            log.info(self.report_footer)
