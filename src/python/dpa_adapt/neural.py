# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prediction and deployment of the downstream task from a neural experiment."""

from __future__ import (
    annotations,
)

import json
import os
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Self,
)

import numpy as np

from deepmd import (
    checkpoint,
    infer,
)
from deepmd.data.dataset import (
    Dataset,
)
from deepmd.metrics.errors import (
    compute_error_stat,
)
from deepmd.train import (
    PublishedCheckpoint,
)
from dpa_adapt.data.loader import (
    data_selection,
)
from dpa_adapt.data.samples import (
    check_condition_sources,
)
from dpa_adapt.scoring import (
    DotDict,
    Variance,
)

if TYPE_CHECKING:
    from deepmd.execution.bindings.models import (
        BaseModel,
    )

RESULT_FILE = "result.json"


def is_writer() -> bool:
    """Use the global rank even after a launcher-owned process group exits."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return int(os.environ.get("RANK", "0")) == 0


@dataclass(frozen=True)
class NeuralModel:
    """The published online checkpoint, formal downstream task and frame output."""

    checkpoint: PublishedCheckpoint
    task: str | None
    output: str
    width: int

    @classmethod
    def load(cls, directory: str | Path) -> Self:
        """Read the experiment record. Each operation verifies the model it opens."""
        root = Path(directory).resolve()
        record = json.loads((root / RESULT_FILE).read_text())
        return cls(
            PublishedCheckpoint(root / record["checkpoint"], record["sha256"]),
            record["task"],
            record["output"],
            record["width"],
        )

    def _restore(self) -> tuple[BaseModel, dict]:
        with self.checkpoint.open() as stream:
            source = checkpoint.read(stream)
        name = source.tasks.resolve(self.task, require_explicit=True)
        if name != self.task:
            raise ValueError(f"Expected formal task {self.task!r}, got {name!r}.")
        model = source.restore(name).eval()
        field = model.model_output_def().def_outp.readout()
        if field is None or field.name != self.output or field.size != self.width:
            raise ValueError(
                f"Expected {self.output!r} of width {self.width} "
                f"in {self.checkpoint.path} for task {self.task!r}."
            )
        return model, source.tasks.definition(name)

    def freeze(self, destination: str | Path = "frozen_model.pt2") -> Path | None:
        """Freeze the selected downstream task on rank zero."""
        if not is_writer():
            return None

        from deepmd.execution.bindings.records import (
            serialize_model,
        )
        from deepmd.export import (
            with_default_suffix,
        )
        from deepmd.export.serialization import (
            export_model_record,
        )
        from deepmd.files import (
            check_output_paths,
        )
        from deepmd.loggers import (
            log_destinations,
        )

        path = Path(with_default_suffix(str(destination), ".pt2")).absolute()
        if path.suffix != ".pt2":
            raise ValueError(f"Expected a .pt2 destination, got {path}.")
        check_output_paths(
            [path, *log_destinations()],
            [self.checkpoint.path, self.checkpoint.path.parent / RESULT_FILE],
        )
        model, params = self._restore()
        path.parent.mkdir(parents=True, exist_ok=True)
        export_model_record(str(path), serialize_model(model, params))
        return path

    def predict(self, data: str | list[str]) -> np.ndarray:
        """Return frame predictions in request order without reading labels."""
        return self._evaluate(data, references=False, include_arrays=True).predictions

    def evaluate(
        self, data: str | list[str], *, include_arrays: bool = True
    ) -> DotDict:
        """Score observed properties or frame total energies in eV.

        The returned arrays preserve every frame. Only rows with a true
        comparable flag contribute to n_valid and the reported metrics.
        """
        return self._evaluate(data, references=True, include_arrays=include_arrays)

    def _evaluate(
        self, data: str | list[str], *, references: bool, include_arrays: bool
    ) -> DotDict:
        systems = data_selection(data, "test_data").systems
        model, _ = self._restore()
        result = DotDict(n_frames=0, n_systems=len(systems))
        predictions, labels, comparable = [], [], []
        variance = Variance()
        absolute = 0.0
        # Discovery has already expanded nested directories in request order.
        with (
            infer.open_session(model) as session,
            Dataset(tuple(Path(path) for path in systems)) as dataset,
        ):
            if references:
                check_condition_sources(
                    dataset.paths, (self.output,), set(session.input_specs)
                )
            for part in infer.iter_predictions(
                session, dataset, outputs=(self.output,), references=references
            ):
                count = len(part.selection)
                result.n_frames += count
                pred = part.result[self.output].reshape(count, self.width)
                if include_arrays:
                    predictions.append(pred)
                if not references:
                    continue
                mask = part.comparable(self.output)
                observation = part.references[self.output]
                if observation is None:
                    if include_arrays:
                        labels.append(np.full_like(pred, np.nan))
                        comparable.append(mask)
                    continue
                ref = observation.values.reshape(pred.shape)
                if include_arrays:
                    labels.append(ref)
                    comparable.append(mask)
                values = ref[mask]
                stat = compute_error_stat(pred[mask], values)
                variance.add(values, stat.squared)
                absolute += stat.absolute

        if include_arrays:
            result.predictions = np.concatenate(predictions)
        if references:
            if not variance.count:
                raise ValueError(f"No comparable observations for {self.output!r}.")
            result.n_valid = variance.count // self.width
            result.mae = absolute / variance.count
            result.rmse = np.sqrt(variance.residual / variance.count)
            if not np.isfinite((result.mae, result.rmse)).all():
                raise ValueError(f"Non-finite MAE or RMSE for {self.output!r}.")
            result.r2 = variance.score()
            if include_arrays:
                result.labels = np.concatenate(labels)
                result.comparable = np.concatenate(comparable)
        return result
