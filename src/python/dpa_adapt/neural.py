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

from deepmd.evaluation.inputs import (
    model_conditions,
)
from deepmd.execution.checkpoint import (
    load_model_state,
    select_checkpoint_head,
)
from deepmd.train import (
    PublishedCheckpoint,
)
from dpa_adapt.data.loader import (
    data_selection,
)
from dpa_adapt.evaluation import (
    DotDict,
    ReadoutTester,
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
class NeuralTask:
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
        from deepmd.execution.bindings.factory import (
            restore_model_state,
        )

        with self.checkpoint.open() as stream:
            selected = select_checkpoint_head(
                load_model_state(stream), self.task, require_head=True
            )
        if selected.head != self.task:
            raise ValueError(
                f"Expected formal task {self.task!r}, got {selected.head!r}."
            )
        model = restore_model_state(selected.state).eval()
        field = model.model_output_def().def_outp.readout()
        if field is None or field.name != self.output or field.size != self.width:
            raise ValueError(
                f"Expected {self.output!r} of width {self.width} "
                f"in {self.checkpoint.path} for task {self.task!r}."
            )
        return model, selected.params

    def freeze(self, output: str | Path = "frozen_model.pt2") -> Path | None:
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

        path = Path(with_default_suffix(str(output), ".pt2")).absolute()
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
        from deepmd.infer import (
            DeepEval,
        )

        systems = data_selection(data, "test_data").systems
        module, _ = self._restore()
        with DeepEval(module) as model:
            tester = ReadoutTester(
                predict=model.predict,
                conditions=model_conditions(model),
                label=self.output,
                width=self.width,
                collect_arrays=include_arrays,
                references=references,
            )
            errors = tester.evaluate(
                systems,
                type_map=model.get_type_map(),
                uniform_charge_spin=model.requires_uniform_charge_spin,
            ).metrics

        result = DotDict(n_frames=tester.n_frames, n_systems=len(systems))
        if include_arrays:
            result.predictions = np.concatenate(tester.predictions)
        if references:
            if not errors:
                raise ValueError(f"No comparable observations for {self.output!r}.")
            if not np.isfinite((errors["mae"].value, errors["rmse"].value)).all():
                raise ValueError(f"Non-finite MAE or RMSE for {self.output!r}.")
            result.n_valid = tester.variance.count // self.width
            result.mae = errors["mae"].value
            result.rmse = errors["rmse"].value
            result.r2 = tester.variance.score()
            if include_arrays:
                result.labels = np.concatenate(tester.labels)
                result.comparable = np.concatenate(tester.comparable)
        return result
