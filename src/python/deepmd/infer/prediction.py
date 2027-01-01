# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select a model once and bind predictions to its state and device."""

from __future__ import (
    annotations,
)

import math
import os
from contextlib import (
    ExitStack,
)
from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
    field,
)
from itertools import (
    chain,
)
from pathlib import (
    Path,
)
from types import (
    MappingProxyType,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Self,
)

from deepmd import (
    checkpoint,
    execution,
)
from deepmd.batch_size import (
    OutOfMemoryError,
)
from deepmd.cache import (
    BoundedCache,
)
from deepmd.device import (
    parameter_placement,
    resolve_device,
)
from deepmd.execution.runtime import (
    torch,
)
from deepmd.execution.runtime.batch_size import (
    AutoBatchSize,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.execution.runtime.target import (
    kernel_target,
)
from deepmd.files import (
    InputFile,
)
from deepmd.infer.arrays import (
    HostResults,
    bind_frames,
    device_frames,
    groups,
)
from deepmd.pretrained import (
    resolve_model_path,
)
from deepmd.quantities import (
    ModelOutputs,
    Prediction,
    QuantitySpec,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
        Sequence,
    )

    from deepmd.deploy.loader import Evaluator as Deployment
    from deepmd.deploy.package import (
        Package,
    )
    from deepmd.dpmodel.descriptor.features import (
        TypeEmbedding,
    )
    from deepmd.execution.binding import (
        Evaluator,
    )
    from deepmd.structures import (
        AtomicFrames,
        FrameRequirements,
    )

type Result = ModelOutputs | Prediction
type BatchSize = int | Literal["auto"]


def _ordered_names(
    names: Sequence[str] | None,
    specs: Mapping[str, QuantitySpec],
    kind: str,
) -> tuple[str, ...]:
    if names is None:
        return ()
    if not names or isinstance(names, str):
        raise ValueError(f"Expected a nonempty sequence of {kind} names, got {names!r}")
    for name in names:
        if not isinstance(name, str) or name not in specs:
            raise ValueError(
                f"Unknown {kind} {name!r}. Available names are {tuple(specs)}"
            )
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate {kind} in {names!r}")
    return tuple(name for name in specs if name in names)


@dataclass(slots=True)
class Prepared:
    """A joint computation bound to the lifetime of one session."""

    _session: Session
    _evaluate: Evaluator | Deployment
    _batch_size: AutoBatchSize | None = None

    @property
    def frame_requirements(self) -> FrameRequirements:
        return self._evaluate.frame_requirements

    @property
    def input_specs(self) -> Mapping[str, FrameRequirements | QuantitySpec]:
        return self._evaluate.input_specs

    def __call__(self, frames: AtomicFrames, **inputs: Any) -> Result:
        """Evaluate device tensors without transferring or splitting the frames."""
        session = self._session
        session._require_open()
        session._check_conditions(frames)
        with (
            kernel_target(session.device),
            session._matmul.applied(training=False),
        ):
            return self._evaluate(frames, **inputs)


@dataclass(frozen=True, slots=True, eq=False)
class Session:
    """One selected task, with reusable functions for different output requests.

    When borrowed is true, model parameters are read directly on each call.
    A device transfer creates an independent snapshot. The caller must finish
    any outstanding reads before modifying borrowed state.
    """

    task: str | None
    type_map: tuple[str, ...]
    device: torch.device
    precision: torch.dtype
    borrowed: bool
    deployed: bool
    source_file: InputFile | None
    reference_columns: Mapping[str, str]
    input_specs: Mapping[str, QuantitySpec]
    output_specs: Mapping[str, QuantitySpec]
    feature_specs: Mapping[str, QuantitySpec]
    _source: torch.nn.Module | Package | None = field(repr=False)
    _resources: ExitStack = field(repr=False)
    _matmul: MatmulPrecisionPolicy = field(repr=False)
    _bindings: BoundedCache[execution.Request, Prepared] = field(
        default_factory=BoundedCache, repr=False
    )

    def _require_open(self) -> None:
        if self._source is None:
            raise RuntimeError("The prediction session is closed")

    def close(self) -> None:
        """Release cached bindings and stop accepting new evaluations."""
        self._bindings.clear()
        object.__setattr__(self, "_source", None)
        self._resources.close()

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    @torch.no_grad()
    def type_embeddings(self) -> dict[str, TypeEmbedding]:
        """Return independent snapshots of the learned tables on this device.

        Keys identify model components. Each table records its element order,
        virtual and padding rows, and the fixed prior when present. The values
        include the learned projection of that prior.
        """
        self._require_open()
        if self.deployed:
            raise ValueError("Type embeddings require a source model")
        with kernel_target(self.device), self._matmul.applied(training=False):
            tables = self._source.type_embeddings()
            if not tables:
                raise ValueError("The selected model has no learned type embeddings")
            return {
                name: table._replace(
                    values=table.values.detach().clone(),
                    prior=None if table.prior is None else table.prior.detach().clone(),
                )
                for name, table in tables.items()
            }

    def prepare(
        self,
        *,
        outputs: Sequence[str] | None = None,
        features: Sequence[str] | None = None,
        target: torch.device | None = None,
    ) -> Prepared:
        """Bind one joint request for direct evaluation on the session device."""
        self._require_open()
        if target is not None and target != self.device:
            raise ValueError(f"Expected execution on {self.device}, got {target}")
        request = execution.Request(
            outputs=_ordered_names(outputs, self.output_specs, "output"),
            features=_ordered_names(features, self.feature_specs, "feature"),
        )
        if request not in self._bindings:
            if self.deployed:
                from deepmd import (
                    deploy,
                )

                evaluate = deploy.load(
                    self._source, request=request, target=self.device
                )
            else:
                evaluate = execution.bind(self._source, request, self.device)
            self._bindings[request] = Prepared(self, evaluate)
        return self._bindings[request]

    def _check_conditions(self, frames: AtomicFrames) -> None:
        if frames.conditions and (
            unknown := frames.conditions.keys() - self.input_specs.keys()
        ):
            raise ValueError(f"Unknown model conditions {sorted(unknown)}")

    def iter_batches(
        self,
        frames: AtomicFrames,
        *,
        outputs: Sequence[str] | None = None,
        features: Sequence[str] | None = None,
        batch_size: BatchSize = "auto",
    ) -> Iterator[tuple[slice, Result]]:
        """Yield each successful frame interval and its device results once."""
        evaluate = self.prepare(outputs=outputs, features=features)
        if batch_size != "auto" and (type(batch_size) is not int or batch_size < 1):
            raise ValueError(
                f"Expected a positive frame count or 'auto', got {batch_size!r}"
            )
        self._check_conditions(frames)
        frames = bind_frames(
            frames, self.type_map, evaluate.frame_requirements, self._source
        )

        def compute(count: int, start: int) -> tuple[int, Result]:
            selected = (
                frames
                if count == frames.nframes
                else frames.take(slice(start, start + count))
            )
            inputs = device_frames(selected, periodic, self.device, self.precision)
            return count, evaluate(inputs)

        if batch_size == "auto" and evaluate._batch_size is None:
            evaluate._batch_size = AutoBatchSize(device=self.device, silent=True)
        start = 0
        for end, width, periodic in groups(frames):
            fixed = (
                evaluate._evaluate.entry(periodic).frame_count if self.deployed else 0
            )
            if fixed and (
                (end - start) % fixed or (batch_size != "auto" and batch_size < fixed)
            ):
                raise ValueError(
                    f"Deployment requires batches of {fixed} frames, got "
                    f"{end - start} frames with batch_size={batch_size!r}"
                )
            while start < end:
                if fixed:
                    count, result = compute(fixed, start)
                elif batch_size == "auto":
                    try:
                        count, result = evaluate._batch_size.execute(
                            compute, start, width, max_nframes=end - start
                        )
                    except OutOfMemoryError as error:
                        raise OutOfMemoryError(
                            f"Frame {start} on {self.device} for outputs={outputs}, "
                            f"features={features}: {error}"
                        ) from error
                    if not count:
                        continue
                else:
                    count, result = compute(min(batch_size, end - start), start)
                yield slice(start, start + count), result
                del result
                start += count

    def predict(
        self,
        frames: AtomicFrames,
        *,
        outputs: Sequence[str] | None = None,
        features: Sequence[str] | None = None,
        batch_size: BatchSize = "auto",
    ) -> Result:
        """Return named NumPy results in the input frame and atom order.

        Request at least one output or feature. When both are requested,
        the two mappings are available separately as outputs and features.
        Manual batch sizes count whole frames. Automatic batching retries
        only uncommitted frames after a recoverable allocation failure.
        """
        physical = HostResults(frames)
        representations = HostResults(frames)
        for rows, batch in self.iter_batches(
            frames, outputs=outputs, features=features, batch_size=batch_size
        ):
            if isinstance(batch, Prediction):
                physical.put(rows, batch.outputs)
                representations.put(rows, batch.features)
            else:
                physical.put(rows, batch)
            del batch
        if outputs is not None and features is not None:
            return Prediction(physical.result(), representations.result())
        return physical.result()


@torch.inference_mode(False)
def open_session(
    source: str | os.PathLike[str] | torch.nn.Module | checkpoint.Checkpoint | Package,
    *,
    task: str | None = None,
    device: str | torch.device | None = None,
    neighbor_skin: float = 0.0,
    expected: str | None = None,
) -> Session:
    """Select a task from a local checkpoint, a live model or a deployment.

    A named checkpoint requires an explicit task or a unique Default.
    An in-memory model already represents a selected task. A session on
    the same device borrows it without modifying its mode or parameters.
    For a deployment, expected pins the generation to a known identity.
    """
    if task is not None and (not isinstance(task, str) or not task.strip()):
        raise ValueError(f"Expected a task name, got {task!r}")
    if not math.isfinite(neighbor_skin) or neighbor_skin < 0:
        raise ValueError("neighbor_skin must be finite and nonnegative")
    if neighbor_skin:
        raise ValueError("This execution target does not support neighbor reuse")
    file = None
    if isinstance(source, (str, os.PathLike)):
        path = resolve_model_path(Path(source), suffixes=(".pt", ".pt2"))
        if path.endswith(".pt"):
            source = checkpoint.read(path)
        else:
            file = InputFile(path)
    if isinstance(source, (torch.nn.Module, checkpoint.Checkpoint)):
        if expected is not None:
            raise ValueError("A deployment identity requires a .pt2 archive")
        return _open_model(source, task, device)

    from deepmd.deploy.package import (
        Package,
        open_package,
    )

    with ExitStack() as resources:
        if file is not None:
            source = resources.enter_context(open_package(file.path, expected=expected))
        if not isinstance(source, Package):
            raise TypeError(
                f"Expected a model or deployment, got {type(source).__name__}"
            )
        info = source.info
        if expected is not None and expected != info.identity:
            raise ValueError(f"Expected deployment {expected!r}, got {info.identity!r}")
        if task is not None and task != info.task:
            raise ValueError(f"Expected deployment task {info.task!r}, got {task!r}")
        devices = {entry.device for entry in info.entries}
        if device is None and "DEVICE" not in os.environ and devices == {"cpu"}:
            device = "cpu"
        target = resolve_device(device)
        dtypes = {
            slot.dtype
            for entry in info.entries
            if entry.device == target.type
            for slot in entry.inputs
            if slot.name == "positions"
        }
        if len(dtypes) != 1:
            raise ValueError(
                f"Expected a single coordinate precision on {target}, got {dtypes}"
            )
        return Session(
            task=info.task,
            type_map=info.type_map,
            device=target,
            precision=getattr(torch, dtypes.pop()),
            borrowed=False,
            deployed=True,
            source_file=file,
            reference_columns=MappingProxyType(info.reference_columns),
            input_specs=MappingProxyType({}),
            output_specs=MappingProxyType(info.output_specs),
            feature_specs=MappingProxyType({}),
            _source=source,
            _matmul=MatmulPrecisionPolicy(
                False, device=target, eval_precision="highest"
            ),
            _resources=resources.pop_all(),
        )


def _open_model(
    source: checkpoint.Checkpoint | torch.nn.Module,
    task: str | None,
    device: str | torch.device | None,
) -> Session:
    borrowed = False
    file = None
    if isinstance(source, checkpoint.Checkpoint):
        name = source.tasks.resolve(task)
        task = source.tasks.definition(name).get("task")
        file = source.source_file
        target = resolve_device(device)
        with (
            kernel_target(target),
            parameter_placement(torch.device("cpu")),
            torch.random.fork_rng(devices=[]),
        ):
            model = source.restore(name).eval().to(target)
    else:
        selected = getattr(source, "definition", {}).get("task")
        if task is not None and task != selected:
            raise ValueError(f"The supplied model has task {selected!r}, got {task!r}")
        task = selected
        states = {t.device for t in chain(source.parameters(), source.buffers())}
        if device is None and "DEVICE" not in os.environ and len(states) == 1:
            device = next(iter(states))
        target = resolve_device(device)
        borrowed = not states.difference({target})
        if not borrowed:
            model = deepcopy(source).to(target).eval()
        elif any(module.training for module in source.modules()):
            # The module modes are private, while every weight and statistic
            # retains the original tensor identity across in-place updates.
            state = chain(source.parameters(), source.buffers())
            model = deepcopy(source, {id(t): t for t in state}).eval()
        else:
            model = source

    precision = os.environ.get("DP_INTERFACE_PREC", "high").lower()
    if precision not in ("high", "low"):
        raise ValueError(f"Expected DP_INTERFACE_PREC=high or low, got {precision!r}")
    return Session(
        task=task,
        type_map=tuple(model.get_type_map()),
        device=target,
        precision=torch.float32 if precision == "low" else torch.float64,
        borrowed=borrowed,
        deployed=False,
        source_file=file,
        reference_columns=MappingProxyType(getattr(model, "reference_columns", {})),
        input_specs=MappingProxyType(model.input_specs),
        output_specs=MappingProxyType(model.output_specs),
        feature_specs=MappingProxyType(model.feature_specs),
        _source=model,
        _resources=ExitStack(),
        _matmul=MatmulPrecisionPolicy(False, device=target),
    )
