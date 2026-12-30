# SPDX-License-Identifier: LGPL-3.0-or-later
"""Live and deployed graph programs and their output requests."""

from __future__ import (
    annotations,
)

import io
from contextvars import (
    ContextVar,
)
from dataclasses import (
    dataclass,
)
from enum import (
    IntEnum,
)
from functools import (
    cache,
    cached_property,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.output_def import (
    OutputVariableCategory,
    OutputVariableDef,
)
from deepmd.execution.kernels.dispatch import (
    kernel_target,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from torch._inductor.package import (
        AOTICompiledModel,
    )

    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )
    from deepmd.execution.graph import (
        GraphInputs,
    )
    from deepmd.execution.programs.executor import (
        ModelExecutor,
    )
    from deepmd.execution.runtime.budget import (
        AutoBatchSize,
    )


def load_package(source: str | bytes, device: torch.device) -> AOTICompiledModel:
    """Bind an on-disk or nested AOTInductor package to the selected device."""
    from torch._inductor import (
        aoti_load_package,
    )

    return aoti_load_package(
        io.BytesIO(source) if isinstance(source, bytes) else source,
        run_single_threaded=True,
        device_index=device.index if device.index is not None else -1,
    )


@dataclass
class LiveGraph:
    """Evaluate named graph inputs with the selected head's live weights."""

    model: torch.nn.Module
    device: torch.device
    compile_eval: bool

    @cached_property
    def executor(self) -> ModelExecutor | None:
        """Share compiled predictions and derivative traces within this session."""
        if not self.compile_eval:
            return None
        from deepmd.execution.programs.capabilities import (
            check_compile_torch_version,
        )
        from deepmd.execution.programs.executor import (
            ModelExecutor,
        )

        check_compile_torch_version()
        return ModelExecutor(self.model, compile_eval=True)

    def __call__(
        self,
        inputs: GraphInputs,
        topologies: dict[str, Topology],
        n_global: torch.Tensor | None,
        *,
        request: frozenset[str],
        do_atomic_virial: bool,
    ) -> dict[str, torch.Tensor]:
        # Python coordinates enter a bounded search in double precision,
        # independently of the working precision of the selected endpoints.
        graph = inputs.graph
        input_precision = (
            torch.float64
            if graph.selection is not None or graph.coord is not None
            else None
        )
        with kernel_target(self.device):
            return inputs.evaluate(
                self.model,
                topologies,
                executor=self.executor,
                do_atomic_virial=do_atomic_virial,
                request=request,
                n_global=n_global,
                input_precision=input_precision,
            )


class BoxedGraph:
    """Resolve a flat tensor input and named output schema once per package."""

    def __init__(
        self,
        package: AOTICompiledModel,
        device: torch.device,
        output_keys: tuple[str, ...],
        checkpoint: bytes | None = None,
    ) -> None:
        self._checkpoint = checkpoint
        self.device = device
        self.loader = package.loader
        self.output_keys = output_keys

    def __call__(self, *args: torch.Tensor | None) -> dict[str, torch.Tensor]:
        # boxed_run steals the list. The persistent inputs keep their owners.
        out = self.loader.boxed_run([x for x in args if x is not None])
        return dict(zip(self.output_keys, out, strict=True))

    @cached_property
    def checkpoint(self) -> BoxedGraph:
        """Load the lower-memory program on the first frame that needs it."""
        if self._checkpoint is None:
            raise RuntimeError("The graph has no checkpointed program")
        runner = load_package(self._checkpoint, self.device)
        self._checkpoint = None
        return BoxedGraph(runner, self.device, self.output_keys)


class _Tally(IntEnum):
    """Native LocalNodeExtent reduction and derivative scope."""

    FORCES = 0
    GLOBAL = 1
    ATOMIC = 2
    ENERGY_ONLY = 3


@dataclass(frozen=True)
class GraphRequest:
    """Resolve the axes and derivative work of a set of public graph outputs."""

    keys: tuple[str, ...]
    requested: frozenset[str]
    frame_keys: frozenset[str]
    tally: _Tally
    hessian: bool

    @classmethod
    def select(
        cls,
        keys: tuple[str, ...],
        fields: dict[str, OutputVariableDef],
    ) -> GraphRequest:
        """Bind a request to the model's physical output definitions."""
        frame_keys = frozenset(key for key in keys if not fields[key].atomic)
        categories = {fields[key].category for key in keys}
        if OutputVariableCategory.DERV_C in categories:
            tally = _Tally.ATOMIC
        elif OutputVariableCategory.DERV_C_REDU in categories:
            tally = _Tally.GLOBAL
        elif categories.intersection(
            (OutputVariableCategory.DERV_R, OutputVariableCategory.DERV_R_MAG)
        ):
            tally = _Tally.FORCES
        else:
            tally = _Tally.ENERGY_ONLY
        return cls(
            keys,
            frozenset(keys),
            frame_keys,
            tally,
            OutputVariableCategory.DERV_R_DERV_R in categories,
        )

    @property
    def atomic_virial(self) -> bool:
        return self.tally == _Tally.ATOMIC

    def evaluate(
        self,
        program: LiveGraph | BoxedGraph | torch.nn.Module,
        inputs: tuple,
        *,
        bind_tally: bool = False,
        batch_size: AutoBatchSize | None = None,
    ) -> dict[str, torch.Tensor]:
        """Limit live derivatives without changing an exported program's ABI."""
        if isinstance(program, LiveGraph):
            with torch.set_grad_enabled(self.tally != _Tally.ENERGY_ONLY):
                return program(
                    *inputs,
                    request=self.requested,
                    do_atomic_virial=self.atomic_virial,
                )
        if not bind_tally or (self.atomic_virial and batch_size is None):
            return program(*inputs)

        # Complete canonical frames share one count tensor for n_node and
        # n_local. The fused operator looks up its request by that address.
        types, _, local = inputs[:3]
        assert types is not None and local is not None
        # Without a source transpose, the native default already stops at
        # the frame virial. Automatic batching still needs workspace feedback.
        if batch_size is None and self.tally is _Tally.GLOBAL:
            source_ptr = inputs[6]
            assert source_ptr is not None
            if source_ptr.numel() != types.numel() + 1:
                return program(*inputs)
        result: dict[str, torch.Tensor]

        def submit(checkpoint: bool) -> None:
            nonlocal result
            result = program(*inputs)

        token = _submission.set(submit)
        try:
            fraction = _session_type().submit(local, types.numel(), int(self.tally))
        finally:
            _submission.reset(token)
        if batch_size is not None:
            batch_size.observe_workspace(fraction)
        return result


# Direct calls, warmup and capture enter Python. Replay runs on the device.
# The context belongs to the submitting thread and holds no model between calls.
_submission: ContextVar[Callable[[bool], None]] = ContextVar("graph_submission")


@cache
def _session_type() -> Any:
    @torch.library.impl("deepmd::_graph_submit", "CUDA")
    def submit(n_local: torch.Tensor, checkpoint: bool) -> None:
        _submission.get()(checkpoint)

    return torch.classes.deepmd.GraphSession
