# SPDX-License-Identifier: LGPL-3.0-or-later
"""Live and deployed graph programs and their output requests."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from enum import (
    IntEnum,
)
from functools import (
    cached_property,
)
from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.output_def import (
    OutputVariableCategory,
    OutputVariableDef,
)
from deepmd.execution.kernels.dispatch import (
    cuda_device,
)
from deepmd.execution.programs.archive import (
    load_package,
)
from deepmd.execution.programs.contract import (
    CanonicalInputs,
)
from deepmd.execution.runtime import (
    torch,
)
from deepmd.execution.runtime.precision import (
    host_matmul_precision,
)
from deepmd.execution.runtime.submission import (
    GraphSubmission,
    graph_session_type,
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
    from deepmd.evaluation.budget import (
        AutoBatchSize,
    )
    from deepmd.execution.graph import (
        GraphInputs,
    )
    from deepmd.execution.programs.executor import (
        ModelExecutor,
    )
    from deepmd.execution.runtime.precision import (
        MatmulPrecisionPolicy,
    )


@dataclass
class LiveGraph:
    """Evaluate named graph inputs with the selected head's live weights."""

    model: torch.nn.Module
    compile_eval: bool

    @cached_property
    def executor(self) -> ModelExecutor | None:
        """Share compiled predictions and derivative traces within this session."""
        if not self.compile_eval:
            return None
        from deepmd.execution.programs.executor import (
            ModelExecutor,
        )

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
        return inputs.evaluate(
            self.model,
            topologies,
            executor=self.executor,
            do_atomic_virial=do_atomic_virial,
            request=request,
            n_global=n_global,
            input_precision=inputs.external_precision,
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
        with cuda_device(self.device), host_matmul_precision():
            # A thread calling get_model() directly may have the right device
            # index but no active driver context for the packaged kernels.
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device)
            return self._run(*args)

    def _run(self, *args: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Invoke the program with device and precision bound by the caller."""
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
    per_frame_keys: frozenset[str]
    tally: _Tally
    hessian: bool
    precision: MatmulPrecisionPolicy

    @classmethod
    def select(
        cls,
        keys: tuple[str, ...],
        fields: dict[str, OutputVariableDef],
        precision: MatmulPrecisionPolicy,
    ) -> GraphRequest:
        """Bind a request to the model's physical output definitions."""
        per_frame_keys = frozenset(key for key in keys if not fields[key].atomic)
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
            per_frame_keys,
            tally,
            OutputVariableCategory.DERV_R_DERV_R in categories,
            precision,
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
        # AOTInductor fixes generated kernels at compilation. External BLAS
        # calls in the package still read the host's matmul precision.
        if isinstance(program, BoxedGraph):
            with host_matmul_precision():
                if not bind_tally:
                    return program._run(*inputs)
                return self._submit(program._run, inputs, inputs, batch_size)

        with self.precision.applied(training=False):
            if isinstance(program, LiveGraph):
                with torch.set_grad_enabled(self.tally != _Tally.ENERGY_ONLY):
                    return program(
                        *inputs,
                        request=self.requested,
                        do_atomic_virial=self.atomic_virial,
                    )
            args = (
                inputs.tensor_args() if isinstance(inputs, CanonicalInputs) else inputs
            )
            if not bind_tally:
                return program(*args)
            return self._submit(program, inputs, args, batch_size)

    def _submit(
        self,
        program: Callable[..., dict[str, torch.Tensor]],
        inputs: CanonicalInputs,
        args: tuple,
        batch_size: AutoBatchSize | None,
    ) -> dict[str, torch.Tensor]:
        """Bind the requested tally to the canonical graph's owned atom counts."""
        if self.atomic_virial and batch_size is None:
            return program(*args)

        # Without a source transpose, the native default already stops at
        # the frame virial. Automatic batching can still request an estimate.
        nodes = inputs.atype.numel()
        if (
            batch_size is None
            and self.tally is _Tally.GLOBAL
            and inputs.source_row_ptr.numel() != nodes + 1
        ):
            return program(*args)
        result: dict[str, torch.Tensor]

        def submit(checkpoint: bool) -> None:
            nonlocal result
            result = program(*args)

        # The fused operator identifies the request by the address of n_local.
        with GraphSubmission(submit):
            fraction = graph_session_type().submit(
                inputs.n_local, nodes, int(self.tally)
            )
        if batch_size is not None:
            # An operator may report its peak workspace fraction. Zero
            # indicates that no estimate is available for this submission.
            batch_size.observe_workspace(fraction)
        return result
