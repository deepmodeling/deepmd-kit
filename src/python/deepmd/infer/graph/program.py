# SPDX-License-Identifier: LGPL-3.0-or-later
"""Live and deployed graph programs and their output requests."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    field,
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
from deepmd.execution.bindings.module import (
    TensorVersions,
    tensor_versions,
)
from deepmd.execution.kernels.dispatch import (
    cuda_device,
    kernel_target,
)
from deepmd.execution.programs.archive import (
    load_package,
)
from deepmd.execution.programs.contract import (
    CanonicalInputs,
    CanonicalRoute,
    resolve_canonical_lower,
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
    from contextlib import (
        AbstractContextManager,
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
    route: CanonicalRoute | None = None

    _shared: bool = field(default=False, init=False)
    _versions: TensorVersions | None = field(default=None, init=False)

    def bind_weights(
        self, route: CanonicalRoute, precision: MatmulPrecisionPolicy
    ) -> None:
        """Pack live weights on their target under the session's precision."""
        assert route.device is not None
        with (
            torch.no_grad(),
            kernel_target(route.device),
            precision.applied(training=False),
        ):
            self.route = route.prepare_weights(snapshot=False)

    def share_model(self) -> torch.nn.Module:
        """Track live constants once another owner can update their storage."""
        if not self._shared and (self.route is not None or self.compile_eval):
            self._versions = self._weight_versions()
            self._shared = True
        return self.model

    def _weight_versions(self) -> TensorVersions | None:
        return tensor_versions(self.model, track_updates=self.route is not None)

    def refresh_weights(
        self,
        precision: MatmulPrecisionPolicy,
        release: Callable[[], None],
    ) -> None:
        """Retire captures before replacing their modules or packed weights."""
        if not self._shared:
            return
        versions = self._weight_versions()
        if versions is not None and versions == self._versions:
            return
        if self.route is None:
            self.__dict__.pop("executor", None)
        else:
            # A replacement may change the descriptor and fitting references.
            # The session retains the kernel policy selected when it opened.
            route = resolve_canonical_lower(
                self.model, device=self.route.device, live=True
            )
            if (
                route.engine is not self.route.engine
                or route.readout != self.route.readout
            ):
                raise ValueError(
                    "The model layout changed. Open a new inference session."
                )
            release()
            self.bind_weights(route, precision)
        self._versions = versions

    @torch.no_grad()
    def canonical(
        self, inputs: CanonicalInputs, do_atomic_virial: bool
    ) -> dict[str, torch.Tensor]:
        """Submit the bound native call in the same field order as deployment."""
        return self.model._evaluate_canonical_graph(
            self.route, **inputs._asdict(), do_atomic_virial=do_atomic_virial
        )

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

    def matmul_scope(
        self, program: LiveGraph | BoxedGraph | torch.nn.Module
    ) -> AbstractContextManager[None]:
        """A compiled package preserves the host's external BLAS settings."""
        return (
            host_matmul_precision()
            if isinstance(program, BoxedGraph)
            else self.precision.applied(training=False)
        )

    def evaluate(
        self,
        program: LiveGraph | BoxedGraph | torch.nn.Module,
        inputs: tuple,
        *,
        bind_tally: bool = False,
        batch_size: AutoBatchSize | None = None,
    ) -> dict[str, torch.Tensor]:
        """Limit live derivatives without changing an exported program's ABI."""
        with self.matmul_scope(program):
            if isinstance(program, BoxedGraph):
                run, args = program._run, inputs
            elif isinstance(program, LiveGraph):
                if program.route is None:
                    with torch.set_grad_enabled(self.tally != _Tally.ENERGY_ONLY):
                        return program(
                            *inputs,
                            request=self.requested,
                            do_atomic_virial=self.atomic_virial,
                        )
                run, args = program.canonical, (inputs, self.atomic_virial)
            else:
                run = program
                args = (
                    inputs.tensor_args()
                    if isinstance(inputs, CanonicalInputs)
                    else inputs
                )
            if not bind_tally:
                return run(*args)
            return self._submit(run, inputs, args, batch_size)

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
