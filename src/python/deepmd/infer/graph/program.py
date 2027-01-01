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

from deepmd.execution.contract import (
    CanonicalRoute,
    resolve_canonical_lower,
)
from deepmd.execution.layers.module import (
    TensorVersions,
    tensor_versions,
)
from deepmd.execution.programs.layout import (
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
from deepmd.execution.runtime.target import (
    cuda_device,
    kernel_target,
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

    from deepmd.batch_size import (
        AutoBatchSize,
    )
    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )
    from deepmd.dpmodel.output_def import (
        ModelOutputDef,
        OutputRequest,
    )
    from deepmd.execution.programs.graph import (
        GraphInputs,
    )
    from deepmd.execution.runtime.communication import (
        Domain,
    )
    from deepmd.execution.runtime.precision import (
        MatmulPrecisionPolicy,
    )


@dataclass
class LiveGraph:
    """Evaluate named graph inputs with the selected head's live weights."""

    model: torch.nn.Module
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
        if self.route is not None and not self._shared:
            self._versions = tensor_versions(self.model)
            self._shared = True
        return self.model

    def refresh_weights(
        self,
        precision: MatmulPrecisionPolicy,
        release: Callable[[], None],
    ) -> None:
        """Retire captures before replacing their modules or packed weights."""
        if not self._shared:
            return
        assert self.route is not None
        versions = tensor_versions(self.model)
        if versions is not None and versions == self._versions:
            return
        # A replacement may change the descriptor and fitting references.
        # The session retains the kernel policy selected when it opened.
        route = resolve_canonical_lower(self.model, device=self.route.device, live=True)
        if (
            route.engine is not self.route.engine
            or route.fitting != self.route.fitting
            or route.readout != self.route.readout
            or route.requires_source_csr != self.route.requires_source_csr
            or route.requires_reciprocal != self.route.requires_reciprocal
        ):
            raise ValueError("The model layout changed. Open a new inference session.")
        release()
        self.bind_weights(route, precision)
        self._versions = versions

    @torch.no_grad()
    def canonical(
        self, inputs: CanonicalInputs, do_atomic_virial: bool
    ) -> dict[str, torch.Tensor]:
        """Submit the live graph with its original integer source indices."""
        return self.model._evaluate_canonical_graph(
            self.route, inputs, do_atomic_virial=do_atomic_virial
        )

    def __call__(
        self,
        inputs: GraphInputs,
        topologies: dict[str, Topology],
        n_global: torch.Tensor | None,
        domain: Domain | None = None,
        *,
        request: GraphRequest,
    ) -> dict[str, torch.Tensor]:
        return inputs.evaluate(
            self.model,
            topologies,
            do_atomic_virial=request.atomic_virial,
            request=request.requested,
            fields=request.fields,
            n_global=n_global,
            comm_dict=domain,
            input_precision=inputs.external_precision,
        )


class BoxedGraph:
    """Resolve a flat tensor input and named output schema once per package."""

    def __init__(
        self,
        package: AOTICompiledModel,
        device: torch.device,
        output_keys: tuple[str, ...],
        load_recompute_program: Callable[[], AOTICompiledModel] | None = None,
    ) -> None:
        self._load_recompute_program = load_recompute_program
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
    def recompute_program(self) -> BoxedGraph:
        """Load the lower-memory program on the first frame that needs it."""
        if self._load_recompute_program is None:
            raise RuntimeError("The graph has no checkpointed program")
        runner = self._load_recompute_program()
        self._load_recompute_program = None
        return BoxedGraph(runner, self.device, self.output_keys)


GraphProgram = LiveGraph | BoxedGraph | torch.nn.Module


@dataclass(frozen=True)
class GraphRequest:
    """Physical outputs and derivative requirements of one graph evaluation."""

    keys: tuple[str, ...]
    requested: frozenset[str]
    per_frame_keys: frozenset[str]
    fields: OutputRequest

    @classmethod
    def select(
        cls,
        keys: tuple[str, ...],
        output_def: ModelOutputDef,
        output_kind: str,
    ) -> GraphRequest:
        """Bind public output names to the model's physical output definitions."""
        requested = frozenset(keys)
        hessian = output_kind == "ener" and "hessian" in requested
        public = {
            target: field
            for field, target, _ in output_def.public_fields(
                output_kind, hessian=hessian
            )
            if target in requested
        }
        per_frame_keys = frozenset(key for key in keys if not public[key].atomic)
        magnetic = any(field.magnetic for field in output_def.def_outp.values())
        fields = output_def.def_outp.request(
            requested,
            output_kind,
            do_atomic_virial=True,
            magnetic=magnetic,
            second_derivatives=hessian,
        )
        return cls(keys, requested, per_frame_keys, fields)

    @property
    def atomic_virial(self) -> bool:
        return self.fields.atom_virial

    @property
    def hessian(self) -> bool:
        return self.fields.second


class _Tally(IntEnum):
    """Native LocalNodeExtent reduction and derivative scope."""

    FORCES = 0
    GLOBAL = 1
    ATOMIC = 2
    ENERGY_ONLY = 3


def native_tally(fields: OutputRequest) -> _Tally:
    """Map physical derivative dependencies to the native reduction scope."""
    if fields.atom_virial:
        return _Tally.ATOMIC
    if fields.virial:
        return _Tally.GLOBAL
    if fields.force or fields.magnetic or fields.second:
        return _Tally.FORCES
    return _Tally.ENERGY_ONLY


def matmul_scope(
    program: GraphProgram, precision: MatmulPrecisionPolicy
) -> AbstractContextManager[None]:
    """A compiled package preserves the host's external BLAS settings."""
    return (
        host_matmul_precision()
        if isinstance(program, BoxedGraph)
        else precision.applied(training=False)
    )


def invoke_program(
    program: GraphProgram,
    inputs: CanonicalInputs | tuple,
    request: GraphRequest,
) -> dict[str, torch.Tensor]:
    """Invoke a bound graph program with precision already applied by the caller."""
    if isinstance(program, BoxedGraph):
        args = (
            inputs.deployment_slots() if isinstance(inputs, CanonicalInputs) else inputs
        )
        return program._run(*args)
    if isinstance(program, LiveGraph):
        if program.route is None:
            with torch.no_grad():
                return program(*inputs, request=request)
        assert isinstance(inputs, CanonicalInputs)
        return program.canonical(inputs, request.atomic_virial)
    args = inputs.tensor_args() if isinstance(inputs, CanonicalInputs) else inputs
    return program(*args)


def submit_program(
    program: GraphProgram,
    inputs: CanonicalInputs | tuple,
    request: GraphRequest,
    precision: MatmulPrecisionPolicy,
    *,
    bind_tally: bool = False,
    batch_size: AutoBatchSize | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate a program, binding native reduction scope and workspace tracking."""
    with matmul_scope(program, precision):
        if not bind_tally:
            return invoke_program(program, inputs, request)
        assert isinstance(inputs, CanonicalInputs)
        tally = native_tally(request.fields)
        if tally is _Tally.ATOMIC and batch_size is None:
            return invoke_program(program, inputs, request)
        # Without a source transpose, the native default already stops at
        # the frame virial. Automatic batching can still request an estimate.
        nodes = inputs.atype.numel()
        if (
            batch_size is None
            and tally is _Tally.GLOBAL
            and inputs.source_row_ptr.numel() != nodes + 1
        ):
            return invoke_program(program, inputs, request)
        result: dict[str, torch.Tensor]

        def submit(checkpoint: bool) -> None:
            nonlocal result
            result = invoke_program(program, inputs, request)

        # The fused operator identifies the request by the address of n_local.
        with GraphSubmission(submit):
            fraction = graph_session_type().submit(inputs.n_local, nodes, int(tally))
        if batch_size is not None:
            # An operator may report its peak workspace fraction. Zero
            # indicates that no estimate is available for this submission.
            batch_size.observe_workspace(fraction)
        return result
