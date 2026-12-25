# SPDX-License-Identifier: LGPL-3.0-or-later
"""Task-local compilation of differentiable regions adjoining a CUDA descriptor."""

from __future__ import (
    annotations,
)

from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.utils.neighbor_graph import (
    PME_MESH,
    flatten_topologies,
)
from deepmd.pt.utils.compile_compat import (
    apply_global_compile_patches,
    build_inductor_compile_options,
    build_make_fx_decompositions,
    rebuild_graph_module,
    relax_views_to_reshapes,
    replace_sym_numel_with_method,
    strip_saved_tensor_detach,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from typing_extensions import (
        Self,
    )

    from deepmd.dpmodel.utils.neighbor_graph.topology import (
        Topology,
    )

_active: ContextVar[CompiledRegion | None] = ContextVar("compiled_region", default=None)


def topology_inputs(topologies: dict[str, Topology]) -> tuple[torch.Tensor, ...]:
    """Trace geometry derivatives inside the lower without training its inputs."""
    return tuple(
        x.detach() if x.requires_grad else x for x in flatten_topologies(topologies)
    )


def pme_mesh_regime(topologies: dict[str, Topology]) -> str | None:
    """Return the PME operator regime for tracing, or ``None`` without a mesh."""
    mesh = topologies.get(PME_MESH)
    return None if mesh is None else mesh.regime()


def compile_lower(
    traced_lower: torch.fx.GraphModule,
    compile_opts: dict[str, Any] | None,
    extra_options: dict[str, Any] | None = None,
) -> torch.nn.Module:
    """Compile a traced lower with differentiable geometry and dynamic strides."""
    # make_fx inserts aten.detach.default for saved tensors used in the
    # decomposed autograd.grad backward ops.  These detach nodes break
    # second-order gradient flow (d(force)/d(params) for force training).
    # The tracer differentiates with respect to geometry leaves. Removing
    # the detach nodes restores the path to every trainable parameter.
    strip_saved_tensor_detach(traced_lower, remove_all=True)
    # Fake strides can make make_fx specialize a reshape to an aten.view that
    # is invalid for a runtime transpose. Keep view-compatible cases free and
    # permit a materializing reshape only when the runtime layout requires it.
    relax_views_to_reshapes(traced_lower)
    # Dynamo breaks the graph at an aten.sym_numel of a tensor whose shape it
    # has specialized, which happens in a batch of one frame. Tensor.numel is
    # traced within the frame for every shape.
    replace_sym_numel_with_method(traced_lower)
    # Rebuild into a fresh graph to eliminate stale C-level node pointers
    # left by erase_node(), which can cause segfaults during dynamo re-trace.
    traced_lower = rebuild_graph_module(traced_lower)

    # This is the common boundary immediately before every pt_expt
    # ``torch.compile`` call. Applying the idempotent process-global patches
    # here leaves eager-only imports untouched while still preceding all
    # Dynamo and Inductor configuration reads.
    apply_global_compile_patches()

    # Keep pt_expt training on the same compiler contract as the PT SeZM path.
    inductor_options = build_inductor_compile_options(inference=False)
    if extra_options:
        inductor_options.update(extra_options)
    if compile_opts:
        inductor_options.update(compile_opts)

    return torch.compile(
        traced_lower,
        backend="inductor",
        dynamic=True,
        options=inductor_options,
    )


def region_grad(
    outputs: tuple[torch.Tensor, ...],
    inputs: tuple[torch.Tensor, ...],
    seeds: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor | None, ...]:
    """Apply a nested VJP with the lifetime of the enclosing autograd graph."""
    from torch._functorch import (
        config,
    )

    # AOTAutograd checks buffer donation during backward as well as compilation.
    with config.patch(donated_buffer=False):
        return torch.autograd.grad(
            outputs,
            inputs,
            seeds,
            allow_unused=True,
            retain_graph=torch._C._autograd._get_current_graph_task_keep_graph(),
        )


class CompiledRegion:
    """Own one task's compiled graphs and select them for the duration of its call."""

    def __init__(
        self, model: torch.nn.Module, compile_opts: dict[str, Any] | None = None
    ) -> None:
        self.model = model
        self.compile_opts = compile_opts
        self._graphs: dict[tuple, torch.nn.Module] = {}

    @classmethod
    def current(cls) -> Self | None:
        region = _active.get()
        return region if isinstance(region, cls) else None

    @contextmanager
    def activate(self) -> Iterator[None]:
        """Restrict the compiler to this task's current invocation."""
        from torch._functorch import (
            config,
        )

        token = _active.set(self)
        try:
            # AOTAutograd compiles lazily and can specialize on new input sizes.
            # Retained pullbacks need their saved tensors on every invocation.
            with config.patch(donated_buffer=False):
                yield
        finally:
            _active.reset(token)

    def clear(self) -> None:
        """Release compiled training graphs at the precision boundary."""
        self._graphs.clear()

    def trace(self, fn: Callable, *sample: torch.Tensor | None) -> torch.nn.Module:
        """Trace symbolic batch axes and explicit tensor state."""
        from torch.fx.experimental.proxy_tensor import (
            make_fx,
        )

        traced = make_fx(
            fn,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
            decomposition_table=build_make_fx_decompositions(),
        )(*sample)
        return compile_lower(traced, self.compile_opts, {"cpp.simdlen": 0})

    def run(
        self,
        key: tuple,
        trace: Callable[[], torch.nn.Module],
        *inputs: torch.Tensor | None,
    ) -> Any:
        """Pass live task inputs through the cached derivative contract."""
        graph = self._graphs.get(key)
        if graph is None:
            graph = trace()
            self._graphs[key] = graph
        return graph(*inputs)
