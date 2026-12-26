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

from deepmd.pt.utils.compile_compat import (
    build_make_fx_decompositions,
)
from deepmd.pt_expt.execution.compiler import (
    compile_lower,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from typing_extensions import (
        Self,
    )


_active: ContextVar[CompiledRegion | None] = ContextVar("compiled_region", default=None)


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
