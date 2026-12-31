# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compilation of differentiable predictions and task-local readouts."""

from __future__ import (
    annotations,
)

from itertools import (
    chain,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
from torch._functorch import (
    config,
)

from deepmd.cache import (
    BoundedCache,
)
from deepmd.dpmodel.neighbor.graph import (
    PME_MESH,
    flatten_topologies,
)
from deepmd.execution.programs.fx import (
    differentiable_graph,
    graph_decompositions,
)
from deepmd.execution.runtime.precision import (
    training_dtype,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )


# A retained readout can consume its saved tensors in multiple pullbacks.
# Each patch owns a context variable, shared across calls and local to each thread.
retain_saved_tensors = config.patch(donated_buffer=False)


def trace_precision(
    device: torch.device,
) -> tuple[torch.dtype | None, torch.dtype | None, str]:
    """Identify the casting and matrix multiplication choices recorded by FX."""
    autocast = (
        torch.get_autocast_dtype(device.type)
        if torch.is_autocast_enabled(device.type)
        else None
    )
    return training_dtype(), autocast, torch.get_float32_matmul_precision()


def input_dtypes(*fields: torch.Tensor | None) -> tuple[torch.dtype | None, ...]:
    """FX specializes both casts and the presence of optional fields."""
    return tuple(x.dtype if x is not None else None for x in fields)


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
    fn: Callable,
    sample: tuple[torch.Tensor | None, ...],
    *,
    device: torch.device,
    training: bool,
    direction_arg: int | None = None,
    bounded: bool = False,
) -> torch.nn.Module:
    """Trace a prediction or a readout with its requested physical derivatives.

    The caller supplies a representative geometry and live state slots. The
    compiler receives the resulting tensor program, including intentional
    gradient stops and the position of any Hessian direction input.
    """
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    from deepmd.execution.programs.inductor import (
        compile_inductor,
    )

    traced = make_fx(
        fn,
        tracing_mode="symbolic",
        _allow_non_fake_inputs=True,
        decomposition_table=graph_decompositions(
            compute_hessian=direction_arg is not None, bounded=bounded
        ),
    )(*sample)
    return compile_inductor(
        differentiable_graph(traced),
        device=device,
        training=training,
        direction_arg=direction_arg,
    )


class CompiledRegion:
    """Compile the differentiable part of one task adjoining a CUDA descriptor."""

    def __init__(self) -> None:
        self._graphs: BoundedCache[tuple, torch.nn.Module] = BoundedCache()
        self._readout: torch.nn.Module | None = None
        self._slots: list[tuple[str, torch.nn.Module, str]] = []
        self._parameter_names: tuple[str, ...] = ()

    def readout_state(
        self, module: torch.nn.Module
    ) -> tuple[dict[str, torch.Tensor], tuple[str, ...]]:
        """Bind named slots once and read their current tensors on each call.

        Keeping the owning modules allows bias replacement and resharding to
        update existing traces. A different readout requires a separate trace.
        """
        if module is not self._readout:
            self.clear()
            self._slots.clear()
            self._parameter_names = tuple(name for name, _ in module.named_parameters())
            buffers = (name for name, _ in module.named_buffers())
            for name in chain(self._parameter_names, buffers):
                path, _, slot = name.rpartition(".")
                self._slots.append((name, module.get_submodule(path), slot))
            self._readout = module
        state = {name: getattr(owner, slot) for name, owner, slot in self._slots}
        return state, self._parameter_names

    def clear(self) -> None:
        """Release compiled training graphs at the precision boundary."""
        self._graphs.clear()

    def run(
        self,
        key: tuple,
        trace: Callable[[], torch.nn.Module],
        first: torch.Tensor,
        *inputs: torch.Tensor | None,
    ) -> Any:
        """Pass live task inputs through the cached derivative contract."""
        from deepmd.execution.programs.compat import (
            live_graph_tracing,
        )

        key = first.device, trace_precision(first.device), key
        graph = self._graphs.get(key)
        # AOTAutograd may specialize lazily. A retained long-range pullback
        # needs each of its saved tensors for every subsequent invocation.
        with live_graph_tracing, retain_saved_tensors:
            if graph is not None:
                return graph(first, *inputs)
            graph = trace()
            result = graph(first, *inputs)
        self._graphs[key] = graph
        return result
