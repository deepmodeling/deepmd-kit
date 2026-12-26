# SPDX-License-Identifier: LGPL-3.0-or-later
"""Persistent graph execution and optional CUDA replay."""

from __future__ import (
    annotations,
)

from contextvars import (
    ContextVar,
)
from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
)

import numpy as np
import torch
from torch.utils._python_dispatch import (
    TorchDispatchMode,
)

from deepmd.dpmodel.utils.neighbor_graph import (
    NeighborGraph,
)
from deepmd.pt_expt.infer.loader import (
    BoxedGraph,
)
from deepmd.pt_expt.utils.canonical_graph import (
    CANONICAL_LOWER_KIND,
    CanonicalGraph,
    canonical_index_bytes,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )


class GraphSource(Protocol):
    """Device-resident geometry producer with a bounded edge axis."""

    count: torch.Tensor
    generation: object
    capacity: int

    def live_count(self) -> int: ...

    def compact(
        self,
        with_source_csr: bool,
        *,
        canonical: bool,
        dtype: torch.dtype,
        capacity: int,
        count_out: torch.Tensor,
    ) -> CanonicalGraph | NeighborGraph: ...


# The dispatcher enters Python only on the warmup and capture submissions.
# The context belongs to the submitting thread and holds no model between calls.
_submission: ContextVar[Callable[[bool], None]] = ContextVar("graph_submission")


@cache
def _session_type() -> Any:
    @torch.library.impl("deepmd::_graph_submit", "CUDA")
    def submit(n_local: torch.Tensor, checkpoint: bool) -> None:
        _submission.get()(checkpoint)

    return torch.classes.deepmd.GraphSession


def graph_inputs(
    graph: CanonicalGraph | NeighborGraph, types: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Pack the geometry prefix of a frozen or eager graph forward."""
    if isinstance(graph, NeighborGraph):
        return (
            types,
            graph.n_node,
            graph.n_local,
            graph.edge_index,
            graph.edge_vec,
            graph.edge_mask,
            graph.destination_order,
            graph.destination_row_ptr,
            graph.source_order,
            graph.source_row_ptr,
        )
    return (
        types,
        graph.n_node,
        graph.n_local,
        canonical_index_bytes(graph.source),
        graph.edge_vec,
        graph.destination_row_ptr,
        graph.source_row_ptr,
        graph.source_order,
    )


class _CaptureProbe(TorchDispatchMode):
    """Detect data-dependent operations during the normal AOTI warmup.

    Even for a fixed input layout, compact attention pairs and block-specific
    cutoffs can read a size from the device. Their launches depend on values
    that vary between steps. The probe runs once, outside stream capture.
    """

    replayable = True

    def __torch_dispatch__(
        self, func: Any, types: tuple, args: tuple = (), kwargs: dict | None = None
    ) -> Any:
        # AOTI can dispatch the resize of a data-dependent result without
        # exposing its producing operation to the Python dispatcher.
        tags = func.tags
        if (
            torch.Tag.dynamic_output_shape in tags
            or torch.Tag.data_dependent_output in tags
            or torch.Tag.inplace_view in tags
        ):
            self.replayable = False
        return func(*args, **(kwargs or {}))


class GraphSession:
    """Keep the device inputs and host outputs of a packed CUDA graph."""

    def __init__(
        self,
        runner: Callable[..., dict[str, torch.Tensor]],
        metadata: dict[str, Any],
        device: torch.device,
        *,
        device_outputs: bool = False,
    ) -> None:
        self.device_outputs = device_outputs
        self.runner = runner
        self.device = device
        self._canonical = metadata["lower_input_kind"] == CANONICAL_LOWER_KIND
        self._profile = metadata.get("canonical_checkpoint", {})
        # Host topology and mesh construction remain outside CUDA replay.
        self._replayable: bool | None = (
            None
            if isinstance(runner, BoxedGraph) and not metadata.get("topologies")
            else False
        )
        self._inputs: dict[str, torch.Tensor] = {}
        self._bindings: tuple[GraphSource, tuple] | None = None
        self._stream: torch.cuda.Stream | None = None
        self._types: np.ndarray | None = None
        self._types_version: object | None = None
        self._outputs: dict[str, torch.Tensor] = {}
        self._condition: np.ndarray | None = None
        self._condition_tensor: torch.Tensor | None = None
        self._epoch = 0
        self._generation: object | None = None
        self._layout = None
        self._engine = None
        self._live = torch.empty((), dtype=torch.int64, device="cpu", pin_memory=True)
        self._capacity = 0
        self._stable_steps = 0

    def stage_device_types(self, types: torch.Tensor) -> torch.Tensor:
        """Order the next device submission before reusing any input buffers."""
        stream = torch.cuda.current_stream(self.device)
        if self._stream is not None and self._stream != stream:
            stream.wait_stream(self._stream)
            # The wait orders writes; the allocator also needs to know which
            # stream may still be using a buffer when the session releases it.
            for buffer in self._inputs.values():
                buffer.record_stream(stream)
            if self._condition_tensor is not None:
                self._condition_tensor.record_stream(stream)
        self._stream = stream
        self.types = self.upload("types", types)
        return self.types

    def stage_types(self, types: np.ndarray, version: object | None) -> torch.Tensor:
        """Refresh the species binding when any node type changes."""
        if version is not None and version is self._types_version:
            return self.types
        if self._types is None or not np.array_equal(self._types, types):
            self.invalidate()
            self._types = types.copy()
            self.types = torch.as_tensor(types, dtype=torch.int64, device=self.device)
        self._types_version = version
        return self.types

    @torch.no_grad()
    def upload(
        self,
        name: str,
        value: torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
        borrow: bool = False,
    ) -> torch.Tensor:
        """Stage a mutable input, optionally borrowing a native contiguous buffer."""
        dtype = dtype or value.dtype
        if self._stream is not None and value.is_cuda:
            value.record_stream(self._stream)
            if borrow and value.dtype == dtype and value.is_contiguous():
                self._inputs.pop(name, None)
                return value
        buffer = self._inputs.get(name)
        if buffer is None or buffer.shape != value.shape or buffer.dtype != dtype:
            buffer = torch.empty_like(
                value,
                device=self.device,
                dtype=dtype,
                memory_format=torch.contiguous_format,
            )
            self._inputs[name] = buffer
            self._layout = None
        return buffer.copy_(value, non_blocking=True)

    def invalidate(self) -> None:
        """Retire captured constants and compact species tables before refolding."""
        self._engine = None
        self._bindings = None
        self._outputs.clear()
        self._layout = None

    def release(self) -> None:
        """Release device storage before an independent or batched evaluation."""
        self.invalidate()
        self._inputs.clear()
        self._stream = None
        self._generation = None
        self._capacity = 0
        self._types_version = None
        self._types = None
        self.types = None
        self._condition_tensor = None
        self._condition = None

    def condition(
        self, nframes: int, value: np.ndarray, build: Callable[[], torch.Tensor | None]
    ) -> torch.Tensor | None:
        """Cache validated electronic inputs for the current frames."""
        if (
            self._condition_tensor is None
            or self._condition_tensor.shape[0] != nframes
            or not np.array_equal(value, self._condition)
        ):
            condition = build()
            if (
                condition is not None
                and self._condition_tensor is not None
                and condition.shape == self._condition_tensor.shape
            ):
                self._condition_tensor.copy_(condition)
            else:
                self._condition_tensor = condition
                self._layout = None
            self._condition = np.array(value, copy=True)
        return self._condition_tensor

    def _evaluate(
        self,
        program: Callable[..., dict[str, torch.Tensor]],
        graph: CanonicalGraph | NeighborGraph,
        tail: tuple[torch.Tensor | None, ...],
        keys: tuple[str, ...],
    ) -> None:
        inputs = (*graph_inputs(graph, self.types), *tail)
        if self._replayable is None:
            with _CaptureProbe() as probe:
                results = program(*inputs)
            self._replayable = probe.replayable
        else:
            results = program(*inputs)
        if self.device_outputs:
            self._outputs = {
                key: results[key].detach()
                for key in keys
                if results.get(key) is not None
            }
            return
        for key in keys:
            value = results.get(key)
            if value is None:
                self._outputs.pop(key, None)
                continue
            buf = self._outputs.get(key)
            if buf is None or buf.shape != value.shape or buf.dtype != value.dtype:
                buf = torch.empty_like(value, device="cpu", pin_memory=True)
                self._outputs[key] = buf
            buf.copy_(value.detach(), non_blocking=True)

    @staticmethod
    def _edge_extent(live: int, capacity: int) -> int:
        """Keep the padded forward near its live size, even after a small overflow."""
        return min(capacity, live + max(live // 16, 256))

    def run(
        self,
        pairs: GraphSource,
        tail: tuple[torch.Tensor | None, ...],
        edge_dtype: torch.dtype,
        source_csr: bool,
        atomic: bool,
        keys: tuple[str, ...],
    ) -> dict[str, np.ndarray] | dict[str, torch.Tensor]:
        """Run a packed batch and retire an overflowing speculative result."""
        virial = 2 if atomic else int("virial" in keys)
        if self._generation != pairs.generation:
            self._stable_steps = 0 if self._generation is not None else 1
            self._generation = pairs.generation
            self._capacity = self._edge_extent(pairs.live_count(), pairs.capacity)
        else:
            self._stable_steps += 1
        if self._engine is None and isinstance(self.runner, BoxedGraph):
            self._engine = _session_type()(
                [] if self._types is None else np.unique(self._types).tolist(),
                self._profile,
            )
            self._layout = None

        def submit(checkpoint: bool) -> None:
            # The engine retires the previous graph before invoking this
            # callback. Retain its inputs until then, even across a resize.
            if self._replayable:
                self._bindings = (pairs, tail)
            graph = pairs.compact(
                source_csr,
                canonical=self._canonical,
                dtype=edge_dtype,
                capacity=self._capacity,
                count_out=self._live,
            )
            program = self.runner
            if checkpoint:
                assert isinstance(program, BoxedGraph)
                program = program.checkpoint
            self._evaluate(program, graph, tail, keys)

        token = _submission.set(submit)
        try:
            while True:
                if self._engine is None:
                    submit(False)
                else:
                    layout = (
                        pairs.generation,
                        source_csr,
                        virial,
                        keys,
                        self._capacity,
                    )
                    if layout != self._layout:
                        if not self.device_outputs:
                            self._outputs.clear()
                        self._epoch += 1
                        self._layout = layout
                    self._engine.run(
                        pairs.count,
                        len(self.types),
                        self._capacity,
                        self._epoch,
                        virial,
                        self._replayable is not False
                        and (not self.device_outputs or self._stable_steps >= 1),
                    )
                if not self.device_outputs or self._capacity < pairs.capacity:
                    torch.cuda.current_stream(self.device).synchronize()
                if self._capacity >= pairs.capacity:
                    break
                live = int(self._live)
                if live <= self._capacity:
                    break
                self._capacity = self._edge_extent(live, pairs.capacity)
        finally:
            _submission.reset(token)
        if self.device_outputs:
            # The replay event covers the launch, not subsequent reads of its
            # output storage. Clones can outlive both the layout and the graph.
            stream = torch.cuda.current_stream(self.device)
            for value in self._outputs.values():
                value.record_stream(stream)
            return {key: value.clone() for key, value in self._outputs.items()}
        return {
            key: self._outputs[key].numpy().copy()
            for key in keys
            if key in self._outputs
        }
