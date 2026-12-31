# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device staging and workspace planning for training batches."""

from collections.abc import (
    Callable,
)
from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
)
from typing import (
    Any,
    NamedTuple,
)

import numpy as np
import torch

from deepmd.data.batch import (
    Prefetchable,
    normalize_batch,
    split_batch,
)
from deepmd.execution.geometry.batch import (
    BatchGraph,
    build_batch_graph,
    reads_broadcast_buffers,
)
from deepmd.execution.neighbor.contact_clamp import (
    ContactClamp,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.env import (
    GLOBAL_PT_FLOAT_PRECISION,
)


class Batch(NamedTuple):
    inputs: dict[str, Any]
    labels: dict[str, Any]

    @property
    def frames(self) -> int:
        return self.inputs.get("n_node", self.inputs["atype"]).shape[0]

    def geometry(self, model: torch.nn.Module) -> BatchGraph:
        """Build a detached graph on the model's training layout."""
        data = self.inputs
        atype = data["atype"]
        box = data.get("box")
        return build_batch_graph(
            model,
            model.neighbor_graph_method,
            data["coord"].detach().reshape(*atype.shape, 3),
            atype,
            box.reshape(self.frames, 9) if box is not None else None,
            data.get("n_node"),
            spin=data.get("spin") if model.has_spin() else None,
            grid=data.get("grid"),
        )


def to_device(batch: dict[str, Any], *, asynchronous: bool = False) -> Batch:
    """Transfer a normalized batch, preserving integer types and optional inputs."""
    inputs, labels = split_batch(batch)
    for fields in (inputs, labels):
        for key, value in fields.items():
            # Homogeneous availability is known on the host. A partial
            # selection travels with the labels as a Boolean frame vector.
            if isinstance(value, np.bool_):
                fields[key] = bool(value)
                continue
            if not isinstance(value, (np.ndarray, float)):
                continue
            tensor = torch.from_numpy(np.asarray(value))
            # Readers already resolve each label's precision. In particular,
            # total energies retain float64 with a float32 model interface.
            dtype = (
                GLOBAL_PT_FLOAT_PRECISION
                if fields is inputs and tensor.is_floating_point()
                else tensor.dtype
            )
            if asynchronous:
                tensor = tensor.pin_memory()
            fields[key] = tensor.to(env.DEVICE, dtype=dtype, non_blocking=True)
    return Batch(inputs, labels)


class BatchPrefetch:
    """Stage one deterministic batch without advancing the sampler.

    The worker issues the graph builder as well as the copies. A builder that
    reads device metadata back to size the graph blocks only that worker.
    """

    def __init__(
        self,
        data: Prefetchable,
        model: torch.nn.Module,
        *,
        distributed: bool = False,
        validate_batch: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.data = data
        self.model = model
        self._validate_batch = validate_batch
        # Neighbor search must read buffers broadcast by DDP on the
        # consumer stream. Host decoding and transfers can still overlap.
        self._stage_geometry = not distributed or not reads_broadcast_buffers(model)
        self._planner = _BatchPlanner(model)
        self._stream = torch.cuda.Stream(device=env.DEVICE)
        self._worker = ThreadPoolExecutor(max_workers=1)
        self._pending: (
            tuple[
                Future[dict[str, Any] | None],
                Future[tuple[Batch, torch.cuda.Event] | None],
            ]
            | None
        ) = None
        self._backward_done = torch.cuda.Event()
        self._busy_steps = 0

    def reset_planner(self) -> None:
        """Recalibrate memory use after changing the training precision."""
        self._planner = _BatchPlanner(self.model)

    def prepare(self, batch: Batch) -> None:
        """Complete the current graph and measure its workspace demand."""
        if "prepared_batch" not in batch.inputs:
            batch.inputs["prepared_batch"] = batch.geometry(self.model)
        self._planner.update(batch)

    @property
    def can_overlap(self) -> bool:
        # A transient backlog (compilation or an unusually dense frame) is
        # insufficient evidence of sustained device work to overlap.
        return self._busy_steps >= 8

    def mark_backward(self) -> None:
        self._backward_done.record(torch.cuda.current_stream(env.DEVICE))
        self._planner.observe()

    def observe_overlap(self) -> None:
        # When backward has already finished by the time optimizer work is
        # queued, there is little device work to hide the second thread's
        # Python dispatch. Query the event without waiting for the GPU.
        self._busy_steps = 0 if self._backward_done.query() else self._busy_steps + 1

    def submit(self) -> None:
        """Order reads of immutable graph configuration after initialization."""
        self._stream.wait_stream(torch.cuda.current_stream(env.DEVICE))
        decoded = self._worker.submit(self._decode)
        self._pending = decoded, self._worker.submit(self._stage, decoded)

    def _decode(self) -> dict[str, Any] | None:
        raw = self.data.peek_batch()
        if raw is None:
            return None
        normalized = normalize_batch(raw)
        if self._validate_batch is not None:
            self._validate_batch(normalized)
        return normalized

    def _stage(
        self, decoded: Future[dict[str, Any] | None]
    ) -> tuple[Batch, torch.cuda.Event] | None:
        normalized = decoded.result()
        if normalized is None or not self._planner.can_stage(normalized):
            return None
        try:
            with torch.cuda.device(env.DEVICE), torch.cuda.stream(self._stream):
                batch = to_device(normalized, asynchronous=True)
                if self._stage_geometry:
                    batch.inputs["prepared_batch"] = batch.geometry(self.model)
                return batch, self._stream.record_event()
        except torch.cuda.OutOfMemoryError:
            # A failed Future retains the traceback and its device tensors.
            # Release the worker frame before the consumer retries the transfer.
            return None

    def take(self) -> Batch | None:
        """Commit the queued read on the main thread and transfer stream ownership."""
        if self._pending is None:
            return None
        (decoded, staged), self._pending = self._pending, None
        normalized = decoded.result()
        if normalized is None:
            return None
        # Advance the sampler as soon as the logical consumer accepts this
        # batch. Decoding its successor can overlap the current graph build.
        self.data.get_batch()
        result = staged.result()
        if result is None:
            return to_device(normalized)
        batch, event = result
        stream = torch.cuda.current_stream(env.DEVICE)
        stream.wait_event(event)
        graph = batch.inputs.get("prepared_batch")
        if graph is not None:
            graph.record_stream(stream)
        for fields in (batch.inputs, batch.labels):
            for tensor in fields.values():
                if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                    tensor.record_stream(stream)
        return batch

    def close(self) -> None:
        """Finish any outstanding read before the reader is released."""
        self._worker.shutdown()
        self._pending = None


class _BatchPlanner:
    """Scale each model's observed peak with its node and edge workload.

    Layer output widths approximate the node workspace. Edge storage includes
    indices, geometry and the per-edge distance and type data of a contact
    clamp. Calibration absorbs the descriptor-specific tape and optimizer
    temporaries. Only tensor shapes and host allocator counters are read.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        self._node_bytes = sum(
            p.shape[-1] * p.element_size() for p in model.parameters() if p.ndim >= 2
        )
        self._edge_bytes = 2 * 8 + 3 * GLOBAL_PT_FLOAT_PRECISION.itemsize + 1
        if any(isinstance(m, ContactClamp) for m in model.modules()):
            self._edge_bytes += 3 * 8
        self._scale = 1.0
        self._work = 0
        self._atoms = 0
        self._base = 0
        self._allocated = 0
        self._budget = 0
        self._peak = 0
        self._profiled_work = 0
        self._steps = 0
        self._sample = False

    def update(self, batch: Batch) -> None:
        """Estimate workspace from allocator peaks for the current batch.

        The bytes allocated during the first step bound the initial
        estimate when earlier work dominates the process-wide peak.
        """
        geometry = batch.inputs["prepared_batch"]
        # Account for both padded outputs and any additional interaction sites.
        self._atoms = batch.inputs["atype"].numel()
        nodes = max(self._atoms, geometry.atype.numel())
        edges = geometry.graph.edge_vec.shape[0]
        self._work = max(1, self._node_bytes * nodes + self._edge_bytes * edges)
        # Sample both sides of optimizer state initialization, then only on
        # significant growth or periodic refresh. Driver queries and allocator
        # traversal need not sit on the critical path of stable batches.
        self._sample = (
            self._steps < 2
            or self._steps % 128 == 0
            or self._work > 1.25 * self._profiled_work
        )
        self._steps += 1
        if self._sample:
            stats = torch.cuda.memory_stats_as_nested_dict(env.DEVICE)
            allocated = stats["allocated_bytes"]["all"]
            self._base = allocated["current"]
            self._allocated = allocated["allocated"]
            self._peak = allocated["peak"]
            free, total = torch.cuda.mem_get_info(env.DEVICE)
            reserved = stats["reserved_bytes"]["all"]["current"]
            limit = int(total * torch.cuda.get_per_process_memory_fraction(env.DEVICE))
            self._budget = min(free + reserved, limit) - self._base
            self._profiled_work = self._work

    def observe(self) -> None:
        """Learn from full batches without resetting the user's peak counters."""
        if not self._sample:
            return
        stats = torch.cuda.memory_stats_as_nested_dict(env.DEVICE)
        allocated = stats["allocated_bytes"]["all"]
        peak = allocated["peak"]
        if self._steps == 1 or peak > self._peak:
            volume = allocated["allocated"] - self._allocated
            self._scale = max(1.0, min(peak - self._base, volume) / self._work)

    def can_stage(self, batch: dict[str, Any]) -> bool:
        """Reserve headroom for the current step and the queued draw.

        Graph construction uses a separate allocator stream. Account for
        the sampled workload as well as the larger of the current and
        queued atom counts, since stream-local caches can outlive a step.
        """
        if self._steps < 2 or not self._atoms:
            return False
        atoms = max(self._atoms, batch["atype"].size)
        transfer = sum(v.nbytes for v in batch.values() if isinstance(v, np.ndarray))
        work = max(self._profiled_work, self._work * atoms / self._atoms)
        return work * self._scale + transfer < 0.7 * self._budget
