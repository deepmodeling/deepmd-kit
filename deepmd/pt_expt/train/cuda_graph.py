# SPDX-License-Identifier: LGPL-3.0-or-later
"""Capture DPA4C forward, energy loss and backward for recurring batch shapes."""

from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)
from typing import (
    Any,
)

import torch
import torch.distributed as dist

from deepmd.dpmodel.utils.neighbor_graph import (
    compact_nodes,
)
from deepmd.pt_expt.utils.graph_builder import (
    build_neighbor_graph_for_method,
    build_ragged_neighbor_graph,
)

_MAX_GRAPHS = 16


@contextmanager
def training_stream(stream: torch.cuda.Stream | None) -> Iterator[None]:
    """Keep DDP construction, warm-up and eager fallback on the capture stream."""
    if stream is None:
        yield
        return
    current = torch.cuda.current_stream(stream.device)
    stream.wait_stream(current)
    try:
        with torch.cuda.stream(stream):
            yield
    finally:
        current.wait_stream(stream)


def _pad_ragged(atype: torch.Tensor, counts: torch.Tensor, labels: dict) -> tuple:
    """Place surplus nodes in an isolated frame excluded by the loss."""
    nf, n = len(counts), len(atype)
    frames = 1 << nf.bit_length()
    nodes = 1 << (n - 1).bit_length()
    counts = torch.nn.functional.pad(counts, (0, frames - nf))
    counts[nf].fill_(nodes - n)
    atype = torch.nn.functional.pad(atype, (0, nodes - n), value=-1)
    padded = {}
    for key, value in labels.items():
        if value is None:
            continue
        if value.ndim == 0:
            padded[key] = value
        elif key in (
            "energy",
            "virial",
            "force",
            "atom_ener",
            "atom_pref",
            "atom_ener_coeff",
        ):
            # Per-atom weights may arrive flat with three entries per atom.
            rows, capacity = (nf, frames) if key in ("energy", "virial") else (n, nodes)
            padded[key] = torch.nn.functional.pad(
                value.reshape(rows, -1), (0, 0, 0, capacity - rows)
            )
    padded["frame_mask"] = (
        torch.arange(frames, dtype=torch.int64, device=atype.device) < nf
    )
    return atype, counts, padded


def graph_stream(trainer: Any) -> torch.cuda.Stream | None:
    """Select a capture stream before DDP constructs its reducer."""
    if not torch.cuda.is_available():
        return None
    from deepmd.pt_expt.descriptor.dpa4c import (
        DescrptDPA4C,
    )
    from deepmd.pt_expt.loss import (
        EnergyLoss,
    )
    from deepmd.pt_expt.model.ener_model import (
        EnergyModel,
    )
    from deepmd.pt_expt.model.graph_lower import (
        model_uses_graph_lower,
    )

    model = trainer.model
    if (
        trainer.multi_task
        or trainer.enable_compile
        or trainer.enable_tf32
        or trainer.sharding.enabled
        or (
            trainer.is_distributed
            and "cuda:nccl" not in dist.get_backend_config().split(",")
        )
        or not isinstance(model, EnergyModel)
        or not isinstance(getattr(model.atomic_model, "descriptor", None), DescrptDPA4C)
        or not isinstance(trainer.loss, EnergyLoss)
        or not trainer.loss.supports_ragged_batches
        or trainer.loss.relative_f is not None
        or not model_uses_graph_lower(model)
        or model.has_spin()
        or any(getattr(m, "use_amp", False) for m in model.modules())
        or model.atomic_model.required_topologies()
        or model.get_dim_aparam()
        or model.get_dim_fparam()
        or model.get_dim_chg_spin()
        or model.atomic_output_def()["energy"].r_hessian
        or any(
            p.dtype != torch.float32 or not p.is_cuda
            for p in model.parameters()
            if p.requires_grad
        )
    ):
        return None
    return torch.cuda.Stream(device=next(model.parameters()).device)


class CudaGraphStep:
    """Keep one graph per joint batch shape, at most sixteen per trainer.

    Consume actual updates as warm-up. Dynamic neighbor construction, the LR
    schedule, display and checkpointing stay outside capture. A replay owns
    the storage of its gradients and metrics until the next use of its slot.
    """

    def __init__(self, trainer: Any, stream: torch.cuda.Stream) -> None:
        self.stream = stream
        self.model = trainer.model
        self.mixed = getattr(trainer.training_data, "mixed_systems", False)
        self.wrapper = trainer.wrapper
        self.warmup = 12 if trainer.is_distributed else 3
        self.graphs: dict = {}
        self.lr = torch.empty((), device=stream.device, dtype=torch.float64)
        self.local_shapes: dict = {}
        self.capacity: dict = {}
        self.ranks = torch.empty(
            trainer.world_size, dtype=torch.int64, device=stream.device
        )
        self.slot = self.ranks.new_empty(1)

    def _key(self, shape: tuple | None) -> tuple | None:
        if self.ranks.numel() == 1:
            return shape
        # Every rank must capture, replay or fall back together. A local
        # ordinal identifies the shape uniquely within that rank.
        index = self.local_shapes.get(shape, len(self.local_shapes))
        if shape is None or index >= _MAX_GRAPHS:
            index = -1
        else:
            self.local_shapes[shape] = index
        self.slot.fill_(index)
        gather = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
        gather(self.ranks, self.slot)
        key = tuple(self.ranks.tolist())
        return None if -1 in key else key

    def _backward(self, values: dict) -> tuple:
        _, loss, metrics = self.wrapper(
            coord=values["edge_vec"].detach(),
            atype=values["atype"],
            cur_lr=self.lr,
            label={k[6:]: v for k, v in values.items() if k.startswith("label:")},
            node_index=values.get("node_index"),
            edges=(
                values["counts"],
                values["edge_index"],
                values["edge_vec"],
                values["edge_mask"],
            ),
        )
        loss.backward()
        return loss.detach(), {k: v.detach() for k, v in metrics.items()}

    def run(self, inputs: dict, labels: dict, rate: float) -> tuple | None:
        atype = inputs["atype"]
        method = self.model.neighbor_graph_method
        args = (
            inputs.get("box"),
            self.model.get_rcut(),
            self.model.atomic_model.pair_excl,
        )
        coord = inputs["coord"].reshape(*atype.shape, 3)
        flat = atype.reshape(-1)
        nodes = {}
        if atype.ndim == 1:
            graph = build_ragged_neighbor_graph(
                method, coord, atype, inputs["n_node"], *args
            )
            atype, counts, labels = _pad_ragged(atype, graph.n_node, labels)
        else:
            graph = build_neighbor_graph_for_method(method, coord, atype, *args)
            if self.mixed or (flat < 0).any().item():
                graph, index = compact_nodes(graph, flat >= 0)
                nodes["node_index"] = torch.cat((index, torch.where(flat < 0)[0]))
                counts = torch.nn.functional.pad(
                    graph.n_node, (0, 1), value=flat.numel() - index.numel()
                )
                flat = flat[index]
            else:
                counts = graph.n_node
        # Give each atom count room for neighbor fluctuations. Overflow
        # takes the original path on all ranks, never a truncated graph.
        count = graph.edge_mask.shape[0]
        if atype.ndim == 1:
            capacity = 1 << (max(count, 1) - 1).bit_length()
            layout = (atype.shape, counts.shape, capacity)
        else:
            layout = (atype.shape, counts.shape)
            if layout not in self.capacity and len(self.capacity) < _MAX_GRAPHS:
                estimate = count * atype.numel() // max(flat.numel(), 1)
                self.capacity[layout] = estimate + (estimate + 3) // 4
            capacity = self.capacity.get(layout, -1)
        pad = capacity - count
        labels = {f"label:{k}": v for k, v in labels.items() if v is not None}
        shape = (
            layout,
            graph.edge_vec.dtype,
            *((name, v.shape, v.dtype) for name, v in labels.items()),
        )
        key = self._key(shape if pad >= 0 else None)
        if key is None or (key not in self.graphs and len(self.graphs) == _MAX_GRAPHS):
            return None
        self.model.observe_contacts(graph, flat)
        self.lr.fill_(rate)
        if key in self.graphs:
            capture, buffers, result, grads = self.graphs[key]
            buffers["atype"].copy_(atype)
            buffers["counts"].copy_(counts)
            for name, value in (nodes | labels).items():
                buffers[name].copy_(value)
            for name, axis in (("edge_index", 1), ("edge_vec", 0), ("edge_mask", 0)):
                dst = buffers[name]
                dst.narrow(axis, 0, count).copy_(getattr(graph, name))
                dst.narrow(axis, count, pad).zero_()
            for param, grad in zip(self.wrapper.parameters(), grads, strict=True):
                param.grad = grad
            capture.replay()
            return result
        values = {
            "atype": atype,
            "counts": counts,
            "edge_index": torch.nn.functional.pad(graph.edge_index, (0, pad)),
            "edge_vec": torch.nn.functional.pad(graph.edge_vec, (0, 0, 0, pad)),
            "edge_mask": torch.nn.functional.pad(graph.edge_mask, (0, pad)),
            **nodes,
            **labels,
        }
        if self.warmup:
            self.warmup -= 1
            with training_stream(self.stream):
                return self._backward(values)
        # Replay overwrites these buffers. Keep them independent of the
        # caller's batches, which may be views into a larger data set.
        values = {name: tensor.clone() for name, tensor in values.items()}
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture, stream=self.stream):
            result = self._backward(values)
        self.graphs[key] = (
            capture,
            values,
            result,
            [p.grad for p in self.wrapper.parameters()],
        )
        capture.replay()
        return result
