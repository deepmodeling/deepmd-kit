# SPDX-License-Identifier: LGPL-3.0-or-later
"""Trace force training through the parameter gradients before compilation."""

from typing import (
    Any,
)

import torch
import torch.distributed as dist
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.pt_expt.execution.compat import (
    build_make_fx_decompositions,
)
from deepmd.pt_expt.execution.compiler import (
    compile_lower,
)
from deepmd.pt_expt.execution.graph import (
    GraphInputs,
)
from deepmd.pt_expt.train.graph_policy import (
    wait_for_compilation,
)


def graph_loss(wrapper: torch.nn.Module, values: dict, rate: torch.Tensor) -> tuple:
    """Use the ordinary loss on an already constructed graph."""
    loss, metrics, _ = wrapper(
        coord=values["edge_vec"].detach(),
        atype=values["atype"],
        cur_lr=rate,
        label={k[6:]: v for k, v in values.items() if k.startswith("label:")},
        graph_inputs=GraphInputs(
            atype=values["atype"].clamp_min(0),
            n_node=values["counts"],
            n_local=values["counts"],
            edge_index=values["edge_index"],
            edge_vec=values["edge_vec"],
            edge_mask=values["edge_mask"],
            destination_order=None,
            destination_row_ptr=None,
            source_order=None,
            source_row_ptr=None,
        ),
    )
    return loss, metrics


class GraphGradients:
    """Compile both derivatives, keeping distributed reduction outside FX."""

    def __init__(self, trainer: Any, options: dict) -> None:
        # autograd.grad on the inner module leaves DDP's reducer dormant.
        self.wrapper = trainer._unwrapped
        self.world_size = trainer.world_size
        self.params = tuple(p for p in self.wrapper.parameters() if p.requires_grad)
        self.options = {**options, "triton.cudagraphs": False}
        self.readout = trainer.model.atomic_model.descriptor.readout
        self.compiled: dict = {}
        self.checked: set[tuple] = set()

    def _compile(self, values: dict, rate: torch.Tensor) -> torch.nn.Module:
        def joint(inputs: dict, lr: torch.Tensor) -> tuple:
            loss, metrics = graph_loss(self.wrapper, inputs, lr)
            grads = torch.autograd.grad(loss, self.params, allow_unused=True)
            return loss.detach(), metrics, grads

        previous = self.readout.fuse_222
        try:
            self.readout.fuse_222 = self.readout.precision == "float32"
            trace = make_fx(
                joint,
                tracing_mode="symbolic",
                _allow_non_fake_inputs=True,
                decomposition_table=build_make_fx_decompositions(),
            )(values, rate)
        finally:
            self.readout.fuse_222 = previous
        trace.graph.eliminate_dead_code()
        return compile_lower(trace, self.options, joint_gradients=True)

    def local(self, values: dict, rate: torch.Tensor) -> tuple:
        """Compile on real inputs without running a gradient collective."""
        # Symbolic tracing still specializes dimensions of length zero or one.
        # A rectangular singleton can be followed by a full batch on restart.
        schema = tuple(
            (k, v.dtype, tuple(min(2, n) for n in v.shape)) for k, v in values.items()
        )
        if schema not in self.compiled:
            self.compiled[schema] = self._compile(values, rate)
        with torch.no_grad():
            return self.compiled[schema](values, rate)

    def _reduce(self, grads: tuple, signature: tuple) -> tuple:
        """Check gradient positions once, before capturing the flat reduction."""
        if signature not in self.checked:
            present = torch.tensor(
                [g is not None for g in grads],
                device=self.params[0].device,
                dtype=torch.int32,
            )
            dist.all_reduce(present)
            if ((present != 0) & (present != self.world_size)).any().item():
                raise RuntimeError("Parameter gradient slots differ across ranks")
            self.checked.add(signature)
        active = [g for g in grads if g is not None]
        if not active:
            return grads
        flat = torch.cat([g.reshape(-1) for g in active])
        flat.div_(self.world_size)
        dist.all_reduce(flat)
        pieces = iter(flat.split([g.numel() for g in active]))
        return tuple(next(pieces).view_as(g) if g is not None else None for g in grads)

    def __call__(self, values: dict, rate: torch.Tensor, signature: tuple) -> tuple:
        loss, metrics, grads = self.local(values, rate)
        with torch.no_grad():
            if self.world_size > 1:
                # Even an existing FX callable can recompile on one rank.
                # Only capture uses a warmed, fixed layout. Replay bypasses
                # this Python path entirely.
                if not (rate.is_cuda and torch.cuda.is_current_stream_capturing()):
                    wait_for_compilation(self.world_size)
                grads = self._reduce(grads, signature)
            for param, grad in zip(self.params, grads, strict=True):
                param.grad = grad
        return loss, metrics
