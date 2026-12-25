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

from deepmd.pt.utils.compile_compat import (
    apply_global_compile_patches,
    build_inductor_compile_options,
    build_make_fx_decompositions,
    relax_views_to_reshapes,
    replace_sym_numel_with_method,
)
from deepmd.pt_expt.train.utils import (
    wait_for_compilation,
)


def graph_loss(wrapper: torch.nn.Module, values: dict, rate: torch.Tensor) -> tuple:
    """Use the ordinary loss on an already constructed graph."""
    _, loss, metrics = wrapper(
        coord=values["edge_vec"].detach(),
        atype=values["atype"],
        cur_lr=rate,
        label={k[6:]: v for k, v in values.items() if k.startswith("label:")},
        edges=(
            values["counts"],
            values["edge_index"],
            values["edge_vec"],
            values["edge_mask"],
        ),
    )
    return loss, {k: v.detach() for k, v in metrics.items()}


class GraphGradients:
    """Compile both derivatives, keeping distributed reduction outside FX."""

    def __init__(self, trainer: Any) -> None:
        # autograd.grad on the inner module leaves DDP's reducer dormant.
        self.wrapper = trainer._unwrapped
        self.world_size = trainer.world_size
        self.params = tuple(p for p in self.wrapper.parameters() if p.requires_grad)
        self.options = self.wrapper.model["Default"]._compile_opts
        self.readout = trainer.model.atomic_model.descriptor.readout
        self.compiled: dict = {}
        self.checked: set[tuple] = set()

    def _compile(self, values: dict, rate: torch.Tensor) -> torch.nn.Module:
        def joint(inputs: dict, lr: torch.Tensor) -> tuple:
            loss, metrics = graph_loss(self.wrapper, inputs, lr)
            grads = torch.autograd.grad(loss, self.params, allow_unused=True)
            return loss.detach(), metrics, grads

        apply_global_compile_patches()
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
        relax_views_to_reshapes(trace)
        replace_sym_numel_with_method(trace)
        trace.recompile()
        options = build_inductor_compile_options(inference=False)
        options.update(self.options or {})
        options["triton.cudagraphs"] = False
        return torch.compile(trace, dynamic=True, fullgraph=True, options=options)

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
            # An unpadded singleton can compile on just one rank. Wait for
            # every local trace before even the gradient-slot collective.
            wait_for_compilation(self.world_size)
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
                grads = self._reduce(grads, signature)
            for param, grad in zip(self.params, grads, strict=True):
                param.grad = grad
        return loss, metrics
