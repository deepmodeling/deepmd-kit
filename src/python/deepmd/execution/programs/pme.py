# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tensor programs for particle-mesh sums over a variable number of FFT groups."""

from typing import (
    Any,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    disable_proxy_modes_tracing,
    get_proxy_mode,
    make_fx,
    track_tensor_tree,
)

from deepmd.dpmodel.long_range.reciprocal import (
    charge_energy,
    prepare_mesh,
)
from deepmd.dpmodel.neighbor.graph import (
    PME_MESH,
)
from deepmd.dpmodel.neighbor.graph.reciprocal_graph import (
    UniformMesh,
    mesh_modes,
)


def _trace_group(
    kernel: torch.nn.Module, channels: int, order: int, *, backward: bool
) -> torch.fx.GraphModule:
    """Trace a uniform sum or its pullback before binding the group loop.

    The first derivative includes the response of mixed charge channels to
    the actual per-atom cotangent. A full transform covers a two-point last
    axis and a spectrum with no active modes without specializing either.
    """

    def evaluate(
        charge: torch.Tensor,
        coord: torch.Tensor,
        strain: torch.Tensor,
        box: torch.Tensor,
        volume: torch.Tensor,
        mask: torch.Tensor,
        frame_id: torch.Tensor,
        live: torch.Tensor,
        seed: torch.Tensor | None,
        *modes: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        charge = charge.reshape(charge.shape[0], channels)
        if backward:
            charge = charge.detach().requires_grad_()
            coord = coord.detach().requires_grad_()
            strain = strain.detach().requires_grad_()
            box = box.detach().requires_grad_()
            volume = volume.detach().requires_grad_()
        mesh = UniformMesh(box, volume, coord, strain, mask, *modes)
        operator = prepare_mesh(
            charge,
            mesh,
            frame_id,
            kernel,
            order,
            channels=channels,
            full_fft=True,
            node_mask=live,
        )
        energy = charge_energy(operator, charge)
        if backward:
            return torch.autograd.grad(
                energy, (charge, coord, strain, box, volume), seed
            )
        return (energy,)

    device = next(kernel.parameters()).device
    # Keep all dynamic axes distinct from each other and the Cartesian width.
    nodes, frames = 13, 5
    charge = torch.ones(nodes, channels, dtype=torch.float64, device=device)
    eye = torch.eye(3, dtype=torch.float64, device=device)
    with torch.enable_grad():
        return make_fx(evaluate, tracing_mode="symbolic", _allow_non_fake_inputs=True)(
            charge,
            charge.new_zeros(nodes, 3),
            charge.new_zeros(frames, 3, 3),
            eye.repeat(frames, 1, 1),
            charge.new_ones(frames),
            torch.ones(frames, dtype=torch.bool, device=device),
            torch.arange(nodes, dtype=torch.int64, device=device) % frames,
            torch.ones(nodes, dtype=torch.bool, device=device),
            charge.new_ones(nodes) if backward else None,
            *(torch.arange(n, dtype=charge.dtype, device=device) for n in (6, 8, 10)),
        )


class _MeshLoop(torch.nn.Module):
    """Run one batched transform per distinct mesh and restore the original rows."""

    def __init__(self, group: torch.fx.GraphModule, *, backward: bool) -> None:
        super().__init__()
        self.group = group
        self.backward = backward

    def forward(
        self,
        charge: torch.Tensor,
        coord: torch.Tensor,
        strain: torch.Tensor,
        box: torch.Tensor,
        volume: torch.Tensor,
        mask: torch.Tensor,
        frame_id: torch.Tensor,
        live: torch.Tensor,
        labels: torch.Tensor,
        dimensions: torch.Tensor,
        seed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        def condition(index: torch.Tensor, *values: torch.Tensor) -> torch.Tensor:
            return index < dimensions.shape[0]

        def axes(sizes: torch.Tensor) -> list[torch.Tensor]:
            modes = []
            for axis in range(3):
                size = sizes[axis].item()
                torch._check(size >= 2)
                modes.append(mesh_modes(torch, size, charge.dtype, charge.device))
            return modes

        def uniform() -> tuple[torch.Tensor, ...]:
            return self.group(
                charge,
                coord,
                strain,
                box,
                volume,
                mask,
                frame_id,
                live,
                seed,
                *axes(dimensions.index_select(0, labels[:1])[0]),
            )

        def body(
            index: torch.Tensor, *values: torch.Tensor
        ) -> tuple[torch.Tensor, ...]:
            sizes = dimensions.index_select(0, index.reshape(1))[0]
            selected = labels == index
            frames = torch.nonzero(selected).flatten()
            torch._check(frames.shape[0] > 0)
            nodes = torch.nonzero(selected[frame_id]).flatten()
            local = selected.long().cumsum(0) - 1
            result = self.group(
                charge[nodes],
                coord[nodes],
                strain[frames],
                box[frames],
                volume[frames],
                mask[frames],
                local[frame_id[nodes]],
                live[nodes],
                seed[nodes] if seed is not None else None,
                *axes(sizes),
            )
            rows = (nodes, nodes, frames, frames, frames) if self.backward else (nodes,)
            return (
                index + 1,
                *(
                    value.index_add(0, row, part)
                    for value, row, part in zip(values, rows, result, strict=True)
                ),
            )

        def grouped() -> tuple[torch.Tensor, ...]:
            outputs = (
                (charge, coord, strain, box, volume)
                if self.backward
                else (charge[:, 0],)
            )
            initial = (labels.new_zeros(()), *(torch.zeros_like(t) for t in outputs))
            return torch.while_loop(condition, body, initial)[1:]

        return torch.cond(torch.all(labels == 0), uniform, grouped, ())

    def emit(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Emit the loop as a submodule for the exporter's control-flow trace.

        The outer derivative trace needs only the input and output layouts.
        Tracing a loop body there would differentiate through a data-dependent
        iteration count. The value and its reverse have separate tensor loops.
        """
        mode = get_proxy_mode()
        if mode is None:
            return self(*inputs)
        tracer = mode.tracer
        name = tracer.get_fresh_qualname("pme")
        tracer.root.add_module(name, self)
        module = tracer.create_proxy("get_attr", name, (), {})
        operands = (module, *(tracer.unwrap_proxy(t) for t in inputs))
        result = tracer.create_proxy("call_method", "forward", operands, {})
        with disable_proxy_modes_tracing():
            outputs = inputs[:5] if self.backward else (inputs[0][:, 0],)
            sample = tuple(torch.empty_like(t) for t in outputs)
        return track_tensor_tree(sample, result, constant=None, tracer=tracer)


class _Energy(torch.autograd.Function):
    """Bind the first derivatives of a frozen periodic charge sum."""

    @staticmethod
    def forward(
        ctx: Any,
        value: _MeshLoop,
        pullback: _MeshLoop,
        *inputs: torch.Tensor,
    ) -> torch.Tensor:
        ctx.pullback = pullback
        ctx.save_for_backward(*inputs)
        return value.emit(*inputs)[0]

    @staticmethod
    def backward(ctx: Any, seed: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        gradients = ctx.pullback.emit(*ctx.saved_tensors, seed)
        return (None, None, *gradients, *(None for _ in ctx.saved_tensors[5:]))


class MeshEnergy:
    """Bind a deployment kernel and spline order, keeping every lattice dynamic."""

    def __init__(self, kernel: torch.nn.Module, channels: int, order: int) -> None:
        self.value, self.pullback = (
            _MeshLoop(
                _trace_group(kernel, channels, order, backward=backward),
                backward=backward,
            )
            for backward in (False, True)
        )

    def __call__(
        self,
        charge: torch.Tensor,
        topologies: dict[str, Any],
        frame_id: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        mesh = topologies[PME_MESH]
        return _Energy.apply(
            self.value,
            self.pullback,
            charge,
            mesh.coord.double(),
            mesh.strain.double(),
            mesh.box.double(),
            mesh.volume.double(),
            mesh.mask,
            frame_id,
            node_mask,
            mesh.labels,
            mesh.dimensions,
        )
