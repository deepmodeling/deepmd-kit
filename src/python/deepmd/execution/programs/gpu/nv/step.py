# SPDX-License-Identifier: LGPL-3.0-or-later
"""CUDA value and physical-derivative training with task-local autograd state."""

from __future__ import (
    annotations,
)

from enum import (
    IntEnum,
    IntFlag,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.charge_state import (
    CHARGE_OFFSET,
)
from deepmd.execution.kernels.dispatch import (
    operator_available,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )


class Head(IntEnum):
    """The final CUDA result is energy, fitted properties or node features."""

    ENERGY = 0
    PROPERTY = 1
    DESCRIPTOR = 2


def supports_invariant_head(fitting: Any, *, gated: bool = False) -> bool:
    """Match a shared residual MLP or a SwiGLU fitting network."""
    if not (
        fitting.mixed_types
        and fitting.precision == "float32"
        and not fitting.numb_fparam
        and not fitting.numb_aparam
        and not fitting.exclude_types
        and not getattr(fitting, "zero_reference_mask", ())
        and (not fitting.dim_case_embd or fitting.case_embd.dtype == torch.float32)
    ):
        return False
    net = fitting.nets[()]
    if gated:
        if not (
            fitting.activation_function == "silu"
            and net.experts is None
            and net.out_dim == 1
        ):
            return False
        layers = (*net.hidden_layers, net.output_layer)
        if any(
            layer.w.dtype != torch.float32
            or (layer.b is not None and layer.b.dtype != torch.float32)
            for layer in layers
        ):
            return False
        film = net.case_film
        if film is not None and any(
            tensor.dtype != torch.float32
            for tensor in (
                film.case_layer1.w,
                film.case_layer2.w,
                film.adam_case_film_scale_strength_log,
                film.adam_case_film_shift_strength_log,
                *film.projectors,
            )
        ):
            return False
        return True
    if fitting.activation_function not in ("tanh", "silu") or fitting.resnet_dt:
        return False
    layers = net.layers
    for layer in layers:
        hidden = layer is not layers[-1]
        if (
            layer.activation_function
            != (fitting.activation_function if hidden else "none")
            or layer.resnet != hidden
            or layer.idt is not None
            or layer.b is None
            or layer.w.dtype != torch.float32
            or layer.b.dtype != torch.float32
        ):
            return False
    return True


_PRECISION = {None: 0, torch.bfloat16: 1, torch.float16: 2}


def supports_weight(weight: torch.Tensor | None, device: torch.device) -> bool:
    """Check the native weight storage independently of the compute precision."""
    return (
        weight is not None and weight.device == device and weight.dtype == torch.float32
    )


class Derivative(IntFlag):
    """Physical outputs reached by a parameter, matching the CUDA field mask."""

    NONE = 0
    FORCE = 1
    VIRIAL = 2
    MAGNETIC = 4
    SPATIAL = FORCE | VIRIAL
    ALL = SPATIAL | MAGNETIC

    @classmethod
    def select(cls, force: bool, virial: bool, magnetic: bool) -> Derivative:
        return (
            (cls.FORCE if force else cls.NONE)
            | (cls.VIRIAL if virial else cls.NONE)
            | (cls.MAGNETIC if magnetic else cls.NONE)
        )


class Outputs(NamedTuple):
    """Separate the selected CUDA head from the fields consumed by the loss."""

    head: Head
    atomic: bool
    reduced: bool
    derivatives: Derivative
    requires_l1: bool

    @property
    def physical(self) -> bool:
        return bool(self.derivatives)


def missing_operators(
    namespace: str, outputs: Outputs, *, long_range: bool, backward: bool
) -> tuple[str, ...]:
    """Report missing CUDA kernels for the requested results and pullback.

    Long-range values consume node features from the value sweep. Physical
    derivatives also require the long-range response during the sweep.
    A descriptor-only head leaves assembly and its pullback to PyTorch.
    A task binds this result once. A later task can use device implementations
    registered after the first one was bound.
    """
    sweep = "value"
    if outputs.physical:
        sweep = "coupled" if long_range else "energy_force"
    passes = (f"{sweep}_fwd", f"{sweep}_bwd") if backward else (f"{sweep}_fwd",)
    helpers = ("nodes",)
    if outputs.head != Head.DESCRIPTOR:
        helpers += ("assemble",)
        if backward and (outputs.atomic or outputs.reduced):
            helpers += ("output_seed",)
    return tuple(
        f"{owner}::{name}"
        for owner, operators in ((namespace, passes), ("deepmd_train", helpers))
        for name in operators
        if not operator_available(name, namespace=owner, device="cuda")
    )


class Layout:
    """Bind parameters, buffers and scalar attributes in program order."""

    def __init__(
        self,
        descriptor: Any,
        dtype: torch.dtype | None,
        blocks: int,
        state: bool,
        eps: float,
        outputs: Outputs,
    ) -> None:
        self.outputs = outputs
        self.record = torch.is_grad_enabled()
        self.energy = outputs.head == Head.ENERGY
        self.weights: list[torch.Tensor] = []
        self.dependencies: list[tuple[int, Derivative]] = []
        self.buffers: list[torch.Tensor] = []
        self.config = [
            descriptor.ntypes,
            blocks,
            _PRECISION[dtype],
            int(state),
            int(descriptor.add_chg_spin_ebd),
            int(outputs.head),
            int(outputs.derivatives),
            int(outputs.requires_l1),
        ]
        self.constants = [float(descriptor.rcut), float(eps)]

    def weight(
        self, tensor: torch.Tensor, *, derivatives: Derivative = Derivative.ALL
    ) -> None:
        """Bind a weight and record any restriction on its physical derivatives."""
        if derivatives != Derivative.ALL:
            self.dependencies.append((len(self.weights), derivatives))
        self.weights.append(tensor)

    def charge_spin_lookup(self, embedding: Any) -> None:
        """Bind the charge and multiplicity tables in lookup order."""
        self.integer(CHARGE_OFFSET)
        self.weight(embedding.charge_embedding.adam_type_embedding)
        self.weight(embedding.spin_embedding.adam_type_embedding)

    def invariant_head(self, fitting: Any, *, gated: bool = False) -> None:
        """Bind the case encoder and each projection in evaluation order."""
        if self.outputs.head == Head.DESCRIPTOR:
            return
        net = fitting.nets[()]
        layers = (*net.hidden_layers, net.output_layer) if gated else net.layers
        film = net.case_film if gated else None
        depth = len(layers) - 1
        self.integer(depth)
        self.integer(fitting.dim_case_embd)
        if not gated:
            self.integer(fitting.activation_function == "tanh")
        if fitting.dim_case_embd:
            self.weight(fitting.case_embd)
            if gated:
                self.integer(film is not None)
        if film is not None:
            self.weight(film.case_layer1.w)
            self.weight(film.case_layer2.w)
            self.weight(film.adam_case_film_scale_strength_log)
            # Only a shift followed by a nonlinearity affects physical
            # derivatives. All layers share one shift-strength parameter.
            self.weight(
                film.adam_case_film_shift_strength_log,
                derivatives=Derivative.ALL if depth else Derivative.NONE,
            )
        if gated:
            self.integer(net.output_layer.b is not None)
        for index, layer in enumerate(layers):
            if film is not None:
                self.weight(film.projectors[index])
            self.weight(layer.w)
            if layer.b is not None:
                self.weight(
                    layer.b,
                    derivatives=Derivative.NONE if index == depth else Derivative.ALL,
                )

    def buffer(self, tensor: torch.Tensor) -> None:
        self.buffers.append(tensor.contiguous())

    def integer(self, value: int) -> None:
        self.config.append(int(value))

    def real(self, value: float) -> None:
        self.constants.append(float(value))


class Batch(NamedTuple):
    """CUDA graph input order shared with the host-side batch binding."""

    types: torch.Tensor
    frame: torch.Tensor
    count: torch.Tensor
    vector: torch.Tensor
    weight: torch.Tensor
    charge: torch.Tensor
    endpoints: torch.Tensor
    mask: torch.Tensor


# The saved CSR replaces both input edge indices and the padding mask.
_SAVED_FIELDS = Batch._fields.index("endpoints")


class Terms(NamedTuple):
    """Non-trainable type statistics and optional analytical corrections."""

    bias: torch.Tensor
    shift: torch.Tensor
    scale: torch.Tensor | None
    parent: torch.Tensor | None
    pair: torch.Tensor | None
    per_type: bool
    intensive: bool


def _contiguous(x: torch.Tensor | None) -> torch.Tensor | None:
    return x.contiguous() if x is not None else None


def _long_range_forward(
    long_range: Any,
    invariant: torch.Tensor,
    l1: torch.Tensor | None,
    parameters: tuple[torch.Tensor, ...],
    *,
    need_response: bool,
    record: bool,
) -> tuple[tuple[torch.Tensor | None, ...], tuple[torch.Tensor | None, ...]]:
    """Build the local derivative graph whose leaves meet the outer VJP."""
    if not record:
        return (), long_range.evaluate(invariant, l1, *parameters)
    leaves = (
        invariant.detach().requires_grad_(need_response),
        l1.detach().requires_grad_(need_response) if l1 is not None else None,
        *(t.detach().requires_grad_(True) for t in parameters),
    )
    with torch.enable_grad():
        return leaves, long_range.evaluate(*leaves)


def _long_range_vjp(
    leaves: tuple[torch.Tensor | None, ...],
    values: tuple[torch.Tensor | None, ...],
    seeds: tuple[torch.Tensor | None, ...],
) -> tuple[torch.Tensor | None, ...]:
    """Contract the selected partial derivatives without traversing DDP hooks."""
    from deepmd.execution.programs.compiler import (
        retain_saved_tensors,
    )

    pairs = [
        (y, g)
        for y, g in zip(values, seeds, strict=True)
        if y is not None and y.requires_grad and g is not None
    ]
    inputs = tuple(leaf for leaf in leaves if leaf is not None)
    if not pairs or not inputs:
        return (None,) * len(leaves)
    outputs, gradients = zip(*pairs, strict=True)
    # AOTAutograd also checks buffer donation during a retained backward.
    with retain_saved_tensors:
        result = iter(
            torch.autograd.grad(
                outputs,
                inputs,
                gradients,
                allow_unused=True,
                retain_graph=torch._C._autograd._get_current_graph_task_keep_graph(),
            )
        )
    return tuple(next(result) if leaf is not None else None for leaf in leaves)


class CudaModelFunction(torch.autograd.Function):
    """Own one batch's saved tensors and the optional external derivative graph."""

    @staticmethod
    def forward(
        ctx: Any,
        ops: Any,
        graph: Batch,
        terms: Terms | None,
        layout: Layout,
        long_range: Any,
        *parameters: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        ctx.set_materialize_grads(False)
        count = len(layout.weights)
        outputs = layout.outputs
        gradients = ctx.needs_input_grad[5:]
        # A frozen backbone can still supply the descriptor tangent to a
        # trainable charge model. Value losses only need its node features.
        train_short = any(gradients[:count])
        save = layout.record and (
            train_short or (outputs.physical and any(gradients[count:]))
        )
        tf32 = torch.backends.cuda.matmul.allow_tf32
        args = (
            graph,
            layout.weights,
            layout.buffers,
            layout.config,
            layout.constants,
            save,
            tf32,
        )
        force = virial = force_mag = None
        leaves = values = ()
        if not outputs.physical:
            raw, invariant, l1, tape, csr = ops.value_fwd(*args, long_range is not None)
            if long_range is not None:
                leaves, values = _long_range_forward(
                    long_range,
                    invariant,
                    l1,
                    parameters[count:],
                    need_response=train_short,
                    record=layout.record,
                )
        elif long_range is None:
            raw, force, virial, force_mag, tape, csr = ops.energy_force_fwd(*args)
        else:
            # Only physical derivatives suspend the CUDA traversal until the
            # long-range response to the node features is available.
            invariant, l1, session = ops.coupled_fwd(*args)
            leaves, values = _long_range_forward(
                long_range,
                invariant,
                l1,
                parameters[count:],
                need_response=True,
                record=layout.record,
            )
            _, scalar_grad, vector_grad, direct_force, direct_virial = values
            raw, force, virial, force_mag, tape, csr = session.physical(
                _contiguous(scalar_grad), _contiguous(vector_grad)
            )
            if force is not None:
                force.add_(direct_force)
            if virial is not None:
                virial.add_(direct_virial)

        scale = counts = None
        if terms is None:
            atomic, reduced = raw, None
        else:
            scale = terms.scale
            atomic, reduced, counts = torch.ops.deepmd_train.assemble(
                graph,
                raw,
                force,
                virial,
                terms.bias,
                terms.shift,
                scale,
                terms.parent,
                terms.pair,
                values[0].double().contiguous() if values else None,
                terms.per_type,
                terms.intensive,
                outputs.atomic,
                outputs.reduced,
            )
        if layout.record and any(gradients):
            ctx.ops = ops
            ctx.outputs = outputs
            ctx.per_type = terms is not None and terms.per_type
            ctx.dependencies = layout.dependencies
            ctx.axes = count, len(layout.buffers), len(leaves)
            ctx.spec = layout.config, layout.constants, tf32
            ctx.save_for_backward(
                *graph[:_SAVED_FIELDS],
                *layout.weights,
                *layout.buffers,
                tape,
                csr,
                counts,
                scale,
                *leaves,
                *values,
            )
        return atomic, reduced, force, virial, force_mag

    @staticmethod
    def backward(
        ctx: Any,
        atomic: torch.Tensor | None,
        total: torch.Tensor | None,
        force: torch.Tensor | None,
        virial: torch.Tensor | None,
        force_mag: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        count, buffers, leaf_count = ctx.axes
        saved = ctx.saved_tensors
        size = _SAVED_FIELDS
        graph = saved[:size]
        end = size + count + buffers
        tape, csr, counts, scale = saved[end : end + 4]
        coupled = leaf_count != 0
        seed = physical_seed = None
        if ctx.outputs.head == Head.DESCRIPTOR:
            seed = _contiguous(atomic)
        elif atomic is not None or total is not None:
            seed, physical_seed = torch.ops.deepmd_train.output_seed(
                graph,
                _contiguous(atomic),
                _contiguous(total),
                counts,
                scale,
                ctx.per_type,
                coupled,
            )
        active = [int(flag) for flag in ctx.needs_input_grad[5 : 5 + count]]
        # A value seed reaches all trainable terms. Derivative losses reach
        # only the terms that depend on their differentiation variables.
        # An explicit zero cotangent still participates in the optimizer step.
        if seed is None and ctx.dependencies:
            live = Derivative.select(
                force is not None, virial is not None, force_mag is not None
            )
            for index, derivatives in ctx.dependencies:
                if not derivatives & live:
                    active[index] = 0
        args = (
            graph,
            list(saved[size : size + count]),
            list(saved[size + count : end]),
            *ctx.spec,
            active,
            tape,
            csr,
            seed,
        )
        lr_gradients = ()
        scalar_grad = vector_grad = None
        scalar_tangent = vector_tangent = None
        train_short = any(active)
        if ctx.outputs.physical:
            args += (_contiguous(force), _contiguous(virial), _contiguous(force_mag))
            if coupled and (
                train_short
                or force is not None
                or virial is not None
                or force_mag is not None
            ):
                scalar_tangent, vector_tangent, session = ctx.ops.coupled_bwd(*args)
                if not train_short:
                    del session
        if coupled:
            # Both feature tangents seed the same VJP, including the mixed
            # terms between scalar and vector features. A frozen backbone
            # still contributes tangents but needs no feature cotangents.
            first = end + 4
            invariant, l1, *parameters = saved[first : first + leaf_count]
            scalar_grad, vector_grad, *lr_gradients = _long_range_vjp(
                (
                    invariant if train_short else None,
                    l1 if train_short else None,
                    *parameters,
                ),
                saved[first + leaf_count :],
                (physical_seed, scalar_tangent, vector_tangent, force, virial),
            )
        if not train_short:
            gradients = ()
        elif not ctx.outputs.physical:
            gradients = ctx.ops.value_bwd(
                *args, _contiguous(scalar_grad), _contiguous(vector_grad), coupled
            )
        elif coupled:
            gradients = session.pullback(
                _contiguous(scalar_grad), _contiguous(vector_grad)
            )
        else:
            gradients = ctx.ops.energy_force_bwd(*args)
        it = iter(gradients)
        return (
            None,
            None,
            None,
            None,
            None,
            *(next(it) if flag else None for flag in active),
            *lr_gradients,
        )


def bind_batch(
    learned: Any,
    graph: NeighborGraph,
    atype: torch.Tensor,
    charge_spin: torch.Tensor | None,
    references: int,
) -> Batch:
    """Bind physical rows and the optional single-site vacuum tail."""
    vector = graph.edge_vec.detach()
    condition = learned.frame_charge_spin(charge_spin, graph.n_node.shape[0], vector)
    if learned.add_chg_spin_ebd and condition is None:
        raise ValueError("`charge_spin` is required for this descriptor.")
    isolated = (
        learned.vacuum_charge_spin if references and condition is not None else None
    )
    types, frame, count, weight, state = torch.ops.deepmd_train.nodes(
        atype.long().contiguous(),
        graph.n_node.long().contiguous(),
        None if graph.n_local is None else graph.n_local.long().contiguous(),
        None if graph.n_global is None else graph.n_global.long().contiguous(),
        vector.new_empty(0, dtype=torch.float32)
        if condition is None
        else condition.float().contiguous(),
        isolated.float().contiguous() if isolated is not None else None,
        learned.descriptor.ntypes,
        references,
    )
    return Batch(
        types,
        frame,
        count,
        vector.double().contiguous(),
        weight,
        state,
        graph.edge_index.long().contiguous(),
        graph.edge_mask.bool().contiguous(),
    )
