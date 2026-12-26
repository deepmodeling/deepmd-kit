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

import deepmd.pt.cxx_op  # noqa: F401
from deepmd.pt_expt.utils.amp import (
    amp_device_error,
    resolve_amp_mode,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.utils.neighbor_graph import (
        NeighborGraph,
    )


class Head(IntEnum):
    """The final CUDA result is energy, fitted properties or node features."""

    ENERGY = 0
    PROPERTY = 1
    DESCRIPTOR = 2


def supports_invariant_head(fitting: Any) -> bool:
    """Match a shared scalar network without residual time scaling."""
    if not (
        fitting.mixed_types
        and fitting.precision == "float32"
        and fitting.activation_function in ("tanh", "silu")
        and not fitting.numb_fparam
        and not fitting.numb_aparam
        and not fitting.resnet_dt
        and not fitting.exclude_types
        and not fitting.eval_return_middle_output
    ):
        return False
    layers = fitting.nets[()].layers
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


def available(namespace: str) -> bool:
    """Check for the bound CUDA implementation, including on CPU-only builds."""
    return hasattr(getattr(torch.ops, namespace), "energy_force_fwd") and bool(
        torch._C._dispatch_has_kernel_for_dispatch_key(
            f"{namespace}::energy_force_fwd", "CUDA"
        )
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

    def invariant_head(self, fitting: Any) -> None:
        """Bind a standard scalar or multichannel network in layer order."""
        if self.outputs.head == Head.DESCRIPTOR:
            return
        layers = fitting.nets[()].layers
        self.integer(len(layers) - 1)
        self.integer(fitting.dim_case_embd)
        self.integer(fitting.activation_function == "tanh")
        if fitting.dim_case_embd:
            self.weight(fitting.case_embd)
        for layer in layers:
            self.weight(layer.w)
            self.weight(
                layer.b,
                derivatives=Derivative.NONE if layer is layers[-1] else Derivative.ALL,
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
) -> tuple[tuple[torch.Tensor | None, ...], tuple[torch.Tensor | None, ...]]:
    """Build the local derivative graph whose leaves meet the outer VJP."""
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
    from deepmd.pt_expt.train.compiled import (
        region_grad,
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
    result = iter(region_grad(outputs, inputs, gradients))
    return tuple(next(result) if leaf is not None else None for leaf in leaves)


class _TrainingStep(torch.autograd.Function):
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
                )
        elif long_range is None:
            raw, force, virial, force_mag, tape, csr = ops.energy_force_fwd(*args)
        else:
            # Only physical derivatives suspend the CUDA traversal until the
            # long-range response to the node features is available.
            invariant, l1, session = ops.coupled_fwd(*args)
            leaves, values = _long_range_forward(
                long_range, invariant, l1, parameters[count:], need_response=True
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
            if coupled and (train_short or force is not None or virial is not None):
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


def _batch(
    learned: Any,
    graph: NeighborGraph,
    atype: torch.Tensor,
    charge_spin: torch.Tensor | None,
    references: int,
) -> Batch:
    """Bind physical rows and the optional single-site vacuum tail."""
    vector = graph.edge_vec.detach()
    condition = learned._frame_charge_spin(charge_spin, graph.n_node.shape[0], vector)
    if learned.add_chg_spin_ebd and condition is None:
        raise ValueError("`charge_spin` is required for this descriptor.")
    isolated = (
        learned.vacuum_charge_spin if references and condition is not None else None
    )
    types, frame, count, weight, state = torch.ops.deepmd_train.nodes(
        atype.long().contiguous(),
        graph.n_node.long().contiguous(),
        None if graph.n_local is None else graph.n_local.long().contiguous(),
        graph.global_count.long().contiguous(),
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


def evaluate(
    model: Any,
    parts: tuple[Any, Any],
    engine: Any,
    graph: NeighborGraph,
    atype: torch.Tensor,
    *,
    charge_spin: torch.Tensor | None,
    fparam: torch.Tensor | None,
    aparam: torch.Tensor | None,
    topologies: dict | None,
    spin: torch.Tensor | None,
    request: frozenset[str] | None = None,
    head: Head = Head.ENERGY,
    compute_virial: bool = True,
) -> dict[str, torch.Tensor]:
    """Apply a resolved graph plan to the task's current parameters and statistics."""
    atomic = model.atomic_model
    learned, pair = parts
    d, fitting = learned.descriptor, learned.fitting_net
    dtype = resolve_amp_mode(d)
    if dtype is not None and (error := amp_device_error(dtype, graph.edge_vec.device)):
        raise RuntimeError(error)
    energy = head == Head.ENERGY
    name = fitting.var_name
    outputs = Outputs(
        head,
        request is None or f"atom_{name}" in request,
        request is None or name in request,
        Derivative.select(
            energy and (request is None or "force" in request),
            energy and compute_virial and (request is None or "virial" in request),
            spin is not None and (request is None or "force_mag" in request),
        ),
        learned.requires_l1(),
    )
    references = d.ntypes if energy and fitting.needs_vacuum_descriptor() else 0
    inputs = _batch(learned, graph, atype, charge_spin, references)
    if spin is None:
        layout = engine.Layout(d, fitting, dtype, inputs, outputs)
    else:
        moments = spin.detach().reshape(atype.numel(), 3).float()
        if references:
            moments = torch.cat((moments, learned.vacuum_spin.to(moments)))
        layout = engine.Layout(d, fitting, dtype, inputs, outputs, spin=moments)
    terms = None
    if head != Head.DESCRIPTOR:
        terms = Terms(
            fitting.bias_atom_e.double().contiguous(),
            learned.out_bias[0].double().contiguous(),
            None if energy else learned.out_std[0].double().contiguous(),
            None if learned is atomic else atomic.out_bias[0].double().contiguous(),
            None if pair is None else pair.pair_table,
            energy or fitting.distinguish_types,
            not energy and fitting.intensive,
        )
    long_range = None
    if learned.has_long_range():
        from deepmd.pt_expt.train.long_range import (
            prepare_long_range,
        )

        long_range = prepare_long_range(
            learned,
            graph,
            inputs.types[: atype.shape[0]],
            inputs.weight.bool(),
            charge_spin,
            fparam,
            aparam,
            topologies,
            force=bool(outputs.derivatives & Derivative.FORCE),
            virial=bool(outputs.derivatives & Derivative.VIRIAL),
        )
    values, total, force, virial, force_mag = _TrainingStep.apply(
        engine.ops,
        inputs,
        terms,
        layout,
        long_range,
        *layout.weights,
        *(long_range.parameters if long_range is not None else ()),
    )
    if head == Head.DESCRIPTOR:
        from deepmd.pt_expt.train.property import (
            evaluate_property,
        )

        return evaluate_property(
            learned,
            values,
            graph,
            inputs.types,
            inputs.weight.bool(),
            fparam,
            aparam,
            request=request,
        )
    result = {"mask": inputs.weight.int()}
    if values is not None:
        result[name] = values
    if total is not None:
        result[f"{name}_redu"] = total
    if force is not None:
        result["energy_derv_r"] = force.to(graph.edge_vec.dtype)[:, None, :]
    if virial is not None:
        result["energy_derv_c_redu"] = virial.to(graph.edge_vec.dtype)[:, None, :]
    if force_mag is not None:
        result["energy_derv_r_mag"] = force_mag.to(spin.dtype)[:, None, :]
    return result
