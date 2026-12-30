# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fused scalar fitting networks on the flat node axis.

The CPU and CUDA implementations of ``deepmd::graph_fitting`` use float32
hidden layers and emit per-node energies in float64. A second output holds
the data needed to differentiate with respect to the descriptor. Layer i
occupies N times its weight's output width, immediately after the preceding
layers. Its contents depend on the kernel. For example, the CPU tanh kernel
saves the activation output. The matching backward interprets the buffer
without retaining the input descriptor.

The joint energy and gradient operator accepts an ownership seed and writes
the descriptor cotangent into the input storage. Both operators keep the
head bias on the device so tracing and eager execution need no scalar read.
"""

import os
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
    NamedTuple,
)

import torch

from deepmd.execution.kernels.dispatch import (
    backend_device_type,
    bind_operator,
    operator_available,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

__all__ = [
    "FittingArguments",
    "FittingLayout",
    "energy_and_input_gradient",
    "fitting_energy_and_gradient",
    "fitting_layout",
    "fitting_operator_arguments",
    "fitting_rejection",
    "graph_fitting",
    "hidden_width",
    "node_tile",
    "op_available",
    "prepare_fitting_weights",
]

#: Bound the node-scale allocations of tiled inference. Setting
#: ``DP_NODE_TILE`` to zero evaluates the whole node axis at once.
_DEFAULT_TILE = 131072


def node_tile() -> int:
    """Return the configured node tile of the tiled inference pipeline."""
    value = os.environ.get("DP_NODE_TILE")
    return _DEFAULT_TILE if value is None else int(value)


def op_available(*, backward: bool = True) -> bool:
    """Check the fitting forward and, when requested, the descriptor pullback."""
    return operator_available("graph_fitting") and (
        not backward or operator_available("graph_fitting_backward")
    )


# Activation codes match the native fitting kernels. SwiGLU separates the
# value and gate columns before applying SiLU to the gate.
ACT_CODES = {"tanh": 0, "silu": 1}
SWIGLU = 2


def hidden_width(weight: torch.Tensor, activation: int) -> int:
    """Return the hidden width after combining the SwiGLU value and gate."""
    columns = int(weight.shape[1])
    return columns // 2 if activation == SWIGLU else columns


class FittingLayout(NamedTuple):
    """Validated layers before any tensor packing."""

    hidden: list[Any]
    head: Any
    activation: int

    def pack(self, transposed: torch.Tensor | None = None) -> "FittingArguments":
        """Pack the validated layers with optional immutable transpose planes."""
        hidden, head, activation = self
        empty = hidden[0].w.new_empty(0)
        return FittingArguments(
            weights=[layer.w.contiguous() for layer in hidden],
            transposed=transposed,
            biases=[
                layer.b.contiguous() if layer.b is not None else empty
                for layer in hidden
            ],
            residuals=[1 if layer.resnet else 0 for layer in hidden],
            head_weight=head.w.reshape(-1).contiguous(),
            head_bias=(
                head.b.to(torch.float32).contiguous() if head.b is not None else empty
            ),
            activation=activation,
        )


def fitting_layout(fit: Any, *, gated: bool | None = None) -> FittingLayout | str:
    """Return the layers the operator can evaluate or the reason for rejection.

    A single mixed-type network must map the descriptor to a linear scalar
    head. Its float32 hidden layers share one activation and have widths
    aligned to four floats. Identity residuals are allowed on elementwise
    layers. Layers with a learned timestep use the reference implementation.
    Each fitting head decides whether to use the operator.

    Parameters
    ----------
    fit
        Energy or charge fitting module.
    gated
        Require SwiGLU when true or an elementwise activation when false.
        The standalone operators accept either layout.
    """
    from deepmd.dpmodel.fitting.dpa4_ener import (
        GLUFittingNet,
    )

    if fit.numb_fparam or fit.numb_aparam or fit.dim_case_embd:
        return "the network requires frame, atomic or case inputs"
    if getattr(fit, "exclude_types", None):
        return "the network excludes atom types"
    if getattr(fit, "remove_vaccum_contribution", None) is not None:
        return "the network subtracts its value at the zero descriptor"
    if fit.has_experts():
        return "the network uses expert weights"
    if not fit.mixed_types or len(fit.nets._networks) != 1:
        return "all atom types must share one network"

    net = fit.nets[0]
    if isinstance(net, GLUFittingNet):
        if gated is False:
            return "the operator requires elementwise hidden activations"
        if not is_nvidia(backend_device_type()):
            return "SwiGLU fitting requires an NVIDIA GPU"
        if net.activation_function != "silu" or len(net.hidden_layers) != 2:
            return "gated fitting requires two SwiGLU hidden layers"
        hidden = list(net.hidden_layers)
        head = net.output_layer
        width = hidden[1].w.shape[0]
        if width % 32 or width > 1024:
            return "SwiGLU widths must be multiples of 32 up to 1024"
        if head.w.shape[0] != width or any(
            layer.w.shape[1] != 2 * width or layer.resnet for layer in hidden
        ):
            return "SwiGLU layers must share one width and omit residuals"
        activation = SWIGLU
    else:
        if gated is True:
            return "the operator requires SwiGLU hidden layers"
        if len(net.layers) < 2:
            return "at least one hidden layer is required"
        *hidden, head = net.layers
        acts = {str(layer.activation_function).lower() for layer in hidden}
        if len(acts) != 1 or not acts.issubset(ACT_CODES):
            return "all hidden layers must use the same tanh or SiLU activation"
        activation = ACT_CODES[acts.pop()]

    if str(head.activation_function).lower() not in ("none", "linear"):
        return "the output layer must be linear"
    if head.w.shape[1] != 1 or head.resnet:
        return "the output layer must have one channel and no residual"
    for layer in (*hidden, head):
        if layer.idt is not None:
            return "the network uses learned timesteps (resnet_dt)"
        if layer.w.dtype != torch.float32 or (
            layer.b is not None and layer.b.dtype != torch.float32
        ):
            return "all weights and biases must use float32"
    for layer in hidden:
        inputs, columns = layer.w.shape
        if layer.resnet and columns == 2 * inputs:
            return "the network uses width-doubling residuals"
        if columns <= 0 or columns % 4:
            return "hidden widths must be positive multiples of four"
    return FittingLayout(hidden, head, activation)


def fitting_rejection(fit: Any, *, gated: bool | None = None) -> str | None:
    """Explain why a compact operator cannot represent the fitting network."""
    layout = fitting_layout(fit, gated=gated)
    return layout if isinstance(layout, str) else None


@dataclass(frozen=True)
class FittingArguments:
    """Fused operator arguments derived from one fitting network.

    Attributes
    ----------
    weights : list[torch.Tensor]
        Hidden layer weights, each with shape (din, dout).
    transposed : torch.Tensor or None
        Packed, quad-aligned transpose planes of an immutable fitting.
        A live fitting supplies only its current weights.
    biases : list[torch.Tensor]
        Hidden layer biases with shape (dout,), empty where a layer has none.
    residuals : list[int]
        One flag per hidden layer marking an identity residual.
    head_weight : torch.Tensor
        Flattened linear head weight with shape (width,).
    head_bias : torch.Tensor
        Scalar head bias with shape (1,), empty where the head has none.
    activation : int
        Hidden activation code, see ``ACT_CODES``.
    """

    weights: list[torch.Tensor]
    transposed: torch.Tensor | None
    biases: list[torch.Tensor]
    residuals: list[int]
    head_weight: torch.Tensor
    head_bias: torch.Tensor
    activation: int

    def canonical_head(self, atom_bias: torch.Tensor) -> tuple[Any, ...]:
        """Pack the shared energy or charge head of a compact operator.

        Both heads share the dispatcher's argument budget. Each carries its
        optional packed backward planes after its forward weight matrices.
        """
        weights = self.weights
        if self.transposed is not None:
            weights = [*weights, self.transposed]
        return (
            weights,
            self.biases,
            self.residuals,
            self.head_weight,
            self.head_bias,
            atom_bias.to(torch.float64).contiguous(),
            self.activation,
        )


def fitting_operator_arguments(
    fit: Any, *, gated: bool | None = None
) -> FittingArguments:
    """Convert a fitting network into fused operator arguments.

    Parameters
    ----------
    fit : EnergyFittingNet
        The fitting module.
    gated : bool, optional
        Activation layout required by the consumer, as in :func:`fitting_layout`.

    Returns
    -------
    FittingArguments
        Contiguous tensors and codes ready for ``deepmd::graph_fitting``.

    Raises
    ------
    ValueError
        If the fused operator cannot reproduce this network.
    """
    layout = fitting_layout(fit, gated=gated)
    if isinstance(layout, str):
        raise ValueError(
            f"The fused fitting operator cannot reproduce this network because {layout}."
        )
    return layout.pack(getattr(fit, "_fitting_transposed", None))


@torch.no_grad()
def prepare_fitting_weights(networks: tuple[torch.nn.Module, ...]) -> None:
    """Pack immutable transposes for the backward pass of compact inference.

    Each sheet has shape (dout, pitch). Rows of four-float vectors require
    rounding the input width up to the next multiple of four.
    """
    for fitting in networks:
        weights = fitting_operator_arguments(fitting).weights
        planes = [
            torch.nn.functional.pad(w.mT, (0, -w.shape[0] % 4)).flatten()
            for w in weights
        ]
        fitting.register_buffer(
            "_fitting_transposed", torch.cat(planes), persistent=False
        )


def _forward_fake(
    x: torch.Tensor,
    atype: torch.Tensor,
    ws: list[torch.Tensor],
    bs: list[torch.Tensor],
    resnets: list[int],
    w_head: torch.Tensor,
    b_head: torch.Tensor,
    bias_atom_e: torch.Tensor,
    act: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_node = x.shape[0]
    total_width = sum(int(w.shape[1]) for w in ws)
    return (
        x.new_empty(n_node, 1, dtype=torch.float64),
        x.new_empty(n_node * total_width, dtype=torch.float32),
    )


def _energy_gradient_fake(
    x: torch.Tensor,
    atype: torch.Tensor,
    ws: list[torch.Tensor],
    bs: list[torch.Tensor],
    resnets: list[int],
    w_head: torch.Tensor,
    b_head: torch.Tensor,
    bias_atom_e: torch.Tensor,
    act: int,
    seed: torch.Tensor,
    tile: int,
) -> torch.Tensor:
    return x.new_empty(x.shape[0], 1, dtype=torch.float64)


def _backward_fake(
    d_e: torch.Tensor,
    saved: torch.Tensor,
    ws: list[torch.Tensor],
    bs: list[torch.Tensor],
    resnets: list[int],
    w_head: torch.Tensor,
    act: int,
) -> torch.Tensor:
    total_width = sum(int(w.shape[1]) for w in ws)
    n_node = saved.shape[0] // total_width
    return saved.new_empty(n_node, ws[0].shape[0])


def _setup_context(ctx: Any, inputs: tuple, output: tuple) -> None:
    x, atype, ws, bs, resnets, w_head, b_head, bias_atom_e, act = inputs
    _e, saved = output
    # The saved buffer is an internal autograd artifact; the backward consumes
    # it as data and produces no cotangent for it.
    ctx.mark_non_differentiable(saved)
    ctx.save_for_backward(saved, w_head, *ws, *bs)
    ctx.n_layers = len(ws)
    ctx.resnets = resnets
    ctx.act = act
    ctx.set_materialize_grads(False)


def _backward(ctx: Any, d_e: torch.Tensor, d_saved: Any) -> tuple:
    saved, w_head, *rest = ctx.saved_tensors
    ws, bs = rest[: ctx.n_layers], rest[ctx.n_layers :]
    d_x = torch.ops.deepmd.graph_fitting_backward(
        d_e, saved, list(ws), list(bs), ctx.resnets, w_head, ctx.act
    )
    # Tensor lists are pytree nodes. Each weight and bias needs its own
    # absent gradient, whereas the integer residual flags form one leaf.
    none_list = [None] * ctx.n_layers
    return (d_x, None, none_list, none_list, None, None, None, None, None)


bind_operator(
    "graph_fitting",
    _forward_fake,
    backward=_backward,
    setup_context=_setup_context,
)
bind_operator("graph_fitting_backward", _backward_fake)
bind_operator("graph_fitting_energy_gradient", _energy_gradient_fake)


def energy_and_input_gradient(
    network: FittingArguments,
    descriptor: torch.Tensor,
    atype: torch.Tensor,
    ownership: torch.Tensor,
    atom_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-node energy and descriptor cotangent of an inference step.

    Inference seeds the fitting backward with the ownership mask, which is
    known before the forward runs, so both directions are evaluated together
    over node tiles without storing all hidden rows at once. The
    cotangent is returned in the descriptor's own storage, which inference no
    longer needs once the forward has consumed it.

    Parameters
    ----------
    network : FittingArguments
        Validated and packed fitting layers.
    descriptor : torch.Tensor
        Flat descriptor with shape (N, nd), fp32 and contiguous.
    atype : torch.Tensor
        Flat node atom types with shape (N,), int64.
    ownership : torch.Tensor
        Mask selecting energy-contributing nodes with shape (N,).
    atom_bias : torch.Tensor
        Combined atomic energy bias with shape (ntypes,).

    Returns
    -------
    atom_energy : torch.Tensor
        Per-node energy with shape (N, 1), fp64, before the ownership mask.
    descriptor_gradient : torch.Tensor
        Cotangent of the descriptor with shape (N, nd), fp32. This is the
        descriptor tensor itself, overwritten in place.
    """
    energy = torch.ops.deepmd.graph_fitting_energy_gradient(
        descriptor,
        atype,
        network.weights,
        network.biases,
        network.residuals,
        network.head_weight,
        network.head_bias,
        atom_bias.to(torch.float64).contiguous(),
        network.activation,
        ownership.to(torch.float64).reshape(-1).contiguous(),
        node_tile(),
    )
    return energy, descriptor


def fitting_energy_and_gradient(
    network: FittingArguments,
    node_descriptor: torch.Tensor,
    atype: torch.Tensor,
    ownership: torch.Tensor,
    atom_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return owned atomic energies and overwrite the descriptor with its gradient.

    The native operator uses the ownership mask as the derivative seed.
    Its raw energy includes all nodes, so the graph readout applies the same
    mask to the energy before reducing it over a frame.
    """
    energy, gradient = energy_and_input_gradient(
        network, node_descriptor, atype, ownership, atom_bias
    )
    return energy * ownership[:, None].to(energy.dtype), gradient


def graph_fitting(
    fit: Any,
    descriptor: torch.Tensor,
    atype: torch.Tensor,
    atom_bias: torch.Tensor,
    *,
    layout: FittingLayout | None = None,
) -> dict[str, torch.Tensor]:
    """Fused energy fitting on the flat node axis.

    The fitting head supplies the validated layers from its eligibility
    check. The registered backward supplies the descriptor gradient for
    force and virial assembly.

    Parameters
    ----------
    fit : EnergyFittingNet
        The fitting module.
    descriptor : torch.Tensor
        Flat descriptor with shape (N, nd).
    atype : torch.Tensor
        Flat node atom types with shape (N,), int64.
    atom_bias : torch.Tensor
        Per-type energy bias added to the network output, shape (ntypes, 1).
    layout : FittingLayout, optional
        Validated layers from the fitting head's eligibility check. Direct
        calls without a layout validate the network before packing.

    Returns
    -------
    dict[str, torch.Tensor]
        ``{fit.var_name: energy}`` with energy shape (N, 1), fp64.
    """
    arguments = fitting_operator_arguments(fit) if layout is None else layout.pack()
    e, _saved = torch.ops.deepmd.graph_fitting(
        descriptor.to(torch.float32).contiguous(),
        atype.contiguous(),
        arguments.weights,
        arguments.biases,
        arguments.residuals,
        arguments.head_weight,
        arguments.head_bias,
        atom_bias.to(torch.float64).reshape(-1, 1)[:, 0].contiguous(),
        arguments.activation,
    )
    return {fit.var_name: e}
