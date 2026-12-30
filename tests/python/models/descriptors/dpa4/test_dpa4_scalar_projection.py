# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression tests for the optimized DPA4 scalar projection paths."""

from collections.abc import (
    Iterable,
)

import numpy as np
import pytest
import torch

from deepmd.execution.descriptors.dpa4 import (
    DescrptDPA4,
)
from deepmd.execution.descriptors.dpa4_nn.activation import (
    GatedActivation,
)
from deepmd.execution.descriptors.dpa4_nn.so3 import (
    SO3Linear,
)


def _make_descriptor() -> DescrptDPA4:
    return DescrptDPA4(
        ntypes=2,
        sel=8,
        rcut=4.0,
        channels=4,
        n_radial=4,
        lmax=2,
        mmax=1,
        kmax=1,
        n_blocks=1,
        l_schedule=[2],
        n_atten_head=1,
        grid_mlp=[True, False, False],
        grid_branch=[0, 0, 0],
        node_wise_so3=True,
        so3_readout="mlp",
        readout_layers=2,
        random_gamma=False,
        precision="float64",
        seed=7,
    ).to("cpu")


def _assert_output_and_gradient_parity(
    full_output: torch.Tensor,
    scalar_output: torch.Tensor,
    full_inputs: tuple[torch.Tensor, ...],
    scalar_inputs: tuple[torch.Tensor, ...],
    parameters: Iterable[torch.nn.Parameter],
    generator: torch.Generator,
) -> None:
    """Compare outputs and first derivatives of two shared-parameter graphs."""
    parameters = tuple(parameters)
    assert parameters
    torch.testing.assert_close(full_output, scalar_output, atol=1e-12, rtol=1e-12)

    probe = torch.randn(
        full_output.shape,
        dtype=full_output.dtype,
        device=full_output.device,
        generator=generator,
    )
    full_grads = torch.autograd.grad(
        torch.sum(full_output * probe),
        (*full_inputs, *parameters),
        allow_unused=True,
    )
    scalar_grads = torch.autograd.grad(
        torch.sum(scalar_output * probe),
        (*scalar_inputs, *parameters),
        allow_unused=True,
    )
    assert all(gradient is not None for gradient in full_grads[: len(full_inputs)])
    assert any(
        gradient is not None and torch.count_nonzero(gradient).item() > 0
        for gradient in full_grads[len(full_inputs) :]
    )
    for full_grad, scalar_grad in zip(full_grads, scalar_grads, strict=True):
        assert (full_grad is None) == (scalar_grad is None)
        if full_grad is not None:
            torch.testing.assert_close(
                full_grad,
                scalar_grad,
                atol=1e-12,
                rtol=1e-12,
            )


def test_so3_linear_multi_focus_scalar_projection_matches_full() -> None:
    """Scalar projection preserves independent focus batches and gradients."""
    layer = SO3Linear(
        lmax=2,
        in_channels=3,
        out_channels=4,
        n_focus=2,
        mlp_bias=True,
        precision="float64",
        seed=8430,
    ).cpu()

    generator = torch.Generator().manual_seed(8430)
    full_input = torch.randn(
        3,
        (layer.lmax + 1) ** 2,
        layer.n_focus,
        layer.in_channels,
        dtype=torch.float64,
        generator=generator,
        requires_grad=True,
    )
    scalar_input = full_input.detach().clone().requires_grad_(True)

    full = layer(full_input)[:, 0:1, :, :]
    scalar = layer.call_scalar(scalar_input)
    _assert_output_and_gradient_parity(
        full,
        scalar,
        (full_input,),
        (scalar_input,),
        layer.parameters(),
        generator,
    )


def test_self_grid_mlp_scalar_readout_matches_full_projection() -> None:
    """Direct Haar contraction matches the full self-grid output and gradients."""
    descriptor = _make_descriptor()
    net = descriptor.output_ffn.act
    assert net.mode == "self"
    assert net.op_type == "mlp"
    assert net.layout == "ndfc"

    generator = torch.Generator().manual_seed(8450)
    coeff_dim = net.projector.coeff_dim // net.n_frames
    full_input = torch.randn(
        2,
        coeff_dim,
        net.n_focus,
        net.query_channels,
        dtype=torch.float64,
        generator=generator,
        requires_grad=True,
    )
    scalar_input = full_input.detach().clone().requires_grad_(True)

    full = net(full_input)[:, 0:1, :, :]
    scalar = net.call_scalar(scalar_input)
    _assert_output_and_gradient_parity(
        full,
        scalar,
        (full_input,),
        (scalar_input,),
        net.parameters(),
        generator,
    )


def test_cross_grid_mlp_scalar_readout_matches_full_projection() -> None:
    """The scalar cross path contracts only the degree-zero frame weights."""
    descriptor = _make_descriptor()
    net = descriptor.blocks[0].so2_conv.node_wise_grid_product
    assert net.mode == "cross"
    assert net.op_type == "mlp"
    assert net.layout == "flat"

    generator = torch.Generator().manual_seed(8460)
    coeff_dim = net.projector.coeff_dim // net.n_frames
    shape = (2, coeff_dim, net.n_focus * net.context_channels)
    full_query = torch.randn(
        shape, dtype=torch.float64, generator=generator, requires_grad=True
    )
    full_context = torch.randn(
        shape, dtype=torch.float64, generator=generator, requires_grad=True
    )
    scalar_query = full_query.detach().clone().requires_grad_(True)
    scalar_context = full_context.detach().clone().requires_grad_(True)

    full = net(full_query, full_context)[:, 0:1, :]
    scalar = net.call_scalar(scalar_query, scalar_context)
    _assert_output_and_gradient_parity(
        full,
        scalar,
        (full_query, full_context),
        (scalar_query, scalar_context),
        net.parameters(),
        generator,
    )


def test_self_grid_mlp_paired_projection_matches_separate_projections() -> None:
    """The shared transform preserves full-grid outputs and first derivatives."""
    descriptor = _make_descriptor()
    net = descriptor.output_ffn.act
    assert net._combine_grid_projection
    net.train()

    generator = torch.Generator().manual_seed(8440)
    coeff_dim = net.projector.coeff_dim // net.n_frames
    paired_input = torch.randn(
        2,
        coeff_dim,
        net.n_focus,
        net.query_channels,
        dtype=torch.float64,
        generator=generator,
        requires_grad=True,
    )
    separate_input = paired_input.detach().clone().requires_grad_(True)

    paired_output = net(paired_input)
    net._combine_grid_projection = False
    separate_output = net(separate_input)
    _assert_output_and_gradient_parity(
        paired_output,
        separate_output,
        (paired_input,),
        (separate_input,),
        net.parameters(),
        generator,
    )


def test_descriptor_readout_scalar_path_matches_full_projection() -> None:
    """The descriptor readout preserves full-stack outputs and gradients."""
    descriptor = _make_descriptor()
    parameters = tuple(
        parameter
        for name, parameter in descriptor.named_parameters()
        if name.startswith(("readout_pre_layers.", "output_ffn."))
    )
    generator = torch.Generator(device="cpu").manual_seed(8470)
    with torch.no_grad():
        for parameter in parameters:
            parameter.add_(
                0.05
                * torch.randn(
                    parameter.shape,
                    dtype=parameter.dtype,
                    device=parameter.device,
                    generator=generator,
                )
            )

    full_input = torch.randn(
        3,
        descriptor.node_readout_dim,
        1,
        descriptor.channels,
        dtype=torch.float64,
        generator=generator,
        requires_grad=True,
    )
    scalar_input = full_input.detach().clone().requires_grad_(True)

    full_hidden = full_input
    for layer in descriptor.readout_pre_layers:
        full_hidden = full_hidden + layer(full_hidden)
    full = (full_hidden + descriptor.output_ffn(full_hidden))[:, 0:1, :, :]
    scalar = descriptor._apply_readout(scalar_input, scalar_input.shape[0])
    _assert_output_and_gradient_parity(
        full,
        scalar,
        (full_input,),
        (scalar_input,),
        parameters,
        generator,
    )


@pytest.mark.parametrize("layout", ["nfdc", "ndfc", "fndc"])
@pytest.mark.parametrize("explicit_gate", [False, True])
def test_vector_gate_third_derivative(layout: str, explicit_gate: bool) -> None:
    """Check third derivatives of the gated nonscalar coefficients in each layout."""
    layer = GatedActivation(
        lmax=2,
        mmax=1,
        channels=2,
        n_focus=2,
        precision="float64",
        layout=layout,
        mlp_bias=True,
        seed=20261029,
    ).cpu()
    shape = {"nfdc": (3, 2, 7, 2), "ndfc": (3, 7, 2, 2), "fndc": (2, 3, 7, 2)}[layout]
    rng = np.random.default_rng(20261029)
    x, dx, gate, dg = (torch.from_numpy(rng.normal(size=shape)) for _ in range(4))

    def objective(t: torch.Tensor) -> torch.Tensor:
        y = layer(x + t * dx, gate + t * dg if explicit_gate else None)
        return y.movedim(layout.index("d"), 0)[1:].square().sum()

    curvature = torch.func.grad(torch.func.grad(objective))
    origin = x.new_zeros(())
    third = torch.func.grad(curvature)(origin)
    step = 2e-5
    expected = (curvature(origin + step) - curvature(origin - step)) / (2 * step)
    assert third.isfinite() and third.abs() > 1e-8
    torch.testing.assert_close(third, expected, rtol=3e-5, atol=1e-7)
