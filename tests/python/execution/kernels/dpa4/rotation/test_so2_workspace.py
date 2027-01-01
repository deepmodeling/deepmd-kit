# SPDX-License-Identifier: LGPL-3.0-or-later
"""Owned residual workspace reuse, without mutating saved or caller tensors."""

from unittest.mock import (
    patch,
)

import pytest
import torch

from deepmd.execution.kernels.device.nv.dpa4.triton.mixing import (
    so2_stack,
)
from deepmd.execution.runtime.target import (
    backend_device,
)

requires_triton = pytest.mark.usefixtures("triton_device")


pytestmark = pytest.mark.usefixtures("kernel_device")


def _operands(
    edges: int,
    gates: int,
    lmax: int,
    focus: int,
    width: int,
    generator: torch.Generator,
) -> tuple:
    """Make well-conditioned operands with nonzero residual and matrix terms."""
    draw = {"device": generator.device, "generator": generator}
    row = (3 * lmax + 1) * width
    m0, m1 = (lmax + 1) * width, 2 * lmax * width
    initial = torch.randn(focus, edges, row, **draw) * 0.1
    alpha = torch.rand(edges, focus, **draw) + 0.2
    weight0 = torch.randn(gates + 1, focus, m0, m0, **draw) * 0.02
    weight1 = torch.randn(gates + 1, focus, m1, m1, **draw) * 0.02
    gate = torch.randn(gates, focus, width, lmax * width, **draw) * 0.02
    return initial, alpha, weight0, weight1, gate


def _inputs(
    edges: int, gates: int, lmax: int, focus: int, width: int, apply_alpha: bool
) -> tuple:
    generator = torch.Generator(device="cuda").manual_seed(42)
    initial, alpha, weight0, weight1, gate = _operands(
        edges, gates, lmax, focus, width, generator
    )
    output, saved, final = so2_stack._mixing_stack_impl(
        initial, alpha, weight0, weight1, gate, lmax, width, apply_alpha
    )
    return initial, (
        torch.randn(
            output.shape, device=output.device, dtype=output.dtype, generator=generator
        ),
        saved,
        final,
        alpha,
        weight0.transpose(2, 3).contiguous(),
        weight1.transpose(2, 3).contiguous(),
        gate,
        gate.transpose(2, 3).contiguous(),
    )


@pytest.mark.cuda_ci
@requires_triton
@pytest.mark.usefixtures("native_bf16")
def test_bfloat16_fused_gate_uses_saved_scalars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Equal rounded scalars cancel in the gate projection and its adjoint."""
    monkeypatch.setattr(so2_stack, "stack_m0_gate_config", lambda *args: (16, 32, 4, 1))
    u = torch.zeros(1, 4, 128, device="cuda", dtype=torch.bfloat16)
    u[..., 0], u[..., 1], u[..., 32] = 128.0, 1.0, 1.0
    u.requires_grad_()
    w0 = u.new_zeros(2, 1, 64, 64)
    # The two scalar outputs 128.5 and 128 both round to 128 in bfloat16.
    w0[0, 0, 0, :2] = 1.0
    w0[0, 0, 1, 0] = 0.5
    w0[0, 0, 32, 32] = 1.0
    gate = u.new_zeros(1, 1, 32, 32)
    gate[0, 0, 0, 0], gate[0, 0, 1, 0] = 8.0, -8.0
    out, *_ = so2_stack._mixing_stack_op(
        u, u.new_ones(4, 1), w0, torch.zeros_like(w0), gate, 1, 32, False
    )
    (grad,) = torch.autograd.grad(out[..., 32].sum(), u)
    # The identity residual adds one to the gate sigmoid(0).
    assert torch.all(out[..., 32] == 1.5)
    assert torch.all(grad[..., 32] == 1.5)


@pytest.mark.cuda_ci
@requires_triton
@pytest.mark.usefixtures("native_bf16")
def test_bfloat16_wide_gate_matches_forward() -> None:
    """The value and scalar derivatives use the rounded gate of the forward."""
    from deepmd.execution.kernels.device.nv.launch.triton_configs import (
        _TABLES,
    )

    u = torch.zeros(1, 17, 512, device="cuda", dtype=torch.bfloat16)
    u[..., 0], u[..., 1], u[..., 2], u[..., 3] = 2.0, 1 / 128, 1.0, 8.0
    u.requires_grad_()
    w0 = u.new_zeros(2, 1, 256, 256)
    w0[0, 0, 0, 0] = w0[0, 0, 1, 1] = w0[0, 0, 3, 3] = 1
    w0[0, 0, 2, 128:130] = 1
    gate = u.new_zeros(1, 1, 128, 128)
    gate[0, 0, :2, 0] = gate[0, 0, 3, 1] = 1
    out, *_ = so2_stack._mixing_stack_op(
        u, u.new_ones(17, 1), w0, torch.zeros_like(w0), gate, 1, 128, False
    )
    # The first logit rounds to 2. The second sigmoid rounds to 1.
    with _TABLES.trial("point_recompute", (128, 1), u.device) as install:
        install((16, 8, 1))
        (value,) = torch.autograd.grad(out[..., 128].sum(), u, retain_graph=True)
        (scalar,) = torch.autograd.grad(out[..., 129].sum(), u)
    assert torch.all(out[:, 0, 128] == u.new_tensor(2).sigmoid())
    assert torch.all(value[0, :, 2] == out[:, 0, 128])
    assert torch.all(out[:, 0, 129] == 1)
    assert torch.all(scalar[..., 3] == 0)


@pytest.mark.cuda_ci
@pytest.mark.parametrize(
    "lmax,focus,width,edges,gates,apply_alpha",
    [
        pytest.param(2, 2, 32, 0, 1, True, id="empty"),
        pytest.param(2, 2, 32, 37, 0, True, id="final-only"),
        pytest.param(2, 2, 32, 37, 1, False, id="one-gate-no-alpha"),
        pytest.param(3, 2, 32, 129, 3, True, id="recurrence-partial-tiles"),
        pytest.param(3, 1, 64, 37, 1, True, id="single-focus"),
        pytest.param(6, 2, 96, 37, 3, False, id="bmm-non-power-of-two"),
        pytest.param(6, 3, 128, 129, 1, True, id="bmm-multiple-focuses"),
    ],
)
@requires_triton
def test_backward_matches_reference_without_mutation(
    lmax: int, focus: int, width: int, edges: int, gates: int, apply_alpha: bool
) -> None:
    """Cover empty edges, partial tiles, wide channels and residual recurrences."""
    _, inputs = _inputs(edges, gates, lmax, focus, width, apply_alpha)
    snapshots = [value.clone() for value in inputs]
    actual = so2_stack._mixing_stack_bwd_impl(*inputs, lmax, width, apply_alpha)
    assert actual[0].shape == (focus, edges, (3 * lmax + 1) * width)
    assert actual[1].shape == (edges, focus)
    if edges:
        expected = so2_stack._mixing_stack_backward_reference(
            *inputs, None, None, lmax, width, apply_alpha
        )
        torch.testing.assert_close(actual[0], expected[0], atol=5e-5, rtol=1e-4)
        if apply_alpha:
            torch.testing.assert_close(actual[1], expected[1], atol=5e-5, rtol=1e-4)
    for value, snapshot in zip(inputs, snapshots, strict=True):
        torch.testing.assert_close(value, snapshot, atol=0, rtol=0)


@pytest.mark.cuda_ci
@pytest.mark.parametrize(
    "with_weights,keep", [(False, False), (True, False), (False, True)]
)
@requires_triton
def test_reuse_only_without_weights_or_saved_state(
    with_weights: bool, keep: bool
) -> None:
    """Check allocation identity at real GEMM launches, including training paths."""
    initial, inputs = _inputs(37, 2, 3, 2, 32, True)
    original_wrap = so2_stack.wrap_triton
    aliases = []

    class LaunchProbe:
        def __init__(self, wrapped) -> None:
            self.wrapped = wrapped

        def __getitem__(self, grid):
            launch = self.wrapped[grid]

            def record(*args, **kwargs):
                # Residual is arg1, independent GEMM input arg0, output arg5.
                aliases.append(
                    (
                        args[1].data_ptr() == args[5].data_ptr(),
                        args[0].data_ptr() == args[5].data_ptr(),
                    )
                )
                return launch(*args, **kwargs)

            return record

    def observed_wrap(kernel):
        wrapped = original_wrap(kernel)
        return (
            LaunchProbe(wrapped)
            if kernel is so2_stack._stack_gemm_bwd_kernel
            else wrapped
        )

    with patch.object(so2_stack, "wrap_triton", observed_wrap):
        actual = so2_stack._stack_backward_traversal(
            *inputs,
            None,
            None,
            3,
            32,
            True,
            keep=keep,
            u0=initial if with_weights else None,
        )
    assert len(aliases) == 3
    assert aliases[0] == (False, False)
    assert aliases[1:] == [(not with_weights and not keep, False)] * 2
    assert (actual[2] is not None) is with_weights
    assert (actual[3] is not None) is keep


@pytest.mark.cuda_ci
@pytest.mark.parametrize(
    ("dtype", "apply_alpha"),
    [(torch.float32, True), (torch.float16, False), (torch.bfloat16, True)],
)
@requires_triton
def test_reuse_matches_separate_workspace(
    dtype: torch.dtype, apply_alpha: bool, request: pytest.FixtureRequest
) -> None:
    """Reuse must not change arithmetic in any supported working precision."""
    if dtype == torch.bfloat16:
        request.getfixturevalue("native_bf16")
    _, values = _inputs(129, 3, 3, 2, 32, apply_alpha)
    inputs = tuple(value.to(dtype) for value in values)
    snapshots = [value.clone() for value in inputs]
    actual = so2_stack._stack_backward_traversal(
        *inputs, None, None, 3, 32, apply_alpha, keep=False
    )
    # Keeping per-layer state uses distinct buffers and identical GEMM arithmetic.
    expected = so2_stack._stack_backward_traversal(
        *inputs,
        None,
        None,
        3,
        32,
        apply_alpha,
        keep=True,
    )
    count = 2 if apply_alpha else 1
    for result, reference in zip(actual[:count], expected[:count], strict=True):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)
    for value, snapshot in zip(inputs, snapshots, strict=True):
        torch.testing.assert_close(value, snapshot, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_focus_gradient_cancellation(
    dtype: torch.dtype, request: pytest.FixtureRequest
) -> None:
    """Check overflow and cancellation before the competition reduction."""
    if backend_device().type == "cuda":
        request.getfixturevalue("triton_device")
        if dtype == torch.bfloat16:
            request.getfixturevalue("native_bf16")
    # Zero maps leave only the residual scaled by the competition weights.
    generator = torch.Generator(device=backend_device())
    u, alpha, w0, w1, gate = (
        value.zero_().to(dtype) for value in _operands(3, 1, 2, 2, 64, generator)
    )
    alpha.fill_(0.5)
    alpha[2, 0], alpha[2, 1] = 43 / 64, 21 / 64
    alpha.requires_grad_()
    u[:, 0, 0], u[:, 0, 64] = 512, 510
    u[:, 1, :64], u[:, 1, 64:128] = 70, 68
    # The first focus rounds both scaled entries to 130/128 in bfloat16.
    u[:, 2, 0], u[:, 2, 64] = 193 / 128, 194 / 128
    output = so2_stack._mixing_stack_op(u, alpha, w0, w1, gate, 2, 64, True)[0]
    seed = torch.zeros_like(output)
    seed[0, :, 0], seed[0, :, 64] = 256, -256
    seed[1, :, :64], seed[1, :, 64:128] = 35, -35
    seed[2, :, 0], seed[2, :, 64] = -256, 256
    (grad,) = torch.autograd.grad(output, alpha, seed)
    reference = (seed.double() * u.transpose(0, 1)).sum(-1)
    torch.testing.assert_close(grad.double(), reference, atol=0, rtol=0)


def _differentiable_inputs(trainable_weights: tuple[bool, bool, bool]) -> list:
    """Small direct-stack operands shared by dispatch and frozen-force checks."""
    generator = torch.Generator(device="cuda").manual_seed(19)
    values = _operands(7, 2, 2, 2, 32, generator)
    requires = (True, True, *trainable_weights)
    return [
        value.requires_grad_(enabled)
        for value, enabled in zip(values, requires, strict=True)
    ]


@pytest.mark.cuda_ci
@pytest.mark.parametrize(
    ("output_index", "trainable_weights"),
    [
        pytest.param(0, (True, True, True), id="trainable"),
        pytest.param(0, (True, False, False), id="partially-frozen"),
        pytest.param(0, (False, False, False), id="inference"),
        pytest.param(1, (False, False, False), id="pre-activation"),
        pytest.param(2, (False, False, False), id="final-activation"),
    ],
)
@requires_triton
def test_backward_dispatch_protects_training(
    output_index: int, trainable_weights: tuple[bool, bool, bool]
) -> None:
    """Check actual dispatch and gradients, including broadcast auxiliary seeds."""
    operands = _differentiable_inputs(trainable_weights)
    output = so2_stack._mixing_stack_op(*operands, 2, 32, True)[output_index]
    reference = so2_stack._mixing_stack_reference(*operands, 2, 32, True)[output_index]
    # The saved activations precede the attention weighting.
    leaves = [operands[0]] if output_index else [v for v in operands if v.requires_grad]
    with (
        patch.object(
            so2_stack,
            "_mixing_stack_train_bwd_op",
            wraps=so2_stack._mixing_stack_train_bwd_op,
        ) as training,
        patch.object(
            so2_stack, "_mixing_stack_bwd_op", wraps=so2_stack._mixing_stack_bwd_op
        ) as inference,
    ):
        actual = torch.autograd.grad(output.sum(), leaves)
    expect_training = bool(output_index or any(trainable_weights))
    assert training.call_count == int(expect_training)
    assert inference.call_count == int(not expect_training)
    expected = torch.autograd.grad(reference.sum(), leaves)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


@pytest.mark.cuda_ci
@pytest.mark.parametrize("parity", [False, True])
def test_fp16x3_rejects_finite_tail_error(
    monkeypatch: pytest.MonkeyPatch, parity: bool
) -> None:
    """A finite error confined to the last row of a shorter launch must fail."""
    pytest.importorskip("triton")
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing import (
        so2_stack_fp16x3,
    )
    from tools.kernels import triton_dpa4 as tuning

    forward = so2_stack_fp16x3._mixing_stack_fp16x3_op
    seen = set()

    def corrupt(*args: object) -> tuple[torch.Tensor, ...]:
        output, *saved = forward(*args)
        if output.shape[0] == 129:
            seen.add(args[-1])
            if args[-1] == parity:
                output[-1] += 10
        return output, *saved

    # Use the CPU stack reference and assign a winning time to every
    # candidate. Only the numerical checks can reject the corrupted launch.
    configs = ((32, 32, 32, 4, 2),)
    monkeypatch.setattr(so2_stack_fp16x3, "_split_fp16", lambda w: (w, w))
    monkeypatch.setattr(so2_stack_fp16x3, "_mixing_stack_fp16x3_op", corrupt)
    monkeypatch.setattr(tuning, "_FP16X3_GEMM_CANDIDATES", configs)
    monkeypatch.setattr(tuning, "_FP16X3_PIN_CANDIDATES", configs)
    monkeypatch.setattr(tuning, "benchmark_launch", lambda *args, **kwargs: 1.0)
    monkeypatch.setattr(tuning, "_STACK_WIN_SPEEDUP", 1.0)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        result = tuning.sweep_fp16x3(
            32, 1, n_layers=2, n_edge=256, parity=parity, device="cpu"
        )
    family = "stack_fp16x3_parity" if parity else "stack_fp16x3"
    assert parity in seen
    assert result[family][32, 1] is None


def test_fp16x3_fallback_gradients() -> None:
    """On CPU the fp16x3 binding differentiates both features and competition weights."""
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_stack_fp16x3 import (
        mixing_stack_fp16x3,
    )

    generator = torch.Generator().manual_seed(19)
    values = _operands(7, 2, 2, 2, 32, generator)
    operands = tuple(value.double() for value in values)
    features, alpha = operands[:2]
    features.requires_grad_()
    alpha.requires_grad_()
    expected = so2_stack._mixing_stack_reference(*operands, 2, 32, True)[0]
    actual = mixing_stack_fp16x3(*operands, 2, 32, True)[0]
    seed = torch.randn(expected.shape, dtype=expected.dtype, generator=generator)
    gradients = torch.autograd.grad(actual, (features, alpha), seed)
    reference = torch.autograd.grad(expected, (features, alpha), seed)
    torch.testing.assert_close(gradients, reference, atol=1e-12, rtol=1e-12)


@pytest.mark.cuda_ci
@requires_triton
def test_frozen_force_loss_second_derivative() -> None:
    """Compare gradients of a combined energy and force loss with frozen weights."""
    actual_inputs = _differentiable_inputs((False, False, False))
    reference_inputs = [
        value.detach().clone().requires_grad_(value.requires_grad)
        for value in actual_inputs
    ]
    results = []
    for operation, operands in (
        (so2_stack._mixing_stack_op, actual_inputs),
        (so2_stack._mixing_stack_reference, reference_inputs),
    ):
        output = operation(*operands, 2, 32, True)[0]
        energy = output.square().sum() / 7
        force = torch.autograd.grad(energy, operands[0], create_graph=True)[0]
        objective = energy + force.square().sum()
        gradients = torch.autograd.grad(objective, operands[:2])
        results.append((output, force, *gradients))
    for actual, expected in zip(*results, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
