# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.descriptor.dpa4.convolution.mixing import (
    SO2Linear,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.so2 import (
    SO2Convolution,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.gating import (
    GatedActivation,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.norm import (
    EquivariantRMSNorm,
)
from deepmd.dpmodel.descriptor.dpa4.grid.network import (
    SO3GridNet,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.execution.kernels.device.nv.dpa4.cuda.so2_value import (
    SO2ValueTrainCuda,
)
from deepmd.execution.kernels.device.nv.dpa4.cuda.so2_value import (
    op_available as cuda_value_available,
)
from deepmd.execution.kernels.device.nv.launch.policy import (
    cuda_train_enabled,
    cuda_train_level,
    triton_available,
)
from deepmd.execution.kernels.device.nv.launch.triton_operands import (
    TRITON_AVAILABLE,
)
from deepmd.execution.kernels.dpa4.selection import (
    select_functions,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.precision import (
    hvp_scope,
    precision_scope,
)
from deepmd.execution.runtime.target import (
    backend_device,
    backend_device_type,
    is_nvidia,
)
from tests.cases.data.neighbor_lists import (
    DPA4Frame,
)
from tests.cases.data.spin import (
    four_atom_spin_inputs,
)
from tests.cases.model_inputs.dpa4 import (
    jitter_zero_arrays,
)
from tests.python.execution.kernels.dpa4.model.inputs import (
    kernel_descriptor,
    selected,
)
from tests.python.execution.kernels.probes.conditioning import (
    assert_conditioned,
    deviations,
)
from tests.support.execution.dpa4_kernels import (
    assert_gradients_close,
    parameter_gradients,
    trace_so2,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.dpmodel.descriptor.dpa4.network.functions import (
        DPA4Functions,
    )

pytestmark = [
    pytest.mark.usefixtures("kernel_device"),
    pytest.mark.usefixtures("portable_baseline"),
]

requires_cuda = pytest.mark.skipif(
    not is_nvidia(backend_device_type()), reason="Requires an NVIDIA GPU"
)


@pytest.fixture
def cpu_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inspect the requested bindings independently of any active GPU driver."""
    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))


@pytest.mark.usefixtures("cpu_policy")
def test_training_levels(monkeypatch: pytest.MonkeyPatch) -> None:
    for raw, expected in (
        ("off", 0),
        ("1", 1),
        ("true", 1),
        ("YES", 1),
        ("on", 1),
        ("2", 2),
    ):
        monkeypatch.setenv("DP_CUDA_TRAIN", raw)
        assert cuda_train_level() == expected
        assert cuda_train_enabled() == (expected > 0)
    monkeypatch.setenv("DP_CUDA_TRAIN", "3")
    with pytest.raises(ValueError, match="DP_CUDA_TRAIN"):
        cuda_train_level()


@pytest.mark.usefixtures("cpu_policy")
def test_deployment_reselects_kernels_on_its_own_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A host trace retains the source model's settings outside the snapshot."""
    from copy import (
        deepcopy,
    )

    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    monkeypatch.setenv("DP_TRITON_INFER", "1")
    source = kernel_descriptor(2, [4], 4.0).eval()
    snapshot = deepcopy(source)
    device = torch.device("cpu")
    conv = snapshot.blocks[0].so2_conv
    before = {layer: set(vars(layer)) for layer in snapshot.modules()}
    first = selected(snapshot)
    assert first.layers[conv].rotate_to_local_fn is not None
    with kernel_target(device):
        second = select_functions(snapshot, device=device, deployment=True)
        assert second.layers[conv].rotate_to_local_fn is None
    assert first.layers[conv].rotate_to_local_fn is not None
    assert {layer: set(vars(layer)) for layer in snapshot.modules()} == before
    for actual, expected in zip(
        snapshot.parameters(), source.parameters(), strict=True
    ):
        assert actual is not expected
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _four_atom_inputs(
    precision: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dtype = torch.float64 if precision == "float64" else torch.float32
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.2, 0.3, -0.4], [-0.8, 1.1, 0.5], [0.5, -1.0, 1.2]]],
        dtype=dtype,
    )
    atype = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64)
    nlist = torch.tensor(
        [[[1, 2, 3, -1], [0, 2, 3, -1], [0, 1, 3, -1], [0, 1, 2, -1]]],
        dtype=torch.int64,
    )
    return coord, atype, nlist


def _traced_triton_ops(
    fn: Callable[..., torch.Tensor], *inputs: torch.Tensor
) -> set[str]:
    """Return Triton operator targets emitted when fake-tracing a CPU callable."""
    graph = make_fx(
        fn,
        tracing_mode="fake",
        _allow_non_fake_inputs=True,
    )(*inputs)
    return {
        str(node.target)
        for node in graph.graph.nodes
        if str(node.target).startswith("sezm_triton.")
    }


@pytest.mark.parametrize(
    ("train_level", "infer_level"),
    [(0, 0), (1, 0), (0, 1)],
    ids=("off", "train", "infer"),
)
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_triton_mode_gate_binds_each_stage(
    monkeypatch: pytest.MonkeyPatch,
    nvidia_target: torch.device,
    train_level: int,
    infer_level: int,
    precision: str,
) -> None:
    """Each Triton gate dispatches supported stages only in its own mode."""
    monkeypatch.setenv("DP_TRITON_TRAIN", str(train_level))
    monkeypatch.setenv("DP_TRITON_INFER", str(infer_level))
    requested = bool(train_level or infer_level)
    descriptor = kernel_descriptor(2, [20], 4.0, precision=precision)
    assert any(isinstance(m, SO2Convolution) for m in descriptor.modules())

    inputs = _four_atom_inputs(precision)
    functions = select_functions(descriptor, device=nvidia_target, deployment=True)
    for module in descriptor.modules():
        if isinstance(module, SO2Convolution):
            target = functions.layers[module].target
            assert target.triton_train == train_level
            assert target.triton_infer == infer_level
    if not requested:
        descriptor.eval()
        assert (
            _traced_triton_ops(
                lambda c, a, n: descriptor(c, a, n, functions=functions)[0], *inputs
            )
            == set()
        )
        return

    active_mode = bool(train_level)
    descriptor.train(active_mode)
    expected = {
        "sezm_triton.rotate_to_local_block.default",
        "sezm_triton.radial_mix_block.default",
        "sezm_triton.gated_act.default",
        "sezm_triton.flash_atten_aggregate.default",
    }
    if TRITON_AVAILABLE and precision == "float32":
        expected.add("sezm_triton.segment_softmax.default")
    if not active_mode:
        expected.add("sezm_triton.wigner_monomials.default")
    assert (
        _traced_triton_ops(
            lambda c, a, n: descriptor(c, a, n, functions=functions)[0], *inputs
        )
        == expected
    )

    descriptor.train(not active_mode)
    assert (
        _traced_triton_ops(
            lambda c, a, n: descriptor(c, a, n, functions=functions)[0], *inputs
        )
        == set()
    )


@pytest.mark.parametrize(
    ("channels", "mmax", "stage_ops"),
    [
        (
            64,
            1,
            {
                "sezm_triton.rotate_to_local_block.default",
                "sezm_triton.rotate_back_block_so2.default",
                *(
                    ("sezm_triton.so2_block_diag_gemm.default",)
                    if TRITON_AVAILABLE
                    else ()
                ),
            },
        ),
        (
            32,
            2,
            {"sezm_triton.rotate_to_local.default", "sezm_triton.rotate_back.default"},
        ),
    ],
    ids=("block-gemm-and-rotate-back", "dense-rotations"),
)
def test_so2_export_device_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    nvidia_target: torch.device,
    channels: int,
    mmax: int,
    stage_ops: set[str],
) -> None:
    """SO(2) inverse rotations and block GEMM restrict Triton to NVIDIA targets."""
    monkeypatch.setenv("DP_TRITON_INFER", "1")
    descriptor = kernel_descriptor(
        2,
        [4],
        4.0,
        n_blocks=1,
        channels=channels,
        mmax=mmax,
        n_atten_head=0,
        grid_branch=[0, 0, 0],
        s2_activation=[False, False],
        ffn_so3_grid=False,
    ).eval()
    inputs = _four_atom_inputs("float32")

    functions = selected(descriptor)

    def run_desc(c: torch.Tensor, a: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        return descriptor(c, a, n, functions=functions)[0]

    # Directly verify SO2Linear CPU dense einsum vs non-NVIDIA portable block
    # matmul on non-zero activations (the full descriptor initializes residual
    # output projections to zero).
    linear = next(m for m in descriptor.modules() if isinstance(m, SO2Linear))
    gen = torch.Generator().manual_seed(2026)
    x_flat = torch.randn(
        linear.n_focus,
        8,
        linear.reduced_dim * linear.in_channels,
        dtype=torch.float32,
        generator=gen,
    )
    with torch.no_grad():
        y_cpu = linear._block_diagonal_matmul(x_flat, functions=functions)
    assert y_cpu.abs().max().item() > 1e-2

    # CPU (no export target) and non-NVIDIA targets never emit Triton ops.
    assert _traced_triton_ops(run_desc, *inputs) == set()
    functions = select_functions(
        descriptor, device=torch.device("xpu"), deployment=True
    )
    assert _traced_triton_ops(run_desc, *inputs) == set()
    with torch.no_grad():
        y_xpu = linear._block_diagonal_matmul(x_flat, functions=functions)
    torch.testing.assert_close(y_xpu, y_cpu)

    functions = select_functions(descriptor, device=nvidia_target, deployment=True)
    assert stage_ops <= _traced_triton_ops(run_desc, *inputs)
    with hvp_scope("exact"):
        assert _traced_triton_ops(run_desc, *inputs) == set()
    descriptor.train(True)
    assert _traced_triton_ops(run_desc, *inputs) == set()
    descriptor.eval()

    functions = select_functions(
        descriptor, device=torch.device("cpu"), deployment=True
    )
    assert _traced_triton_ops(run_desc, *inputs) == set()
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", "6.0")
    functions = select_functions(
        descriptor, device=torch.device("cuda"), deployment=True
    )
    assert _traced_triton_ops(run_desc, *inputs) == set()


@pytest.mark.usefixtures("cpu_policy")
def test_aligned_block_gemm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DP_TRITON_TRAIN", "1")
    descriptor = kernel_descriptor(2, [20], 4.0, channels=64)
    layers = [m for m in descriptor.modules() if isinstance(m, SO2Linear)]
    assert layers
    functions = selected(descriptor)
    for layer in layers:
        assert (
            functions.layers[layer].keywords["kernel"] is not None
        ) is TRITON_AVAILABLE


@pytest.mark.cuda_ci
@requires_cuda
@pytest.mark.usefixtures("triton_device")
@pytest.mark.parametrize("edges", [0, 7])
def test_block_gemm_derivatives(edges: int) -> None:
    """Strided rectangular blocks retain their order and independent trainability."""
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_block_gemm import (
        block_diag_gemm,
    )

    rng = torch.Generator(device="cuda").manual_seed(27)

    def sample(*shape: int) -> torch.Tensor:
        # Small integer products and reductions are exact in FP32.
        return torch.randint(-2, 3, shape, device="cuda", generator=rng).float()

    x = sample(edges, 2, 160).transpose(0, 1).requires_grad_()
    fixed = sample(96, 2, 64).transpose(0, 1)
    weight = sample(64, 2, 128).transpose(0, 1).requires_grad_()
    grad = sample(2, edges, 192).requires_grad_()
    dense = torch.stack(
        [torch.block_diag(a, b) for a, b in zip(fixed, weight, strict=True)]
    )
    results = []
    for out in (torch.bmm(x, dense), block_diag_gemm(x, [fixed, weight])):
        first = torch.autograd.grad(out, (x, weight), grad, create_graph=True)
        second = torch.autograd.grad(
            sum(v.square().sum() for v in first), (x, weight, grad)
        )
        results.append((out, *first, *second))
    torch.testing.assert_close(*results, atol=0, rtol=0)


@pytest.mark.cuda_ci
@requires_cuda
@pytest.mark.usefixtures("triton_device")
@pytest.mark.parametrize(("training", "channels"), [(False, 32), (True, 8)])
def test_gated_activation_selects_the_active_mode(
    monkeypatch: pytest.MonkeyPatch, training: bool, channels: int
) -> None:
    monkeypatch.setenv("DP_TRITON_TRAIN" if training else "DP_TRITON_INFER", "1")
    descriptor = kernel_descriptor(2, [20], 4.0, channels=channels).cuda()
    layer = next(
        m
        for m in descriptor.modules()
        if isinstance(m, GatedActivation) and m.layout == "fndc"
    )
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing import (
        gated_activation,
    )

    activation = Mock(wraps=gated_activation.fused_gated_activation)
    monkeypatch.setattr(gated_activation, "fused_gated_activation", activation)
    functions = selected(layer)
    gen = torch.Generator(device="cuda").manual_seed(73)
    x = torch.randn(
        1, 32, 7, channels, device="cuda", generator=gen, requires_grad=True
    )
    cotangent = torch.randn(1, 32, 7, 2 * channels, device="cuda", generator=gen)[
        ..., ::2
    ]
    direction = torch.randn(1, 32, 7, 2 * channels, device="cuda", generator=gen)[
        ..., 1::2
    ]

    def evaluate(mode: bool) -> tuple[torch.Tensor, ...]:
        value = functions.apply(layer.train(mode), x)
        (grad,) = torch.autograd.grad(value, x, cotangent, create_graph=True)
        (curvature,) = torch.autograd.grad(grad, x, direction)
        return value, grad, curvature

    reference = evaluate(not training)
    assert not activation.called
    actual = evaluate(training)
    assert activation.called
    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)


@pytest.mark.cuda_ci
@requires_cuda
@pytest.mark.usefixtures("triton_device")
@pytest.mark.parametrize("channels", [32, 96])
def test_equivariant_rms_projection(
    monkeypatch: pytest.MonkeyPatch, channels: int
) -> None:
    """Both adjoints project the scalar row, including for non-scalar probes."""
    from deepmd.execution.kernels.device.nv.dpa4.triton.node import (
        equivariant_rms,
    )

    monkeypatch.setenv("DP_TRITON_TRAIN", "1")
    layer = EquivariantRMSNorm(1, channels, precision="float32").cuda()
    functions = selected(layer)
    gen = torch.Generator(device="cuda").manual_seed(37)
    x, g, h = torch.randn(3, 4, 6, 1, channels, device="cuda", generator=gen)[:, :, :4]
    # Raising 16 channels by one FP32 spacing leaves the rounded mean at
    # 16 for both widths. The centered row has a nonzero residual mean.
    x[:3] = 0.001
    x[:3, 0] = 16.0
    x[:3, 0, 0, 1:32:2] = 16.0 + 2**-19
    # Pure translations vanish. A non-scalar direction also exercises
    # the final projection of the state cotangent. The last node is random.
    h[:2] = 0.0
    h[:2, 0] = 1.0
    g[0] = h[0]
    g[1] = 1.0 - h[1]
    g[2] = h[2] = g[1]
    x.requires_grad_()
    g.requires_grad_()

    def evaluate(training: bool) -> tuple[torch.Tensor, ...]:
        y = functions.apply(layer.train(training), x)
        (grad,) = torch.autograd.grad(y, x, g, create_graph=True)
        dx, dg = torch.autograd.grad(grad, (x, g), h)
        return y, grad, dx, dg

    reference = evaluate(False)
    with patch.object(
        equivariant_rms, "equivariant_rms", wraps=equivariant_rms.equivariant_rms
    ) as kernel:
        actual = evaluate(True)
        kernel.assert_called_once()
    for response in actual[2:]:
        assert torch.count_nonzero(response[:2]) == 0
    torch.testing.assert_close(actual, reference, atol=5e-5, rtol=2e-5)


@pytest.mark.cuda_ci
@requires_cuda
@pytest.mark.usefixtures("triton_device", "native_bf16")
def test_bfloat16_gate_mixed_derivative() -> None:
    """The scalar gradient of sigmoid(x * w) depends on w through both factors."""
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.gated_activation import (
        fused_gated_activation,
    )

    width = 8
    z = torch.zeros(1, 1, 4 * width, device="cuda", dtype=torch.bfloat16)
    z[0, 0, 0], z[0, 0, 1] = 1.0, 8.0
    z[0, 0, width : width + 2] = 1.0
    z.requires_grad_()
    weight = torch.eye(width, device=z.device, dtype=z.dtype)[None].requires_grad_()
    out = fused_gated_activation(z, weight, weight.mT.contiguous(), 1, width)
    (grad,) = torch.autograd.grad(
        out[0, 0, width : width + 2].sum(), z, create_graph=True
    )
    (mixed,) = torch.autograd.grad(grad[0, 0, :2].sum(), weight)
    x = z[0, 0, :2].double()
    sig = x.sigmoid()
    expected = sig * (1 - sig) * (1 + x * (1 - 2 * sig))
    torch.testing.assert_close(mixed[0].diagonal()[:2], expected.to(z.dtype))


@pytest.mark.cuda_ci
@pytest.mark.usefixtures("cpu_policy")
def test_cuda_train_gate_binds_the_value_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``DP_CUDA_TRAIN`` binds the fused value path without the Triton gate."""
    if not cuda_value_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    monkeypatch.setenv("DP_CUDA_TRAIN", "1")

    descriptor = kernel_descriptor(2, [20], 4.0)
    convolutions = [
        module for module in descriptor.modules() if isinstance(module, SO2Convolution)
    ]
    assert convolutions
    functions = selected(descriptor)
    for layer in convolutions:
        conv = functions.layers[layer]
        assert conv.cuda_value_train is not None
        # The two layers are independent: the CUDA value stream does not
        # switch on any Triton stage, and the attention span stays dense
        # until the Triton gate asks for it.
        assert conv.target.triton_train == 0
        assert conv.segment_softmax_fn is None
        assert conv.flash_atten_train_fn is None


@pytest.mark.usefixtures("cpu_policy")
@pytest.mark.parametrize(
    ("gate", "lmax", "parity", "slots", "eligible"),
    [
        ("DP_TRITON_TRAIN", 2, False, 27, False),
        ("DP_TRITON_TRAIN", 4, False, 75, True),
        ("DP_TRITON_TRAIN", 2, True, 27, True),
        ("DP_TRITON_INFER", 4, False, 75, False),
    ],
)
def test_grid_pair_train_follows_its_gate_and_slot_bound(
    monkeypatch: pytest.MonkeyPatch,
    gate: str,
    lmax: int,
    parity: bool,
    slots: int,
    eligible: bool,
) -> None:
    """Inversion-projected grids support training below the 75-slot threshold."""
    monkeypatch.setenv(gate, "1")
    net = SO3GridNet(
        lmax=lmax,
        kmax=1,
        channels=32,
        mode="cross",
        op_type="glu",
        layout="ndfc",
        parity=parity,
        precision="float32",
        trainable=True,
        seed=7,
    )
    functions = selected(net)
    assert net.projector.to_grid_mat.shape[1] == slots
    assert net._project_inversion is parity
    grid = functions.layers.get(net)
    assert (grid is not None and grid.training is not None) is (
        eligible and TRITON_AVAILABLE
    )
    net.cpu().train()
    shape = (2, (lmax + 1) ** 2, 1)
    query = torch.ones(*shape, net.query_channels, requires_grad=True)
    context = torch.ones(*shape, net.context_channels)
    result = net(query, context, functions=functions)
    (grad,) = torch.autograd.grad(result.sum(), query)
    assert torch.isfinite(grad).all()


@requires_cuda
class TestDPA4TrainPathParity(DPA4Frame):
    """Compare fused and dense BF16 training against shared FP64 weights."""

    def _step(
        self, descriptor: DescrptDPA4, functions: DPA4Functions
    ) -> dict[str, torch.Tensor]:
        """Differentiate a force loss against a harmonic reference field."""
        descriptor.zero_grad(set_to_none=True)
        dtype = torch.float64 if descriptor.precision == "float64" else torch.float32
        positions, atype, nlist, owner = self.inputs(dtype)
        # Each periodic image moves with its owner at fixed cell.
        positions = positions.view(self.nf, self.nall, 3)
        coord = positions[:, : self.nloc].detach().requires_grad_()
        owned = coord.gather(1, owner[..., None].expand(-1, -1, 3))
        shift = positions - owned.detach()
        output = descriptor(owned + shift, atype, nlist, owner, functions=functions)[0]
        objective = output.square().sum()
        force = -torch.autograd.grad(objective, coord, create_graph=True)[0]
        # The zero-initialized residual projections give zero initial forces.
        # A spatially varying target drives their gradients even at this point.
        (force + coord.detach()).square().mean().backward()
        return {
            "objective": objective.detach(),
            "force": force.detach(),
            **{
                name: p.grad
                for name, p in descriptor.named_parameters()
                if p.grad is not None
            },
        }

    @pytest.mark.cuda_ci
    @pytest.mark.parametrize("path", ["triton", "cuda", "cuda-triton"])
    def test_training_step_matches_the_dense_path(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            pytest.skip("Native CUDA bfloat16 is required")
        if "triton" in path and not triton_available(backend_device()):
            pytest.skip("Requires Triton on the selected device")
        if "cuda" in path and not cuda_value_available():
            pytest.skip("the DPA4 CUDA training operators are unavailable")

        args = (self.nt, self.sel_mix, self.rcut)
        dense = kernel_descriptor(*args).to(self.device).train()
        gold = kernel_descriptor(*args, precision="float64").to(self.device).train()
        dense_functions = selected(dense)
        gold_functions = selected(gold)

        if "triton" in path:
            monkeypatch.setenv("DP_TRITON_TRAIN", "1")
        if "cuda" in path:
            monkeypatch.setenv("DP_CUDA_TRAIN", "1")
        fused = kernel_descriptor(*args).to(self.device).train()
        if path == "cuda-triton":
            separate = selected(fused.cpu())
            assert separate.geometry.__self__.provider(fused) is None
            fused.to(self.device)
        calls = trace_so2(monkeypatch, fused)
        functions = selected(fused)
        if path == "cuda-triton":
            assert functions.geometry.__self__.provider(fused) is not None
        for block in fused.blocks:
            conv = functions.layers[block.so2_conv]
            if "cuda" in path:
                assert conv.cuda_value_train is not None
            if "triton" in path:
                assert conv.segment_softmax_fn is not None

        from deepmd.execution.kernels.device.nv.dpa4.triton.rotation import (
            wigner_monomials,
        )

        # Reversing both settings after binding must leave the value stream
        # and its rotation derivatives unchanged.
        monkeypatch.setenv("DP_CUDA_TRAIN", "0" if "cuda" in path else "1")
        monkeypatch.setenv("DP_TRITON_TRAIN", "0" if "triton" in path else "1")

        def compare_step() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
            # Each comparison starts from identical weights so optimizer
            # rounding cannot accumulate across the two evaluations.
            gold.load_state_dict(dense.state_dict())
            fused.load_state_dict(dense.state_dict())
            with precision_scope(torch.float32):
                truth = self._step(gold, gold_functions)
            with precision_scope(torch.bfloat16):
                expected = self._step(dense, dense_functions)
                calls.clear()
                # Both convolutions have the same degree. Their rotation
                # rows belong to this geometry and must be rebuilt on the next.
                with (
                    patch.object(
                        SO2ValueTrainCuda,
                        "_build_runs",
                        autospec=True,
                        side_effect=SO2ValueTrainCuda._build_runs,
                    ) as runs,
                    patch.object(
                        wigner_monomials,
                        "_monomials_op",
                        wraps=wigner_monomials._monomials_op,
                    ) as basis,
                    patch.object(
                        wigner_monomials,
                        "_monomials_bwd_op",
                        wraps=wigner_monomials._monomials_bwd_op,
                    ) as pullback,
                ):
                    actual = self._step(fused, functions)
                assert basis.called is (path == "cuda-triton")
                assert pullback.called is (path == "cuda-triton")
                assert runs.call_count == int("cuda" in path)
            blocks = set(range(len(fused.blocks)))
            assert calls.get("_cuda_value_train", set()) == (
                blocks if "cuda" in path else set()
            )
            triton = blocks if "triton" in path else set()
            assert calls.get("_segment_softmax_fn", set()) == triton
            assert calls.get("_flash_atten_train_fn", set()) == triton
            assert truth.keys() == expected.keys() == actual.keys()
            assert_conditioned(
                deviations(
                    list(truth),
                    list(truth.values()),
                    [expected[name] for name in truth],
                    [actual[name] for name in truth],
                    factor=4.0,
                    working_dtype=torch.bfloat16,
                )
            )
            return expected, actual

        expected, actual = compare_step()
        torch.testing.assert_close(
            actual["objective"], expected["objective"], rtol=2e-5, atol=2e-6
        )
        torch.testing.assert_close(
            actual["force"], expected["force"], rtol=2e-4, atol=2e-5
        )

        # One update opens the residual projections and carries force-loss
        # gradients through the SO(2) mixing stack in both blocks.
        torch.optim.SGD(dense.parameters(), lr=1e-3).step()
        positions = self.coord_ext.reshape(self.nf, self.nall, 3)
        positions[..., 0] += positions[..., 2] / 8
        for result in compare_step():
            assert result["force"].abs().max() > 1e-6
            for index in range(len(dense.blocks)):
                name = f"blocks.{index}.so2_conv.so2_linears.0.weight_m0"
                assert torch.count_nonzero(result[name]) > 0, name


@pytest.mark.cuda_ci
@requires_cuda
@pytest.mark.parametrize("spin_mode", ["orbit", "exchange"])
def test_native_spin_magnetic_loss_matches_dense(
    monkeypatch: pytest.MonkeyPatch, spin_mode: str
) -> None:
    """The fused training operators preserve the magnetic-loss second backward."""
    if not cuda_value_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    config = kernel_descriptor(2, [16], 4.0).serialize()["config"]
    config.update(use_spin=[True, False], spin_mode=spin_mode)
    descriptor = DescrptDPA4(**config)
    data = descriptor.serialize()
    data = jitter_zero_arrays(data, np.random.default_rng(319))
    dense = DescrptDPA4.deserialize(data).cuda().train()
    dense_functions = selected(dense)
    monkeypatch.setenv("DP_CUDA_TRAIN", "1")
    monkeypatch.setenv("DP_TRITON_TRAIN", "1")
    fused = DescrptDPA4.deserialize(data).cuda().train()
    assert selected(fused).layers[fused.blocks[0].so2_conv].cuda_value_train is not None
    coord_array, atype_array, spin_array, nlist_array = four_atom_spin_inputs()
    coord = torch.as_tensor(coord_array, dtype=torch.float32, device="cuda")
    atype = torch.as_tensor(atype_array, device="cuda")
    nlist = torch.as_tensor(nlist_array, device="cuda")
    moment = torch.as_tensor(spin_array, dtype=torch.float32, device="cuda")

    def evaluate(
        model: DescrptDPA4,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        spin = moment.detach().requires_grad_(True)
        output = model(
            coord,
            atype,
            nlist,
            spin=spin,
            functions=dense_functions if model is dense else selected(model),
        )[0]
        force = -torch.autograd.grad(output.sum(), spin, create_graph=True)[0]
        (force - 0.2).square().sum().backward()
        return force.detach(), parameter_gradients(model)

    calls = trace_so2(monkeypatch, fused)
    expected_force, expected_grad = evaluate(dense)
    actual_force, actual_grad = evaluate(fused)
    assert "_cuda_value_train" in calls
    assert ("_segment_softmax_fn" in calls) is triton_available(backend_device())
    assert expected_force.abs().max() > 1e-6
    torch.testing.assert_close(actual_force, expected_force, atol=3e-5, rtol=3e-4)
    assert any(gradient is not None for gradient in expected_grad.values())
    for gradients in (expected_grad, actual_grad):
        spin_gradients = [
            gradient
            for name, gradient in gradients.items()
            if "spin_output_proj" in name and gradient is not None
        ]
        assert spin_gradients
        assert any(torch.count_nonzero(gradient) > 0 for gradient in spin_gradients)
        assert all(
            torch.isfinite(gradient).all()
            for gradient in gradients.values()
            if gradient is not None
        )
    assert_gradients_close(expected_grad, actual_grad, atol=4e-5, rtol=5e-4)


@pytest.mark.cuda_ci
@pytest.mark.skipif(
    not is_nvidia(backend_device_type()), reason="Requires an NVIDIA GPU"
)
def test_block_kernels_under_fp16_autocast(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepmd.dpmodel.descriptor.dpa4.convolution.mixing import (
        SO2Linear,
    )
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_block_gemm import (
        block_diag_gemm,
        block_diag_gemm_reference,
    )
    from deepmd.execution.runtime.precision import (
        supports_block_kernels,
    )
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    with torch.autocast("cuda", dtype=torch.float16):
        assert not supports_block_kernels(training=False)
        assert not supports_block_kernels(training=True)

    monkeypatch.setenv("DP_TRITON_INFER", "1")
    monkeypatch.setenv("DP_CUDA_INFER", "0")
    with kernel_target(torch.device("cuda", 0)):
        lin = (
            SO2Linear(
                in_channels=64,
                out_channels=64,
                lmax=1,
                mmax=1,
                n_focus=1,
                precision="float32",
                seed=0,
                trainable=True,
            )
            .to("cuda")
            .eval()
        )
        x = torch.randn(1, 8, 4 * 64, device="cuda", dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.float16):
            y = lin._block_diagonal_matmul(x, functions=selected(lin))
        assert y.dtype is torch.float16

    # Unaligned block_diag_gemm falls back to exact reference instead of uninitialized memory.
    xf = torch.ones(1, 4, 32, device="cuda", dtype=torch.float32)
    w_small = [torch.ones(1, 32, 32, device="cuda", dtype=torch.float32)]
    torch.testing.assert_close(
        block_diag_gemm(xf, w_small), block_diag_gemm_reference(xf, w_small)
    )
