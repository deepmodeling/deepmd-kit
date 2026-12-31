# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 dispatch and force-loss gradients before and after an optimizer step.

CUDA can replace the value stream. Triton supplies individual stages including
the attention reduction, which remains separate during CUDA training.
"""

from __future__ import (
    annotations,
)

from unittest.mock import (
    Mock,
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
from deepmd.execution.descriptors.dpa4_nn.grid_net import (
    SO3GridNet,
)
from deepmd.execution.descriptors.dpa4_nn.so2 import (
    DynamicRadialDegreeMixer,
    SO2Convolution,
    SO2Linear,
)
from deepmd.execution.kernels.dispatch import (
    cuda_train_enabled,
    cuda_train_level,
)
from deepmd.execution.kernels.dpa4.gpu.nv.cuda.so2_conv_train import (
    op_available as cuda_value_available,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton import (
    TRITON_AVAILABLE,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.precision import (
    active_triton_level,
    precision_scope,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
)

from ....cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
)
from ....cases.models.dpa4 import (
    four_atom_spin_inputs,
    jitter_zero_arrays,
)
from ...support.dpa4_kernels import (
    assert_gradients_close,
    kernel_descriptor,
    parameter_gradients,
    trace_so2,
)
from .conditioning import (
    assert_conditioned,
    deviations,
)

pytestmark = pytest.mark.usefixtures("portable_baseline")
requires_cuda = pytest.mark.skipif(
    not is_nvidia(backend_device_type()), reason="Requires an NVIDIA GPU"
)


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


@pytest.mark.parametrize(
    ("train_level", "infer_level"),
    [(0, 0), (1, 0), (0, 1)],
    ids=("off", "train", "infer"),
)
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_triton_mode_gate_binds_each_stage(
    monkeypatch: pytest.MonkeyPatch, train_level: int, infer_level: int, precision: str
) -> None:
    """Each Triton gate binds every supported stage for only its own mode."""
    monkeypatch.setenv("DP_TRITON_TRAIN", str(train_level))
    monkeypatch.setenv("DP_TRITON_INFER", str(infer_level))
    requested = bool(train_level or infer_level)
    descriptor = kernel_descriptor(2, [20], 4.0, precision=precision)
    convolutions = [
        module for module in descriptor.modules() if isinstance(module, SO2Convolution)
    ]
    assert convolutions

    for conv in convolutions:
        assert conv.triton_train_level == train_level
        assert conv.triton_infer_level == infer_level
        # Rotation and flash wrappers retain their eager implementations when
        # Triton is unavailable, so their binding follows the mode gates alone.
        assert (conv._rotate_to_local_fn is not None) is requested
        assert (conv._rotate_back_fn is not None) is requested
        assert (conv._flash_atten_fn is not None) is bool(infer_level)
        assert (conv._flash_atten_train_fn is not None) is bool(train_level)
        # Segment softmax uses fp32 accumulation and preserves fp64 compute
        # through the descriptor's reference path.
        assert (conv._segment_softmax_fn is not None) is (
            requested and TRITON_AVAILABLE and precision == "float32"
        )
        # The rotate-mix front end is bound by a profitability bound on the
        # hidden width, which this narrow block sits below.
        assert conv._triton_rotate_mix is None
        # The CUDA gate is off, so the value stream stays on the stages.
        assert conv._cuda_value_train is None

    for module in descriptor.modules():
        if isinstance(module, SO2Linear):
            assert module._block_diag_slices == [(0, 96, 0, 96), (96, 224, 96, 224)]
            assert module._block_diag_gemm is None
        if isinstance(module, DynamicRadialDegreeMixer):
            # The callable contains its eager fallback, so construction binds it
            # whenever either mode requests the stage.
            assert (module._radial_mix_block is not None) is requested
        if isinstance(module, GatedActivation):
            assert module.triton_train_level == train_level
            assert module.triton_infer_level == infer_level
            # The fused activation is bounded by the register footprint of one
            # focus stream's degrees.
            footprint_ok = module.channels <= 32 or (
                module.channels <= 64 and module.lmax <= 3
            )
            assert (module._fused_gated_act is not None) is (
                requested and footprint_ok and module.layout == "fndc"
            )

    # A shared binding is only a construction-time capability. Runtime dispatch
    # follows the active module mode, so the opposite gate remains disabled.
    for mode, active_level in ((True, train_level), (False, infer_level)):
        descriptor.train(mode)
        for module in descriptor.modules():
            if isinstance(
                module, (SO2Convolution, SO2Linear, DynamicRadialDegreeMixer)
            ):
                assert active_triton_level(module) == active_level
            if isinstance(module, SO2Convolution):
                assert module._rotation_active() is bool(active_level)


def test_aligned_block_gemm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DP_TRITON_TRAIN", "1")
    descriptor = kernel_descriptor(2, [20], 4.0, channels=64)
    layers = [m for m in descriptor.modules() if isinstance(m, SO2Linear)]
    assert layers
    for layer in layers:
        assert layer._block_diag_slices == [(0, 192, 0, 192), (192, 448, 192, 448)]
        assert (layer._block_diag_gemm is not None) is TRITON_AVAILABLE


@requires_cuda
@pytest.mark.parametrize(("training", "channels"), [(False, 32), (True, 8)])
def test_gated_activation_selects_the_active_mode(
    monkeypatch: pytest.MonkeyPatch, training: bool, channels: int
) -> None:
    if not TRITON_AVAILABLE:
        pytest.skip("Triton is unavailable")
    monkeypatch.setenv("DP_TRITON_TRAIN" if training else "DP_TRITON_INFER", "1")
    descriptor = kernel_descriptor(2, [20], 4.0, channels=channels).cuda()
    layer = next(
        m
        for m in descriptor.modules()
        if isinstance(m, GatedActivation) and m.layout == "fndc"
    )
    assert layer._fused_gated_act is not None
    activation = Mock(wraps=layer._fused_gated_act)
    monkeypatch.setattr(layer, "_fused_gated_act", activation)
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
        value = layer.train(mode)(x)
        (grad,) = torch.autograd.grad(value, x, cotangent, create_graph=True)
        (curvature,) = torch.autograd.grad(grad, x, direction)
        return value, grad, curvature

    reference = evaluate(not training)
    assert not activation.called
    actual = evaluate(training)
    assert activation.called
    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)


@requires_cuda
@pytest.mark.skipif(not TRITON_AVAILABLE, reason="Requires Triton")
def test_bfloat16_gate_mixed_derivative() -> None:
    """The scalar gradient of sigmoid(x * w) depends on w through both factors."""
    from deepmd.execution.kernels.dpa4.gpu.nv.triton.gated_activation import (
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
    for conv in convolutions:
        assert conv._cuda_value_train is not None
        # The two layers are independent: the CUDA value stream does not
        # switch on any Triton stage, and the attention span stays dense
        # until the Triton gate asks for it.
        assert conv.triton_train_level == 0
        assert conv._segment_softmax_fn is None
        assert conv._flash_atten_train_fn is None


def test_cuda_triton_train_reuses_packed_wigner_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Packed Wigner runs follow the device of a bound convolution."""
    if not cuda_value_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    if not TRITON_AVAILABLE:
        pytest.skip("Triton is unavailable")
    monkeypatch.setenv("DP_CUDA_TRAIN", "1")
    monkeypatch.setenv("DP_TRITON_TRAIN", "1")

    descriptor = kernel_descriptor(2, [20], 4.0).train()
    for block in descriptor.blocks:
        conv = block.so2_conv
        assert conv._cuda_value_train is not None
        assert conv._flash_atten_fn is None
        assert conv._flash_atten_train_fn is not None

    descriptor.cpu()
    assert not descriptor._packed_wigner_train
    assert descriptor._build_full_wigner()
    if is_nvidia(backend_device_type()):
        descriptor.cuda()
        assert descriptor._packed_wigner_train
        assert not descriptor._build_full_wigner()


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
    assert net.projector.to_grid_mat.shape[1] == slots
    assert net._project_inversion is parity
    assert (net._grid_pair_train_fn is not None) is (eligible and TRITON_AVAILABLE)
    net.cpu().train()
    shape = (2, (lmax + 1) ** 2, 1)
    query = torch.ones(*shape, net.query_channels, requires_grad=True)
    context = torch.ones(*shape, net.context_channels)
    result = net(query, context)
    (grad,) = torch.autograd.grad(result.sum(), query)
    assert torch.isfinite(grad).all()


@requires_cuda
class TestDPA4TrainPathParity(TestCaseSingleFrameWithNlist):
    """Compare fused and dense BF16 training against shared FP64 weights."""

    def setup_method(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)
        self.device = env.DEVICE

    def _step(self, descriptor: DescrptDPA4) -> dict[str, torch.Tensor]:
        """Differentiate a force loss against a harmonic reference field."""
        descriptor.zero_grad(set_to_none=True)
        dtype = torch.float64 if descriptor.precision == "float64" else torch.float32
        coord = torch.tensor(
            self.coord_ext, dtype=dtype, device=self.device, requires_grad=True
        )
        atype = torch.tensor(self.atype_ext, dtype=torch.int64, device=self.device)
        nlist = torch.tensor(self.nlist, dtype=torch.int64, device=self.device)
        output = descriptor(coord, atype, nlist)[0]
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

    @pytest.mark.parametrize("path", ["triton", "cuda", "cuda-triton"])
    def test_training_step_matches_the_dense_path(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        if "triton" in path and not TRITON_AVAILABLE:
            pytest.skip("Triton is unavailable")
        if "cuda" in path and not cuda_value_available():
            pytest.skip("the DPA4 CUDA training operators are unavailable")

        args = (self.nt, self.sel_mix, self.rcut)
        dense = kernel_descriptor(*args).to(self.device).train()
        gold = kernel_descriptor(*args, precision="float64").to(self.device).train()

        if "triton" in path:
            monkeypatch.setenv("DP_TRITON_TRAIN", "1")
        if "cuda" in path:
            monkeypatch.setenv("DP_CUDA_TRAIN", "1")
        fused = kernel_descriptor(*args).to(self.device).train()
        for block in fused.blocks:
            if "cuda" in path:
                assert block.so2_conv._cuda_value_train is not None
            if "triton" in path:
                assert block.so2_conv._segment_softmax_fn is not None

        calls = trace_so2(monkeypatch, fused)

        def compare_step() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
            # Each comparison starts from identical weights so optimizer
            # rounding cannot accumulate across the two evaluations.
            gold.load_state_dict(dense.state_dict())
            fused.load_state_dict(dense.state_dict())
            with precision_scope(torch.float32):
                truth = self._step(gold)
            with precision_scope(torch.bfloat16):
                expected = self._step(dense)
                calls.clear()
                actual = self._step(fused)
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
        for result in compare_step():
            assert result["force"].abs().max() > 1e-6
            for index in range(len(dense.blocks)):
                name = f"blocks.{index}.so2_conv.so2_linears.0.weight_m0"
                assert torch.count_nonzero(result[name]) > 0, name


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
    monkeypatch.setenv("DP_CUDA_TRAIN", "1")
    monkeypatch.setenv("DP_TRITON_TRAIN", "1")
    fused = DescrptDPA4.deserialize(data).cuda().train()
    assert fused.blocks[0].so2_conv._cuda_value_train is not None
    coord_array, atype_array, spin_array, nlist_array = four_atom_spin_inputs()
    coord = torch.as_tensor(coord_array, dtype=torch.float32, device="cuda")
    atype = torch.as_tensor(atype_array, device="cuda")
    nlist = torch.as_tensor(nlist_array, device="cuda")
    moment = torch.as_tensor(spin_array, dtype=torch.float32, device="cuda")

    def evaluate(
        model: DescrptDPA4,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        spin = moment.detach().requires_grad_(True)
        output = model(coord, atype, nlist, spin=spin)[0]
        force = -torch.autograd.grad(output.sum(), spin, create_graph=True)[0]
        (force - 0.2).square().sum().backward()
        return force.detach(), parameter_gradients(model)

    calls = trace_so2(monkeypatch, fused)
    expected_force, expected_grad = evaluate(dense)
    actual_force, actual_grad = evaluate(fused)
    assert "_cuda_value_train" in calls
    if TRITON_AVAILABLE:
        assert "_segment_softmax_fn" in calls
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
