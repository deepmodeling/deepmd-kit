# SPDX-License-Identifier: LGPL-3.0-or-later
"""The PyTorch DPA4 training paths: bindings, and gradients against the dense path.

The accelerated training paths are two mutually independent layers over the
same block. The Triton layer (``DP_TRITON_TRAIN``) replaces individual stages
-- the rotations, the block-diagonal GEMM, the radial mixer, the gated
activation, the rotate-mix front end, the segmented attention softmax and the
flash aggregation -- each carrying its own analytic backward and second order.
The CUDA layer (``DP_CUDA_TRAIN``) replaces the whole value stream up to the
attention aggregation with one operator, and supersedes the Triton stages it
covers while leaving the attention span to them.

Two things are asserted: that each gate binds exactly the paths it owns, and
that the objective, forces and force-loss parameter gradients agree with the
dense reference at initialization and after a training step. The gates are
read at construction, so every case builds its own descriptor.
"""

from __future__ import (
    annotations,
)

import numpy as np
import pytest
import torch

try:
    # Loads ``libdeepmd_op_pt.so``, which registers the hand-written operators.
    import deepmd.execution.runtime.cxx_op  # noqa: F401
except ImportError:
    pass

from deepmd.execution.descriptors.dpa4 import (
    DescrptDPA4,
)
from deepmd.execution.descriptors.dpa4_nn.activation import (
    GatedActivation,
)
from deepmd.execution.descriptors.dpa4_nn.grid_net import (
    S2GridNet,
    SO3GridNet,
)
from deepmd.execution.descriptors.dpa4_nn.so2 import (
    DynamicRadialDegreeMixer,
    SO2Convolution,
    SO2Linear,
    _active_triton_level,
)
from deepmd.execution.kernels.dispatch import (
    cuda_train_enabled,
    cuda_train_level,
)
from deepmd.execution.kernels.dpa4.gpu.nv.cuda.so2_conv_train import (
    op_available as cuda_value_available,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton.grid_pair import (
    GRID_PAIR_TRITON_AVAILABLE,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton.segment_softmax import (
    SEGMENT_SOFTMAX_TRITON_AVAILABLE,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_block_gemm import (
    SO2_BLOCK_GEMM_TRITON_AVAILABLE,
    slices_supported,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_value_path import (
    SO2_VALUE_PATH_TRITON_AVAILABLE,
)
from deepmd.execution.runtime import (
    env,
)

from .....cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
)
from .....cases.models.dpa4 import (
    four_atom_spin_inputs,
    jitter_zero_arrays,
)
from ....execution.kernels.conditioning import (
    assert_conditioned,
    deviations,
)

TRAIN_GATES = ("DP_TRITON_TRAIN", "DP_CUDA_TRAIN")
INFER_GATES = ("DP_TRITON_INFER", "DP_CUDA_INFER", "DP_CUTILE_INFER", "DP_CUTE_INFER")


def _make_descriptor(
    ntypes: int, sel: list[int], rcut: float, *, precision: str = "float32"
) -> DescrptDPA4:
    """Build a small DPA4 descriptor in the deployed layout."""
    return DescrptDPA4(
        ntypes=ntypes,
        sel=sel,
        rcut=rcut,
        channels=32,
        n_radial=8,
        lmax=2,
        mmax=1,
        n_blocks=2,
        mixing_layers=3,
        radial_so2_mode="degree_channel",
        radial_so2_rank=1,
        n_atten_head=1,
        grid_branch=[1, 1, 1],
        s2_activation=[False, True],
        random_gamma=False,
        precision=precision,
        seed=7,
    )


def _clear_gates(monkeypatch) -> None:
    """Silence every accelerated gate so a case only sets what it needs."""
    for name in TRAIN_GATES + INFER_GATES:
        monkeypatch.setenv(name, "0")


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
    ("gate_name", "training"),
    [("DP_TRITON_TRAIN", True), ("DP_TRITON_INFER", False)],
    ids=("training", "inference"),
)
@pytest.mark.parametrize("enabled", [0, 1])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_triton_mode_gate_binds_each_stage(
    monkeypatch, gate_name: str, training: bool, enabled: int, precision: str
) -> None:
    """Each Triton gate binds every supported stage for only its own mode."""
    _clear_gates(monkeypatch)
    monkeypatch.setenv(gate_name, str(enabled))
    requested = bool(enabled)
    train_level = enabled if training else 0
    infer_level = enabled if not training else 0

    descriptor = _make_descriptor(2, [20], 4.0, precision=precision)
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
            requested and SEGMENT_SOFTMAX_TRITON_AVAILABLE and precision == "float32"
        )
        # The rotate-mix front end is bound by a profitability bound on the
        # hidden width, which this narrow block sits below.
        assert conv.hidden_channels < 128
        assert conv._triton_rotate_mix is None
        # The CUDA gate is off, so the value stream stays on the stages.
        assert conv._cuda_value_train is None

    for module in descriptor.modules():
        if isinstance(module, SO2Linear):
            # The fused GEMM additionally needs every |m| block width to align
            # to its BN=64 tile, which a narrow block does not satisfy.
            aligned = slices_supported(module._block_diag_slices)
            assert (module._block_diag_gemm is not None) is (
                requested and SO2_BLOCK_GEMM_TRITON_AVAILABLE and aligned
            )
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
    for mode, active_level in ((training, enabled), (not training, 0)):
        descriptor.train(mode)
        for module in descriptor.modules():
            if isinstance(
                module, (SO2Convolution, SO2Linear, DynamicRadialDegreeMixer)
            ):
                assert _active_triton_level(module) == active_level
            if isinstance(module, SO2Convolution):
                assert module._rotation_active() is bool(active_level)
            if isinstance(module, GatedActivation):
                level = (
                    module.triton_train_level
                    if module.training
                    else module.triton_infer_level
                )
                assert level == active_level


def test_cuda_train_gate_binds_the_value_stream(monkeypatch) -> None:
    """``DP_CUDA_TRAIN`` binds the fused value path without the Triton gate."""
    if not cuda_value_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    _clear_gates(monkeypatch)
    monkeypatch.setenv("DP_CUDA_TRAIN", "1")

    descriptor = _make_descriptor(2, [20], 4.0)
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


def test_cuda_triton_train_reuses_packed_wigner_runs(monkeypatch) -> None:
    """Packed Wigner runs follow the device of a bound convolution."""
    if not cuda_value_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    if not SO2_VALUE_PATH_TRITON_AVAILABLE:
        pytest.skip("Triton is unavailable")
    _clear_gates(monkeypatch)
    monkeypatch.setenv("DP_CUDA_TRAIN", "1")
    monkeypatch.setenv("DP_TRITON_TRAIN", "1")

    descriptor = _make_descriptor(2, [20], 4.0).train()
    for block in descriptor.blocks:
        conv = block.so2_conv
        assert conv._cuda_value_train is not None
        assert conv._flash_atten_fn is None
        assert conv._flash_atten_train_fn is not None

    descriptor.cpu()
    assert not descriptor._packed_wigner_train
    assert descriptor._build_full_wigner()
    if torch.cuda.is_available():
        descriptor.cuda()
        assert descriptor._packed_wigner_train
        assert not descriptor._build_full_wigner()


@pytest.mark.parametrize("gate_name", ["DP_TRITON_TRAIN", "DP_TRITON_INFER"])
def test_grid_pair_train_follows_its_gate_and_slot_bound(
    monkeypatch, gate_name: str
) -> None:
    """Grid-pair training ignores the inference gate and its narrow layouts."""
    _clear_gates(monkeypatch)
    monkeypatch.setenv(gate_name, "1")

    descriptor = _make_descriptor(2, [20], 4.0)
    grid_nets = [
        module
        for module in descriptor.modules()
        if isinstance(module, (S2GridNet, SO3GridNet))
    ]
    assert grid_nets
    for net in grid_nets:
        slots = int(net.projector.to_grid_mat.shape[1])
        # Below the crossover the dense section is small enough that the
        # operator's dispatch costs more than its kernels save.
        expected = (
            gate_name == "DP_TRITON_TRAIN"
            and GRID_PAIR_TRITON_AVAILABLE
            and slots >= 75
        )
        assert (net._grid_pair_train_fn is not None) is expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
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
        if "triton" in path and not SO2_VALUE_PATH_TRITON_AVAILABLE:
            pytest.skip("Triton is unavailable")
        if "cuda" in path and not cuda_value_available():
            pytest.skip("the DPA4 CUDA training operators are unavailable")

        _clear_gates(monkeypatch)
        args = (self.nt, self.sel_mix, self.rcut)
        dense = _make_descriptor(*args).to(self.device).train()
        gold = _make_descriptor(*args, precision="float64").to(self.device).train()
        gold.use_amp = False

        if "triton" in path:
            monkeypatch.setenv("DP_TRITON_TRAIN", "1")
        if "cuda" in path:
            monkeypatch.setenv("DP_CUDA_TRAIN", "1")
        fused = _make_descriptor(*args).to(self.device).train()
        for block in fused.blocks:
            if "cuda" in path:
                assert block.so2_conv._cuda_value_train is not None
            if "triton" in path:
                assert block.so2_conv._segment_softmax_fn is not None

        def compare_step() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
            # Each comparison starts from identical weights so optimizer
            # rounding cannot accumulate across the two evaluations.
            gold.load_state_dict(dense.state_dict())
            fused.load_state_dict(dense.state_dict())
            truth = self._step(gold)
            expected = self._step(dense)
            actual = self._step(fused)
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("spin_mode", ["orbit", "exchange"])
def test_native_spin_magnetic_loss_matches_dense(
    monkeypatch: pytest.MonkeyPatch, spin_mode: str
) -> None:
    """The fused training operators preserve the magnetic-loss second backward."""
    if not cuda_value_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    _clear_gates(monkeypatch)
    config = _make_descriptor(2, [16], 4.0).serialize()["config"]
    config.update(use_spin=[True, False], spin_mode=spin_mode, use_amp=False)
    descriptor = DescrptDPA4(**config)
    data = descriptor.serialize()
    data = jitter_zero_arrays(data, np.random.default_rng(319))
    dense = DescrptDPA4.deserialize(data).cuda().train()
    # Autocast is runtime policy and is not part of the portable record.
    dense.use_amp = False
    monkeypatch.setenv("DP_CUDA_TRAIN", "1")
    monkeypatch.setenv("DP_TRITON_TRAIN", "1")
    fused = DescrptDPA4.deserialize(data).cuda().train()
    fused.use_amp = False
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
        return force.detach(), {
            name: None if parameter.grad is None else parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
        }

    expected_force, expected_grad = evaluate(dense)
    actual_force, actual_grad = evaluate(fused)
    assert expected_force.abs().max() > 1e-6
    torch.testing.assert_close(actual_force, expected_force, atol=3e-5, rtol=3e-4)
    assert actual_grad.keys() == expected_grad.keys()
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
    for name, expected in expected_grad.items():
        actual = actual_grad[name]
        assert (actual is None) == (expected is None), name
        if actual is not None:
            torch.testing.assert_close(actual, expected, atol=4e-5, rtol=5e-4, msg=name)
