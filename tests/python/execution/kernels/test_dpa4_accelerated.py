# SPDX-License-Identifier: LGPL-3.0-or-later
"""End-to-end parity of the PyTorch DPA4 accelerated inference paths."""

import copy
from types import (
    SimpleNamespace,
)

import numpy as np
import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.descriptors.dpa4 import (
    DescrptDPA4,
)
from deepmd.execution.descriptors.dpa4_nn.embedding import (
    GeometricInitialEmbedding,
)
from deepmd.execution.descriptors.dpa4_nn.grid_net import (
    S2GridNet,
    SO3GridNet,
)
from deepmd.execution.descriptors.dpa4_nn.so2 import (
    SO2Convolution,
)
from deepmd.execution.descriptors.dpa4_nn.wignerd import (
    WignerDCalculator,
)
from deepmd.execution.kernels import (
    dispatch,
)
from deepmd.execution.kernels.dpa4.gpu.nv.cuda import (
    edge_radial,
    grid_pair,
    so2_conv,
    so2_conv_train,
    wigner_dense,
    wigner_runs,
    zonal_scatter,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton import (
    TRITON_AVAILABLE,
)
from deepmd.execution.kernels.dpa4.topology import (
    edge_csr,
)
from deepmd.execution.kernels.launch.gpu.nv.cutile_configs import (
    CUTILE_AVAILABLE,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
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
from ....cases.models.native_spin import (
    NATIVE_SPIN_CONFIG,
)
from ...support.dpa4_kernels import (
    kernel_descriptor,
    trace_so2,
)
from ...support.dpa4_parity import (
    perturb_parameters,
)
from .conditioning import (
    assert_conditioned,
    deviations,
)

pytestmark = pytest.mark.usefixtures("portable_baseline")
requires_cuda = pytest.mark.skipif(
    not is_nvidia(backend_device_type()), reason="Requires an NVIDIA GPU"
)


def _require_convolution() -> None:
    if not (so2_conv.op_available() and wigner_runs.op_available()):
        pytest.skip("Requires CUDA convolution and Wigner runs operators")


@pytest.mark.parametrize(
    ("precision", "env_exp", "expected_bound"),
    [("float32", 5, True), ("float32", [7, 5], True), ("float64", [7, 5], False)],
)
def test_fp32_only_cuda_bindings(
    monkeypatch: pytest.MonkeyPatch,
    precision: str,
    expected_bound: bool,
    env_exp: int | list[int],
) -> None:
    """Bind the handwritten CUDA path only for its supported precision."""
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    monkeypatch.setattr(edge_radial, "op_available", lambda: True)
    monkeypatch.setattr(grid_pair, "op_available", lambda: True)
    monkeypatch.setattr(zonal_scatter, "op_available", lambda: True)

    descriptor = kernel_descriptor(
        2, [20], 4.0, precision=precision, env_exp=env_exp
    ).eval()
    initial_embeddings = [
        module
        for module in descriptor.modules()
        if isinstance(module, GeometricInitialEmbedding)
    ]
    grid_nets = [
        module
        for module in descriptor.modules()
        if isinstance(module, (S2GridNet, SO3GridNet))
    ]

    assert len(initial_embeddings) == 1
    assert grid_nets
    assert (descriptor._cuda_radial_fn is not None) is expected_bound
    assert all(module._cuda_scatter is expected_bound for module in initial_embeddings)
    assert all(
        (module._grid_pair_fn is not None) is expected_bound for module in grid_nets
    )
    cpu_zonal = torch.empty(1)
    assert all(not module._can_fuse_scatter(cpu_zonal) for module in initial_embeddings)
    for module in initial_embeddings:
        module._force_fused_scatter = True
    assert all(
        module._can_fuse_scatter(cpu_zonal) is expected_bound
        for module in initial_embeddings
    )


@pytest.mark.usefixtures("calibrated_so2_device")
def test_profitability_counts_the_shared_parity_block() -> None:
    """The fused convolution is judged on the arithmetic it executes.

    A parity map multiplies both signs of an order by one shared ``W_u``
    block, half the order arithmetic of the plain layer of the same shape, so
    a shape whose plain layer exceeds the budget can stay within it.
    """

    def conv(parity: bool) -> SimpleNamespace:
        # lmax 1, focus width 64, two focus streams: 73728 multiply-adds per
        # plain layer and 57344 with the shared parity block.
        return SimpleNamespace(so2_focus_dim=64, lmax=1, n_focus=2, parity=parity)

    assert not so2_conv._profitable(conv(False))
    assert so2_conv._profitable(conv(True))


@pytest.mark.parametrize(
    ("ridge_scale", "depth", "expected"),
    [(0.14, 2, False), (0.14, 3, True), (0.27, 2, True)],
)
def test_degree_one_dispatch_by_device_ridge(
    monkeypatch: pytest.MonkeyPatch, ridge_scale: float, depth: int, expected: bool
) -> None:
    conv = SimpleNamespace(
        parity=True,
        so2_focus_dim=32,
        lmax=1,
        n_focus=1,
        so2_linears=[None] * depth,
        _triton_value_path=object(),
    )
    monkeypatch.setattr(so2_conv, "_device_ridge_scale", lambda: ridge_scale)
    assert so2_conv._profitable(conv) is expected
    conv._triton_value_path = None
    assert so2_conv._profitable(conv)


def test_edge_csr_preserves_symbolic_node_count() -> None:
    """Keep the CSR row-pointer length tied to the dynamic node axis."""

    class EdgeCSR(torch.nn.Module):
        def forward(
            self,
            key: torch.Tensor,
            nodes: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return edge_csr(key, nodes.shape[0])

    key = torch.tensor([0, 2, 1, 6, 2, 0, 5, 3, 6, 4, 1])
    nodes = torch.empty(7)
    exported = torch.export.export(
        EdgeCSR(),
        (key, nodes),
        dynamic_shapes=(
            {0: torch.export.Dim("n_edge", min=2)},
            {0: torch.export.Dim("n_node", min=2)},
        ),
        strict=False,
    )

    assert all(
        "bincount" not in str(node.target) for node in exported.graph_module.graph.nodes
    )
    replay_key = torch.tensor([4, 0, 1, 4, 3, 1, 0, 2])
    replay_nodes = torch.empty(5)
    order, row_ptr = exported.module()(replay_key, replay_nodes)
    torch.testing.assert_close(order, torch.tensor([1, 6, 2, 5, 7, 4, 0, 3]))
    torch.testing.assert_close(row_ptr, torch.tensor([0, 2, 4, 5, 6, 8]))


@requires_cuda
@pytest.mark.usefixtures("calibrated_so2_device")
class TestDPA4AcceleratedParity(TestCaseSingleFrameWithNlist):
    def setup_method(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)
        self.device = env.DEVICE

    def _inputs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        coord = torch.tensor(
            self.coord_ext, dtype=torch.float32, device=self.device, requires_grad=True
        )
        atype = torch.tensor(self.atype_ext, dtype=torch.int64, device=self.device)
        nlist = torch.tensor(self.nlist, dtype=torch.int64, device=self.device)
        return coord, atype, nlist

    def _step(self, descriptor: DescrptDPA4) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate one descriptor output and its coordinate gradient."""
        coord, atype, nlist = self._inputs()
        output = descriptor(coord, atype, nlist)[0]
        gradient = torch.autograd.grad(output.sum(), coord)[0]
        return output.detach(), gradient.detach()

    @pytest.mark.usefixtures("deterministic_reductions")
    @pytest.mark.parametrize(("degree", "rank", "amp"), [(4, 26, False), (2, 1, True)])
    def test_convolution_gradient_by_layout(
        self, monkeypatch: pytest.MonkeyPatch, degree: int, rank: int, amp: bool
    ) -> None:
        """Forward and adjoint must support the tile size and active precision."""
        _require_convolution()
        monkeypatch.setenv("DP_AMP_INFER", "1" if amp else "0")
        model = kernel_descriptor(
            self.nt,
            self.sel_mix,
            self.rcut,
            lmax=degree,
            radial_so2_rank=rank,
            parity=True,
        )
        data = jitter_zero_arrays(model.serialize(), np.random.default_rng(712))
        # Under autocast, keep the geometry operators identical so that
        # rounding before a BF16 projection cannot change the comparison.
        if amp:
            monkeypatch.setenv("DP_CUDA_INFER", "1")
        expected = self._step(DescrptDPA4.deserialize(data).to(self.device).eval())
        monkeypatch.setenv("DP_CUDA_INFER", "2")
        accelerated = DescrptDPA4.deserialize(data).to(self.device).eval()
        calls = trace_so2(monkeypatch, accelerated)
        actual = self._step(accelerated)
        supported = not amp and torch.ops.deepmd.dpa4_so2_conv_supported(
            degree, 32, 1, rank, True
        )
        assert calls.get("_cuda_conv_fn", set()) == (
            set(range(len(accelerated.blocks))) if supported else set()
        )
        if amp:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)

    def test_bessel_small_distance(self) -> None:
        """The bare sinc derivative vanishes smoothly at the origin."""
        if not edge_radial.op_available():
            pytest.skip("DPA4 CUDA radial operators are unavailable")
        freq = torch.tensor([torch.pi / 2], device=self.device)
        x = freq.new_tensor([0.0, 1e-7, 1e-5, 0.249, 0.251]) / freq
        x.requires_grad_()
        factor = torch.ones_like(freq)
        _, value = edge_radial.edge_radial(
            x,
            torch.ones_like(x),
            freq,
            factor,
            factor[:0],
            4.0,
            0.0,
            edge_radial.BESSEL,
        )
        (grad,) = torch.autograd.grad(value.sum(), x)
        t = freq.double() * x.double()
        reference = freq * torch.sinc(t / torch.pi)
        (expected,) = torch.autograd.grad(reference.sum(), x)
        torch.testing.assert_close(value[:, 0], reference.float())
        torch.testing.assert_close(grad, expected, atol=5e-9, rtol=1e-5)

    def test_serialized_radial_basis_reaches_fused_inference(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fused inference of a deserialized descriptor reads its learned basis."""
        if not edge_radial.op_available():
            pytest.skip("DPA4 CUDA radial operators are unavailable")
        data = kernel_descriptor(self.nt, self.sel_mix, self.rcut).serialize()
        data = jitter_zero_arrays(data, np.random.default_rng(73))
        variables = data["@variables"]
        variables["radial_basis.adam_freqs"] = (
            variables["radial_basis.adam_freqs"] + np.pi / self.rcut
        )
        reference = DescrptDPA4.deserialize(data).to(self.device).eval()
        output_ref, gradient_ref = self._step(reference)
        assert gradient_ref.abs().max() > 1e-10

        monkeypatch.setenv("DP_CUDA_INFER", "1")
        restored = DescrptDPA4.deserialize(data).to(self.device).eval()
        assert restored._cuda_radial_fn is not None
        calls: list[tuple[int, ...]] = []
        original = edge_radial.EdgeRadialCuda.__call__

        def spy(
            operator: edge_radial.EdgeRadialCuda,
            edge_len: torch.Tensor,
            keep: torch.Tensor,
        ) -> tuple[torch.Tensor, ...]:
            calls.append(tuple(edge_len.shape))
            return original(operator, edge_len, keep)

        monkeypatch.setattr(edge_radial.EdgeRadialCuda, "__call__", spy)
        output, gradient = self._step(restored)
        assert calls, "the fused radial operator was not used"
        torch.testing.assert_close(
            (output, gradient), (output_ref, gradient_ref), rtol=2e-4, atol=2e-5
        )

    @pytest.mark.parametrize("l_schedule", [[1, 2], [2, 1]])  # rising and falling
    def test_fused_convolution_of_a_lower_degree_block_with_two_focus_streams(
        self, monkeypatch: pytest.MonkeyPatch, l_schedule: list[int]
    ) -> None:
        """A block below the largest degree competes its focus streams exactly.

        The cross-focus competition reads the edge Wigner blocks of the largest
        degree of the descriptor against the node features of the block, which
        span only the block's own degree.
        """
        _require_convolution()
        data = kernel_descriptor(
            self.nt,
            self.sel_mix,
            self.rcut,
            l_schedule=l_schedule,
            n_focus=2,
            channels=64,
            focus_dim=32,
        ).serialize()
        data = jitter_zero_arrays(data, np.random.default_rng(79))
        reference = DescrptDPA4.deserialize(data).to(self.device).eval()
        output_ref, gradient_ref = self._step(reference)

        monkeypatch.setenv("DP_CUDA_INFER", "2")
        fused = DescrptDPA4.deserialize(data).to(self.device).eval()
        assert all(block.so2_conv._cuda_conv_fn is not None for block in fused.blocks)
        assert all(
            block.so2_conv._cuda_conv_fn.requires_dense_rotation
            for block in fused.blocks
        )
        calls = trace_so2(monkeypatch, fused)
        output, gradient = self._step(fused)
        assert l_schedule.index(1) in calls["_cuda_conv_fn"]
        torch.testing.assert_close(
            (output, gradient), (output_ref, gradient_ref), rtol=2e-4, atol=2e-5
        )

    def test_bridged_inference_takes_the_fused_convolution(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A bridged descriptor runs the fused convolution and matches the dense path.

        The contact clamp acts on the edge lengths before the envelope and the
        radial features are built, so the fused convolution and the flash
        attention see it through the inputs they already read, and the dense
        per-edge rotations are not built. The data edges are set so that the
        pairs of the fixture lie in the frozen zone and in the transition zone
        of their clamp, where the clamped descriptor differs from the
        unbridged one.
        """
        _require_convolution()
        if not TRITON_AVAILABLE:
            pytest.skip("Triton is unavailable")

        data = kernel_descriptor(
            self.nt,
            self.sel_mix,
            self.rcut,
            type_map=["O", "H"],
            contact_clamp=0.75,
        ).serialize()
        # Pair distances of the fixture in Å: O-O 1.0 and 2.0, O-H 1.0 and
        # sqrt(2). With the edges below, the O-O pair at 1.0 and the O-H
        # pair at 1.0 are frozen, the O-H pair at sqrt(2) lies in the
        # transition zone, and the O-O pair at 2.0 is read unchanged.
        data["@variables"]["contact_clamp.edges"] = np.array(
            [[1.5, 1.8, 1.0], [1.8, 1.4, 1.0], [1.0, 1.0, 1.0]]
        )
        data = jitter_zero_arrays(data, np.random.default_rng(3))
        unbridged = {
            **data,
            "config": {**data["config"], "contact_clamp": None},
            "@variables": {
                key: value
                for key, value in data["@variables"].items()
                if key != "contact_clamp.edges"
            },
        }
        dense = DescrptDPA4.deserialize(data).to(self.device).eval()
        dense_output, dense_gradient = self._step(dense)
        control = DescrptDPA4.deserialize(unbridged).to(self.device).eval()
        control_output, _ = self._step(control)
        assert (dense_output - control_output).abs().max() > 1e-3

        monkeypatch.setenv("DP_TRITON_INFER", "1")
        monkeypatch.setenv("DP_CUDA_INFER", "2")
        accelerated = DescrptDPA4.deserialize(data).to(self.device).eval()
        conv = next(
            module
            for module in accelerated.modules()
            if isinstance(module, SO2Convolution)
        )
        assert conv._cuda_conv_fn is not None
        assert conv._flash_atten_fn is not None
        assert conv._cuda_value_train is None
        assert accelerated._wigner_free_conv
        assert not accelerated._build_full_wigner()

        calls = trace_so2(monkeypatch, accelerated)
        actual = self._step(accelerated)
        assert "_cuda_conv_fn" in calls
        torch.testing.assert_close(
            actual, (dense_output, dense_gradient), rtol=2e-4, atol=2e-5
        )

    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="Requires Triton")
    @pytest.mark.parametrize("amp", [False, True])
    def test_compensated_stack_precision(
        self, monkeypatch: pytest.MonkeyPatch, amp: bool
    ) -> None:
        """The compensated stack consumes FP32 activations, including wide gates."""
        from unittest.mock import (
            Mock,
        )

        from deepmd.execution.kernels.dpa4.gpu.nv.triton import (
            so2_stack_fp16x3,
        )
        from deepmd.execution.kernels.dpa4.gpu.nv.triton.tile_configs import (
            stack_fp16x3_configs,
        )

        if stack_fp16x3_configs(96, 6, device=self.device) is None:
            pytest.skip("No validated wide fp16x3 schedule on this device")
        monkeypatch.setenv("DP_AMP_INFER", str(int(amp)))
        monkeypatch.setenv("DP_TRITON_INFER", "2")
        descriptor = kernel_descriptor(
            self.nt, self.sel_mix, self.rcut, channels=96, lmax=6, n_blocks=1
        )
        data = jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(71))
        expected = self._step(DescrptDPA4.deserialize(data).to(self.device).eval())

        stack = Mock(wraps=so2_stack_fp16x3.mixing_stack_fp16x3)
        monkeypatch.setattr(so2_stack_fp16x3, "mixing_stack_fp16x3", stack)
        monkeypatch.setenv("DP_TRITON_INFER", "3")
        actual = self._step(DescrptDPA4.deserialize(data).to(self.device).eval())
        assert stack.called is (not amp)
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)

    @pytest.mark.parametrize(
        ("backend", "env_exp"),
        [("triton", None), ("cuda", None), ("cuda", 5), ("cutile", 5)],
    )
    def test_forward_and_coordinate_gradient(
        self, monkeypatch: pytest.MonkeyPatch, backend: str, env_exp: int | None
    ) -> None:
        if backend == "cuda":
            _require_convolution()
            if not (edge_radial.op_available() and wigner_dense.op_available()):
                pytest.skip("Requires CUDA radial and Wigner operators")
        if backend == "triton" and not TRITON_AVAILABLE:
            pytest.skip("Triton is unavailable")
        if backend == "cutile" and not CUTILE_AVAILABLE:
            pytest.skip("cuda.tile is unavailable")

        data = kernel_descriptor(
            self.nt, self.sel_mix, self.rcut, env_exp=env_exp
        ).serialize()
        data = jitter_zero_arrays(data, np.random.default_rng(73))
        reference = DescrptDPA4.deserialize(data).to(self.device).eval()

        output_ref, grad_ref = self._step(reference)
        assert grad_ref.abs().max() > 1e-10
        setting, level, binding = {
            "triton": ("DP_TRITON_INFER", "2", "_triton_value_path"),
            "cuda": ("DP_CUDA_INFER", "2", "_cuda_conv_fn"),
            "cutile": ("DP_CUTILE_INFER", "1", "_cutile_value_path"),
        }[backend]
        monkeypatch.setenv(setting, level)
        accelerated = DescrptDPA4.deserialize(data).to(self.device).eval()

        so2 = next(
            module
            for module in accelerated.modules()
            if isinstance(module, SO2Convolution)
        )
        wigner = next(
            module
            for module in accelerated.modules()
            if isinstance(module, WignerDCalculator)
        )
        if backend == "triton":
            assert so2._flash_atten_fn is not None
            assert so2._triton_value_path is not None
            assert wigner._use_triton_monomials
        elif backend == "cuda":
            assert so2._cuda_conv_fn is not None
            assert accelerated._cuda_radial_fn is not None
            assert accelerated._cuda_wigner_fn is not None
        else:
            assert so2._flash_atten_fn is not None
            assert so2._cutile_value_path is not None
            assert wigner._use_cutile_monomials

        calls = trace_so2(monkeypatch, accelerated)
        actual = self._step(accelerated)
        assert binding in calls
        torch.testing.assert_close(actual, (output_ref, grad_ref), rtol=2e-4, atol=2e-5)

        # Moving a bound model to the CPU restores dense rotations and messages.
        self.device = torch.device("cpu")
        torch.testing.assert_close(
            self._step(accelerated.cpu()),
            (output_ref.cpu(), grad_ref.cpu()),
            rtol=2e-4,
            atol=2e-5,
        )


def test_launch_validation_preserves_the_reference_shape_and_scale() -> None:
    """A zero half-precision output must match without accepting broadcasting."""
    from deepmd.execution.kernels.launch.autotune import (
        launch_matches,
    )

    zeros = torch.zeros(3, 4, dtype=torch.float16)
    assert launch_matches(zeros, zeros)
    assert not launch_matches(zeros[0].float(), zeros.float())
    assert not launch_matches((zeros,), (zeros, zeros))


def test_launch_tables_follow_the_current_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A measured launch overrides its device default without altering another GPU."""
    from deepmd.execution.kernels.launch.autotune import (
        LaunchTables,
    )
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    names = ("GPU A extra", "GPU AB")
    current = 0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(torch.cuda, "get_device_name", names.__getitem__)
    key = (32, 2)
    tables = LaunchTables(
        ("gate",),
        {"GPU": {"gate": {key: (8, 4, 2)}}, "GPU A": {"gate": {key: (16, 4, 2)}}},
    )
    assert tables.entries("gate")[key] == (16, 4, 2)
    missing = (16, 2)
    with tables.trial("gate", key) as install:
        install(None)
        assert tables.entries("gate")[key] is None
        with (
            pytest.raises(RuntimeError, match="discard trial"),
            tables.trial("gate", missing) as trial,
        ):
            trial((16, 4, 2))
            assert tables.entries("gate")[missing] == (16, 4, 2)
            raise RuntimeError("discard trial")
        assert missing not in tables.entries("gate")
    assert tables.entries("gate")[key] == (16, 4, 2)
    tables.entries("gate")[key] = (32, 8, 1)
    current = 1
    assert tables.entries("gate")[key] == (8, 4, 2)
    assert tables.entries("gate", torch.device("cuda:0"))[key] == (32, 8, 1)
    tables.entries("gate")[key] = (64, 8, 2)
    current = 0
    with kernel_target(torch.device("cuda:1"), trace_levels={}):
        assert tables.entries("gate", torch.device("cpu"))[key] == (64, 8, 2)
    assert tables.entries("gate")[key] == (32, 8, 1)


@pytest.mark.parametrize("operation", ["load", "share"])
def test_packed_weights_follow_replaced_parameters(operation: str) -> None:
    """The next inference uses both weight planes of the replacement model."""
    from deepmd.execution.layers.module import (
        share_parameters,
    )

    def convolution(seed: int) -> SO2Convolution:
        descriptor = kernel_descriptor(2, [8], 4.0, parity=True, seed=seed).eval()
        return descriptor.blocks[0].so2_conv

    source, target = convolution(3), convolution(4)
    kernel = so2_conv.SO2ConvCuda(target)
    kernel.prepare_inference_weights()
    expected = so2_conv.SO2ConvCuda(source)._pack_weights()
    assert not torch.equal(kernel._pack_weights()[0], expected[0])
    if operation == "load":
        target.load_state_dict(source.state_dict())
    else:
        share_parameters(target, source)
    torch.testing.assert_close(kernel._pack_weights(), expected, atol=0, rtol=0)


@requires_cuda
@pytest.mark.usefixtures("calibrated_so2_device")
@pytest.mark.parametrize("spin_mode", ["orbit", "exchange"])
def test_native_spin_cuda_matches_reference_and_symmetry(
    monkeypatch: pytest.MonkeyPatch, spin_mode: str
) -> None:
    """The fused inference path preserves scalar spin conditioning and axial parity."""
    _require_convolution()
    if not edge_radial.op_available():
        pytest.skip("Requires CUDA radial operators")
    native = kernel_descriptor(
        2, [16], 4.0, use_spin=[True, False], spin_mode=spin_mode
    )
    data = jitter_zero_arrays(native.serialize(), np.random.default_rng(319))
    reference = DescrptDPA4.deserialize(data).cuda().eval()
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    fused = DescrptDPA4.deserialize(data).cuda().eval()
    conv = fused.blocks[0].so2_conv
    assert conv._cuda_conv_fn is not None
    assert fused._cuda_radial_fn is not None
    coord_array, atype_array, spin_array, nlist_array = four_atom_spin_inputs()
    coord = torch.as_tensor(coord_array, dtype=torch.float32, device="cuda")
    atype = torch.as_tensor(atype_array, device="cuda")
    nlist = torch.as_tensor(nlist_array, device="cuda")
    spin = torch.as_tensor(spin_array, dtype=torch.float32, device="cuda")

    def evaluate(
        model: DescrptDPA4, positions: torch.Tensor, moments: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        positions = positions.detach().requires_grad_(True)
        moments = moments.detach().requires_grad_(True)
        output = model(positions, atype, nlist, spin=moments)[0]
        dr, ds = torch.autograd.grad(output.sum(), (positions, moments))
        return output.detach(), dr.detach(), ds.detach()

    expected = evaluate(reference, coord, spin)
    calls = trace_so2(monkeypatch, fused)
    actual = evaluate(fused, coord, spin)
    assert "_cuda_conv_fn" in calls
    assert actual[2].abs().max() > 1e-6
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-4)
    reversed_spin = evaluate(fused, coord, -spin)
    torch.testing.assert_close(
        reversed_spin, (actual[0], actual[1], -actual[2]), atol=0, rtol=0
    )
    inverted = evaluate(fused, -coord, spin)
    torch.testing.assert_close(
        inverted, (actual[0], -actual[1], actual[2]), atol=3e-5, rtol=3e-4
    )
    zero = evaluate(fused, coord, torch.zeros_like(spin))
    torch.testing.assert_close(zero[2], torch.zeros_like(spin), atol=0, rtol=0)


@requires_cuda
@pytest.mark.usefixtures(
    "tf32_disabled", "calibrated_so2_device", "deterministic_reductions"
)
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(
    "gate,binding,training",
    [
        ("DP_CUDA_INFER", "_cuda_conv_fn", False),
        ("DP_TRITON_INFER", "_triton_value_path", False),
        ("DP_CUDA_TRAIN", "_cuda_value_train", True),
        ("DP_TRITON_TRAIN", "_flash_atten_train_fn", True),
    ],
)
def test_o3_accelerated_model_matches_dense(
    monkeypatch: pytest.MonkeyPatch,
    native: bool,
    gate: str,
    binding: str,
    training: bool,
) -> None:
    """Fused value paths preserve parity and force-loss parameter gradients."""
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    if not native:
        config.pop("spin")
    config["enable_tf32"] = False
    config["descriptor"].update(
        parity=True,
        channels=48,
        focus_dim=32,
        l_schedule=[1, 2],
        mixing_layers=[2, 3],
        precision="float32",
        message_node_so3=True,
        ffn_so3_grid=True,
        grid_branch=[0, 0, 1],
        so3_readout="mlp",
    )
    config["fitting_net"]["precision"] = "float32"
    if gate == "DP_CUDA_INFER":
        _require_convolution()
    if gate == "DP_CUDA_TRAIN" and not so2_conv_train.op_available():
        pytest.skip("Requires CUDA training operators")
    if gate.startswith("DP_TRITON") and not TRITON_AVAILABLE:
        pytest.skip("Requires Triton")
    dense = get_model(config).to("cuda").train(training)
    perturb_parameters(dense, 541)
    baseline_calls = trace_so2(monkeypatch, dense.atomic_model.descriptor)
    coord, atype, spin, _ = (
        torch.from_numpy(value).to("cuda") for value in four_atom_spin_inputs()
    )
    args = (atype, spin.float()) if native else (atype,)
    expected = dense(coord.float(), *args)
    assert not baseline_calls

    monkeypatch.setenv(gate, "1" if training else "2")
    fused = get_model(config).to("cuda").train(training)
    fused.load_state_dict(dense.state_dict())
    calls = trace_so2(monkeypatch, fused.atomic_model.descriptor)
    actual = fused(coord.float(), *args)
    assert binding in calls
    inverted = fused(-coord.float(), *args)
    for key, sign in (("energy", 1), ("force", -1), ("virial", 1)):
        torch.testing.assert_close(actual[key], expected[key], atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(
            inverted[key], sign * actual[key], atol=2e-5, rtol=2e-4
        )
    if native:
        assert expected["force_mag"].abs().max() > 1e-8
        torch.testing.assert_close(
            actual["force_mag"], expected["force_mag"], atol=2e-5, rtol=2e-4
        )
        torch.testing.assert_close(
            inverted["force_mag"], actual["force_mag"], atol=2e-5, rtol=2e-4
        )
    if training:
        monkeypatch.setenv(gate, "0")
        gold_config = copy.deepcopy(config)
        gold_config["descriptor"]["precision"] = "float64"
        gold_config["fitting_net"]["precision"] = "float64"
        gold = get_model(gold_config).to("cuda").train()
        gold.load_state_dict(dense.state_dict())
        # The gold model evaluates exactly the geometry seen by the FP32 pair.
        gold_args = (atype, spin.float().double()) if native else (atype,)
        gold_out = gold(coord.float().double(), *gold_args)
        # Compare the same vector-Jacobian product on all three paths.
        # The force loss supplies a common, representable upstream gradient.
        cotangent = 2 * gold_out["force"].detach().float()
        for out in (gold_out, expected, actual):
            (out["energy"].sum() + (out["force"] * cotangent).sum()).backward()

        def gradients(module: torch.nn.Module) -> dict[str, torch.Tensor]:
            return {
                name: p.grad
                for name, p in module.named_parameters()
                if p.grad is not None
            }

        truth, reference, result = map(gradients, (gold, dense, fused))
        assert truth and truth.keys() == result.keys() == reference.keys()
        assert_conditioned(
            deviations(
                list(truth),
                list(truth.values()),
                [reference[name] for name in truth],
                [result[name] for name in truth],
                factor=4.0,
                working_dtype=torch.float32,
            )
        )


def test_convolution_weight_planes() -> None:
    """Both orientations pack four consecutive reduction coefficients per vector."""
    weight = torch.arange(3 * 2 * 8 * 12, dtype=torch.float32).reshape(3, 2, 8, 12)
    planes = so2_conv.pack_conv_weight(weight)
    for plane, matrix in zip(planes.unbind(0), (weight, weight.mT), strict=True):
        # Recover the logical K,N axes from the physical K/4,N,4 vectors.
        layers, streams, k, n = matrix.shape
        restored = plane.reshape(layers, streams, k // 4, n, 4).transpose(-2, -1)
        torch.testing.assert_close(restored.reshape_as(matrix), matrix, rtol=0, atol=0)


def test_triton_infer_level_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """``DP_TRITON_INFER`` accepts levels 0..3 and rejects invalid values."""
    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    monkeypatch.delenv("DP_TRITON_INFER", raising=False)
    assert dispatch.triton_infer_level() == 0
    for raw, expected in (("0", 0), ("1", 1), ("2", 2), ("3", 3), (" 2 ", 2)):
        monkeypatch.setenv("DP_TRITON_INFER", raw)
        assert dispatch.triton_infer_level() == expected
    for raw in ("on", "off", "true", "false", "yes", "4", "-1"):
        monkeypatch.setenv("DP_TRITON_INFER", raw)
        with pytest.raises(ValueError):
            dispatch.triton_infer_level()


def test_unavailable_triton_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CUDA target without Triton disables nonzero inference levels."""
    monkeypatch.setenv("DP_TRITON_INFER", "2")
    monkeypatch.setattr(env, "DEVICE", torch.device("cuda"))
    monkeypatch.setattr(dispatch, "triton_available", lambda device: False)
    assert dispatch.triton_infer_level() == 0
