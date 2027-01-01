# SPDX-License-Identifier: LGPL-3.0-or-later
"""End-to-end parity of the PyTorch DPA4 accelerated inference paths."""

import copy
from types import (
    SimpleNamespace,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4_nn.embedding import (
    GeometricInitialEmbedding,
)
from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import (
    S2GridNet,
    SO3GridNet,
)
from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
    SO2Convolution,
)
from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
    WignerDCalculator,
)
from deepmd.execution.kernels import (
    dispatch,
)
from deepmd.execution.kernels.dpa4.convolution import (
    KernelTarget,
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
from deepmd.execution.kernels.dpa4.selection import (
    _accelerated_monomials,
    select_functions,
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

from ....cases.models.dpa4 import (
    four_atom_spin_inputs,
    jitter_zero_arrays,
)
from ....cases.models.native_spin import (
    NATIVE_SPIN_CONFIG,
)
from ...support.dpa4_kernels import (
    kernel_descriptor,
    selected,
    trace_so2,
)
from ...support.dpa4_parity import (
    DPA4Frame,
    perturb_parameters,
)
from .conditioning import (
    Deviation,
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
    functions = selected(descriptor)
    geometry = functions.geometry.__self__
    assert (geometry.radial is not None) is expected_bound
    assert all(
        (module in functions.layers) is expected_bound for module in initial_embeddings
    )
    assert all((module in functions.layers) is expected_bound for module in grid_nets)
    traced = select_functions(descriptor, device=torch.device("cuda"), deployment=True)
    for module in initial_embeddings:
        assert (module in traced.layers) is expected_bound
        if expected_bound:
            assert functions.layers[module].keywords["target"].export_device is None
            assert traced.layers[module].keywords["target"].export_device.type == "cuda"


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
    )
    monkeypatch.setattr(so2_conv, "_device_ridge_scale", lambda: ridge_scale)
    assert so2_conv._profitable(conv, triton_value=True) is expected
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
class TestDPA4AcceleratedParity(DPA4Frame):
    def _step(self, descriptor: DescrptDPA4) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate one descriptor output and its coordinate gradient."""
        coord, *neighbors = self.inputs(torch.float32)
        output = descriptor(
            coord.requires_grad_(), *neighbors, functions=selected(descriptor)
        )[0]
        gradient = torch.autograd.grad(output.sum(), coord)[0]
        return output.detach(), gradient.detach()

    @pytest.mark.cuda_ci
    @pytest.mark.usefixtures("deterministic_reductions")
    @pytest.mark.parametrize(("degree", "rank", "amp"), [(4, 26, False), (2, 1, True)])
    def test_convolution_gradient_by_layout(
        self, monkeypatch: pytest.MonkeyPatch, degree: int, rank: int, amp: bool
    ) -> None:
        """Forward and adjoint must support the tile size and active precision."""
        _require_convolution()
        if amp and not torch.cuda.is_bf16_supported(including_emulation=False):
            pytest.skip("Native CUDA bfloat16 is required")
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
        descriptor = DescrptDPA4.deserialize(data).to(self.device).eval()
        expected = self._step(descriptor)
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

    @pytest.mark.cuda_ci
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

    @pytest.mark.cuda_ci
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
        assert selected(restored).geometry.__self__.radial is not None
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

    @pytest.mark.cuda_ci
    @pytest.mark.parametrize("l_schedule", [[1, 2], [2, 1]])  # rising and falling
    def test_fused_convolution_of_a_lower_degree_block_with_two_focus_streams(
        self, monkeypatch: pytest.MonkeyPatch, l_schedule: list[int]
    ) -> None:
        """A block below the largest degree competes its focus streams exactly.

        Competition and convolution share the packed rows of the block's
        own degree even when neighboring blocks use a different degree.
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
        layers = selected(fused).layers
        assert all(
            layers[block.so2_conv].cuda_conv_fn is not None for block in fused.blocks
        )
        assert all(
            layers[block.so2_conv].inference_runs
            is layers[block.so2_conv].cuda_conv_fn.runs
            for block in fused.blocks
        )
        calls = trace_so2(monkeypatch, fused)
        output, gradient = self._step(fused)
        assert l_schedule.index(1) in calls["_cuda_conv_fn"]
        torch.testing.assert_close(
            (output, gradient), (output_ref, gradient_ref), rtol=2e-4, atol=2e-5
        )

    @pytest.mark.cuda_ci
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
        if not dispatch.triton_available(env.DEVICE):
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
        functions = selected(accelerated)
        conv = functions.layers[conv]
        assert conv.cuda_conv_fn is not None
        assert conv.flash_atten_fn is not None
        assert conv.cuda_value_train is None
        assert functions.geometry.__self__.provider(accelerated) is not None

        calls = trace_so2(monkeypatch, accelerated)
        actual = self._step(accelerated)
        assert "_cuda_conv_fn" in calls
        torch.testing.assert_close(
            actual, (dense_output, dense_gradient), rtol=2e-4, atol=2e-5
        )

    @pytest.mark.cuda_ci
    @pytest.mark.usefixtures("triton_device")
    @pytest.mark.parametrize(
        ("parity", "amp"),
        [(False, False), (True, False), (False, True)],
    )
    def test_compensated_stack_precision(
        self, monkeypatch: pytest.MonkeyPatch, parity: bool, amp: bool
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

        if amp and not torch.cuda.is_bf16_supported(including_emulation=False):
            pytest.skip("Native CUDA bfloat16 is required")
        if stack_fp16x3_configs(96, 6, parity, device=self.device) is None:
            pytest.skip("No validated wide fp16x3 schedule on this device")
        monkeypatch.setenv("DP_AMP_INFER", str(int(amp)))
        monkeypatch.setenv("DP_TRITON_INFER", "2")
        descriptor = kernel_descriptor(
            self.nt,
            self.sel_mix,
            self.rcut,
            channels=96,
            lmax=6,
            parity=parity,
            n_blocks=1,
        )
        data = jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(71))
        descriptor = DescrptDPA4.deserialize(data).to(self.device).eval()
        expected = self._step(descriptor)

        stack = Mock(wraps=so2_stack_fp16x3.mixing_stack_fp16x3)
        monkeypatch.setattr(so2_stack_fp16x3, "mixing_stack_fp16x3", stack)
        monkeypatch.setenv("DP_TRITON_INFER", "3")
        descriptor = DescrptDPA4.deserialize(data).eval().to(self.device)
        actual = self._step(descriptor)
        assert stack.called is (not amp)
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)

    @pytest.mark.cuda_ci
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
        if backend == "triton" and not dispatch.triton_available(env.DEVICE):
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
        functions = selected(accelerated)
        so2 = functions.layers[so2]
        if backend == "triton":
            assert so2.flash_atten_fn is not None
            assert so2.triton_value_path is not None
            assert functions.layers[wigner].keywords["target"].infer
        elif backend == "cuda":
            assert so2.cuda_conv_fn is not None
            assert functions.geometry.__self__.radial is not None
            assert functions.geometry.__self__.wigner is not None
        else:
            assert so2.flash_atten_fn is not None
            assert so2.cutile_value_path is not None
            assert functions.layers[wigner].keywords["cutile"]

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


def test_sweep_layouts_follow_bound_convolutions() -> None:
    """Offline tuning visits a shared layout once even on an inactive device."""
    from deepmd.execution.kernels.dpa4.gpu.nv.triton.tuning import (
        SweepShape,
        collect_model_sweep_specs,
    )

    descriptor = kernel_descriptor(2, [20], 4.0, n_focus=2).eval()
    assert len(descriptor.blocks) == 2
    assert collect_model_sweep_specs(descriptor) == [SweepShape(32, 2)]
    assert not collect_model_sweep_specs(descriptor, active_only=True)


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


def test_compensated_stack_checks_reloaded_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both SO(2) matrices must fit the unscaled FP16 head."""
    from deepmd.execution.kernels.dpa4.gpu.nv.triton import (
        so2_value_path,
    )

    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    monkeypatch.setenv("DP_TRITON_INFER", "3")
    monkeypatch.setattr(so2_value_path, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(so2_value_path, "stack_fp16x3_configs", lambda *a, **kw: ())
    conv = kernel_descriptor(2, [8], 4.0).blocks[0].so2_conv
    operation = selected(conv).layers[conv]
    path = operation.triton_value_path
    initial = copy.deepcopy(conv.state_dict())
    linear = conv.so2_linears[-1]
    x = linear.weight_m0
    conv.eval()
    for weight in (linear.weight_m0, linear.weight_m[0]):
        for peak, eligible in ((65504.0, True), (65536.0, False)):
            with torch.no_grad():
                weight[0, 0] = peak
            packed, compensated = path._pack_weights(x)
            assert compensated is eligible
            assert path._pack_weights(x)[0] is packed
        operation.prepare_triton_weights(conv)
        assert not path._pack_weights(x)[1]
        conv.load_state_dict(initial)
        assert path._pack_weights(x)[1]


@pytest.mark.parametrize("operation", ["load", "share"])
def test_packed_weights_follow_replaced_parameters(operation: str) -> None:
    """The next inference uses both weight planes of the replacement model."""
    from deepmd.dpmodel.nn.module import (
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


@pytest.mark.cuda_ci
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
    dense_functions = selected(reference)
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    fused = DescrptDPA4.deserialize(data).cuda().eval()
    conv = fused.blocks[0].so2_conv
    functions = selected(fused)
    assert functions.layers[conv].cuda_conv_fn is not None
    assert functions.geometry.__self__.radial is not None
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
        output = model(
            positions,
            atype,
            nlist,
            spin=moments,
            functions=dense_functions if model is reference else selected(model),
        )[0]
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


@pytest.mark.cuda_ci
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
    if gate.startswith("DP_TRITON") and not dispatch.triton_available(env.DEVICE):
        pytest.skip("Requires Triton")
    dense = build(config).to("cuda").train(training)
    perturb_parameters(dense, 541)
    baseline_calls = trace_so2(monkeypatch, dense.atomic_model.descriptor)
    coord, atype, spin, _ = (
        torch.from_numpy(value).to("cuda") for value in four_atom_spin_inputs()
    )
    args = (atype, spin.float()) if native else (atype,)
    expected = dense(coord.float(), *args)
    assert not baseline_calls

    monkeypatch.setenv(gate, "1" if training else "2")
    fused = build(config).to("cuda").train(training)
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
        gold = build(gold_config).to("cuda").train()
        gold.load_state_dict(dense.state_dict())

        def collect_gradients(module: torch.nn.Module) -> dict[str, torch.Tensor]:
            return {
                name: p.grad.detach().clone()
                for name, p in module.named_parameters()
                if p.grad is not None
            }

        # Evaluate all three exact cyclic SO(3) axis permutations (bit-exact
        # in FP32 with zero coordinate rounding) plus the parity-inverted
        # fused graph. Comparing across cyclic orientations avoids single-draw
        # cancellation on scalar parameters while checking rotational and
        # inversion equivariance of the second-order parameter gradients.
        truth_cols: dict[str, list[torch.Tensor]] = {}
        ref_cols: dict[str, list[torch.Tensor]] = {}
        res_cols: dict[str, list[torch.Tensor]] = {}
        base_coord = coord.float()
        base_spin = spin.float()
        for shift in range(3):
            if shift == 0:
                rot_coord = base_coord
                rot_spin = base_spin
                d_out, f_out = expected, actual
            else:
                rot_coord = torch.roll(base_coord, -shift, dims=-1)
                rot_spin = torch.roll(base_spin, -shift, dims=-1)
                rot_args = (atype, rot_spin) if native else (atype,)
                for module in (gold, dense, fused):
                    module.zero_grad(set_to_none=True)
                d_out = dense(rot_coord, *rot_args)
                f_out = fused(rot_coord, *rot_args)
            # The gold model evaluates exactly the geometry seen by the FP32 pair.
            gold_args = (atype, rot_spin.double()) if native else (atype,)
            gold_out = gold(rot_coord.double(), *gold_args)
            # Compare the same vector-Jacobian product on all three paths.
            # The force loss supplies a common, representable upstream gradient.
            cotangent = 2 * gold_out["force"].detach().float()
            for out in (gold_out, d_out, f_out):
                (out["energy"].sum() + (out["force"] * cotangent).sum()).backward()
            for bucket, module in (
                (truth_cols, gold),
                (ref_cols, dense),
                (res_cols, fused),
            ):
                for name, grad in collect_gradients(module).items():
                    bucket.setdefault(name, []).append(grad)
            if shift == 0:
                # Spatial inversion flips forces and leaves axial spins fixed,
                # so the negated force cotangent yields the same scalar loss.
                fused.zero_grad(set_to_none=True)
                (
                    inverted["energy"].sum() - (inverted["force"] * cotangent).sum()
                ).backward()
                inv_grads = collect_gradients(fused)

        names = list(truth_cols)
        assert names and set(names) == set(ref_cols) == set(res_cols) == set(inv_grads)
        for name in names:
            for col in truth_cols[name][1:]:
                torch.testing.assert_close(
                    col, truth_cols[name][0], rtol=1e-5, atol=1e-6
                )
            truth_cols[name].append(truth_cols[name][0])
            ref_cols[name].append(ref_cols[name][0])
            res_cols[name].append(inv_grads[name])

        truth_values = [torch.stack(truth_cols[name], dim=0) for name in names]
        measured = deviations(
            names,
            truth_values,
            [torch.stack(ref_cols[name], dim=0) for name in names],
            [torch.stack(res_cols[name], dim=0) for name in names],
            factor=4.0,
            working_dtype=torch.float32,
        )
        # Floor single-parameter conditioning at the model's own median eager
        # relative error so rare simultaneous cancellations across cyclic axes
        # do not collapse a scalar parameter bound below the network noise.
        eager_rel = sorted(
            entry.eager / scale
            for entry, target in zip(measured, truth_values, strict=True)
            if (scale := target.abs().max().item()) > 0.0
        )
        median_rel = eager_rel[len(eager_rel) // 2]
        assert median_rel < 1e-4
        assert_conditioned(
            [
                Deviation(
                    entry.name,
                    entry.eager,
                    entry.fused,
                    max(entry.bound, 4.0 * median_rel * target.abs().max().item()),
                )
                for entry, target in zip(measured, truth_values, strict=True)
            ]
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
    """A CUDA target without Triton uses neither training nor inference kernels."""
    monkeypatch.setenv("DP_TRITON_INFER", "2")
    monkeypatch.setenv("DP_TRITON_TRAIN", "1")
    monkeypatch.setattr(env, "DEVICE", torch.device("cuda"))
    monkeypatch.setattr(dispatch, "triton_available", lambda device: False)
    assert dispatch.triton_infer_level() == 0
    assert dispatch.triton_train_level() == 0


def test_triton_boundary_fallbacks_and_fp16_eval_autocast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eval float16 autocast disables bfloat16-pinned kernels and ops guard shapes/devices."""
    from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
        SO2Linear,
    )
    from deepmd.execution.kernels.dpa4.gpu.nv.triton.grid_pair import (
        grid_pair_train,
    )
    from deepmd.execution.kernels.dpa4.gpu.nv.triton.segment_softmax import (
        _segment_softmax_reference,
        segment_softmax,
    )
    from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_block_gemm import (
        block_diag_gemm,
        block_diag_gemm_reference,
    )
    from deepmd.execution.runtime.precision import (
        supports_block_kernels,
    )
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    # grid_pair_train on CPU falls back to the eager reference.
    left = torch.randn(2, 4, 1, 16)
    right = torch.randn(2, 4, 1, 16)
    to_grid = torch.randn(6, 4)
    from_grid = torch.randn(6, 4)
    out_cpu = grid_pair_train(left, right, to_grid, from_grid, 1)
    assert out_cpu.shape == left.shape and torch.isfinite(out_cpu).all()

    # Fake-tracing segment_softmax on CPU without an NVIDIA target must stay on CPU.
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    cpu_logits = torch.randn(4, 2, dtype=torch.float32)
    cpu_env = torch.ones(4, dtype=torch.float32)
    cpu_null = torch.zeros(2, dtype=torch.float32)
    cpu_order = torch.arange(4, dtype=torch.int64)
    cpu_row_ptr = torch.tensor([0, 2, 4], dtype=torch.int64)
    cpu_dst = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    cpu_gm = make_fx(segment_softmax, tracing_mode="fake")(
        cpu_logits, cpu_env, cpu_null, cpu_order, cpu_row_ptr, cpu_dst
    )
    assert not any("sezm_triton" in str(n.target) for n in cpu_gm.graph.nodes)
    torch.testing.assert_close(
        cpu_gm(cpu_logits, cpu_env, cpu_null, cpu_order, cpu_row_ptr, cpu_dst),
        _segment_softmax_reference(cpu_logits, cpu_env, cpu_null, cpu_dst, 2)[0],
    )

    if not (is_nvidia(env.DEVICE) and torch.cuda.is_available()):
        return

    from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
        WignerDCalculator,
    )

    # cuTile monomials stay eager-only once an export target is bound.
    wigner = WignerDCalculator(lmax=2, precision="float32").to("cuda").eval()
    target = KernelTarget(0, 0, torch.device("cpu"))
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    assert (
        _accelerated_monomials(wigner, quat, "exp_l2", 4, target=target, cutile=True)
        is None
    )

    # Mismatched right-operand dtype or CPU parity_order must bypass Triton.
    with pytest.raises(RuntimeError):
        grid_pair_train(
            torch.randn(2, 4, 1, 32, device="cuda", dtype=torch.float32),
            torch.randn(2, 4, 1, 32, device="cuda", dtype=torch.float64),
            torch.randn(6, 4, device="cuda", dtype=torch.float32),
            torch.randn(6, 4, device="cuda", dtype=torch.float32),
            1,
        )
    with pytest.raises(RuntimeError):
        grid_pair_train(
            torch.randn(2, 4, 1, 32, device="cuda", dtype=torch.float32),
            torch.randn(2, 4, 1, 32, device="cuda", dtype=torch.float32),
            torch.randn(6, 4, device="cuda", dtype=torch.float32),
            torch.randn(6, 4, device="cuda", dtype=torch.float32),
            1,
            parity_order=torch.tensor([0, 2, 1, 3], device="cpu", dtype=torch.int64),
            even_count=2,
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

    # Mixed-dtype segment_softmax falls back cleanly and remains differentiable.
    logits = torch.zeros(2, 2, device="cuda", dtype=torch.float32, requires_grad=True)
    env_f64 = torch.ones(2, device="cuda", dtype=torch.float64, requires_grad=True)
    null_l = torch.zeros(2, device="cuda", dtype=torch.float32, requires_grad=True)
    order = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
    row_ptr = torch.tensor([0, 2], device="cuda", dtype=torch.int64)
    dst = torch.tensor([0, 0], device="cuda", dtype=torch.int64)
    got = segment_softmax(logits, env_f64, null_l, order, row_ptr, dst)
    ref = _segment_softmax_reference(logits, env_f64, null_l, dst, 1)[0]
    torch.testing.assert_close(got, ref)
    got.sum().backward()
    assert logits.grad is not None and env_f64.grad is not None
