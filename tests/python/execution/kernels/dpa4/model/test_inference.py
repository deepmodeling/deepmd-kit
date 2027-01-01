# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from copy import (
    deepcopy,
)
from types import (
    SimpleNamespace,
)

import numpy as np
import pytest
import torch

from deepmd import (
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.mixing import (
    DynamicRadialDegreeMixer,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.so2 import (
    SO2Convolution,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.wigner import (
    WignerDCalculator,
)
from deepmd.dpmodel.descriptor.dpa4.grid.network import (
    S2GridNet,
    SO3GridNet,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4.network.embedding import (
    GeometricInitialEmbedding,
)
from deepmd.dpmodel.descriptor.embedding.radial import (
    RadialBasis,
)
from deepmd.dpmodel.neighbor.environment.cutoff import (
    C3CutoffEnvelope,
)
from deepmd.execution.kernels.device.nv.dpa4.cuda import (
    channel_projection,
    edge_radial,
    grid_pair,
    so2_conv,
)
from deepmd.execution.kernels.device.nv.dpa4.cuda import so2_value as so2_conv_train
from deepmd.execution.kernels.device.nv.dpa4.cuda import (
    wigner_dense,
    wigner_runs,
    zonal_scatter,
)
from deepmd.execution.kernels.device.nv.launch import policy as dispatch
from deepmd.execution.kernels.device.nv.launch.cutile_configs import (
    CUTILE_AVAILABLE,
)
from deepmd.execution.kernels.dpa4.selection import (
    select_functions,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
    is_nvidia,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.compositions.native_spin import (
    NATIVE_SPIN_CONFIG,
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
from tests.cases.model_inputs.parameters import (
    perturb_parameters,
)
from tests.python.execution.graph_inputs.dpa4_weights import (
    RuntimeFrame,
)
from tests.python.execution.kernels.dpa4.model.inputs import (
    kernel_descriptor,
    selected,
)
from tests.python.execution.kernels.probes.conditioning import (
    Deviation,
    assert_conditioned,
    deviations,
)
from tests.support.execution.dpa4_kernels import (
    trace_so2,
)

pytestmark = pytest.mark.usefixtures("kernel_device")

requires_cuda = pytest.mark.skipif(
    not is_nvidia(backend_device_type()), reason="Requires an NVIDIA GPU"
)


@pytest.mark.cuda_ci
@requires_cuda
@pytest.mark.parametrize("channels", [(64, 32), (17, 19)])
def test_channel_projection_rows(channels: tuple[int, int]) -> None:
    """Changing row layout preserves each dot and its input adjoint."""
    if not hasattr(torch.ops.deepmd, channel_projection.OPERATOR):
        pytest.skip("Requires the CUDA channel projection")
    project = torch.ops.deepmd.dpa4_channel_projection
    device = default_device()
    generator = torch.Generator(device=device).manual_seed(45)
    inner, width = channels
    x, w, g = (
        torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
        for shape in ((65, inner), (inner, width), (65, width))
    )
    for values, weight in ((x, w), (g, w.T)):
        actual = project(values, weight, False)
        reference = values.double() @ weight.double()
        bound = values.double().abs() @ weight.double().abs()
        bound *= values.shape[-1] * torch.finfo(values.dtype).eps
        assert torch.all((actual - reference).abs() <= bound)
        assert torch.equal(project(weight.T, values.T, True), actual.T)
        for subset in (slice(0), slice(3, 4), slice(1, None, 3)):
            rows = values[subset]
            result = project(rows[None], weight[None], False)
            assert torch.equal(result[0], actual[subset])


@pytest.mark.cuda_ci
@requires_cuda
def test_frozen_channel_maps() -> None:
    """Only fixed channel maps in an already native graph are lowered."""
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    if not hasattr(torch.ops.deepmd, channel_projection.OPERATOR):
        pytest.skip("Requires the CUDA channel projection")
    project = torch.ops.deepmd.dpa4_channel_projection.default
    device = default_device()
    weight = torch.nn.Parameter(
        torch.ones(5, 7, device=device, dtype=torch.float32), requires_grad=False
    )
    order = torch.arange(5, device=device).flip(0)
    x = weight.new_ones(9, 5)

    def maps(
        rows: torch.Tensor, index: torch.Tensor, other: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        return (
            rows @ weight,
            weight.t() @ rows.t(),
            torch.bmm(rows[None], weight.index_select(0, order)[None]),
            rows @ other,
            rows @ weight.index_select(0, index),
            rows.t() @ rows,
            torch.bmm(rows.expand(2, -1, -1), weight.expand(2, -1, -1)),
        )

    def native(
        rows: torch.Tensor, index: torch.Tensor, other: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        return (*maps(rows, index, other), project(rows, other, False))

    args = (x, order.clone(), weight.detach().clone())
    for fn in (maps, native):
        graph = make_fx(fn, tracing_mode="symbolic", _allow_non_fake_inputs=True)(*args)
        channel_projection.lower(graph)
        graph.graph.lint()
        outputs = next(n for n in graph.graph.nodes if n.op == "output").args[0]
        assert [v.target == project for v in outputs] == (
            [False] * 7 if fn is maps else [True] * 3 + [False] * 4 + [True]
        )
        torch.testing.assert_close(graph(*args), fn(*args))


@pytest.mark.cuda_ci
@requires_cuda
@pytest.mark.parametrize("wide", [False, True])
def test_zonal_accumulation(wide: bool) -> None:
    """Only the destination sum changes precision, including in the scale gradient."""
    if not zonal_scatter.op_available():
        pytest.skip("Requires CUDA zonal scatter")
    device = default_device()
    zonal = torch.ones(3, 3, device=device, dtype=torch.float32, requires_grad=True)
    radial = zonal.new_tensor([1.0, 2**-24, 2**-24]).reshape(3, 1, 1).requires_grad_()
    scale = zonal.new_ones(1, requires_grad=True)
    out = zonal_scatter.zonal_scatter(
        zonal,
        radial,
        torch.zeros(3, device=device, dtype=torch.int64),
        torch.arange(3, device=device),
        torch.tensor([0, 3], device=device),
        scale,
        1,
        accumulate_double=wide,
    )
    value = 1 + 2**-23 if wide else 1.0
    expected = zonal.new_tensor([0.0, value, value, value]).reshape(1, 4, 1)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    gradients = torch.autograd.grad(out.sum(), (zonal, radial, scale))
    torch.testing.assert_close(
        gradients,
        (
            radial[:, 0].expand_as(zonal),
            torch.full_like(radial, 3),
            expected.sum().view(1),
        ),
        rtol=0,
        atol=0,
    )


def _require_convolution() -> None:
    if not (so2_conv.op_available() and wigner_runs.op_available()):
        pytest.skip("Requires CUDA convolution and Wigner runs operators")


@pytest.mark.usefixtures("portable_baseline")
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
    monkeypatch.setattr(wigner_dense, "op_available", lambda: False)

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
    operators: set[str] = set()
    traced = select_functions(
        descriptor, device=torch.device("cuda"), deployment=True, operators=operators
    )
    expected = (
        {"dpa4_edge_radial", "dpa4_grid_pair", "dpa4_zonal_scatter"}
        if expected_bound
        else set()
    )
    assert operators == expected | {f"{name}_backward" for name in expected}
    for module in initial_embeddings:
        assert (module in traced.layers) is expected_bound
        if expected_bound:
            assert functions.layers[module].target.export_device is None
            assert traced.layers[module].target.export_device.type == "cuda"


@pytest.mark.usefixtures("portable_baseline")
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


@pytest.mark.usefixtures("portable_baseline")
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


@pytest.mark.usefixtures("portable_baseline")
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
    @pytest.mark.parametrize("family", ["bessel", "gaussian"])
    @pytest.mark.parametrize("exponent", [0, 7])
    def test_radial_distance_precision(self, family: str, exponent: int) -> None:
        """FP64 distances return FP32 features and an FP64 pullback."""
        if not edge_radial.op_available():
            pytest.skip("DPA4 CUDA radial operators are unavailable")
        radius = torch.tensor(
            [0.0, 1e-8, 0.03, 1.23456789, 3.7 - 2**-24, 3.7, 4.0, 1.0],
            device=self.device,
            dtype=torch.float64,
            requires_grad=True,
        )[:, None]
        keep = torch.ones_like(radius, dtype=torch.float32)
        keep[-1] = 0
        envelope = C3CutoffEnvelope(3.7)
        basis = RadialBasis(
            3.7, family, n_radial=8, precision="float32", exponent=exponent
        ).to(self.device)
        op = edge_radial.make_cuda_edge_radial(envelope, basis)
        assert op is not None
        expected = ((envelope(radius) * keep).float(), (basis(radius) * keep).float())
        actual = op(radius, keep)
        weights = (
            keep,
            torch.arange(1, 9, device=self.device).float().expand_as(actual[1]),
        )
        (grad,) = torch.autograd.grad(actual, radius, weights)
        (reference,) = torch.autograd.grad(expected, radius, weights)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(grad, reference, atol=1e-12, rtol=1e-12)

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
        if not dispatch.triton_available(default_device()):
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

        from deepmd.execution.kernels.device.nv.dpa4.triton.mixing import (
            so2_stack_fp16x3,
        )
        from deepmd.execution.kernels.device.nv.launch.triton_configs import (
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
    @pytest.mark.usefixtures("triton_device")
    @pytest.mark.parametrize("cuda_level", [0, 1])
    def test_triton_rotation_provider(
        self, monkeypatch: pytest.MonkeyPatch, cuda_level: int
    ) -> None:
        """Eager replay and export use the packed provider only with CUDA permission."""
        if not wigner_runs.op_available():
            pytest.skip("Requires the CUDA Wigner runs operator")

        from unittest.mock import (
            patch,
        )

        from deepmd.execution.kernels.device.nv.dpa4.triton.mixing import (
            so2_rotate_mix,
        )
        from deepmd.execution.runtime.target import (
            kernel_target,
        )

        monkeypatch.setenv("DP_TRITON_INFER", "2")
        monkeypatch.setenv("DP_CUDA_INFER", str(cuda_level))
        monkeypatch.setenv("DP_ACT_INFER", "1")
        data = kernel_descriptor(self.nt, self.sel_mix, self.rcut).serialize()
        data = jitter_zero_arrays(data, np.random.default_rng(29))
        descriptor = DescrptDPA4.deserialize(data).to(self.device).eval()
        functions = selected(descriptor)
        assert functions.checkpoint
        monkeypatch.setenv("DP_CUDA_INFER", str(1 - cuda_level))
        monkeypatch.setenv("DP_TRITON_INFER", "0")
        levels = {"DP_CUDA_INFER": str(cuda_level), "DP_TRITON_INFER": "2"}
        snapshot = deepcopy(descriptor)
        with kernel_target(self.device, trace_levels=levels):
            frozen = select_functions(snapshot, device=self.device, deployment=True)
        assert not frozen.checkpoint
        for model, bound in ((descriptor, functions), (snapshot, frozen)):
            for block in model.blocks:
                conv = bound.layers[block.so2_conv]
                assert conv.triton_value_path is not None
                assert (conv.inference_runs is not None) is bool(cuda_level)

        coord, *neighbors = self.inputs(torch.float32)
        with patch.object(
            so2_rotate_mix, "_rotate_mix_op", wraps=so2_rotate_mix._rotate_mix_op
        ) as rotate:
            output = descriptor(
                coord.requires_grad_(), *neighbors, functions=functions
            )[0]
            forward = rotate.call_count
            (gradient,) = torch.autograd.grad(output.sum(), coord)
        assert gradient.abs().max() > 1e-10
        assert rotate.call_count > forward == len(descriptor.blocks)
        # Both invocations consume dense matrices or packed rows per edge.
        for call in rotate.call_args_list:
            assert call.args[4].ndim == (2 if cuda_level else 3)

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
        if backend == "triton" and not dispatch.triton_available(default_device()):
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
            assert functions.layers[wigner].keywords["target"].triton_infer
        elif backend == "cuda":
            assert so2.cuda_conv_fn is not None
            assert functions.geometry.__self__.radial is not None
            assert functions.geometry.__self__.wigner is not None
        else:
            assert so2.flash_atten_fn is not None
            assert so2.cutile_value_path is not None
            assert functions.layers[wigner].keywords["target"].cutile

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


@pytest.mark.usefixtures("portable_baseline")
def test_sweep_layouts_follow_bound_convolutions() -> None:
    """Offline tuning visits a shared layout once even on an inactive device."""
    from tools.kernels.triton_dpa4 import (
        SweepShape,
        collect_model_sweep_specs,
    )

    descriptor = kernel_descriptor(2, [20], 4.0, n_focus=2).eval()
    assert len(descriptor.blocks) == 2
    assert collect_model_sweep_specs(descriptor) == [SweepShape(32, 2)]


@pytest.mark.usefixtures("portable_baseline")
def test_launch_validation_preserves_the_reference_shape_and_scale() -> None:
    """A zero half-precision output must match without accepting broadcasting."""
    from tools.kernels.sweep import (
        launch_matches,
    )

    zeros = torch.zeros(3, 4, dtype=torch.float16)
    assert launch_matches(zeros, zeros)
    assert not launch_matches(zeros[0].float(), zeros.float())
    assert not launch_matches((zeros,), (zeros, zeros))


@pytest.mark.usefixtures("portable_baseline")
def test_launch_tables_follow_the_current_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A measured launch overrides its device default without altering another GPU."""
    from deepmd.execution.kernels.device.nv.launch.tables import (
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


@pytest.mark.usefixtures("portable_baseline")
@pytest.mark.usefixtures("cpu_policy")
def test_compensated_stack_checks_reloaded_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both SO(2) matrices must fit the unscaled FP16 head."""
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing import (
        so2_value_path,
    )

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


@pytest.mark.usefixtures("portable_baseline")
@pytest.mark.parametrize("operation", ["load", "share"])
def test_packed_weights_follow_replaced_parameters(operation: str) -> None:
    """The next inference uses both weight planes of the replacement model."""
    from deepmd.dpmodel.nn.state.module import (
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


@pytest.mark.usefixtures("portable_baseline")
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


@pytest.mark.usefixtures("portable_baseline")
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
    if gate.startswith("DP_TRITON") and not dispatch.triton_available(default_device()):
        pytest.skip("Requires Triton")
    dense = build(config).to("cuda").train(training)
    perturb_parameters(dense, 541)
    baseline_calls = trace_so2(monkeypatch, dense.atomic_model.descriptor)
    coord, atype, spin, _ = (
        torch.from_numpy(value).to("cuda") for value in four_atom_spin_inputs()
    )

    def frames(positions: torch.Tensor, moments: torch.Tensor) -> AtomicFrames:
        return AtomicFrames(
            positions, atype, conditions={"spin": moments} if native else {}
        )

    outputs = ("energy", "force", "virial")
    if native:
        outputs += ("force_mag",)
    request = execution.Request(
        outputs, parameter_gradients=("energy", "force") if training else ()
    )
    target = execution.Target(coord.device, geometry_dtype=torch.float32)
    reference = execution.bind(dense, request, target)
    base_coord = coord.float()
    base_spin = spin.float()
    expected = reference(frames(base_coord, base_spin))
    assert not baseline_calls
    assert expected["force"].abs().max() > 1e-8

    monkeypatch.setenv(gate, "1" if training else "2")
    fused = build(config).to("cuda").train(training)
    fused.load_state_dict(dense.state_dict())
    calls = trace_so2(monkeypatch, fused.atomic_model.descriptor)
    accelerated = execution.bind(fused, request, target)
    actual = accelerated(frames(base_coord, base_spin))
    assert binding in calls
    inverted = accelerated(frames(-base_coord, base_spin))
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
        exact = execution.bind(
            gold, request, execution.Target(coord.device, geometry_dtype=torch.float64)
        )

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
        for shift in range(3):
            if shift == 0:
                rot_coord = base_coord
                rot_spin = base_spin
                d_out, f_out = expected, actual
            else:
                rot_coord = torch.roll(base_coord, -shift, dims=-1)
                rot_spin = torch.roll(base_spin, -shift, dims=-1)
                for module in (gold, dense, fused):
                    module.zero_grad(set_to_none=True)
                rotated = frames(rot_coord, rot_spin)
                d_out = reference(rotated)
                f_out = accelerated(rotated)
                assert not baseline_calls
            # The gold model evaluates exactly the geometry seen by the FP32 pair.
            gold_out = exact(frames(rot_coord.double(), rot_spin.double()))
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


@pytest.mark.usefixtures("portable_baseline")
def test_convolution_weight_planes() -> None:
    """Both orientations pack four consecutive reduction coefficients per vector."""
    weight = torch.arange(3 * 2 * 8 * 12, dtype=torch.float32).reshape(3, 2, 8, 12)
    planes = so2_conv.pack_conv_weight(weight)
    for plane, matrix in zip(planes.unbind(0), (weight, weight.mT), strict=True):
        # Recover the logical K,N axes from the physical K/4,N,4 vectors.
        layers, streams, k, n = matrix.shape
        restored = plane.reshape(layers, streams, k // 4, n, 4).transpose(-2, -1)
        torch.testing.assert_close(restored.reshape_as(matrix), matrix, rtol=0, atol=0)


class TestDPA4RuntimeFeatures(RuntimeFrame):
    @pytest.mark.parametrize("mmax", [1, 2], ids=["block", "dense"])
    def test_triton_eager_fallback_parity(
        self, monkeypatch: pytest.MonkeyPatch, mmax: int
    ) -> None:
        """CPU fallback preserves eager predictions and their coordinate derivatives."""
        data = self._weights(mmax)
        monkeypatch.setenv("DP_TRITON_INFER", "0")
        eager = DescrptDPA4.deserialize(data).cpu().eval()
        monkeypatch.setenv("DP_TRITON_INFER", "1")
        model = DescrptDPA4.deserialize(data).cpu().eval()
        functions = selected(model)
        so2 = next(x for x in model.modules() if isinstance(x, SO2Convolution))
        assert functions.layers[so2].target.triton_infer >= 1
        assert functions.layers[so2].rotate_to_local_fn is not None
        assert functions.layers[so2].rotate_back_fn is not None
        mixers = [x for x in model.modules() if isinstance(x, DynamicRadialDegreeMixer)]
        assert mixers and all(x in functions.layers for x in mixers)

        inputs = self.inputs()
        positions = inputs[0].requires_grad_()
        reference = eager(*inputs)[0]
        if mmax == 2:
            # A copied dense rotation must read the copy's coefficient indices.
            copied = deepcopy(model)
            so2.coeff_index_m = so2.coeff_index_m.flip(0)
            altered = model(*inputs, functions=functions)[0]
            out = copied(*inputs, functions=selected(copied))[0]
            assert not torch.allclose(altered, out)
        else:
            out = model(*inputs, functions=functions)[0]

        torch.testing.assert_close(out, reference, rtol=1e-12, atol=1e-14)
        (gradient,) = torch.autograd.grad(out.sum(), positions)
        (expected,) = torch.autograd.grad(reference.sum(), positions)
        assert expected.abs().max() > 1e-10
        torch.testing.assert_close(gradient, expected, rtol=1e-12, atol=1e-14)
