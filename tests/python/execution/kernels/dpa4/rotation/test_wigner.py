# SPDX-License-Identifier: LGPL-3.0-or-later
from types import (
    SimpleNamespace,
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4.convolution.so2 import (
    SO2Convolution,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.wigner import (
    WignerDCalculator,
)
from deepmd.execution.kernels.device.nv.dpa4.cuda import (
    wigner_runs,
)
from deepmd.execution.kernels.device.nv.launch.triton_operands import (
    TRITON_AVAILABLE,
)
from deepmd.execution.kernels.dpa4.selection import (
    select_functions,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
    is_nvidia,
)
from tests.python.execution.kernels.dpa4.rotation.so2 import (
    _pack_wigner_rows,
)


def test_wigner_monomial_coefficients_rejects_out_of_range_degree() -> None:
    """Monomial Wigner tables reject degrees outside their supported range."""
    from deepmd.dpmodel.descriptor.dpa4.equivariant.wigner import (
        wigner_monomial_coefficients,
    )

    for bad_degree in (-1, 11):
        with pytest.raises(ValueError, match="Monomial Wigner tables"):
            wigner_monomial_coefficients(bad_degree)


requires_runs = pytest.mark.skipif(
    not is_nvidia(backend_device_type()) or not wigner_runs.op_available(),
    reason="Requires the CUDA Wigner runs operator",
)


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.usefixtures("portable_baseline")
@pytest.mark.parametrize("lmax", [2, 6])
def test_wigner_kernels_are_device_buffers_outside_the_state_dict(lmax: int) -> None:
    """Device moves preserve the active, configuration-derived Wigner kernels."""
    calculator = WignerDCalculator(lmax, precision="float32").float()
    tables = {
        name: value
        for name, value in calculator.named_buffers()
        if name.startswith("_small_order_") or name == "_l2_monomial_coeff"
    }
    assert "_small_order_C_l2" in tables
    assert "_l2_monomial_coeff" in tables
    assert tables.keys().isdisjoint(calculator.state_dict())

    # The identity rotation exposes every entry of the degree-two diagonal.
    # Alter the converted buffer to detect a stale reference to the FP64 table.
    coeff = tables["_small_order_C_l2"]
    quaternion = coeff.new_tensor([[1.0, 0.0, 0.0, 0.0]])
    rotation, _ = calculator(quaternion)
    block = rotation[0, 4:9, 4:9]
    torch.testing.assert_close(
        block, torch.eye(5, device=coeff.device, dtype=coeff.dtype)
    )
    coeff.zero_()
    rotation, _ = calculator(quaternion)
    torch.testing.assert_close(rotation[0, 4:9, 4:9], torch.zeros_like(block))


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.usefixtures("portable_baseline")
@pytest.mark.cpu_ci
def test_transposed_rotation_gradients_replay_flatten() -> None:
    """Reshaping gradients in a fake-tensor trace must also work on real tensors."""
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_rotate_mix import (
        _rotate_mix_op,
    )
    from deepmd.execution.kernels.device.nv.dpa4.triton.rotation.so2_rotation import (
        rotate_back_dense,
    )
    from deepmd.execution.kernels.device.nv.dpa4.triton.rotation.wigner_monomials import (
        wigner_monomials,
    )

    def flattened(
        q: torch.Tensor, wigner: torch.Tensor, local: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        edge = torch.arange(q.shape[0])
        offsets = torch.arange(q.shape[0] + 1)
        monomials = wigner_monomials(q, [1, 1, 0, 0], 1)
        inverse = rotate_back_dense(local, wigner.detach(), torch.arange(4), 4)
        mix = _rotate_mix_op(
            local.detach(),
            edge,
            edge,
            offsets,
            wigner,
            q.new_ones(q.shape[0], 2, 8),
            q.new_empty(0),
            1,
            1,
            0,
        )
        dq, dw, dx = torch.autograd.grad(
            monomials.sum() + inverse.sum() + mix.sum(), (q, wigner, local)
        )
        return dq.flatten(), dw.flatten(), dx.mT.flatten()

    rng = torch.Generator().manual_seed(39)
    inputs = tuple(
        torch.randn(shape, generator=rng).mT.requires_grad_()
        for shape in ((4, 7), (7, 4, 4), (7, 8, 4))
    )
    traced = make_fx(flattened, tracing_mode="fake")(*inputs)
    torch.testing.assert_close(traced(*inputs), flattened(*inputs))


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.usefixtures("portable_baseline")
class TestWignerPacked:
    """Packed Wigner run layout, bridges, and value-path / CUDA operator parity."""

    @staticmethod
    def _dense_blocks(lmax: int, quat: torch.Tensor) -> torch.Tensor:
        precision = "float64" if quat.dtype == torch.float64 else "float32"
        calculator = WignerDCalculator(lmax, precision=precision).to(quat.device)
        return calculator(quat)[0]

    @pytest.mark.parametrize(("lmax", "n_edge"), [(0, 5), (1, 5), (2, 0), (6, 5)])
    def test_packed_layout_and_bridges_round_trip(self, lmax: int, n_edge: int) -> None:
        from deepmd.execution.kernels.device.nv.dpa4.triton.rotation.wigner_packed import (
            dense_to_packed,
            packed_to_dense,
        )

        dim = (lmax + 1) ** 2
        dense = torch.randn(
            n_edge, dim, dim, generator=torch.Generator().manual_seed(lmax)
        )
        runs = _pack_wigner_rows(dense, lmax)
        assert runs.shape == (n_edge, 3 * dim - 2)
        assert torch.equal(dense_to_packed(dense, lmax), runs)
        assert torch.equal(dense_to_packed(dense.mT, lmax, transposed=True), runs)

        # Keep only the three central rows of each degree block.
        expected = torch.zeros_like(dense)
        for degree in range(lmax + 1):
            center = degree * (degree + 1)
            radius = min(1, degree)
            rows = slice(center - radius, center + radius + 1)
            columns = slice(degree**2, (degree + 1) ** 2)
            expected[:, rows, columns] = dense[:, rows, columns]
        assert torch.equal(packed_to_dense(runs, lmax), expected)
        assert torch.equal(packed_to_dense(runs, lmax, transposed=True), expected.mT)

    @pytest.mark.cuda_ci
    @requires_runs
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="Requires Triton")
    @pytest.mark.parametrize(
        "case",
        [
            (1, 32, 1, 0, 3, "none", 0),
            (2, 32, 1, 0, 3, "degree_channel", 1),
            (3, 64, 1, 0, 4, "degree_channel", 1),
            (6, 64, 1, 0, 4, "degree_channel", 2),
        ],
    )
    def test_packed_value_path_matches_dense_operand(self, case: tuple) -> None:
        from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_value_path import (
            make_triton_value_path,
        )

        lmax, channels = case[0], case[1]
        conv = (
            SO2Convolution(
                lmax=lmax,
                mmax=1,
                channels=channels,
                n_focus=case[2],
                focus_dim=case[3],
                mixing_layers=case[4],
                radial_so2_mode=case[5],
                radial_so2_rank=case[6],
                n_atten_head=1,
                precision="float32",
                seed=7,
                trainable=False,
            )
            .to("cuda")
            .eval()
        )
        fused = make_triton_value_path(conv)
        assert fused is not None
        gen = torch.Generator(device="cuda").manual_seed(42)
        dim = (lmax + 1) ** 2
        x = torch.randn(
            96, dim, conv.n_focus * conv.so2_focus_dim, device="cuda", generator=gen
        )
        src = torch.randint(0, 96, (900,), device="cuda", generator=gen)
        radial = torch.randn(900, lmax + 1, channels, device="cuda", generator=gen)
        quat = torch.randn(900, 4, device="cuda", generator=gen)
        quat = quat / quat.norm(dim=-1, keepdim=True)

        def evaluate(packed: bool) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
            cache = SimpleNamespace(
                src=src, dst=src, edge_quat=quat, csr_cache={}, wigner_runs={}
            )
            x_leaf = x.clone().requires_grad_(True)
            rad_leaf = radial.clone().requires_grad_(True)
            if packed:
                provider = wigner_runs.WignerRuns(lmax)
                cache.D_full = None
                wigner = provider.edge_runs(cache).requires_grad_(True)
            else:
                provider = None
                cache.D_full = self._dense_blocks(lmax, quat).requires_grad_(True)
                wigner = cache.D_full
            out, _ = fused(x_leaf, cache, rad_leaf, provider)
            return out, (x_leaf, rad_leaf, wigner)

        out_dense, leaves_dense = evaluate(False)
        out_packed, leaves_packed = evaluate(True)
        scale = max(out_dense.abs().max().item(), 1.0)
        torch.testing.assert_close(out_packed, out_dense, atol=5e-5 * scale, rtol=1e-4)
        seed = torch.randn(
            out_dense.shape, dtype=out_dense.dtype, device="cuda", generator=gen
        )
        grads_dense = torch.autograd.grad(out_dense, leaves_dense, seed)
        grads_packed = torch.autograd.grad(out_packed, leaves_packed, seed)
        for ref, obs in zip(grads_dense[:2], grads_packed[:2], strict=True):
            gscale = max(ref.abs().max().item(), 1.0)
            torch.testing.assert_close(obs, ref, atol=1e-4 * gscale, rtol=1e-4)
        expected = _pack_wigner_rows(grads_dense[2], lmax)
        torch.testing.assert_close(
            grads_packed[2],
            expected,
            atol=1e-4 * max(expected.abs().max().item(), 1.0),
            rtol=1e-4,
        )

    @pytest.mark.cuda_ci
    @requires_runs
    @pytest.mark.parametrize("autocast", [False, True])
    def test_cuda_wigner_runs_matches_dense_structural_entries(
        self, autocast: bool
    ) -> None:

        gen = torch.Generator(device="cuda").manual_seed(17)
        for lmax in range(1, 7):
            raw = torch.randn(64, 4, device="cuda", generator=gen, requires_grad=True)
            quat = raw / raw.norm(dim=-1, keepdim=True)
            cache = SimpleNamespace(edge_quat=quat, wigner_runs={})
            with torch.autocast("cuda", enabled=autocast):
                observed = wigner_runs.WignerRuns(lmax).edge_runs(cache)
            assert observed.dtype == quat.dtype
            expected = _pack_wigner_rows(self._dense_blocks(lmax, quat.double()), lmax)
            torch.testing.assert_close(
                observed.double(), expected, atol=2e-6, rtol=8e-6
            )
            seed = torch.randn(observed.shape, device=raw.device, generator=gen)
            with torch.autocast("cuda", enabled=autocast):
                (actual,) = torch.autograd.grad(observed, raw, seed, retain_graph=True)
            (reference,) = torch.autograd.grad(expected, raw, seed.double())
            torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-5)


@pytest.mark.usefixtures("portable_baseline")
def test_export_disables_eager_monomials(
    monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    """A CUDA trace excludes eager-only backends even with live inference enabled."""
    from deepmd.execution.runtime.target import (
        kernel_target,
    )
    from tests.python.execution.kernels.dpa4.model.inputs import (
        kernel_descriptor,
    )

    descriptor = kernel_descriptor(2, [4], 4.0).eval()
    monkeypatch.setenv("DP_CUDA_TRAIN", "1")
    monkeypatch.setenv("DP_TRITON_TRAIN", "1")
    monkeypatch.setenv("DP_CUTILE_INFER", "1")
    monkeypatch.setenv("DP_CUTE_INFER", "1")
    with kernel_target(nvidia_target, trace_levels={}):
        functions = select_functions(descriptor, device=nvidia_target, deployment=True)
    assert descriptor.wigner_calc not in functions.layers
    for block in descriptor.blocks:
        conv = functions.layers[block.so2_conv]
        assert conv.target.cuda_train == conv.target.triton_train == 0
        assert conv.cute_value_path is None
        assert conv.cutile_value_path is None
        assert conv.flash_atten_fn is None
