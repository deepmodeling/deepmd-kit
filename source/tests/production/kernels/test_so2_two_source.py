# SPDX-License-Identifier: LGPL-3.0-or-later
"""Two-source messages in the fused SO(2) value-path operators.

A two-source convolution gathers ``x[src[e]] + x_dst[dst[e]]`` as the message
of edge ``e``. The fused training operator adds the destination row inside its
gather, reduces the destination cotangent over the destination CSR view, and
carries the destination cotangent through second order for a force loss.
The Triton path gathers both endpoints in one rotate-mix launch. Both
implementations are compared with the eager reference evaluated on the
materialized edge operand.
"""

from __future__ import (
    annotations,
)

from types import (
    SimpleNamespace,
)

import numpy as np
import pytest
import torch

try:
    # Loads ``libdeepmd_op_pt.so``, which registers the hand-written operators.
    import deepmd.execution.runtime.cxx_op  # noqa: F401
except ImportError:
    pass

from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
    compact_degree_kernel_layout,
)
from deepmd.kernels.cuda.dpa4.so2_conv_train import (
    float64_available,
    op_available,
)
from deepmd.kernels.triton.sezm.so2_value_path import (
    SO2_VALUE_PATH_TRITON_AVAILABLE,
)
from deepmd.model.descriptor.dpa4_nn.so2 import (
    SO2Convolution,
)

from .conditioning import (
    assert_conditioned,
    deviations,
    grad_chain,
    median_deviations,
)
from .test_so2_value_train import (
    DRAW_SEEDS,
    LABEL_SMOOTHING,
    LEAF_NAMES,
    NORM_EPS,
    SOFTMAX_TAU,
    _pack_wigner_rows,
    _ValuePathCase,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or not SO2_VALUE_PATH_TRITON_AVAILABLE,
    reason="CUDA and Triton are required",
)

TWO_SOURCE_LEAVES = (*LEAF_NAMES, "x_dst")


class _TwoSourceCase(_ValuePathCase):
    """A value-path case whose message adds a destination operand.

    The destination operand and its endpoint are drawn after every draw of the
    one-sided case, so the shared operands coincide with that case's.
    """

    def __init__(self, *shape, n_node: int = 512, **kwargs) -> None:
        super().__init__(*shape, n_node=n_node, **kwargs)
        x = self.operands[0]
        self.dst = torch.randint(
            0, n_node, (self.n_edge,), device=self.device, dtype=torch.long
        )
        self.operands = (*self.operands, torch.randn_like(x))
        self.requires_grad = (*self.requires_grad, True)
        self.second_cotangents = (
            *self.second_cotangents,
            (len(LEAF_NAMES), torch.randn_like(x)),
        )
        order = torch.argsort(self.dst, dim=0, stable=True)
        counts = self.dst.new_zeros(n_node).scatter_add(
            0, self.dst, torch.ones_like(self.dst)
        )
        self.dst_csr = (
            order,
            torch.cat([counts.new_zeros(1), torch.cumsum(counts, 0)]),
        )

    @property
    def active_names(self) -> list[str]:
        return [
            name
            for name, active in zip(TWO_SOURCE_LEAVES, self.requires_grad, strict=True)
            if active
        ]

    def evaluate(
        self, *, fused: bool, dtype: torch.dtype, amp: bool, second: bool
    ) -> tuple[torch.Tensor, ...]:
        """Evaluate the two-source value path and its differentiated forms."""
        from deepmd.kernels.cuda.dpa4.so2_conv_train import (
            _value_train_op,
        )
        from deepmd.kernels.triton.sezm.so2_value_path import (
            _mixing_stack_op,
            _mixing_stack_reference,
            _rotate_mix_message,
            _rotate_mix_reference,
        )

        leaves = tuple(
            operand.to(dtype).clone().requires_grad_(active)
            for operand, active in zip(self.operands, self.requires_grad, strict=True)
        )
        targets = [leaf for leaf in leaves if leaf.requires_grad]
        inputs = tuple(leaf.to(torch.bfloat16) for leaf in leaves) if amp else leaves
        (x, wigner, kernel, basis, compete_w, compete_b, norm_scale, w0, w1, gw) = (
            inputs[:-1]
        )
        x_dst = inputs[-1]
        kernel_flat = kernel.flatten(1) if self.rank > 0 else kernel
        basis_flat = basis.reshape(-1) if self.rank > 0 else basis
        context = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if amp
            else torch.autocast("cuda", enabled=False)
        )
        with context:
            if fused and self.backend == "cuda":
                out, *_ = _value_train_op(
                    x,
                    self.src,
                    self.csr[0],
                    self.csr[1],
                    _pack_wigner_rows(wigner, self.lmax),
                    kernel_flat,
                    basis_flat,
                    compete_w if self.compete else None,
                    compete_b if self.compete else None,
                    norm_scale if (self.compete and self.norm) else None,
                    w0,
                    w1,
                    gw,
                    self.lmax,
                    self.n_focus,
                    self.rank,
                    self.compete,
                    SOFTMAX_TAU,
                    LABEL_SMOOTHING,
                    NORM_EPS,
                    x_dst,
                    self.dst,
                    *self.dst_csr,
                )
            else:
                if fused:
                    # Both endpoint gradients reduce over their own CSR views.
                    conv = SimpleNamespace(
                        lmax=self.lmax, n_focus=self.n_focus, two_source_message=True
                    )
                    edge_cache = SimpleNamespace(
                        src=self.src,
                        dst=self.dst,
                        D_full=wigner,
                        destination_message=x_dst,
                        csr_cache={"src": self.csr, "dst": self.dst_csr},
                    )
                    u0 = _rotate_mix_message(
                        conv, x, edge_cache, kernel_flat, basis_flat, self.rank
                    )
                    stack = _mixing_stack_op
                else:
                    # The definition: the summed edge operand under the identity
                    # edge index.
                    x_edge = x.index_select(0, self.src) + x_dst.index_select(
                        0, self.dst
                    )
                    u0 = _rotate_mix_reference(
                        x_edge,
                        torch.arange(self.n_edge, device=self.device),
                        wigner,
                        kernel_flat,
                        basis_flat,
                        self.lmax,
                        self.n_focus,
                        self.rank,
                    )
                    stack = _mixing_stack_reference
                    if self.parity:
                        zero = torch.zeros_like(w1)
                        w1 = torch.cat(
                            [
                                torch.cat([w1, zero], dim=-1),
                                torch.cat([zero, w1], dim=-1),
                            ],
                            dim=-2,
                        )
                out, *_ = stack(
                    u0,
                    self._competition(u0, compete_w, compete_b, norm_scale),
                    w0,
                    w1,
                    gw,
                    self.lmax,
                    self.focus_dim,
                    self.compete,
                )
        return grad_chain(
            out,
            targets,
            self.cotangent,
            self._second_targets(targets, leaves) if second else (),
        )


@requires_cuda
@pytest.mark.parametrize(
    ("lmax", "rank", "backend", "parity", "amp"),
    [
        (1, 1, "cuda", False, False),
        (1, 1, "triton", True, False),
        (2, 1, "cuda", True, True),
        (2, 1, "triton", False, False),
        (2, 2, "cuda", False, True),
        (2, 2, "triton", True, False),
        (3, 1, "cuda", True, False),
        (3, 1, "triton", False, False),
        (3, 2, "cuda", False, False),
        (3, 2, "triton", True, False),
    ],
)
def test_two_source_matches_eager_conditioning(
    lmax: int, rank: int, backend: str, parity: bool, amp: bool
) -> None:
    """Compare both endpoint gradients and the force-loss Hessian-vector product."""
    shape = (lmax, 1, 32, 2, rank, False, False)
    if backend == "cuda" and not op_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    if amp and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("Native CUDA bfloat16 is required")
    working = torch.bfloat16 if amp else torch.float32
    runs = []
    for seed in DRAW_SEEDS:
        case = _TwoSourceCase(
            *shape, seed=seed, n_node=256, n_edge=2048, parity=parity, backend=backend
        )
        common = {"dtype": torch.float32, "amp": amp, "second": True}
        runs.append(
            deviations(
                case.quantity_names(second=True),
                case.evaluate(fused=False, dtype=torch.float64, amp=False, second=True),
                case.evaluate(fused=False, **common),
                case.evaluate(fused=True, **common),
                factor=4.0,
                factor_overrides={"d2/d compete_b": 8.0},
                working_dtype=working,
                project=case.restrict,
            )
        )
    assert_conditioned(median_deviations(runs))


@requires_cuda
@pytest.mark.parametrize(
    ("lmax", "rank", "parity"), [(1, 1, False), (2, 1, True), (3, 2, True)]
)
def test_float64_agrees_with_eager_to_reduction_order(
    lmax: int, rank: int, parity: bool
) -> None:
    """In float64 the fused operator and the definition coincide.

    A dropped destination term, a destination cotangent reduced over the
    wrong endpoint, or a missing destination curvature survives the precision
    increase, whereas reduction order leaves only double rounding.
    """
    if not op_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    if not float64_available():
        pytest.skip("the build omits the float64 kernels (DEEPMD_ENABLE_DPA4_FP64)")
    shape = (lmax, 1, 32, 2, rank, False, False)
    for seed in DRAW_SEEDS:
        case = _TwoSourceCase(*shape, seed=seed, n_node=128, parity=parity)
        common = {"dtype": torch.float64, "amp": False, "second": True}
        reference = case.evaluate(fused=False, **common)
        fused = case.evaluate(fused=True, **common)
        for name, truth, got in zip(
            case.quantity_names(second=True), reference, fused, strict=True
        ):
            truth, got = case.restrict(name, truth), case.restrict(name, got)
            scale = truth.abs().max().clamp_min(1.0).item()
            error = (got - truth).abs().max().item() / scale
            assert error <= 1e-12, f"{name}: float64 disagreement {error:.3e}"


@requires_cuda
@pytest.mark.parametrize("amp", [False, True])
def test_endpoint_sum_matches_one_sided_operator(amp: bool) -> None:
    """Gathering two node tables matches their explicit sum through second order."""
    if not op_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    if amp and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("Native CUDA bfloat16 is required")
    shape = (2, 1, 32, 2, 1, False, False)
    options = {"seed": DRAW_SEEDS[0], "n_node": 29, "n_edge": 67, "parity": True}
    case = _TwoSourceCase(*shape, **options)
    one_sided = _ValuePathCase(*shape, **options)
    # Equal endpoint maps allow the sum to move before the gather. The
    # interleaved columns exercise non-unit strides on both indices.
    case.src, case.dst = torch.stack((case.src, case.src), dim=1).unbind(1)
    case.dst_csr = case.csr
    zero = torch.zeros_like(case.operands[-1])
    if amp:
        combined = case.operands[0].bfloat16() + case.operands[-1].bfloat16()
        one_sided.operands = (combined, *one_sided.operands[1:])
    else:
        case.operands = (*case.operands[:-1], zero)
    # The same input tangent enters the sum through the source alone.
    case.second_cotangents = (*case.second_cotangents[:-1], (len(LEAF_NAMES), zero))
    common = {"dtype": torch.float32, "amp": amp, "second": True}
    expected = dict(
        zip(
            one_sided.quantity_names(second=True),
            one_sided.evaluate(fused=True, **common),
            strict=True,
        )
    )
    observed = dict(
        zip(
            case.quantity_names(second=True),
            case.evaluate(fused=True, **common),
            strict=True,
        )
    )
    assert set(observed) - set(expected) == {"d/d x_dst", "d2/d x_dst"}
    for name, value in expected.items():
        torch.testing.assert_close(observed[name], value, atol=0.0, rtol=0.0, msg=name)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=requires_cuda)],
)
def test_two_source_projection_and_destination_operand(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """Standalone and preprojected convolutions use the same endpoint maps."""
    from dataclasses import (
        replace,
    )

    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
        EdgeCache,
    )
    from deepmd.dpmodel.descriptor.dpa4_nn.so2 import SO2Convolution as DPConvolution
    from deepmd.model.descriptor.dpa4_nn.block import (
        SeZMInteractionBlock,
    )

    from ...dpa4_fixtures import (
        jitter_zero_arrays,
    )

    triton_infer = "1" if device == "cuda" else "0"
    dtype = torch.float32 if device == "cuda" else torch.float64
    monkeypatch.setenv("DP_TRITON_INFER", triton_infer)
    monkeypatch.setenv("DP_TRITON_TRAIN", "0")
    monkeypatch.setenv("DP_CUDA_INFER", "0")
    monkeypatch.setenv("DP_CUDA_TRAIN", "0")
    monkeypatch.setenv("DP_CUTE_INFER", "0")
    monkeypatch.setenv("DP_CUTILE_INFER", "0")
    lmax, channels = 1, 32
    dim = (lmax + 1) ** 2
    n_node, n_edge = 3, 5
    precision = "float64" if dtype == torch.float64 else "float32"
    kwargs = {
        "lmax": lmax,
        "mmax": 1,
        "channels": channels,
        "n_focus": 1,
        "focus_dim": channels,
        "mixing_layers": 1,
        "n_atten_head": 0,
        "precision": precision,
        "seed": 7,
        "trainable": False,
    }

    def convolution(two_source: bool) -> SO2Convolution:
        data = DPConvolution(**kwargs, two_source_message=two_source).serialize()
        data = jitter_zero_arrays(data, np.random.default_rng(19))
        return SO2Convolution.deserialize(data).to(device).eval()

    single = convolution(False)
    dual = convolution(True)
    gen = torch.Generator(device=device).manual_seed(13)
    x = torch.randn(n_node, dim, channels, device=device, dtype=dtype, generator=gen)
    extra_dst = torch.randn(
        n_node, dim, channels, device=device, dtype=dtype, generator=gen
    )
    radial = torch.randn(
        n_edge, lmax + 1, channels, device=device, dtype=dtype, generator=gen
    )
    src = torch.tensor([0, 1, 2, 0, 2], device=device, dtype=torch.int64)
    dst = torch.tensor([1, 2, 0, 2, 1], device=device, dtype=torch.int64)
    wigner = (
        torch.eye(dim, device=device, dtype=dtype).expand(n_edge, dim, dim).contiguous()
    )
    cache_no_dst = EdgeCache(
        src=src,
        dst=dst,
        edge_type_feat=torch.zeros(n_edge, channels, device=device, dtype=dtype),
        edge_vec=torch.zeros(n_edge, 3, device=device, dtype=dtype),
        edge_len=torch.ones(n_edge, 1, device=device, dtype=dtype),
        edge_rbf=torch.zeros(n_edge, 1, device=device, dtype=dtype),
        edge_env=torch.ones(n_edge, 1, device=device, dtype=dtype),
        deg=torch.ones(n_node, device=device, dtype=dtype),
        inv_sqrt_deg=torch.ones(n_node, 1, 1, device=device, dtype=dtype),
        D_full=wigner,
        Dt_full=wigner,
    )
    cache_with_dst = replace(cache_no_dst, destination_message=extra_dst)

    features = x[:, :, None, :]
    out_plain = single(features, cache_no_dst, radial)
    out_extra = single(features, cache_with_dst, radial)
    assert out_plain.abs().max() > 1e-6
    torch.testing.assert_close(out_extra, out_plain, atol=0.0, rtol=0.0)

    with pytest.raises(ValueError, match="destination_message"):
        dual(features, cache_no_dst, radial)
    out_dual = dual(features, cache_with_dst, radial)
    out_dual_zero = dual(
        features,
        replace(cache_no_dst, destination_message=torch.zeros_like(extra_dst)),
        radial,
    )
    assert (out_dual - out_dual_zero).abs().max() > 1e-6

    # A standalone call derives both projections from the unprojected nodes.
    source = dual.pre_focus_mix(features)
    destination = dual.dst_focus_mix(features)[:, :, 0, :]
    expected = dual(
        source, replace(cache_no_dst, destination_message=destination), radial
    )
    restored = SO2Convolution.deserialize(dual.serialize()).to(device).eval()
    actual = restored(x, cache_no_dst, radial)
    assert cache_no_dst.destination_message is None
    assert actual.abs().max() > 1e-6
    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)

    # A block projects before the halo exchange and calls the convolution once.
    block = SeZMInteractionBlock(
        **kwargs, so2_pre_norm=False, ffn_activation_function="silu"
    )
    block.so2_conv = restored
    block.to(device).eval()
    updates: list[torch.Tensor] = []
    with restored.register_forward_hook(lambda _m, _args, out: updates.append(out)):
        block(features, cache_no_dst, radial)
    assert len(updates) == 1
    torch.testing.assert_close(updates[0], expected, atol=0.0, rtol=0.0)


def _rotate_mix_operands(
    lmax: int,
    c_wide: int,
    rank: int,
    seed: int,
    n_node: int = 96,
    n_edge: int = 640,
) -> dict:
    """Operands of one rotate-mix call with both endpoint views."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    dim = (lmax + 1) ** 2

    def draw(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return scale * torch.randn(
            *shape, device="cuda", dtype=torch.float64, generator=generator
        )

    src = torch.randint(0, n_node, (n_edge,), device="cuda", generator=generator)
    dst = torch.randint(0, n_node, (n_edge,), device="cuda", generator=generator)
    mask = torch.zeros(dim, dim, device="cuda", dtype=torch.float64)
    for degree in range(lmax + 1):
        lo, hi = degree * degree, (degree + 1) ** 2
        mask[lo:hi, lo:hi] = 1.0

    def csr(index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        order = torch.argsort(index, stable=True)
        counts = torch.bincount(index, minlength=n_node)
        return order, torch.cat([counts.new_zeros(1), torch.cumsum(counts, 0)])

    layout = compact_degree_kernel_layout(lmax, 1, rank)
    kernel = draw(n_edge, layout.projection_width, scale=0.3)
    basis = draw(layout.basis_count * c_wide)
    return {
        "x": draw(n_node, dim, c_wide),
        "x_dst": draw(n_node, dim, c_wide),
        "wigner": draw(n_edge, dim, dim) * mask,
        "kc": kernel,
        "cb": basis,
        "src": src,
        "dst": dst,
        "csr": (*csr(src), *csr(dst)),
        "mask": mask,
    }


def _rotate_mix_chain(
    ops: dict, *, fused: bool, dtype: torch.dtype, lmax: int, rank: int
) -> tuple[torch.Tensor, ...]:
    """Value, VJP and force-loss HVP of the two-source rotate-mix.

    The fused side is one ``so2_rotate_mix_dual`` call. The reference is the
    definition evaluated eagerly: the summed message ``x[src] + x_dst[dst]``,
    a dense Wigner product and the low-rank degree mixing, differentiated by
    autograd alone.
    """
    from deepmd.kernels.triton.sezm.so2_value_path import (
        _rotate_mix_dual_op,
        _rotate_mix_reference,
    )

    names = ("x", "x_dst", "wigner", "kc", "cb")
    leaves = [ops[name].to(dtype).clone().requires_grad_(True) for name in names]
    x, x_dst, wigner, kc, cb = leaves
    if fused:
        out = _rotate_mix_dual_op(
            x, x_dst, ops["src"], ops["dst"], *ops["csr"], wigner, kc, cb, lmax, 1, rank
        )
    else:
        message = x.index_select(0, ops["src"]) + x_dst.index_select(0, ops["dst"])
        edge = torch.arange(message.shape[0], device="cuda")
        out = _rotate_mix_reference(message, edge, wigner, kc, cb, lmax, 1, rank)
    generator = torch.Generator(device="cuda").manual_seed(5)
    cotangent = torch.randn(out.shape, device="cuda", generator=generator)
    first = torch.autograd.grad(
        (out * cotangent.to(dtype)).sum(), leaves, create_graph=True
    )
    # A force loss differentiates the node, Wigner and kernel gradients again;
    # the Wigner cotangent lives on the structural block diagonal the operator
    # reads.
    weights = [
        torch.randn(g.shape, device="cuda", generator=generator).to(dtype)
        for g in first[:4]
    ]
    weights[2] = weights[2] * ops["mask"].to(dtype)
    scalar = sum((g * w).sum() for g, w in zip(first[:4], weights, strict=True))
    second = torch.autograd.grad(scalar, leaves)
    return tuple(t.double() for t in (out, *first, *second))


# ``(lmax, C_wide, rank)``: width 32 at degrees one to three with both
# ranks, and a 64-wide rank-one key whose backward takes the edge-block
# kernel on the H20 table (width 32 takes the per-edge kernel).
ROTATE_MIX_KEYS = [(1, 32, 1), (2, 32, 2), (3, 32, 1), (3, 32, 2), (2, 64, 1)]


@requires_cuda
@pytest.mark.parametrize(("lmax", "c_wide", "rank"), ROTATE_MIX_KEYS)
def test_dual_rotate_mix_matches_the_definition_through_second_order(
    lmax: int, c_wide: int, rank: int
) -> None:
    """Output, VJP and HVP of the one-launch two-source rotate-mix."""
    ops = _rotate_mix_operands(lmax, c_wide, rank, seed=lmax * 100 + c_wide + rank)
    # An edge-major pair table gives both endpoint views a stride of two.
    ops["src"], ops["dst"] = torch.stack((ops["src"], ops["dst"]), dim=1).unbind(1)
    names = ["fwd"] + [
        f"{order}/d {leaf}"
        for order in ("d", "d2")
        for leaf in ("x", "x_dst", "wigner", "kc", "cb")
    ]
    gold = _rotate_mix_chain(
        ops, fused=False, dtype=torch.float64, lmax=lmax, rank=rank
    )
    eager = _rotate_mix_chain(
        ops, fused=False, dtype=torch.float32, lmax=lmax, rank=rank
    )
    fused = _rotate_mix_chain(
        ops, fused=True, dtype=torch.float32, lmax=lmax, rank=rank
    )
    mask = ops["mask"]

    def project(name: str, value: torch.Tensor) -> torch.Tensor:
        return value * mask if name.endswith("wigner") else value

    assert_conditioned(
        deviations(
            names,
            gold,
            eager,
            fused,
            factor=4.0,
            working_dtype=torch.float32,
            project=project,
        )
    )


@requires_cuda
def test_dual_rotate_mix_is_one_launch_per_direction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two-source message is gathered by one edge launch per direction.

    The forward launches the rotate-mix kernel once with the destination
    gather enabled, and the one-sided kernels never run. The backward
    launches one rotate-mix backward kernel with the gather enabled and two
    node reductions.
    """
    from deepmd.kernels.triton.sezm import so2_value_path as vp

    launches: list[tuple[str, bool | None]] = []
    original = vp.wrap_triton

    def recording(kernel):
        wrapped = original(kernel)

        class Probe:
            def __getitem__(self, grid):
                launch = wrapped[grid]

                def record(*args, **kwargs):
                    launches.append((kernel.fn.__name__, kwargs.get("HAS_DST")))
                    return launch(*args, **kwargs)

                return record

        return Probe()

    monkeypatch.setattr(vp, "wrap_triton", recording)
    for lmax, c_wide, rank in ((2, 32, 2), (2, 64, 1)):
        ops = _rotate_mix_operands(lmax, c_wide, rank, seed=3)
        x = ops["x"].float().requires_grad_(True)
        x_dst = ops["x_dst"].float().requires_grad_(True)
        wigner = ops["wigner"].float().requires_grad_(True)
        kc = ops["kc"].float().requires_grad_(True)
        cb = ops["cb"].float()
        conv = SimpleNamespace(lmax=lmax, n_focus=1, two_source_message=True)
        edge_cache = SimpleNamespace(
            src=ops["src"],
            dst=ops["dst"],
            D_full=wigner,
            destination_message=x_dst,
            csr_cache={"src": ops["csr"][:2], "dst": ops["csr"][2:]},
        )
        launches.clear()
        out = vp._rotate_mix_message(conv, x, edge_cache, kc, cb, rank)
        assert launches == [("_rotate_mix_fwd_kernel", True)]
        launches.clear()
        torch.autograd.grad(out.square().sum(), (x, x_dst, wigner, kc))
        rotate = [entry for entry in launches if entry[0].startswith("_rotate_mix")]
        # The win list decides, at every mixer rank the value path supports:
        # the edge-block kernel is reached wherever the swept table carries a
        # configuration.
        expected = (
            "_rotate_mix_bwd_block_kernel"
            if vp.rotate_mix_bwd_block_config(c_wide, lmax) is not None
            else "_rotate_mix_bwd_kernel"
        )
        names = [name for name, _ in launches]
        assert rotate == [(expected, True)]
        assert names.count("_segment_sum_kernel") == 2


@requires_cuda
def test_one_sided_rotate_mix_keeps_its_route() -> None:
    """The one-sided operator keeps its schema and matches the definition."""
    from deepmd.kernels.triton.sezm.so2_value_path import (
        _rotate_mix_op,
        _rotate_mix_reference,
    )

    schema = str(torch.ops.sezm_triton.so2_rotate_mix.default._schema)
    assert "x_dst" not in schema
    ops = _rotate_mix_operands(2, 32, 2, seed=11)
    fused = _rotate_mix_op(
        ops["x"].float(),
        ops["src"],
        *ops["csr"][:2],
        ops["wigner"].float(),
        ops["kc"].float(),
        ops["cb"].float(),
        2,
        1,
        2,
    )
    reference = _rotate_mix_reference(
        ops["x"], ops["src"], ops["wigner"], ops["kc"], ops["cb"], 2, 1, 2
    )
    torch.testing.assert_close(fused.double(), reference, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    ("ridge_scale", "depth", "expected"),
    [(0.14, 2, False), (0.14, 3, True), (0.27, 2, True), (1.0, 2, True)],
)
def test_degree_one_dispatch_by_device_ridge(
    monkeypatch: pytest.MonkeyPatch, ridge_scale: float, depth: int, expected: bool
) -> None:
    from deepmd.kernels.cuda.dpa4 import (
        so2_conv,
    )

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


def test_single_source_fake_omits_optional_destination() -> None:
    """A one-source training graph traces both adjoints without destination operands."""
    from deepmd.kernels.cuda.dpa4.so2_conv_train import (
        _value_train_bwd_op,
        _value_train_op,
    )

    x = torch.empty((3, 4, 32), device="meta")
    edge = torch.empty(7, device="meta", dtype=torch.int64)
    rowptr = edge.new_empty(4)
    radial = x.new_empty((7, 2, 32))
    basis = x.new_empty(1)
    runs = x.new_empty((7, 4))
    weight = x.new_empty((2, 1, 32, 32))
    gate = x.new_empty((1, 1, 32, 32))
    inputs = (
        x,
        edge,
        edge,
        rowptr,
        runs,
        radial,
        basis,
        None,
        None,
        None,
        weight,
        weight,
        gate,
    )
    config = (1, 1, 0, False, 1.0, 0.0, 0.0)
    output = _value_train_op(*inputs, *config)
    assert output[0].shape == (7, 1, 128)
    grad = _value_train_bwd_op(
        torch.empty_like(output[0]),
        *inputs,
        *output,
        None,
        None,
        None,
        *config,
        True,
        False,
    )
    assert grad[0].shape == x.shape
    assert grad[-1].numel() == 0


class TestWignerPacked:
    """Packed Wigner run layout, bridges, and value-path / CUDA operator parity."""

    @staticmethod
    def _dense_blocks(lmax: int, quat: torch.Tensor) -> torch.Tensor:
        from deepmd.model.descriptor.dpa4_nn.wignerd import (
            WignerDCalculator,
        )

        precision = "float64" if quat.dtype == torch.float64 else "float32"
        calculator = WignerDCalculator(lmax, precision=precision).to(quat.device)
        return calculator(quat)[0]

    @staticmethod
    def _exact_runs(dense: torch.Tensor, lmax: int) -> torch.Tensor:
        from deepmd.kernels.cuda.dpa4.wigner_tables import (
            reduced_rows,
        )

        pieces = []
        for row in reduced_rows(lmax):
            degree = int(row**0.5)
            base = degree * degree
            pieces.append(dense[:, row, base : base + 2 * degree + 1])
        return torch.cat(pieces, dim=1)

    @pytest.mark.parametrize(
        ("lmax", "n_edge"), [(0, 5), (1, 5), (2, 0), (4, 5), (6, 5)]
    )
    def test_packed_layout_and_bridges_round_trip(self, lmax: int, n_edge: int) -> None:
        from deepmd.kernels.triton.sezm.wigner_packed import (
            dense_to_packed,
            dense_transposed_to_packed,
            packed_to_dense,
            packed_to_dense_transposed,
            packed_width,
            structural_positions,
        )

        dim = (lmax + 1) ** 2
        assert packed_width(lmax) == 3 * dim - 2
        positions, transposed = structural_positions(lmax, torch.device("cpu"))
        dense = torch.randn(
            n_edge, dim, dim, generator=torch.Generator().manual_seed(lmax)
        )
        runs = dense_to_packed(dense, lmax)
        assert runs.shape == (n_edge, packed_width(lmax))
        assert torch.equal(packed_to_dense(runs, lmax).flatten(1)[:, positions], runs)
        assert torch.equal(
            packed_to_dense_transposed(runs, lmax).flatten(1)[:, transposed], runs
        )
        assert torch.equal(dense_to_packed(packed_to_dense(runs, lmax), lmax), runs)
        assert torch.equal(
            dense_transposed_to_packed(packed_to_dense_transposed(runs, lmax), lmax),
            runs,
        )

    @requires_cuda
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
        from deepmd.kernels.cuda.dpa4.so2_conv import (
            WignerRuns,
            runs_op_available,
        )
        from deepmd.kernels.triton.sezm.so2_value_path import (
            make_triton_value_path,
        )
        from deepmd.kernels.triton.sezm.wigner_packed import (
            dense_to_packed,
        )

        if not runs_op_available():
            pytest.skip("dpa4_wigner_runs operator is unavailable")
        lmax, channels = case[0], case[1]
        torch.manual_seed(11)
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

        def evaluate(packed: bool):
            cache = SimpleNamespace(
                src=src, dst=src, edge_quat=quat, csr_cache={}, D_to_m_cache={}
            )
            x_leaf = x.clone().requires_grad_(True)
            rad_leaf = radial.clone().requires_grad_(True)
            if packed:
                provider = WignerRuns(lmax)
                conv._inference_runs = provider
                cache.D_full = None
                wigner = provider.edge_runs(cache).requires_grad_(True)
                cache.csr_cache = {}
                conv._inference_runs = SimpleNamespace(edge_runs=lambda _c: wigner)
            else:
                conv._inference_runs = None
                cache.D_full = self._dense_blocks(lmax, quat).requires_grad_(True)
                wigner = cache.D_full
            out, _ = fused(x_leaf, cache, rad_leaf)
            return out, (x_leaf, rad_leaf, wigner)

        out_dense, leaves_dense = evaluate(False)
        out_packed, leaves_packed = evaluate(True)
        scale = max(out_dense.abs().max().item(), 1.0)
        torch.testing.assert_close(out_packed, out_dense, atol=5e-5 * scale, rtol=1e-4)
        seed = torch.randn_like(out_dense)
        grads_dense = torch.autograd.grad(out_dense, leaves_dense, seed)
        grads_packed = torch.autograd.grad(out_packed, leaves_packed, seed)
        for ref, obs in zip(grads_dense[:2], grads_packed[:2], strict=True):
            gscale = max(ref.abs().max().item(), 1.0)
            torch.testing.assert_close(obs, ref, atol=1e-4 * gscale, rtol=1e-4)
        expected = dense_to_packed(grads_dense[2], lmax)
        torch.testing.assert_close(
            grads_packed[2],
            expected,
            atol=1e-4 * max(expected.abs().max().item(), 1.0),
            rtol=1e-4,
        )

    @requires_cuda
    def test_cuda_wigner_runs_matches_dense_structural_entries(self) -> None:
        from deepmd.kernels.cuda.dpa4.so2_conv import (
            WignerRuns,
            runs_op_available,
        )

        if not runs_op_available():
            pytest.skip("dpa4_wigner_runs operator is unavailable")
        gen = torch.Generator(device="cuda").manual_seed(17)
        for lmax in range(1, 7):
            quat = torch.randn(64, 4, device="cuda", generator=gen)
            quat = quat / quat.norm(dim=-1, keepdim=True)
            cache = SimpleNamespace(edge_quat=quat, csr_cache={})
            observed = WignerRuns(lmax).edge_runs(cache)
            expected = self._exact_runs(self._dense_blocks(lmax, quat.double()), lmax)
            torch.testing.assert_close(
                observed.double(), expected, atol=2e-6, rtol=8e-6
            )
