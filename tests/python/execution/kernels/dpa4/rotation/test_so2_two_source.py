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

from deepmd.dpmodel.descriptor.dpa4.convolution.so2 import (
    SO2Convolution,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.layout import (
    compact_degree_kernel_size,
)
from deepmd.execution.kernels.device.nv.dpa4.cuda.so2_value import (
    op_available,
)
from deepmd.execution.kernels.dpa4.topology import (
    edge_csr,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
    is_nvidia,
)
from tests.python.execution.kernels.dpa4.rotation.so2 import (
    LEAF_NAMES,
    _block_diagonal_mask,
    _ValuePathCase,
)
from tests.python.execution.kernels.probes.conditioning import (
    DRAW_SEEDS,
    assert_conditioned,
    deviations,
)
from tests.support.pytest.targets import (
    DEVICES,
)

requires_triton = pytest.mark.usefixtures("triton_device")


pytestmark = pytest.mark.usefixtures("kernel_device")


@pytest.mark.cuda_ci
@pytest.mark.skipif(not is_nvidia(backend_device_type()), reason="Requires CUDA")
@pytest.mark.parametrize("amp", [False, True])
def test_endpoint_sum_matches_one_sided_operator(amp: bool) -> None:
    """Gathering two node tables matches their explicit sum through second order."""
    if not op_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    if amp and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("Native CUDA bfloat16 is required")
    shape = (2, 1, 32, 2, 1, False, False)
    options = {"seed": DRAW_SEEDS[0], "n_node": 29, "n_edge": 67, "parity": True}
    case = _ValuePathCase(*shape, two_source=True, **options)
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
    expected["d/d x_dst"] = expected["d/d x"]
    expected["d2/d x_dst"] = expected["d2/d x"]
    assert observed.keys() == expected.keys()
    for name, value in expected.items():
        torch.testing.assert_close(observed[name], value, atol=0.0, rtol=0.0, msg=name)


@pytest.mark.usefixtures("portable_baseline")
@pytest.mark.parametrize("device", DEVICES)
def test_two_source_projection_and_destination_operand(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, device: str
) -> None:
    """Standalone and preprojected convolutions use the same endpoint maps."""
    if device == "cuda":
        request.getfixturevalue("triton_device")
    from dataclasses import (
        replace,
    )

    from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
        EdgeCache,
    )
    from deepmd.dpmodel.descriptor.dpa4.convolution.so2 import (
        SO2Convolution as DPConvolution,
    )
    from deepmd.dpmodel.descriptor.dpa4.network.block import (
        SeZMInteractionBlock,
    )
    from tests.cases.model_inputs.dpa4 import (
        jitter_zero_arrays,
    )

    if device == "cuda":
        monkeypatch.setenv("DP_TRITON_INFER", "1")
    dtype = torch.float32 if device == "cuda" else torch.float64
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
    mask = _block_diagonal_mask(lmax, src.device)
    width = compact_degree_kernel_size(lmax, 1) * rank
    kernel = draw(n_edge, width, scale=0.3)
    basis = draw(rank * c_wide)
    return {
        "x": draw(n_node, dim, c_wide),
        "x_dst": draw(n_node, dim, c_wide),
        "wigner": draw(n_edge, dim, dim) * mask,
        "kc": kernel,
        "cb": basis,
        "src": src,
        "dst": dst,
        "csr": (*edge_csr(src, n_node), *edge_csr(dst, n_node)),
        "mask": mask,
    }


def _rotate_mix_chain(
    ops: dict, *, fused: bool, dtype: torch.dtype, lmax: int, rank: int
) -> tuple[torch.Tensor, ...]:
    """Value, VJP and force-loss HVP of the two-source rotate-mix.

    The fused side is one ``so2_rotate_mix`` call. The reference is the
    definition evaluated eagerly: the summed message ``x[src] + x_dst[dst]``,
    a dense Wigner product and the low-rank degree mixing, differentiated by
    autograd alone.
    """
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_rotate_mix import (
        _rotate_mix_op,
        _rotate_mix_reference,
    )

    names = ("x", "x_dst", "wigner", "kc", "cb")
    leaves = [ops[name].to(dtype).clone().requires_grad_(True) for name in names]
    x, x_dst, wigner, kc, cb = leaves
    if fused:
        out = _rotate_mix_op(
            x,
            ops["src"],
            *ops["csr"][:2],
            wigner,
            kc,
            cb,
            lmax,
            1,
            rank,
            x_dst,
            ops["dst"],
            *ops["csr"][2:],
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
    # Pass the strided coefficient cotangent directly to the second backward.
    weights[3] = torch.stack((weights[3], -weights[3]), -1)[..., 0]
    second = torch.autograd.grad(first[:4], leaves, weights)
    return tuple(t.double() for t in (out, *first, *second))


# ``(lmax, C_wide, rank)``: width 32 at degrees one to three with both
# ranks, and a 64-wide rank-one key whose backward takes the edge-block
# kernel on the H20 table (width 32 takes the per-edge kernel).
ROTATE_MIX_KEYS = [(1, 32, 1), (3, 32, 2), (2, 64, 1)]


@pytest.mark.cuda_ci
@requires_triton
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


@pytest.mark.parametrize(
    ("device", "block"),
    [
        pytest.param("cpu", None, marks=pytest.mark.cpu_ci),
        pytest.param("cuda", None, marks=pytest.mark.cuda_ci),
        pytest.param("cuda", (4, 2, 1), marks=pytest.mark.cuda_ci),
    ],
)
def test_rotate_mix_basis_cancellation(
    device: str, block: tuple[int, int, int] | None, request: pytest.FixtureRequest
) -> None:
    """A small representable residual survives endpoint and second-order sums."""
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_rotate_mix import (
        _rotate_mix_op,
    )
    from deepmd.execution.kernels.device.nv.launch.triton_configs import (
        _TABLES,
    )

    if device == "cuda":
        request.getfixturevalue("triton_device")
        request.getfixturevalue("native_bf16")

    # Only the scalar degree contributes. A BF16 sum rounds 1 + 2**-9 to 1.
    small = 2.0**-9
    x = torch.zeros(2, 4, 128, device=device, dtype=torch.bfloat16)
    x[0, 0], x[1, 0] = 1, -1
    destination = torch.zeros_like(x)
    destination[0, 0] = small
    edge = torch.arange(2, device=device)
    csr = edge_csr(edge, 2)
    wigner = torch.eye(4, device=device, dtype=x.dtype).repeat(2, 1, 1)
    kernel = x.new_zeros(2, 5)
    kernel[:, 0] = 1
    basis = x.new_ones(128, requires_grad=True)
    leaves = (x.requires_grad_(), wigner.requires_grad_(), kernel.requires_grad_())

    with (
        _TABLES.trial("rotate_mix_bwd_block", (128, 1), x.device) as install,
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=device == "cpu"),
    ):
        install(block)
        out = _rotate_mix_op(
            x, edge, *csr, wigner, kernel, basis, 1, 1, 1, destination, edge, *csr
        )
        first = torch.autograd.grad(out.sum(), (*leaves, basis), create_graph=True)
        # The three substitutions contribute 1, 2**-9 and -1, respectively.
        hx, hw, hk = (torch.zeros_like(v) for v in leaves)
        hx[0, 0], hw[1, 0, 0], hk[1, 0] = 1, -small, 1
        (second,) = torch.autograd.grad(first[:3], basis, (hx, hw, hk))
    expected = torch.full_like(basis, small)
    torch.testing.assert_close(first[3], expected, atol=0, rtol=0)
    torch.testing.assert_close(second, expected, atol=0, rtol=0)


@pytest.mark.cuda_ci
@requires_triton
def test_dual_rotate_mix_is_one_launch_per_direction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two-source message is gathered by one edge launch per direction.

    The forward launches the rotate-mix kernel once with the destination
    gather enabled, and the one-sided kernels never run. The backward
    launches one rotate-mix backward kernel with the gather enabled and two
    node reductions.
    """
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing import (
        so2_rotate_mix as vp,
    )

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
            if vp.rotate_mix_bwd_block_config(c_wide, lmax, rank) is not None
            else "_rotate_mix_bwd_kernel"
        )
        names = [name for name, _ in launches]
        assert rotate == [(expected, True)]
        assert names.count("_segment_sum_kernel") == 2


@pytest.mark.cuda_ci
@requires_triton
@pytest.mark.usefixtures("native_bf16")
@pytest.mark.parametrize("block", [False, True])
def test_repeated_source_rotation_gradient(block: bool) -> None:
    """Identity rotations preserve the edge count in both derivative orders."""
    from deepmd.execution.kernels.device.nv.dpa4.triton.rotation.so2_rotation import (
        rotate_to_local_block,
        rotate_to_local_dense,
    )

    edges = 512
    x = torch.ones(1, 4, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    src = torch.zeros(edges, device=x.device, dtype=torch.long)
    rotation = torch.eye(4, device=x.device, dtype=x.dtype).repeat(edges, 1, 1)
    rotation.requires_grad_()
    if block:
        out = rotate_to_local_block(x, src, rotation, 1)
    else:
        rows = torch.arange(4, device=x.device)
        out = rotate_to_local_dense(x, src, rotation, rows, 4)
    first, matrix_grad = torch.autograd.grad(
        out.sum(), (x, rotation), create_graph=True
    )
    (second,) = torch.autograd.grad(matrix_grad, x, rotation.detach())
    expected = torch.full_like(x, edges)
    torch.testing.assert_close(first, expected, atol=0, rtol=0)
    torch.testing.assert_close(second, expected, atol=0, rtol=0)


@pytest.mark.cuda_ci
@requires_triton
def test_one_sided_rotate_mix_repeated_sources() -> None:
    """Repeated sources contribute to one node through both derivative orders."""
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_rotate_mix import (
        _rotate_mix_op,
        _rotate_mix_reference,
    )

    ops = _rotate_mix_operands(2, 32, 2, seed=11, n_node=4, n_edge=13)
    x = ops["x"].float().requires_grad_()
    kc = ops["kc"].float().requires_grad_()
    args = ops["wigner"].float(), kc, ops["cb"].float(), 2, 1, 2
    fused = _rotate_mix_op(x, ops["src"], *ops["csr"][:2], *args)
    reference = _rotate_mix_reference(x, ops["src"], *args)
    results = []
    for value in (fused, reference):
        first = torch.autograd.grad(value.square().sum(), (x, kc), create_graph=True)
        second = torch.autograd.grad(first[1].sum(), x)
        results.append((value, *first, *second))
    torch.testing.assert_close(*results, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_radial_mix_basis_cancellation(
    device: str, request: pytest.FixtureRequest
) -> None:
    """Channel gradients retain residuals of both the degree sum and the product."""
    if device == "cuda":
        request.getfixturevalue("triton_device")
        request.getfixturevalue("native_bf16")
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.radial_mix import (
        radial_mix_block,
    )

    # The two edges contribute (1 + 2**-9) - 1 in one channel and
    # (1 + 2**-7)**2 - (1 + 2**-6) in the other. Both residuals are exact.
    kernel = torch.zeros((2, 5, 1), device=device, dtype=torch.bfloat16)
    kernel[:, 0] = 1
    kernel[0, 1] = 2.0**-9
    x = kernel.new_zeros((2, 4, 2))
    x[:, 0] = 1
    x[0, 0, 1] += 2.0**-7
    g = torch.zeros_like(x)
    g[0, 0, 0], g[0, 1, 0], g[1, 0, 0] = 1, 1, -1
    g[0, 0, 1], g[1, 0, 1] = 1 + 2.0**-7, -1 - 2.0**-6
    basis = kernel.new_ones((1, 2), requires_grad=True)
    with torch.autocast(device, dtype=torch.bfloat16):
        out = radial_mix_block(kernel.requires_grad_(), x.requires_grad_(), basis, 1)
        dk, dx, first = torch.autograd.grad(
            out, (kernel, x, basis), g, create_graph=True
        )
        # Differentiating in either input's own direction reproduces the
        # basis gradient by trilinearity.
        (second,) = torch.autograd.grad((dk, dx), basis, (kernel.detach(), x.detach()))
    expected = basis.new_tensor([[2.0**-9, 2.0**-14]])
    torch.testing.assert_close(first, expected, atol=0, rtol=0)
    torch.testing.assert_close(second, 2 * expected, atol=0, rtol=0)


@pytest.mark.cuda_ci
@requires_triton
def test_radial_mix_strided_adjoint() -> None:
    """Adjoints read a transposed cotangent with its own storage strides."""
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.radial_mix import (
        radial_mix_block,
        radial_mix_reference,
    )

    gen = torch.Generator(device="cuda").manual_seed(11)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda", generator=gen, requires_grad=True)

    kernel = sample(2, 2, 5).mT
    x = sample(2, 32, 4).mT
    basis = sample(2, 32)
    cotangent = sample(2, 32, 4).mT
    results = []
    for operation in (radial_mix_reference, radial_mix_block):
        value = operation(kernel, x, basis, 1)
        first = torch.autograd.grad(
            value, (kernel, x, basis), cotangent, create_graph=True
        )
        second = torch.autograd.grad(
            first[0].sum() + first[1].sum(), (kernel, x, basis, cotangent)
        )
        results.append((value, *first, *second))
    torch.testing.assert_close(*results, atol=2e-5, rtol=2e-5)


@pytest.mark.cuda_ci
@pytest.mark.skipif(not op_available(), reason="Requires the SO(2) train operators")
def test_single_source_fake_omits_optional_destination() -> None:
    """A one-source training graph traces both adjoints without destination operands."""
    from deepmd.execution.kernels.device.nv.dpa4.cuda.so2_value import (
        _value_train_op,
    )

    def evaluate(device: str, keep_state: bool) -> tuple[torch.Tensor, ...]:
        x = torch.zeros((3, 4, 32), device=device, dtype=torch.bfloat16)
        edge = torch.tensor([1, 2, 0, 2, 2, 0, 1], device=device)
        order, rowptr = edge_csr(edge, 3)
        radial = x.new_zeros((7, 2, 32))
        basis = x.new_empty(1)
        runs = x.new_zeros((7, 10))
        weight = x.new_zeros((2, 1, 64, 64))
        gate = x.new_zeros((1, 1, 32, 32))
        inputs = (
            x,
            edge,
            order,
            rowptr,
            runs,
            radial,
            basis,
            x.new_zeros(32, 1),
            x.new_zeros(1),
            x.new_ones(1, 32),
            weight,
            weight,
            gate,
        )
        config = (1, 1, 0, False, 1.0, 0.0, 0.0)
        output = _value_train_op(*inputs, *config)
        assert output[0].shape == (7, 1, 128)
        upstream = torch.zeros_like(output[0], requires_grad=keep_state)
        grad = torch.ops.deepmd.sezm_so2_value_bwd(
            upstream,
            *inputs,
            output[4],
            *output[1:4],
            None,
            None,
            None,
            *config,
            keep_state,
            keep_state,
        )
        assert grad[0].shape == x.shape
        assert grad[-1].numel() == 0
        adjoint = torch.autograd.grad(grad[0].sum(), upstream) if keep_state else ()
        # An inactive competition head has no parameter derivatives even
        # when its tensors accompany the ordinary mixing weights.
        assert all(grad[i].numel() == 0 for i in (4, 5, 14))
        if keep_state:
            second = torch.ops.deepmd.sezm_so2_value_bwd2(
                x,
                None,
                None,
                upstream,
                *inputs,
                output[4],
                output[1],
                output[3],
                *grad[9:14],
                *config,
            )
            assert all(second[i].numel() == 0 for i in (5, 6, 7))
        return (*output, *grad, *adjoint)

    for keep in (False, True):
        fake = evaluate("meta", keep)
        if is_nvidia(backend_device_type()) and torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            with torch.autocast("cuda", torch.bfloat16):
                actual = evaluate("cuda", keep)
            for meta, real in zip(fake, actual, strict=True):
                assert meta.shape == real.shape
                assert meta.dtype == real.dtype
                assert meta.stride() == real.stride()
