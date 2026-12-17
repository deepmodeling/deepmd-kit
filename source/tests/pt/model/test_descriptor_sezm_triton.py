# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the opt-in Triton inference kernels of the SeZM descriptor
(enabled via the ``DP_TRITON_INFER`` level, see
:func:`deepmd.pt_expt.kernels.utils.triton_infer_level`): the
block-diagonal SO(2)/Wigner rotation, the fused dynamic radial degree mixer,
the fused value path with its table-routed edge-block backwards, and the
level-3 fp16x3 mixing stack.

For the rotation kernels two properties are checked against the eager PyTorch
reference:

1. Numerical correctness of ``rotate_to_local`` / ``rotate_back`` (forward and
   backward) across ``lmax`` 2-5 with ``mmax == 1`` -- the only layout the block
   kernels accept. The Wigner-D is block-diagonal by ``l``, so the kernel touches
   only the structural non-zeros; the gradient w.r.t. the Wigner therefore matches
   the reference on the block entries (the off-block reference gradient is
   structurally discarded by the model, which builds the Wigner with zero
   off-block entries).
2. ``make_fx(tracing_mode="symbolic")`` composability: the traced graph contains
   both the rotation forward and the autograd graph used by inference forces.
   This mirrors the SeZM inference path, which traces with ``make_fx`` before
   lowering the resulting graph through AOTAutograd's forward-only compiler.
"""

import contextlib
import math
import typing
import unittest
from unittest import (
    mock,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.pt.model.descriptor.sezm_nn.indexing import (
    build_m_major_index,
    get_so3_dim_of_lmax,
)
from deepmd.pt.model.descriptor.sezm_nn.so2 import (
    DynamicRadialDegreeMixer,
)
from deepmd.pt_expt.kernels.triton.sezm import (
    TRITON_AVAILABLE,
)
from deepmd.pt_expt.kernels.triton.sezm.radial_mix import (
    radial_mix_block,
    radial_mix_reference,
)
from deepmd.pt_expt.kernels.triton.sezm.so2_rotation import (
    rotate_back_block,
    rotate_back_block_so2,
    rotate_back_dense,
    rotate_back_reference,
    rotate_to_local_block,
    rotate_to_local_dense,
    rotate_to_local_reference,
)

_CUDA = torch.cuda.is_available()

# All SeZM Triton kernels ship together (every per-module availability flag
# reduces to "the triton package imports"), so one gate covers every
# GPU-kernel test class.  Dispatch- and parsing-only classes stay ungated.
_GPU_KERNELS = unittest.skipUnless(
    _CUDA and TRITON_AVAILABLE,
    "CUDA and Triton are required for the SeZM GPU kernels",
)


def _block_diagonal_wigner(n_edge, lmax, device, dtype, generator):
    """Random Wigner-D that is block-diagonal by ``l`` (block ``l`` occupies
    rows/cols ``[l**2 : (l+1)**2]``); off-block entries are exactly zero.
    """
    dim = get_so3_dim_of_lmax(lmax)
    wigner = torch.zeros(n_edge, dim, dim, device=device, dtype=dtype)
    for ll in range(lmax + 1):
        start, end = ll * ll, (ll + 1) ** 2
        wigner[:, start:end, start:end] = torch.randn(
            n_edge,
            end - start,
            end - start,
            device=device,
            dtype=dtype,
            generator=generator,
        )
    return wigner


def _pack_wigner_dt(wigner_dt, lmax):
    """Pack the three structural transpose columns consumed by mmax=1."""
    dim = get_so3_dim_of_lmax(lmax)
    m0, mm, mp = [], [], []
    for ll in range(lmax + 1):
        start, end = ll * ll, (ll + 1) ** 2
        row0 = start + ll
        m0.append(wigner_dt[:, start:end, row0])
        if ll >= 1:
            mm.append(wigner_dt[:, start:end, row0 - 1])
            mp.append(wigner_dt[:, start:end, row0 + 1])
    runs = torch.cat(m0 + mm + mp, dim=1)
    assert runs.shape[1] == 3 * dim - 2
    return runs


def _unpack_wigner_dt(runs, lmax):
    """Expand packed mmax=1 structural entries into dense transpose blocks."""
    dim = get_so3_dim_of_lmax(lmax)
    wigner_dt = runs.new_zeros(runs.shape[0], dim, dim)
    for ll in range(lmax + 1):
        start, end = ll * ll, (ll + 1) ** 2
        row0 = start + ll
        wigner_dt[:, start:end, row0] = runs[:, start:end]
        if ll >= 1:
            wigner_dt[:, start:end, row0 - 1] = runs[:, dim + start - 1 : dim + end - 1]
            wigner_dt[:, start:end, row0 + 1] = runs[
                :, 2 * dim + start - 2 : 2 * dim + end - 2
            ]
    return wigner_dt


def _block_mask(lmax, device):
    dim = get_so3_dim_of_lmax(lmax)
    mask = torch.zeros(dim, dim, dtype=torch.bool, device=device)
    for ll in range(lmax + 1):
        start, end = ll * ll, (ll + 1) ** 2
        mask[start:end, start:end] = True
    return mask


class TestSeZMTritonRotationDispatch(unittest.TestCase):
    def test_noncanonical_same_length_uses_dense_reference(self):
        device = torch.device("cpu")
        dtype = torch.float32
        lmax = 3
        dim = get_so3_dim_of_lmax(lmax)
        canonical = build_m_major_index(lmax, 1, device=device)
        coeff_index = torch.roll(canonical, shifts=1)
        x = torch.randn(4, dim, 3, device=device, dtype=dtype)
        src = torch.tensor([0, 2, 1, 3, 0], dtype=torch.long, device=device)
        wigner = torch.randn(src.numel(), dim, dim, device=device, dtype=dtype)
        x_local = torch.randn(
            src.numel(), coeff_index.numel(), 3, device=device, dtype=dtype
        )

        torch.testing.assert_close(
            rotate_to_local_dense(x, src, wigner, coeff_index, dim),
            rotate_to_local_reference(x, src, wigner, coeff_index, dim),
        )
        torch.testing.assert_close(
            rotate_back_dense(x_local, wigner, coeff_index, dim),
            rotate_back_reference(x_local, wigner, coeff_index, dim),
        )

    def test_symbolic_trace_noncanonical_same_length_uses_dense_op(self):
        device = torch.device("cpu")
        dtype = torch.float32
        lmax = 3
        dim = get_so3_dim_of_lmax(lmax)
        canonical = build_m_major_index(lmax, 1, device=device)
        coeff_index = torch.roll(canonical, shifts=1)
        x = torch.randn(4, dim, 3, device=device, dtype=dtype)
        src = torch.tensor([0, 2, 1, 3, 0], dtype=torch.long, device=device)
        wigner = torch.randn(src.numel(), dim, dim, device=device, dtype=dtype)

        def fn(x, src, wigner, coeff_index):
            return rotate_to_local_dense(x, src, wigner, coeff_index, dim)

        graph_module = make_fx(
            fn,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )(x, src, wigner, coeff_index)
        graph_code = graph_module.code
        self.assertIn("sezm_triton.rotate_to_local.default", graph_code)
        self.assertNotIn("sezm_triton.rotate_to_local_block.default", graph_code)


@_GPU_KERNELS
class TestSeZMTritonRotation(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda")
        self.dtype = torch.float32
        self.n_node, self.n_edge, self.channels = 64, 2000, 16
        self.tol = {"rtol": 2e-4, "atol": 2e-4}

    def _inputs(self, lmax, seed):
        gen = torch.Generator(device=self.device).manual_seed(seed)
        dim = get_so3_dim_of_lmax(lmax)
        coeff_index = build_m_major_index(lmax, 1, device=self.device)
        x = torch.randn(
            self.n_node,
            dim,
            self.channels,
            device=self.device,
            dtype=self.dtype,
            generator=gen,
        )
        src = torch.randint(
            0, self.n_node, (self.n_edge,), device=self.device, generator=gen
        )
        wigner = _block_diagonal_wigner(self.n_edge, lmax, self.device, self.dtype, gen)
        return x, src, wigner, coeff_index, dim

    def _local_inputs(self, lmax, seed):
        _, _, wigner, coeff_index, dim = self._inputs(lmax, seed=seed)
        gen = torch.Generator(device=self.device).manual_seed(100 + seed)
        x_local = torch.randn(
            self.n_edge,
            int(coeff_index.numel()),
            self.channels,
            device=self.device,
            dtype=self.dtype,
            generator=gen,
        )
        return x_local, wigner, coeff_index, dim

    def _assert_to_local_matches_reference(self, x0, src, w0, coeff_index, dim):
        lmax = math.isqrt(int(dim)) - 1
        mask = _block_mask(lmax, self.device)

        xa = x0.clone().requires_grad_(True)
        wa = w0.clone().requires_grad_(True)
        out = rotate_to_local_block(xa, src, wa, lmax)
        xr = x0.clone().requires_grad_(True)
        wr = w0.clone().requires_grad_(True)
        ref = rotate_to_local_reference(xr, src, wr, coeff_index, dim)

        torch.testing.assert_close(out, ref, **self.tol)

        grad_out = torch.randn_like(ref)
        gxa, gwa = torch.autograd.grad(out, [xa, wa], grad_out, retain_graph=True)
        gxr, gwr = torch.autograd.grad(ref, [xr, wr], grad_out)
        torch.testing.assert_close(gxa, gxr, **self.tol)
        torch.testing.assert_close(gwa[:, mask], gwr[:, mask], **self.tol)
        self.assertEqual(float(gwa[:, ~mask].abs().max()), 0.0)

    def _assert_back_matches_reference(self, xl0, w0, coeff_index, dim):
        lmax = math.isqrt(int(dim)) - 1
        mask = _block_mask(lmax, self.device)

        xa = xl0.clone().requires_grad_(True)
        wa = w0.clone().requires_grad_(True)
        out = rotate_back_block(xa, wa, lmax)
        xr = xl0.clone().requires_grad_(True)
        wr = w0.clone().requires_grad_(True)
        ref = rotate_back_reference(xr, wr, coeff_index, dim)

        torch.testing.assert_close(out, ref, **self.tol)

        grad_out = torch.randn_like(ref)
        gxa, gwa = torch.autograd.grad(out, [xa, wa], grad_out, retain_graph=True)
        gxr, gwr = torch.autograd.grad(ref, [xr, wr], grad_out)
        torch.testing.assert_close(gxa, gxr, **self.tol)
        torch.testing.assert_close(gwa[:, mask], gwr[:, mask], **self.tol)
        self.assertEqual(float(gwa[:, ~mask].abs().max()), 0.0)

    def test_eager_rotate_to_local_forward_backward_matches_reference(self):
        for lmax in (2, 3, 4, 5):
            with self.subTest(lmax=lmax):
                x0, src, w0, coeff_index, dim = self._inputs(lmax, seed=lmax)
                self._assert_to_local_matches_reference(x0, src, w0, coeff_index, dim)

    def test_eager_rotate_back_forward_backward_matches_reference(self):
        for lmax in (2, 3, 4, 5):
            with self.subTest(lmax=lmax):
                xl0, w0, coeff_index, dim = self._local_inputs(lmax, seed=lmax)
                self._assert_back_matches_reference(xl0, w0, coeff_index, dim)

    def test_rotate_back_so2_matches_block_on_focus_layout(self):
        """The layout-aware rotate_back reads the per-focus layout (E, F, D_m, Cf)
        directly and reproduces the standard block kernel on the transposed
        (E, D_m, F * Cf) input, forward and backward (including grad_wigner on the
        block entries). This is the in-place transpose the SeZM SO(2) pipeline
        avoids materializing.
        """
        n_focus, focus_dim = 2, 8
        for lmax in (2, 3, 4, 5):
            with self.subTest(lmax=lmax):
                gen = torch.Generator(device=self.device).manual_seed(lmax)
                reduced = 3 * lmax + 1
                mask = _block_mask(lmax, self.device)
                x4 = torch.randn(
                    self.n_edge,
                    n_focus,
                    reduced,
                    focus_dim,
                    device=self.device,
                    dtype=self.dtype,
                    generator=gen,
                )
                w0 = _block_diagonal_wigner(
                    self.n_edge, lmax, self.device, self.dtype, gen
                )

                xa = x4.clone().requires_grad_(True)
                wa = w0.clone().requires_grad_(True)
                out = rotate_back_block_so2(xa, wa, lmax)

                x_std = x4.transpose(1, 2).reshape(
                    self.n_edge, reduced, n_focus * focus_dim
                )
                xr = x_std.clone().requires_grad_(True)
                wr = w0.clone().requires_grad_(True)
                ref = rotate_back_block(xr, wr, lmax)
                torch.testing.assert_close(out, ref, **self.tol)

                grad_out = torch.randn_like(ref)
                gxa, gwa = torch.autograd.grad(
                    out, [xa, wa], grad_out, retain_graph=True
                )
                gxr, gwr = torch.autograd.grad(ref, [xr, wr], grad_out)
                gxa_std = gxa.transpose(1, 2).reshape(
                    self.n_edge, reduced, n_focus * focus_dim
                )
                torch.testing.assert_close(gxa_std, gxr, **self.tol)
                torch.testing.assert_close(gwa[:, mask], gwr[:, mask], **self.tol)

    def test_symbolic_make_fx_rotate_to_local_forward_backward_matches_eager(self):
        """Symbolic FX captures rotate_to_local forward and autograd graph."""
        lmax = 3
        x0, src, w0, coeff_index, dim = self._inputs(lmax, seed=7)
        mask = _block_mask(lmax, self.device)
        grad_seed = torch.randn(
            self.n_edge,
            int(coeff_index.numel()),
            self.channels,
            device=self.device,
            dtype=self.dtype,
        )

        def forward_and_grad(x, wigner):
            x_req = x.detach().requires_grad_(True)
            w_req = wigner.detach().requires_grad_(True)
            out = rotate_to_local_block(x_req, src, w_req, lmax)
            grad_x, grad_wigner = torch.autograd.grad(
                out,
                (x_req, w_req),
                grad_seed,
            )
            return out, grad_x, grad_wigner

        out_eager, grad_x_eager, grad_w_eager = forward_and_grad(x0, w0)

        traced = make_fx(
            forward_and_grad,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )(x0, w0)
        out_traced, grad_x_traced, grad_w_traced = traced(x0, w0)

        torch.testing.assert_close(out_traced, out_eager, **self.tol)
        torch.testing.assert_close(grad_x_traced, grad_x_eager, **self.tol)
        torch.testing.assert_close(
            grad_w_traced[:, mask],
            grad_w_eager[:, mask],
            **self.tol,
        )
        self.assertGreater(float(grad_w_eager[:, mask].abs().max()), 0.0)
        self.assertEqual(float(grad_w_traced[:, ~mask].abs().max()), 0.0)

    def test_symbolic_make_fx_rotate_back_forward_backward_matches_eager(self):
        """Symbolic FX captures rotate_back forward and autograd graph."""
        lmax = 3
        xl0, w0, coeff_index, dim = self._local_inputs(lmax, seed=7)
        mask = _block_mask(lmax, self.device)
        grad_seed = torch.randn(
            self.n_edge,
            dim,
            self.channels,
            device=self.device,
            dtype=self.dtype,
        )

        def forward_and_grad(x_local, wigner):
            x_req = x_local.detach().requires_grad_(True)
            w_req = wigner.detach().requires_grad_(True)
            out = rotate_back_block(x_req, w_req, lmax)
            grad_x, grad_wigner = torch.autograd.grad(
                out,
                (x_req, w_req),
                grad_seed,
            )
            return out, grad_x, grad_wigner

        out_eager, grad_x_eager, grad_w_eager = forward_and_grad(xl0, w0)

        traced = make_fx(
            forward_and_grad,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )(xl0, w0)
        out_traced, grad_x_traced, grad_w_traced = traced(xl0, w0)

        torch.testing.assert_close(out_traced, out_eager, **self.tol)
        torch.testing.assert_close(grad_x_traced, grad_x_eager, **self.tol)
        torch.testing.assert_close(
            grad_w_traced[:, mask],
            grad_w_eager[:, mask],
            **self.tol,
        )
        self.assertGreater(float(grad_w_eager[:, mask].abs().max()), 0.0)
        self.assertEqual(float(grad_w_traced[:, ~mask].abs().max()), 0.0)

    def _check_make_fx_force(self, forward_and_grad, eager_args):
        """Trace ``forward_and_grad`` (forward + ``autograd.grad``) under symbolic
        ``make_fx`` and assert the traced graph reproduces the eager result.

        Returns the eager ``(out, grad_x, grad_wigner)`` triple for further checks.
        """
        eager = forward_and_grad(*eager_args)
        traced = make_fx(
            forward_and_grad,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )(*eager_args)
        for got, want in zip(traced(*eager_args), eager, strict=True):
            torch.testing.assert_close(got, want, **self.tol)
        return eager

    def test_symbolic_make_fx_rotate_to_local_dense_matches_eager_and_reference(self):
        """Dense op composes with symbolic make_fx + autograd and matches the eager
        reference on a full (non-block) Wigner-D, honoring ``coeff_index``.
        """
        lmax = 3
        _, src, _, coeff_index, dim = self._inputs(lmax, seed=11)
        gen = torch.Generator(device=self.device).manual_seed(11)
        x0 = torch.randn(
            self.n_node,
            dim,
            self.channels,
            device=self.device,
            dtype=self.dtype,
            generator=gen,
        )
        w0 = torch.randn(
            self.n_edge, dim, dim, device=self.device, dtype=self.dtype, generator=gen
        )
        grad_seed = torch.randn(
            self.n_edge,
            int(coeff_index.numel()),
            self.channels,
            device=self.device,
            dtype=self.dtype,
        )

        def forward_and_grad(x, wigner):
            x_req = x.detach().requires_grad_(True)
            w_req = wigner.detach().requires_grad_(True)
            out = rotate_to_local_dense(x_req, src, w_req, coeff_index, dim)
            grad_x, grad_wigner = torch.autograd.grad(out, (x_req, w_req), grad_seed)
            return out, grad_x, grad_wigner

        out_eager, grad_x_eager, grad_w_eager = self._check_make_fx_force(
            forward_and_grad, (x0, w0)
        )

        xr = x0.detach().requires_grad_(True)
        wr = w0.detach().requires_grad_(True)
        ref = rotate_to_local_reference(xr, src, wr, coeff_index, dim)
        grad_x_ref, grad_w_ref = torch.autograd.grad(ref, (xr, wr), grad_seed)
        torch.testing.assert_close(out_eager, ref, **self.tol)
        torch.testing.assert_close(grad_x_eager, grad_x_ref, **self.tol)
        torch.testing.assert_close(grad_w_eager, grad_w_ref, **self.tol)
        self.assertGreater(float(grad_w_eager.abs().max()), 0.0)

    def test_symbolic_make_fx_rotate_back_dense_matches_eager_and_reference(self):
        """Dense rotate_back composes with symbolic make_fx + autograd and matches
        the eager reference on a full (non-block) Wigner-D, honoring ``coeff_index``.
        """
        lmax = 3
        _, _, _, coeff_index, dim = self._inputs(lmax, seed=11)
        gen = torch.Generator(device=self.device).manual_seed(11)
        xl0 = torch.randn(
            self.n_edge,
            int(coeff_index.numel()),
            self.channels,
            device=self.device,
            dtype=self.dtype,
            generator=gen,
        )
        w0 = torch.randn(
            self.n_edge, dim, dim, device=self.device, dtype=self.dtype, generator=gen
        )
        grad_seed = torch.randn(
            self.n_edge, dim, self.channels, device=self.device, dtype=self.dtype
        )

        def forward_and_grad(x_local, wigner):
            x_req = x_local.detach().requires_grad_(True)
            w_req = wigner.detach().requires_grad_(True)
            out = rotate_back_dense(x_req, w_req, coeff_index, dim)
            grad_x, grad_wigner = torch.autograd.grad(out, (x_req, w_req), grad_seed)
            return out, grad_x, grad_wigner

        out_eager, grad_x_eager, grad_w_eager = self._check_make_fx_force(
            forward_and_grad, (xl0, w0)
        )

        xr = xl0.detach().requires_grad_(True)
        wr = w0.detach().requires_grad_(True)
        ref = rotate_back_reference(xr, wr, coeff_index, dim)
        grad_x_ref, grad_w_ref = torch.autograd.grad(ref, (xr, wr), grad_seed)
        torch.testing.assert_close(out_eager, ref, **self.tol)
        torch.testing.assert_close(grad_x_eager, grad_x_ref, **self.tol)
        torch.testing.assert_close(grad_w_eager, grad_w_ref, **self.tol)
        self.assertGreater(float(grad_w_eager.abs().max()), 0.0)


@_GPU_KERNELS
class TestSeZMTritonRadialMix(unittest.TestCase):
    """Fused dynamic radial degree mixer (``degree_channel``, ``mmax == 1``).

    The Triton kernel and its eager reference are checked against the production
    scatter path of :class:`DynamicRadialDegreeMixer`, and the forward/backward
    are checked for symbolic ``make_fx`` composability with the inference-force
    autograd graph.
    """

    def setUp(self):
        self.device = torch.device("cuda")
        self.dtype = torch.float32
        self.n_edge, self.channels, self.rank = 4096, 64, 1
        self.tol = {"rtol": 2e-4, "atol": 2e-4}

    def _mixer(self, lmax):
        return (
            DynamicRadialDegreeMixer(
                lmax=lmax,
                mmax=1,
                channels=self.channels,
                mode="degree_channel",
                rank=self.rank,
                dtype=self.dtype,
                seed=1,
                trainable=True,
            )
            .to(self.device)
            .eval()
        )

    def _inputs(self, mixer, seed):
        gen = torch.Generator(device=self.device).manual_seed(seed)
        x_local = torch.randn(
            self.n_edge,
            mixer.reduced_dim,
            self.channels,
            device=self.device,
            dtype=self.dtype,
            generator=gen,
        )
        radial_feat = torch.randn(
            self.n_edge,
            mixer.reduced_dim,
            self.channels,
            device=self.device,
            dtype=self.dtype,
            generator=gen,
        )
        compact = mixer._project_radial(radial_feat).view(
            self.n_edge, mixer.degree_kernel_size, self.rank
        )
        return x_local, radial_feat, compact

    def test_reference_matches_module_eager_path(self):
        """The block-split reference reproduces the module's dense scatter path."""
        for lmax in (2, 3, 4, 5):
            with self.subTest(lmax=lmax):
                mixer = self._mixer(lmax)
                # Force the dense scatter path regardless of the ambient flag.
                mixer._radial_mix_block = None
                x_local, radial_feat, compact = self._inputs(mixer, seed=lmax)
                with torch.no_grad():
                    module_out = mixer(x_local, radial_feat)
                    ref_out = radial_mix_reference(
                        compact, x_local, mixer.channel_basis, lmax
                    )
                torch.testing.assert_close(ref_out, module_out, **self.tol)

    def test_triton_forward_matches_reference(self):
        for lmax in (2, 3, 4, 5):
            with self.subTest(lmax=lmax):
                mixer = self._mixer(lmax)
                x_local, _, compact = self._inputs(mixer, seed=lmax)
                with torch.no_grad():
                    out = radial_mix_block(compact, x_local, mixer.channel_basis, lmax)
                    ref = radial_mix_reference(
                        compact, x_local, mixer.channel_basis, lmax
                    )
                torch.testing.assert_close(out, ref, **self.tol)

    def test_triton_backward_matches_reference(self):
        """Backward correctness on a fresh first call (checks reset_to_zero)."""
        for lmax in (2, 3, 4, 5):
            with self.subTest(lmax=lmax):
                mixer = self._mixer(lmax)
                x_local, _, compact = self._inputs(mixer, seed=lmax)
                grad_out = torch.randn_like(x_local)

                ca = compact.detach().requires_grad_(True)
                xa = x_local.detach().requires_grad_(True)
                out = radial_mix_block(ca, xa, mixer.channel_basis, lmax)
                grad_ca, grad_xa = torch.autograd.grad(out, [ca, xa], grad_out)

                cr = compact.detach().requires_grad_(True)
                xr = x_local.detach().requires_grad_(True)
                ref = radial_mix_reference(cr, xr, mixer.channel_basis, lmax)
                grad_cr, grad_xr = torch.autograd.grad(ref, [cr, xr], grad_out)

                torch.testing.assert_close(grad_ca, grad_cr, **self.tol)
                torch.testing.assert_close(grad_xa, grad_xr, **self.tol)

    def test_symbolic_make_fx_forward_backward_matches_eager(self):
        """Symbolic FX captures the mixer forward and its inference-force graph."""
        lmax = 3
        mixer = self._mixer(lmax)
        x_local, _, compact = self._inputs(mixer, seed=7)
        channel_basis = mixer.channel_basis
        grad_seed = torch.randn_like(x_local)

        def forward_and_grad(compact, x_local):
            compact_req = compact.detach().requires_grad_(True)
            x_req = x_local.detach().requires_grad_(True)
            out = radial_mix_block(compact_req, x_req, channel_basis, lmax)
            grad_compact, grad_x = torch.autograd.grad(
                out, (compact_req, x_req), grad_seed
            )
            return out, grad_compact, grad_x

        eager = forward_and_grad(compact, x_local)
        traced = make_fx(
            forward_and_grad,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )(compact, x_local)
        for got, want in zip(traced(compact, x_local), eager, strict=True):
            torch.testing.assert_close(got, want, **self.tol)
        self.assertIn("sezm_triton.radial_mix_block", traced.code)


class TestSeZMTritonValuePath(unittest.TestCase):
    """Cross-check the fused SO(2) value path against ``SO2Convolution``.

    The fused entry replaces ``so2_message(..., return_local=True)``
    end to end (rotation, radial degree mixing, gated mixing stack, focus
    competition), so the reference is the module's own eager path.  Cases
    span the supported family axes: mixer-free ``lmax = 1``, the rank-1
    ``degree_channel`` mixer at small and large ``lmax``, a rank-2 mixer with
    two focus streams, and a non-power-of-two focus width.
    """

    CASES: typing.ClassVar[list[tuple]] = [
        # (lmax, channels, n_focus, focus_dim, mixing_layers, mode, rank)
        (1, 32, 1, 0, 3, "none", 0),
        (2, 32, 1, 0, 3, "degree_channel", 1),
        (4, 64, 1, 0, 4, "degree_channel", 1),
        (5, 64, 2, 0, 4, "degree_channel", 2),
        (3, 64, 2, 96, 4, "degree_channel", 1),
    ]

    N_NODE = 512
    N_EDGE = 20000

    @mock.patch.dict(
        "os.environ",
        {
            "DP_TRITON_INFER": "0",
            "DP_CUDA_INFER": "0",
            "DP_TRITON_TRAIN": "0",
            "DP_CUDA_TRAIN": "0",
        },
    )
    def _build_conv(self, lmax, channels, n_focus, focus_dim, layers, mode, rank):
        """Build the dense reference independently of ambient acceleration gates."""
        from deepmd.pt.model.descriptor.sezm_nn.so2 import (
            SO2Convolution,
        )

        return (
            SO2Convolution(
                lmax=lmax,
                mmax=1,
                channels=channels,
                n_focus=n_focus,
                focus_dim=focus_dim,
                mixing_layers=layers,
                radial_so2_mode=mode,
                radial_so2_rank=rank,
                n_atten_head=1,
                dtype=torch.float32,
                seed=7,
                trainable=False,
            )
            .to("cuda")
            .eval()
        )

    def _edge_inputs(self, conv, lmax, channels, cache_lmax=None):
        """Random node, edge and radial inputs with a Wigner cache.

        ``cache_lmax`` builds the cached Wigner matrices at a higher degree
        than the convolution's, as for a block below the working degree of
        its descriptor.
        """
        from deepmd.pt.model.descriptor.sezm_nn.wignerd import (
            WignerDCalculator,
        )

        generator = torch.Generator(device="cuda").manual_seed(42)
        dim = (lmax + 1) ** 2
        c_wide = conv.n_focus * conv.so2_focus_dim
        x = (
            torch.randn(self.N_NODE, dim, c_wide, device="cuda", generator=generator)
            * 0.5
        )
        src = torch.randint(
            0, self.N_NODE, (self.N_EDGE,), device="cuda", generator=generator
        )
        radial = (
            torch.randn(
                self.N_EDGE, lmax + 1, channels, device="cuda", generator=generator
            )
            * 0.3
        )
        calculator = WignerDCalculator(
            lmax if cache_lmax is None else cache_lmax, dtype=torch.float32
        ).to("cuda")
        quaternion = torch.randn(self.N_EDGE, 4, device="cuda", generator=generator)
        quaternion = quaternion / quaternion.norm(dim=-1, keepdim=True)
        wigner = calculator(quaternion)[0]

        class _Cache:
            pass

        cache = _Cache()
        cache.src = src
        cache.dst = torch.randint(
            0, self.N_NODE, (self.N_EDGE,), device="cuda", generator=generator
        )
        cache.D_full = wigner
        cache.D_to_m_cache = {}
        return x, cache, radial

    @_GPU_KERNELS
    def test_forward_backward_matches_reference_across_family(self):
        for case in self.CASES:
            with self.subTest(case=case):
                self._assert_fused_matches_reference(case)

    @_GPU_KERNELS
    def test_forward_backward_matches_reference_on_a_wider_wigner_cache(self):
        # A block below the working degree of its descriptor reads the leading
        # rows and columns of Wigner matrices built at the working degree.
        for case in self.CASES[:2]:
            with self.subTest(case=case):
                self._assert_fused_matches_reference(case, cache_lmax=case[0] + 1)

    def _assert_fused_matches_reference(self, case, cache_lmax=None) -> None:
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            make_triton_value_path,
        )

        lmax, channels, n_focus, focus_dim, layers, mode, rank = case
        conv = self._build_conv(*case)
        fused = make_triton_value_path(conv)
        self.assertIsNotNone(fused)
        x, cache, radial = self._edge_inputs(
            conv, lmax, channels, cache_lmax=cache_lmax
        )

        x_ref = x.clone().requires_grad_(True)
        rad_ref = radial.clone().requires_grad_(True)
        wigner_ref = cache.D_full.clone().requires_grad_(True)
        cache.D_full = wigner_ref
        ref_local, _ = conv.so2_message(x_ref, cache, rad_ref, return_local=True)

        x_fused = x.clone().requires_grad_(True)
        rad_fused = radial.clone().requires_grad_(True)
        wigner_fused = wigner_ref.detach().clone().requires_grad_(True)
        cache.D_full = wigner_fused
        out_local, _ = fused(x_fused, cache, rad_fused)

        scale = ref_local.abs().max().item()
        torch.testing.assert_close(
            out_local, ref_local, atol=5e-5 * max(scale, 1.0), rtol=1e-4
        )

        grad_seed = torch.randn_like(ref_local)
        ref_grads = torch.autograd.grad(
            ref_local, [x_ref, rad_ref, wigner_ref], grad_seed
        )
        fused_grads = torch.autograd.grad(
            out_local, [x_fused, rad_fused, wigner_fused], grad_seed
        )
        # The Wigner gradient is compared on the structural block
        # diagonal only: off-block entries multiply exactly-zero
        # Wigner values, so the model discards them.
        mask = _block_mask(lmax if cache_lmax is None else cache_lmax, "cuda")
        comparisons = [
            (ref_grads[0], fused_grads[0]),
            (ref_grads[1], fused_grads[1]),
            (ref_grads[2] * mask, fused_grads[2] * mask),
        ]
        for ref_grad, fused_grad in comparisons:
            grad_scale = ref_grad.abs().max().item()
            torch.testing.assert_close(
                fused_grad,
                ref_grad,
                atol=1e-4 * max(grad_scale, 1.0),
                rtol=1e-4,
            )

    def test_float64_fallback_channel_basis_gradient_preserves_precision(self) -> None:
        """The non-Triton fallback accumulates the basis gradient in float64."""
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            _rotate_mix_op,
            _rotate_mix_reference,
        )

        generator = torch.Generator(device="cpu").manual_seed(29)
        lmax, n_focus, focus_dim, rank = 2, 2, 8, 2
        n_node, n_edge = 5, 17
        dim = (lmax + 1) ** 2
        c_wide = n_focus * focus_dim
        kernel_slots = dim + lmax**2
        x = torch.randn(
            n_node,
            dim,
            c_wide,
            dtype=torch.float64,
            device="cpu",
            generator=generator,
        )
        src = torch.randint(0, n_node, (n_edge,), device="cpu", generator=generator)
        order = torch.argsort(src, stable=True)
        counts = torch.bincount(src, minlength=n_node)
        row_ptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        wigner = _block_diagonal_wigner(n_edge, lmax, "cpu", torch.float64, generator)
        kernel = torch.randn(
            n_edge,
            kernel_slots * rank,
            dtype=torch.float64,
            device="cpu",
            generator=generator,
        )
        basis = torch.randn(
            rank,
            c_wide,
            dtype=torch.float64,
            device="cpu",
            generator=generator,
        )
        grad_out = torch.randn(
            n_focus,
            n_edge,
            (3 * lmax + 1) * focus_dim,
            dtype=torch.float64,
            device="cpu",
            generator=generator,
        )

        basis_fused = basis.clone().requires_grad_(True)
        fused = _rotate_mix_op(
            x,
            src,
            order,
            row_ptr,
            wigner,
            kernel,
            basis_fused,
            lmax,
            n_focus,
            rank,
            0,  # CPU tensors take the reference path; level 0 keeps it
        )
        (grad_fused,) = torch.autograd.grad(fused, basis_fused, grad_out)

        basis_reference = basis.clone().requires_grad_(True)
        reference = _rotate_mix_reference(
            x, src, wigner, kernel, basis_reference, lmax, n_focus, rank
        )
        (grad_reference,) = torch.autograd.grad(reference, basis_reference, grad_out)
        torch.testing.assert_close(grad_fused, grad_reference, atol=1e-12, rtol=1e-12)

    def test_float64_gated_activation_derivatives(self) -> None:
        """The fp64 fallback preserves first and second finite-difference derivatives."""
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            fused_gated_activation,
        )

        generator = torch.Generator(device="cpu").manual_seed(41)
        z = torch.randn(
            1, 2, 14, dtype=torch.float64, device="cpu", generator=generator
        ).requires_grad_(True)
        weight = torch.randn(
            1, 2, 4, dtype=torch.float64, device="cpu", generator=generator
        ).requires_grad_(True)

        def activate(z: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            return fused_gated_activation(
                z, weight, weight.transpose(1, 2).contiguous(), 2, 2
            )

        for check in (torch.autograd.gradcheck, torch.autograd.gradgradcheck):
            self.assertTrue(
                check(activate, (z, weight), atol=1e-8, rtol=1e-6, fast_mode=True)
            )

    @_GPU_KERNELS
    def test_competition_gradient_preserves_small_positive_scale(self) -> None:
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            _mixing_stack_op,
        )

        generator = torch.Generator(device="cuda").manual_seed(31)
        lmax, n_focus, focus_dim, n_edge, n_layers = 2, 2, 32, 9, 3
        row = (3 * lmax + 1) * focus_dim
        m0, m1 = (lmax + 1) * focus_dim, 2 * lmax * focus_dim
        u0 = torch.randn(n_focus, n_edge, row, device="cuda", generator=generator)
        alpha = torch.full((n_edge, n_focus), 1e-20, device="cuda", requires_grad=True)
        w0 = (
            torch.randn(n_layers, n_focus, m0, m0, device="cuda", generator=generator)
            / m0**0.5
        )
        w1 = (
            torch.randn(n_layers, n_focus, m1, m1, device="cuda", generator=generator)
            / m1**0.5
        )
        gw = (
            torch.randn(
                n_layers - 1,
                n_focus,
                focus_dim,
                lmax * focus_dim,
                device="cuda",
                generator=generator,
            )
            / focus_dim**0.5
        )
        out, _, _ = _mixing_stack_op(u0, alpha, w0, w1, gw, lmax, focus_dim, True)
        grad_out = torch.randn_like(out)
        (grad_alpha,) = torch.autograd.grad(out, alpha, grad_out)
        expected = (grad_out * out.detach()).sum(-1) / alpha.detach()
        torch.testing.assert_close(grad_alpha, expected, atol=2e-5, rtol=2e-5)

    @_GPU_KERNELS
    def test_prepared_weights_follow_device_without_entering_state_dict(self) -> None:
        """Frozen layouts move as buffers while training reads live weights."""
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            make_triton_value_path,
            prepare_triton_value_path_weights,
        )

        conv = self._build_conv(*self.CASES[1]).cpu()
        value_path = make_triton_value_path(conv)
        self.assertIsNotNone(value_path)
        conv._triton_value_path = value_path

        buffer_names = (
            "_triton_w0_all",
            "_triton_w1_all",
            "_triton_gw_all",
        )
        for name in buffer_names:
            self.assertFalse(hasattr(conv, name))

        prepare_triton_value_path_weights(conv)
        for name, weight in zip(
            buffer_names,
            value_path._pack_weights(differentiable=False),
            strict=True,
        ):
            self.assertIs(weight, getattr(conv, name))
            self.assertEqual(weight.device.type, "cpu")
            self.assertNotIn(name, conv.state_dict())

        conv.to("cuda")
        cached = value_path._pack_weights(differentiable=False)
        for name, weight in zip(buffer_names, cached, strict=True):
            self.assertIs(weight, getattr(conv, name))
            self.assertEqual(weight.device.type, "cuda")

        with torch.no_grad():
            conv.so2_linears[0].weight_m0.add_(0.125)
        live = value_path._pack_weights(differentiable=True)
        self.assertFalse(torch.equal(live[0], cached[0]))
        self.assertIs(value_path._pack_weights(differentiable=False)[0], cached[0])

    @_GPU_KERNELS
    def test_factory_rejects_unsupported_layouts(self):
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            make_triton_value_path,
        )

        conv = self._build_conv(2, 32, 1, 0, 3, "degree_channel", 1)
        conv.mmax = 2
        self.assertIsNone(make_triton_value_path(conv))


@_GPU_KERNELS
class TestSeZMTritonWignerMonomials(unittest.TestCase):
    """Check the fused quaternion monomial operator against its reference."""

    def _exponents(self, degree):
        """All exponent 4-tuples of the given total degree, flattened."""
        exps = []
        for a in range(degree + 1):
            for b in range(degree + 1 - a):
                for c in range(degree + 1 - a - b):
                    exps.extend((a, b, c, degree - a - b - c))
        return exps

    def test_forward_backward_matches_reference(self):
        from deepmd.pt_expt.kernels.triton.sezm.wigner_monomials import (
            _monomials_reference,
            wigner_monomials,
        )

        generator = torch.Generator(device="cuda").manual_seed(3)
        for degree in (4, 6, 8, 10, 12):
            with self.subTest(degree=degree):
                exponents = self._exponents(degree)
                q = torch.randn(4096, 4, device="cuda", generator=generator)
                q = q / q.norm(dim=-1, keepdim=True)

                q_fused = q.clone().requires_grad_(True)
                out = wigner_monomials(q_fused, exponents, degree)
                q_ref = q.clone().requires_grad_(True)
                ref = _monomials_reference(q_ref, exponents, degree)
                torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-5)

                grad_seed = torch.randn_like(ref)
                (grad_fused,) = torch.autograd.grad(out, q_fused, grad_seed)
                (grad_ref,) = torch.autograd.grad(ref, q_ref, grad_seed)
                torch.testing.assert_close(grad_fused, grad_ref, atol=1e-5, rtol=1e-5)

    def test_second_order_matches_reference(self):
        """The force-loss Hessian contraction stays on the fused path."""
        from deepmd.pt_expt.kernels.triton.sezm.wigner_monomials import (
            _monomials_reference,
            wigner_monomials,
        )

        generator = torch.Generator(device="cuda").manual_seed(17)
        for degree in (4, 8, 12):
            with self.subTest(degree=degree):
                exponents = self._exponents(degree)
                q = torch.randn(257, 4, device="cuda", generator=generator)
                q = q / q.norm(dim=-1, keepdim=True)
                q[0] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
                grad_seed = torch.randn(
                    257,
                    len(exponents) // 4,
                    device="cuda",
                    generator=generator,
                )
                h = torch.randn(257, 4, device="cuda", generator=generator)

                q_fused = q.clone().requires_grad_(True)
                seed_fused = grad_seed.clone().requires_grad_(True)
                grad_fused = torch.autograd.grad(
                    wigner_monomials(q_fused, exponents, degree),
                    q_fused,
                    seed_fused,
                    create_graph=True,
                )[0]
                second_fused = torch.autograd.grad(
                    grad_fused,
                    (seed_fused, q_fused),
                    h,
                )

                q_ref = q.clone().requires_grad_(True)
                seed_ref = grad_seed.clone().requires_grad_(True)
                grad_ref = torch.autograd.grad(
                    _monomials_reference(q_ref, exponents, degree),
                    q_ref,
                    seed_ref,
                    create_graph=True,
                )[0]
                second_ref = torch.autograd.grad(
                    grad_ref,
                    (seed_ref, q_ref),
                    h,
                )
                for got, want in zip(second_fused, second_ref, strict=True):
                    torch.testing.assert_close(got, want, atol=2e-4, rtol=2e-5)

    def test_wigner_calculator_matches_reference_chain(self):
        """The fused calculator matches the dense chain and inverse layout policy."""
        import os
        from unittest import (
            mock,
        )

        from deepmd.pt.model.descriptor.sezm_nn import wignerd as wignerd_module

        generator = torch.Generator(device="cuda").manual_seed(11)
        q = torch.randn(2048, 4, device="cuda", generator=generator)
        q = q / q.norm(dim=-1, keepdim=True)
        for lmax in (2, 3, 4, 5):
            with self.subTest(lmax=lmax):
                with mock.patch.dict(os.environ, {"DP_TRITON_INFER": "1"}):
                    fused_calc = (
                        wignerd_module.WignerDCalculator(lmax, dtype=torch.float32)
                        .to("cuda")
                        .eval()
                    )
                with mock.patch.dict(os.environ, {"DP_TRITON_INFER": "0"}):
                    ref_calc = (
                        wignerd_module.WignerDCalculator(lmax, dtype=torch.float32)
                        .to("cuda")
                        .eval()
                    )
                self.assertTrue(fused_calc._use_triton_monomials)
                got, got_t = fused_calc(q)
                want, want_t = ref_calc(q)
                torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(got_t, want_t, atol=1e-5, rtol=1e-5)
                if fused_calc._materialize_inverse_rotation:
                    self.assertTrue(got_t.is_contiguous())
                    self.assertNotEqual(
                        got.untyped_storage().data_ptr(),
                        got_t.untyped_storage().data_ptr(),
                    )
                else:
                    self.assertEqual(
                        got.untyped_storage().data_ptr(),
                        got_t.untyped_storage().data_ptr(),
                    )
                    self.assertEqual(
                        got_t.stride(),
                        (got.stride(0), got.stride(2), got.stride(1)),
                    )


@_GPU_KERNELS
class TestSeZMTritonForceAssembly(unittest.TestCase):
    """Check the segmented force / virial assembly against ``index_add``."""

    def _topology(self, n_edge, n_ext, device, generator):
        dst = torch.randint(0, n_ext, (n_edge,), device=device, generator=generator)
        src = torch.randint(0, n_ext, (n_edge,), device=device, generator=generator)
        dst_order = torch.argsort(dst)
        src_order = torch.argsort(src)
        boundaries = torch.arange(n_ext + 1, device=device, dtype=dst.dtype)
        dst_row_ptr = torch.searchsorted(dst.index_select(0, dst_order), boundaries)
        src_row_ptr = torch.searchsorted(src.index_select(0, src_order), boundaries)
        return dst, src, dst_order, dst_row_ptr, src_order, src_row_ptr

    def test_matches_index_add_assembly(self):
        from deepmd.pt_expt.kernels.triton.sezm.force_assembly import (
            edge_force_assembly,
        )

        generator = torch.Generator(device="cuda").manual_seed(5)
        n_edge, n_ext = 50000, 700
        g = torch.randn(n_edge, 3, device="cuda", generator=generator)
        edge_vec = torch.randn(n_edge, 3, device="cuda", generator=generator)
        dst, src, dst_order, dst_row_ptr, src_order, src_row_ptr = self._topology(
            n_edge, n_ext, "cuda", generator
        )

        force, virial = edge_force_assembly(
            g, edge_vec, dst_order, dst_row_ptr, src_order, src_row_ptr
        )

        force_ref = torch.zeros(n_ext, 3, device="cuda")
        force_ref.index_add_(0, dst, g)
        force_ref.index_add_(0, src, -g)
        w_edge = -torch.einsum("ek,ej->ekj", g, edge_vec).reshape(-1, 9)
        virial_ref = torch.zeros(n_ext, 9, device="cuda")
        virial_ref.index_add_(0, src, w_edge)

        torch.testing.assert_close(force, force_ref, atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(virial, virial_ref, atol=1e-4, rtol=1e-5)


@_GPU_KERNELS
class TestSeZMTritonFlashAttenSegmented(unittest.TestCase):
    """Check the destination-segmented flash forward against the reference.

    Destinations are deliberately unsorted: the traced SeZM graph keeps
    masked padding edges in arbitrary destination order, so the CSR view the
    caller supplies is what establishes the segment order (a
    sorted-input-only regression once produced silently wrong aggregates on
    the compiled path).
    """

    def test_forward_matches_reference_on_unsorted_destinations(self):
        from deepmd.pt_expt.kernels.triton.sezm.flash_atten import (
            flash_atten_aggregate,
            flash_atten_aggregate_reference,
        )

        generator = torch.Generator(device="cuda").manual_seed(9)
        lmax, n_focus, focus_dim, n_head = 3, 2, 32, 2
        n_edge, n_node = 30000, 400
        reduced_dim = 3 * lmax + 1
        dim = (lmax + 1) ** 2

        x_local = torch.randn(
            n_edge, n_focus, reduced_dim, focus_dim, device="cuda", generator=generator
        )
        wigner_dt = _block_diagonal_wigner(
            n_edge, lmax, "cuda", torch.float32, generator
        )
        rescale = torch.rand(dim, device="cuda", generator=generator) + 0.5
        alpha = torch.rand(n_edge, n_focus, n_head, device="cuda", generator=generator)
        dst = torch.randint(0, n_node, (n_edge,), device="cuda", generator=generator)
        # The destination CSR view the step would build once and share.
        order = torch.argsort(dst, dim=0, stable=True)
        counts = torch.bincount(dst, minlength=n_node)
        row_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, 0)])

        got = flash_atten_aggregate(
            x_local, wigner_dt, rescale, alpha, order, row_ptr, dst, lmax, n_head
        )
        want = flash_atten_aggregate_reference(
            x_local, wigner_dt, rescale, alpha, dst, n_node, lmax, n_head
        )
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-5)

    def test_backward_matches_reference_on_both_dispatch_paths(self):
        """The backward is exact on the edge-block and the per-edge dispatch.

        The routing table keys on ``(C_wide, lmax)``.  Both routes are pinned
        through explicit runtime registrations (an entry for the narrow case,
        ``None`` for the wide one) so the test exercises both kernels
        regardless of the built-in coverage of the running GPU.
        """
        from deepmd.pt_expt.kernels.triton.sezm import (
            tile_configs,
        )
        from deepmd.pt_expt.kernels.triton.sezm.flash_atten import (
            _flash_atten_backward_reference,
            _flash_bwd_op,
        )

        runtime = tile_configs._RUNTIME["flash_bwd_block"]
        saved = dict(runtime)
        self.addCleanup(lambda: (runtime.clear(), runtime.update(saved)))
        tile_configs.register_tile_configs(
            "flash_bwd_block",
            {(64, 2): (4, 2, 2), (64, 3): (4, 2, 2), (256, 3): None},
        )

        generator = torch.Generator(device="cuda").manual_seed(13)
        cases = [
            # (lmax, storage_lmax, n_focus, focus_dim, dtype, block dispatch)
            (3, 3, 2, 32, torch.float32, True),
            (3, 3, 2, 128, torch.float32, False),
            # A descending schedule reuses a rotation allocated at the
            # preceding block's larger degree.
            (2, 3, 2, 32, torch.float32, True),
            (2, 3, 2, 32, torch.bfloat16, True),
        ]
        for lmax, storage_lmax, n_focus, focus_dim, dtype, expects_block in cases:
            with self.subTest(
                lmax=lmax,
                storage_lmax=storage_lmax,
                c_wide=n_focus * focus_dim,
                dtype=dtype,
            ):
                self.assertEqual(
                    tile_configs.flash_bwd_block_config(n_focus * focus_dim, lmax)
                    is not None,
                    expects_block,
                )
                n_edge, n_node, n_head = 20000, 300, 1
                reduced_dim = 3 * lmax + 1
                dim = (lmax + 1) ** 2
                grad_pre_gate = torch.randn(
                    n_node,
                    dim,
                    n_focus * focus_dim,
                    device="cuda",
                    dtype=dtype,
                    generator=generator,
                )
                x_local = torch.randn(
                    n_edge,
                    n_focus,
                    reduced_dim,
                    focus_dim,
                    device="cuda",
                    dtype=dtype,
                    generator=generator,
                )
                wigner_dt = _block_diagonal_wigner(
                    n_edge, storage_lmax, "cuda", dtype, generator
                )
                if storage_lmax > lmax:
                    wigner_dt = wigner_dt.transpose(-1, -2)
                rescale = (
                    torch.rand(dim, device="cuda", dtype=dtype, generator=generator)
                    + 0.5
                )
                alpha = torch.rand(
                    n_edge,
                    n_focus,
                    n_head,
                    device="cuda",
                    dtype=dtype,
                    generator=generator,
                )
                dst = torch.randint(
                    0, n_node, (n_edge,), device="cuda", generator=generator
                )

                order = torch.argsort(dst)
                row_ptr = torch.cat(
                    [
                        torch.zeros(1, device="cuda", dtype=torch.long),
                        torch.bincount(dst, minlength=n_node).cumsum(0),
                    ]
                )
                got = _flash_bwd_op(
                    grad_pre_gate,
                    x_local,
                    wigner_dt,
                    rescale,
                    alpha,
                    order,
                    row_ptr,
                    dst,
                    lmax,
                    n_head,
                )
                want = _flash_atten_backward_reference(
                    grad_pre_gate, x_local, wigner_dt, rescale, alpha, dst, lmax, n_head
                )
                storage_dim = (storage_lmax + 1) ** 2
                mask = torch.zeros(
                    storage_dim, storage_dim, dtype=torch.bool, device="cuda"
                )
                mask[:dim, :dim] = _block_mask(lmax, "cuda")
                comparisons = [
                    (got[0], want[0]),
                    (got[1] * mask, want[1] * mask),
                    (got[2], want[2]),
                ]
                for got_grad, want_grad in comparisons:
                    scale = want_grad.abs().max().item()
                    tolerance = 2e-2 if dtype is torch.bfloat16 else 1e-4
                    torch.testing.assert_close(
                        got_grad,
                        want_grad,
                        atol=tolerance * max(scale, 1.0),
                        rtol=tolerance,
                    )

    def test_packed_rotation_matches_dense_through_second_order(self):
        """Packed structural rows preserve the forward and force-loss graph."""
        from deepmd.pt_expt.kernels.triton.sezm.flash_atten import (
            flash_atten_aggregate,
        )

        generator = torch.Generator(device="cuda").manual_seed(17)
        lmax, n_focus, focus_dim, n_head = 3, 2, 32, 2
        n_edge, n_node = 4096, 128
        reduced_dim = 3 * lmax + 1
        dim = (lmax + 1) ** 2
        x_local = torch.randn(
            n_edge,
            n_focus,
            reduced_dim,
            focus_dim,
            device="cuda",
            generator=generator,
        )
        wigner_dt = _block_diagonal_wigner(
            n_edge, lmax, "cuda", torch.float32, generator
        )
        runs = _pack_wigner_dt(wigner_dt, lmax)
        rescale = torch.rand(dim, device="cuda", generator=generator) + 0.5
        alpha = torch.rand(n_edge, n_focus, n_head, device="cuda", generator=generator)
        dst = torch.randint(0, n_node, (n_edge,), device="cuda", generator=generator)
        order = torch.argsort(dst, stable=True)
        counts = torch.zeros(n_node, device="cuda", dtype=torch.long).scatter_add(
            0, dst, torch.ones_like(dst)
        )
        row_ptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        grad_out = torch.randn(
            n_node, dim, n_focus * focus_dim, device="cuda", generator=generator
        )
        h_x = torch.randn_like(x_local)
        h_runs = torch.randn_like(runs)
        h_alpha = torch.randn_like(alpha)

        def evaluate(rotation, h_rotation):
            x = x_local.detach().clone().requires_grad_(True)
            rot = rotation.detach().clone().requires_grad_(True)
            weights = alpha.detach().clone().requires_grad_(True)
            out = flash_atten_aggregate(
                x,
                rot,
                rescale,
                weights,
                order,
                row_ptr,
                dst,
                lmax,
                n_head,
            )
            first = torch.autograd.grad(
                out, (x, rot, weights), grad_out, create_graph=True
            )
            probe = sum(
                (grad * tangent).sum()
                for grad, tangent in zip(first, (h_x, h_rotation, h_alpha), strict=True)
            )
            second = torch.autograd.grad(probe, (x, rot, weights))
            return out, first, second

        dense = evaluate(wigner_dt, _unpack_wigner_dt(h_runs, lmax))
        packed = evaluate(runs, h_runs)
        comparisons = [
            (packed[0], dense[0]),
            (packed[1][0], dense[1][0]),
            (packed[1][1], _pack_wigner_dt(dense[1][1], lmax)),
            (packed[1][2], dense[1][2]),
            (packed[2][0], dense[2][0]),
            (packed[2][1], _pack_wigner_dt(dense[2][1], lmax)),
            (packed[2][2], dense[2][2]),
        ]
        for got, want in comparisons:
            scale = want.abs().max().item()
            torch.testing.assert_close(
                got,
                want,
                atol=2e-4 * max(scale, 1.0),
                rtol=2e-4,
            )


class TestTritonInferLevel(unittest.TestCase):
    """Parse and reject semantics of the ``DP_TRITON_INFER`` level."""

    def test_levels_parse_and_non_numeric_values_are_rejected(self):
        import os
        from unittest import (
            mock,
        )

        from deepmd.pt_expt.kernels.utils import (
            triton_infer_level,
        )

        for raw, expected in (("0", 0), ("1", 1), ("2", 2), ("3", 3), (" 2 ", 2)):
            with mock.patch.dict(os.environ, {"DP_TRITON_INFER": raw}):
                self.assertEqual(triton_infer_level(), expected)
        with mock.patch.dict(os.environ, clear=False):
            os.environ.pop("DP_TRITON_INFER", None)
            self.assertEqual(triton_infer_level(), 0)
        for raw in ("on", "off", "true", "false", "yes", "4", "-1"):
            with (
                mock.patch.dict(os.environ, {"DP_TRITON_INFER": raw}),
                self.assertRaises(ValueError),
            ):
                triton_infer_level()


def _build_so2_conv(lmax: int = 3, channels: int = 32, **overrides) -> torch.nn.Module:
    """Build a small gated SO(2) convolution of the fused value-path layout.

    The convolution reads the Triton inference level when it is built, so a
    caller that needs a level sets ``DP_TRITON_INFER`` around the call.
    """
    from deepmd.pt.model.descriptor.sezm_nn.so2 import (
        SO2Convolution,
    )

    kwargs = {
        "lmax": lmax,
        "mmax": 1,
        "channels": channels,
        "n_focus": 2,
        "focus_dim": 0,
        "mixing_layers": 3,
        "radial_so2_mode": "degree_channel",
        "radial_so2_rank": 1,
        "n_atten_head": 1,
        "dtype": torch.float32,
        "seed": 7,
        "trainable": False,
    }
    kwargs.update(overrides)
    return SO2Convolution(**kwargs)


@_GPU_KERNELS
class TestSeZMStackFP16x3(unittest.TestCase):
    """Correctness of the level-3 fp16x3 mixing-stack operator.

    The accuracy contract is relative: the fp16x3 error against an fp64
    reference must stay within a small factor of the fp32 operator's own
    rounding error on identical data (absolute thresholds mis-fire because
    fp32 rounding grows with the reduction width).  Finiteness is asserted
    over the full tensors and across input magnitude scales spanning the
    documented dynamic-range protections.
    """

    LMAX = 3
    FOCUS_DIM = 32
    N_FOCUS = 2
    N_LAYERS = 3
    N_EDGE = 20000

    def setUp(self) -> None:
        """Pin launch configurations so the tests run on any CUDA device.

        The fp16x3 operator refuses shapes without a table entry, and the
        built-in tables only cover swept GPU models.  On uncovered devices a
        conservative single-stage configuration is registered for the test
        shapes: ``num_stages = 1`` disables the software pipeliner, which is
        the component whose miscompilation the validated tables guard
        against, and the fp64 comparisons of this class independently verify
        the numerics on whatever device runs the suite.
        """
        from deepmd.pt_expt.kernels.triton.sezm import (
            tile_configs,
        )

        for parity in (False, True):
            family = "stack_fp16x3_parity" if parity else "stack_fp16x3"
            for key in ((self.FOCUS_DIM, self.LMAX), (32, 2)):
                if tile_configs.stack_fp16x3_configs(*key, parity) is None:
                    tile_configs.register_tile_configs(
                        family, {key: ((64, 64, 32, 4, 1),) * 4}
                    )
                    self.addCleanup(
                        lambda family=family, key=key: tile_configs._RUNTIME[
                            family
                        ].pop(key, None)
                    )

    def _stack_inputs(self, generator):
        lmax, focus_dim, n_focus = self.LMAX, self.FOCUS_DIM, self.N_FOCUS
        m0 = (lmax + 1) * focus_dim
        half = lmax * focus_dim
        row = (3 * lmax + 1) * focus_dim

        def randn(*shape):
            return torch.randn(*shape, device="cuda", generator=generator)

        u0 = randn(n_focus, self.N_EDGE, row)
        alpha = (
            torch.rand(self.N_EDGE, n_focus, device="cuda", generator=generator) + 0.1
        )
        w0_all = randn(self.N_LAYERS, n_focus, m0, m0) * 0.2
        block_u = randn(self.N_LAYERS, n_focus, half, half) * 0.2
        block_v = randn(self.N_LAYERS, n_focus, half, half) * 0.2
        # The |m| = 1 weight carries the [[U, V], [-V, U]] complex structure
        # of SO2Linear so the synthetic stack matches the production operator.
        w1_all = torch.cat(
            [
                torch.cat([block_u, block_v], dim=3),
                torch.cat([-block_v, block_u], dim=3),
            ],
            dim=2,
        ).contiguous()
        gw_all = randn(self.N_LAYERS - 1, n_focus, focus_dim, half) * 0.3
        return u0, alpha, w0_all, w1_all, gw_all

    def _parity_blocks(self, w1_all):
        """Return the shared parity block of ``w1_all`` and its dense equivalent.

        The reference stack reads the dense ``[[W, 0], [0, W]]`` layout, while the
        operators read the single block ``W`` that both order components share.
        """
        half = self.LMAX * self.FOCUS_DIM
        shared = w1_all[..., :half, :half].contiguous()
        zero = torch.zeros_like(shared)
        dense = torch.cat(
            [torch.cat([shared, zero], dim=-1), torch.cat([zero, shared], dim=-1)],
            dim=-2,
        )
        return shared, dense

    def _fp64_reference(
        self, u0, alpha, w0_all, w1_all, gw_all, grad_seed, w1_dense=None
    ):
        """Evaluate one oracle for both fp32 and fp16x3 on identical operands."""
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            _mixing_stack_reference,
        )

        # The reference reads the dense layout; ``w1_dense`` stands in for a
        # shared parity block that only the operators read in its compact form.
        w1_ref = w1_all if w1_dense is None else w1_dense
        u0_ref = u0.double().requires_grad_(True)
        alpha_ref = alpha.double().requires_grad_(True)
        x_ref, _, _ = _mixing_stack_reference(
            u0_ref,
            alpha_ref,
            w0_all.double(),
            w1_ref.double(),
            gw_all.double(),
            self.LMAX,
            self.FOCUS_DIM,
            True,
        )
        gu_ref, _ = torch.autograd.grad(x_ref, [u0_ref, alpha_ref], grad_seed.double())
        return x_ref.detach(), gu_ref.detach()

    def _errors_against_fp64(
        self, op, u0, alpha, w0_all, w1_all, gw_all, grad_seed, *, reference
    ):
        x_ref, gu_ref = reference
        u0_run = u0.clone().requires_grad_(True)
        alpha_run = alpha.clone().requires_grad_(True)
        stack_output = op(
            u0_run, alpha_run, w0_all, w1_all, gw_all, self.LMAX, self.FOCUS_DIM, True
        )
        x_run, z_run = stack_output[:2]
        self.assertTrue(bool(torch.isfinite(x_run).all()))
        self.assertTrue(bool(torch.isfinite(z_run).all()))
        gu_run, _ = torch.autograd.grad(x_run, [u0_run, alpha_run], grad_seed)
        self.assertTrue(bool(torch.isfinite(gu_run).all()))

        def relerr(a, b):
            return float((a - b.float()).abs().max() / b.abs().max().clamp_min(1e-30))

        return relerr(x_run, x_ref), relerr(gu_run, gu_ref)

    def test_parity_shared_weight_matches_zero_blocks(self) -> None:
        """The level-3 stack shares W_u across the two order components."""
        from deepmd.pt_expt.kernels.triton.sezm.so2_stack_fp16x3 import (
            mixing_stack_fp16x3,
        )
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            _mixing_stack_reference,
        )

        generator = torch.Generator(device="cuda").manual_seed(22)
        u, alpha, w0, w1, gate = self._stack_inputs(generator)
        u, alpha = u[:, :128].contiguous(), alpha[:128].contiguous()
        shared, dense = self._parity_blocks(w1)
        x = u.clone().requires_grad_(True)
        reference, *_ = _mixing_stack_reference(
            x, alpha, w0, dense, gate, self.LMAX, self.FOCUS_DIM, True
        )
        value, *_ = mixing_stack_fp16x3(
            x, alpha, w0, shared, gate, self.LMAX, self.FOCUS_DIM, True
        )
        probe = torch.randn_like(reference)
        (expected,) = torch.autograd.grad(reference, x, probe)
        (observed,) = torch.autograd.grad(value, x, probe)
        for actual, want in ((value, reference), (observed, expected)):
            scale = max(float(want.abs().max()), 1.0)
            torch.testing.assert_close(actual, want, atol=8e-6 * scale, rtol=1e-4)

    def test_parity_matches_fp64_within_fp32_error_budget(self) -> None:
        """The compact parity layout keeps the fp32 error budget through the stack."""
        from deepmd.pt_expt.kernels.triton.sezm.so2_stack_fp16x3 import (
            mixing_stack_fp16x3,
        )
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            _mixing_stack_op,
        )

        generator = torch.Generator(device="cuda").manual_seed(23)
        u0, alpha, w0_all, w1_all, gw_all = self._stack_inputs(generator)
        shared, dense = self._parity_blocks(w1_all)
        row = (3 * self.LMAX + 1) * self.FOCUS_DIM
        grad_seed = torch.randn(
            self.N_EDGE, self.N_FOCUS, row, device="cuda", generator=generator
        )
        inputs = (u0, alpha, w0_all, shared, gw_all)
        reference = self._fp64_reference(*inputs, grad_seed, w1_dense=dense)
        fp32_fwd, fp32_bwd = self._errors_against_fp64(
            _mixing_stack_op, *inputs, grad_seed, reference=reference
        )
        x3_fwd, x3_bwd = self._errors_against_fp64(
            mixing_stack_fp16x3, *inputs, grad_seed, reference=reference
        )
        self.assertLess(x3_fwd, max(3.0 * fp32_fwd, 2e-6))
        self.assertLess(x3_bwd, max(3.0 * fp32_bwd, 8e-6))

    def test_m0_block_that_is_not_a_multiple_of_block_k_stays_exact(self) -> None:
        """A reduction tile past the ``m = 0`` block reads none of its neighbors.

        The ``m = 0`` block of ``(Cf, lmax) = (32, 2)`` is 96 wide, so a reduction
        tile of 64 overruns it in the second step.
        """
        from deepmd.pt_expt.kernels.triton.sezm import (
            tile_configs,
        )
        from deepmd.pt_expt.kernels.triton.sezm.so2_stack_fp16x3 import (
            mixing_stack_fp16x3,
        )
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            _mixing_stack_op,
        )

        key = (32, 2)
        self.FOCUS_DIM, self.LMAX, self.N_EDGE = key[0], key[1], 4096
        tile_configs.register_tile_configs(
            "stack_fp16x3", {key: ((64, 64, 64, 4, 1),) * 4}
        )
        self.addCleanup(lambda: tile_configs._RUNTIME["stack_fp16x3"].pop(key, None))

        generator = torch.Generator(device="cuda").manual_seed(24)
        inputs = self._stack_inputs(generator)
        row = (3 * self.LMAX + 1) * self.FOCUS_DIM
        grad_seed = torch.randn(
            self.N_EDGE, self.N_FOCUS, row, device="cuda", generator=generator
        )
        reference = self._fp64_reference(*inputs, grad_seed)
        fp32_fwd, fp32_bwd = self._errors_against_fp64(
            _mixing_stack_op, *inputs, grad_seed, reference=reference
        )
        x3_fwd, x3_bwd = self._errors_against_fp64(
            mixing_stack_fp16x3, *inputs, grad_seed, reference=reference
        )
        self.assertLess(x3_fwd, max(3.0 * fp32_fwd, 2e-6))
        self.assertLess(x3_bwd, max(3.0 * fp32_bwd, 8e-6))

    def test_matches_fp64_within_fp32_error_budget(self):
        from deepmd.pt_expt.kernels.triton.sezm.so2_stack_fp16x3 import (
            mixing_stack_fp16x3,
        )
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            _mixing_stack_op,
        )

        generator = torch.Generator(device="cuda").manual_seed(21)
        inputs = self._stack_inputs(generator)
        row = (3 * self.LMAX + 1) * self.FOCUS_DIM
        grad_seed = torch.randn(
            self.N_EDGE, self.N_FOCUS, row, device="cuda", generator=generator
        )

        reference = self._fp64_reference(*inputs, grad_seed)
        fp32_fwd, fp32_bwd = self._errors_against_fp64(
            _mixing_stack_op, *inputs, grad_seed, reference=reference
        )
        x3_fwd, x3_bwd = self._errors_against_fp64(
            mixing_stack_fp16x3, *inputs, grad_seed, reference=reference
        )
        self.assertLess(x3_fwd, max(3.0 * fp32_fwd, 2e-6))
        self.assertLess(x3_bwd, max(3.0 * fp32_bwd, 8e-6))

    def test_extreme_input_scales_stay_finite_and_accurate(self):
        """The tail scaling and the activation prescale hold across magnitudes.

        Inputs four orders of magnitude below and two above the typical
        working point must stay finite with the error budget intact; this
        pins the ``2^11`` tail scaling (small magnitudes) and the ``2^-4``
        activation prescale (large magnitudes).
        """
        from deepmd.pt_expt.kernels.triton.sezm.so2_stack_fp16x3 import (
            mixing_stack_fp16x3,
        )
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            _mixing_stack_op,
        )

        generator = torch.Generator(device="cuda").manual_seed(22)
        u0, alpha, w0_all, w1_all, gw_all = self._stack_inputs(generator)
        row = (3 * self.LMAX + 1) * self.FOCUS_DIM
        grad_seed = torch.randn(
            self.N_EDGE, self.N_FOCUS, row, device="cuda", generator=generator
        )
        for scale in (1e-4, 1e2):
            with self.subTest(scale=scale):
                scaled = (u0 * scale, alpha, w0_all, w1_all, gw_all)
                reference = self._fp64_reference(*scaled, grad_seed)
                fp32_fwd, fp32_bwd = self._errors_against_fp64(
                    _mixing_stack_op, *scaled, grad_seed, reference=reference
                )
                x3_fwd, x3_bwd = self._errors_against_fp64(
                    mixing_stack_fp16x3, *scaled, grad_seed, reference=reference
                )
                del reference
                self.assertLess(x3_fwd, max(3.0 * fp32_fwd, 2e-6))
                self.assertLess(x3_bwd, max(3.0 * fp32_bwd, 8e-6))

    def test_inductor_compiled_matches_eager(self):
        """The Inductor-lowered force graph is bitwise identical to eager.

        Guards the weight fp16 splits: the tail of a split is defined by an
        ``fp32 -> fp16 -> fp32`` rounding round-trip, which Inductor's
        pointwise fusion elides when the split is expressed in aten (the
        intermediate stays in an fp32 register), zeroing the tails and
        silently degrading the compiled operator to fp16-head weights.  The
        split therefore runs as a Triton kernel. Tracing the input gradient
        also keeps the fp16x3 backward inside the same make_fx + Inductor
        pipeline that compiled force inference uses.
        """
        from torch._functorch.aot_autograd import (
            aot_module_simplified,
        )
        from torch._inductor.compile_fx import (
            compile_fx_inner,
        )
        from torch._inductor.decomposition import (
            select_decomp_table,
        )
        from torch.fx.experimental.proxy_tensor import (
            make_fx,
        )

        from deepmd.pt_expt.kernels.triton.sezm.so2_stack_fp16x3 import (
            mixing_stack_fp16x3,
        )

        generator = torch.Generator(device="cuda").manual_seed(23)
        inputs = self._stack_inputs(generator)
        inputs = (inputs[0].requires_grad_(True), *inputs[1:])
        lmax, focus_dim = self.LMAX, self.FOCUS_DIM

        def fn(u0, alpha, w0_all, w1_all, gw_all):
            x_local, z_all = mixing_stack_fp16x3(
                u0, alpha, w0_all, w1_all, gw_all, lmax, focus_dim, True
            )
            (grad_u0,) = torch.autograd.grad(x_local.sum(), u0)
            return (x_local, z_all, grad_u0)

        eager = fn(*inputs)
        graph = make_fx(fn, tracing_mode="symbolic")(*inputs)
        # AOTAutograd's PhiloxStateTracker allocates tensors without an
        # explicit device and would trip the pt-test default-device sentinel
        # (source/tests/pt/__init__.py), so the sentinel is suspended here.
        saved_device = torch.get_default_device()
        torch.set_default_device(None)
        try:
            with torch.no_grad(), torch.device("cuda"):
                compiled = aot_module_simplified(
                    graph,
                    inputs,
                    fw_compiler=lambda gm, args: compile_fx_inner(gm, args),
                    inference_compiler=lambda gm, args: compile_fx_inner(gm, args),
                    decompositions=select_decomp_table(),
                )
                actual = compiled(*inputs)
        finally:
            torch.set_default_device(saved_device)
        for got, expected in zip(actual, eager, strict=True):
            torch.testing.assert_close(got, expected, atol=0.0, rtol=0.0)

    def test_dynamic_compile_survives_int32_stride_overflow_edge_counts(self):
        """A graph traced on a small system must run beyond 2^31 / ROW edges.

        Triton specializes scalar kernel arguments to int32 when the first
        compilation sees a small value, so any scalar that grows as
        ``n_edge * ROW`` overflows the launcher on large systems (observed
        at 1.1e7 edges, ``ROW = 224``).  The mixing-stack kernels (fp32 and
        fp16x3 alike) therefore derive their strides in-kernel from
        constexpr layout flags; this test pins that contract for both stack
        operators by tracing at 4e4 edges and running at 9.7e6 edges, where
        ``n_edge * ROW`` exceeds int32.
        """
        if torch.cuda.get_device_properties(0).total_memory < 60 * 2**30:
            self.skipTest("requires ~40 GB of free device memory")
        from deepmd.pt_expt.kernels.triton.sezm.so2_stack_fp16x3 import (
            mixing_stack_fp16x3,
        )
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            _mixing_stack_op,
        )

        lmax, focus_dim, n_focus = 2, 32, 1
        generator = torch.Generator(device="cuda").manual_seed(29)

        def stack_inputs(n_edge):
            m0, half = (lmax + 1) * focus_dim, lmax * focus_dim
            row = (3 * lmax + 1) * focus_dim
            u0 = torch.randn(n_focus, n_edge, row, device="cuda", generator=generator)
            alpha = (
                torch.rand(n_edge, n_focus, device="cuda", generator=generator) + 0.1
            )
            w0 = torch.randn(3, n_focus, m0, m0, device="cuda", generator=generator)
            bu = torch.randn(3, n_focus, half, half, device="cuda", generator=generator)
            bv = torch.randn(3, n_focus, half, half, device="cuda", generator=generator)
            w1 = torch.cat(
                [torch.cat([bu, bv], 3), torch.cat([-bv, bu], 3)], 2
            ).contiguous()
            gw = torch.randn(
                2, n_focus, focus_dim, half, device="cuda", generator=generator
            )
            return u0, alpha, w0 * 0.2, w1 * 0.2, gw * 0.3

        def make_fn(op):
            def fn(u0, alpha, w0, w1, gw):
                x_local = op(u0, alpha, w0, w1, gw, lmax, focus_dim, True)[0]
                return (x_local,)

            return fn

        for stack_op in (mixing_stack_fp16x3, _mixing_stack_op):
            with self.subTest(stack_op=getattr(stack_op, "__name__", str(stack_op))):
                fn = make_fn(stack_op)

                small = stack_inputs(40000)
                graph = make_fx(fn, tracing_mode="symbolic")(*small)
                compiled = torch.compile(graph, backend="inductor", dynamic=True)
                with torch.no_grad():
                    compiled(*small)
                    big = stack_inputs(9_700_000)
                    out_big = compiled(*big)[0]
                    eager_big = fn(*big)[0]
                torch.testing.assert_close(out_big, eager_big, atol=0.0, rtol=0.0)
                del big, out_big, eager_big
                torch.cuda.empty_cache()

    def test_value_path_selects_fp16x3_only_at_level_3(self):
        """The stack operator selection follows the gate level and the table."""
        import os
        from unittest import (
            mock,
        )

        from deepmd.pt_expt.kernels.triton.sezm.so2_stack_fp16x3 import (
            mixing_stack_fp16x3,
        )
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            _mixing_stack_op,
            make_triton_value_path,
        )

        def build_conv():
            return _build_so2_conv(self.LMAX, self.FOCUS_DIM, n_focus=self.N_FOCUS)

        with mock.patch.dict(os.environ, {"DP_TRITON_INFER": "3"}):
            entry = make_triton_value_path(build_conv())
        self.assertIs(entry._stack_op, mixing_stack_fp16x3)

        with mock.patch.dict(os.environ, {"DP_TRITON_INFER": "2"}):
            entry = make_triton_value_path(build_conv())
        self.assertIs(entry._stack_op, _mixing_stack_op)

    def test_unswept_shape_has_no_config_and_operator_refuses_it(self):
        from deepmd.pt_expt.kernels.triton.sezm.so2_stack_fp16x3 import (
            mixing_stack_fp16x3,
        )
        from deepmd.pt_expt.kernels.triton.sezm.tile_configs import (
            stack_fp16x3_configs,
        )

        self.assertIsNone(stack_fp16x3_configs(48, 3))
        row = (3 * 3 + 1) * 48
        u0 = torch.zeros(1, 8, row, device="cuda")
        alpha = torch.ones(8, 1, device="cuda")
        w0 = torch.zeros(3, 1, 4 * 48, 4 * 48, device="cuda")
        w1 = torch.zeros(3, 1, 6 * 48, 6 * 48, device="cuda")
        gw = torch.zeros(2, 1, 48, 3 * 48, device="cuda")
        with self.assertRaises(RuntimeError):
            mixing_stack_fp16x3(u0, alpha, w0, w1, gw, 3, 48, True)


class _TileConfigRuntimeIsolation(unittest.TestCase):
    """Base fixture: snapshot and restore the process-local runtime tables."""

    def setUp(self) -> None:
        from deepmd.pt_expt.kernels.triton.sezm import (
            tile_configs,
        )

        self.tile_configs = tile_configs
        saved = {family: dict(table) for family, table in tile_configs._RUNTIME.items()}

        def restore() -> None:
            for family, table in tile_configs._RUNTIME.items():
                table.clear()
                table.update(saved[family])

        self.addCleanup(restore)


class TestTileConfigLookup(_TileConfigRuntimeIsolation):
    """Device-independent resolution semantics of the launch-config tables.

    Configurations resolve through the process-local runtime registrations,
    then the built-in tables of the running GPU, then the family fallback;
    ``has_tile_config`` distinguishes "swept, default won" (an explicit
    ``None`` entry) from "never swept" so the freeze auto-tuner only sweeps
    genuinely uncovered keys.  These semantics hold identically on hosts
    without CUDA, where the built-in layer is empty.
    """

    def test_runtime_registration_precedes_builtin_and_none_means_default(self):
        tc = self.tile_configs
        # An unswept key resolves to the family fallback and reports uncovered.
        self.assertEqual(tc.gate_config(48, 3), (16, 8, 2))
        self.assertFalse(tc.has_tile_config("gate", (48, 3)))
        # A registration serves lookups and marks the key covered.
        tc.register_tile_configs("gate", {(48, 3): (32, 4, 1)})
        self.assertEqual(tc.gate_config(48, 3), (32, 4, 1))
        self.assertTrue(tc.has_tile_config("gate", (48, 3)))
        # A None registration records "swept, default won": the lookup keeps
        # the fallback while the key counts as covered.
        tc.register_tile_configs("rotate_mix_fwd", {(96, 3): None})
        self.assertEqual(tc.rotate_mix_fwd_config(96, 3), (2, 2))
        self.assertTrue(tc.has_tile_config("rotate_mix_fwd", (96, 3)))
        # Unknown families are rejected on every entry point.
        with self.assertRaises(ValueError):
            tc.register_tile_configs("bogus", {})
        with self.assertRaises(ValueError):
            tc.has_tile_config("bogus", (32, 3))
        with self.assertRaises(ValueError):
            tc._runtime_tile_configs("bogus")


@_GPU_KERNELS
class TestTileConfigLayering(_TileConfigRuntimeIsolation):
    """GPU-bound layering behaviour: built-in dispatch, collection, tuning."""

    def test_unknown_gpu_resolves_every_family_to_its_fallback(self):
        from unittest import (
            mock,
        )

        tc = self.tile_configs
        with mock.patch.object(tc, "_builtin_tables", return_value={}):
            self.assertEqual(tc.gate_config(32, 3), (16, 8, 2))
            self.assertEqual(tc.rotate_mix_fwd_config(64, 3), (2, 2))
            self.assertIsNone(tc.flash_bwd_block_config(64, 3))
            self.assertIsNone(tc.flash_bwd_edge_config(64, 3))
            self.assertIsNone(tc.stack_m0_gate_config(32, 3))
            self.assertEqual(tc.stack_fp32_configs(32, 3), ((64, 64, 32, 4, 2),) * 3)
            self.assertIsNone(tc.stack_fp16x3_configs(32, 3))
            self.assertFalse(tc.has_tile_config("gate", (32, 3)))
            # Runtime registrations still resolve on an untuned GPU.
            tc.register_tile_configs(
                "stack_fp16x3", {(32, 3): ((64, 64, 32, 4, 1),) * 4}
            )
            self.assertIsNotNone(tc.stack_fp16x3_configs(32, 3))

    def test_parity_stack_configs_resolve_before_the_plain_table(self):
        from unittest import (
            mock,
        )

        tc = self.tile_configs
        default = ((64, 64, 32, 4, 2),) * 3
        plain = ((64, 64, 32, 4, 3),) * 3
        parity = ((32, 32, 32, 4, 2),) * 3
        with mock.patch.object(tc, "_builtin_tables", return_value={}):
            self.assertEqual(tc.stack_fp32_configs(32, 1, True), default)
            tc.register_tile_configs("stack_fp32", {(32, 1): plain, (32, 3): plain})
            self.assertEqual(tc.stack_fp32_configs(32, 1, True), plain)
            tc.register_tile_configs(
                "stack_fp32_parity", {(32, 1): parity, (32, 3): None}
            )
            self.assertEqual(tc.stack_fp32_configs(32, 1, True), parity)
            self.assertEqual(tc.stack_fp32_configs(32, 1, False), plain)
            # A recorded default win of the parity weights hides the plain entry.
            self.assertEqual(tc.stack_fp32_configs(32, 3, True), default)
            self.assertEqual(tc.stack_fp32_configs(32, 3, False), plain)
            # A key without a parity record resolves through the plain table.
            self.assertEqual(tc.stack_fp32_configs(32, 2, True), default)

    def test_collect_model_shape_keys_reports_supported_convolutions(self):
        from deepmd.pt_expt.kernels.triton.sezm.sweep_tile_configs import (
            collect_model_shape_keys,
        )

        model = torch.nn.ModuleList(
            [
                _build_so2_conv(),
                _build_so2_conv(),  # duplicate shape, deduplicated
                _build_so2_conv(mmax=3),  # unsupported layout, contributes no key
                _build_so2_conv(parity=True),  # reflection-preserving weights, own key
            ]
        )
        self.assertEqual(
            collect_model_shape_keys(model),
            [(32, 3, 2, 1, False), (32, 3, 2, 1, True)],
        )

    def test_tune_missing_configs_sweeps_only_uncovered_groups(self):
        from dataclasses import (
            replace,
        )
        from unittest import (
            mock,
        )

        from deepmd.pt_expt.kernels.triton.sezm import (
            sweep_tile_configs,
        )

        tc = self.tile_configs
        # Cover the base pointwise and fp16x3 groups; leave the independent
        # point-recompute, fp32 and (C_wide, lmax) groups uncovered.
        tc.register_tile_configs("gate", {(48, 2): (16, 4, 1)})
        tc.register_tile_configs("stack_fp16x3", {(48, 2): None})
        calls: list[str] = []

        def fake_sweep(group, family, key):
            def run(cf, lmax, **kwargs):
                calls.append(group)
                return {family: {key: (4, 2, 1)}}

            return run

        def fake_flash_sweep(cf, lmax, **kwargs):
            calls.append("flash_bwd")
            return {
                "flash_bwd_edge": {(96, 2): (1, 1)},
                "flash_bwd_block": {(96, 2): None},
            }

        fake_sweeps = {
            "pointwise": fake_sweep("pointwise", "gate", (48, 2)),
            "point_recompute": fake_sweep(
                "point_recompute", "point_recompute", (48, 2)
            ),
            "rotate_fwd": fake_sweep("rotate_fwd", "rotate_mix_fwd", (96, 2)),
            "rotate_bwd": fake_sweep("rotate_bwd", "rotate_mix_bwd_block", (96, 2)),
            "flash_bwd": fake_flash_sweep,
            "fp32": fake_sweep("fp32", "stack_fp32", (48, 2)),
            "fp32_parity": fake_sweep("fp32_parity", "stack_fp32_parity", (48, 2)),
            "m0_gate": fake_sweep("m0_gate", "stack_m0_gate", (48, 2)),
            "fp16x3": fake_sweep("fp16x3", "stack_fp16x3", (48, 2)),
            "fp16x3_parity": fake_sweep(
                "fp16x3_parity", "stack_fp16x3_parity", (48, 2)
            ),
        }
        fake_specs = {
            name: replace(spec, sweep=fake_sweeps[name])
            for name, spec in sweep_tile_configs._SWEEP_SPECS.items()
            # Training-profile families are tuned by explicit sweep runs and
            # are outside the freeze auto-tuner under test.
            if not spec.train_only
        }
        shape_keys = [(48, 2, 2, 1, False)]
        with mock.patch.dict(sweep_tile_configs._SWEEP_SPECS, fake_specs, clear=True):
            registered = sweep_tile_configs.tune_missing_configs(
                shape_keys, level=2, device="cuda"
            )
        self.assertEqual(
            sorted(calls),
            [
                "flash_bwd",
                "fp32",
                "m0_gate",
                "point_recompute",
                "rotate_bwd",
                "rotate_fwd",
            ],
        )
        self.assertEqual(
            sorted(registered),
            [
                "flash_bwd_block",
                "flash_bwd_edge",
                "point_recompute",
                "rotate_mix_bwd_block",
                "rotate_mix_fwd",
                "stack_fp32",
                "stack_m0_gate",
            ],
        )
        # Every level-2 group is covered, while the pre-registered fp16x3 key
        # covers the only additional level-3 group.
        calls.clear()
        with mock.patch.dict(sweep_tile_configs._SWEEP_SPECS, fake_specs, clear=True):
            self.assertEqual(
                sweep_tile_configs.tune_missing_configs(
                    shape_keys, level=3, device="cuda"
                ),
                {},
            )
        self.assertEqual(calls, [])
        # Levels below 2 never sweep.
        with mock.patch.dict(sweep_tile_configs._SWEEP_SPECS, fake_specs, clear=True):
            self.assertEqual(
                sweep_tile_configs.tune_missing_configs(
                    [(64, 5, 2, 1, False)], level=1, device="cuda"
                ),
                {},
            )
        self.assertEqual(calls, [])

    def test_tune_missing_configs_runs_the_real_flash_bwd_sweep(self):
        """The flash-backward sweep launches the kernels it tunes.

        The other tuning tests replace every sweep with a fake, so a sweep
        launch that drifts from its kernel signature (as happened when the
        ``PACKED`` layout flag and the Wigner strides were added to the
        flash-attention backward kernels) is only caught by running the real
        sweep once.  The built-in tables are hidden so the key is uncovered on
        every GPU, and the edge count is kept tiny because the launch contract,
        not the timing, is under test; the winners are therefore only checked
        for membership in the candidate sets.
        """
        import itertools
        from unittest import (
            mock,
        )

        from deepmd.pt_expt.kernels.triton.sezm import (
            sweep_tile_configs,
        )

        tc = self.tile_configs
        specs = {"flash_bwd": sweep_tile_configs._SWEEP_SPECS["flash_bwd"]}
        with (
            mock.patch.object(tc, "_builtin_tables", return_value={}),
            mock.patch.dict(sweep_tile_configs._SWEEP_SPECS, specs, clear=True),
        ):
            registered = sweep_tile_configs.tune_missing_configs(
                [(32, 2, 1, 1, False)], level=2, device="cuda", n_edge=4096
            )
        key = (32, 2)
        self.assertEqual(sorted(registered), ["flash_bwd_block", "flash_bwd_edge"])
        self.assertIn(
            registered["flash_bwd_edge"][key],
            set(itertools.product((1, 2, 4), (1, 2))),
        )
        block = registered["flash_bwd_block"][key]
        self.assertTrue(
            block is None or block in set(sweep_tile_configs._EDGE_BLOCK_CANDIDATES)
        )
        self.assertTrue(tc.has_tile_config("flash_bwd_edge", key))
        self.assertTrue(tc.has_tile_config("flash_bwd_block", key))

    def test_tune_missing_configs_runs_the_real_fp16x3_sweep(self):
        """The fp16x3 sweep validates a candidate and compares the stack routes.

        A single pipeliner-free candidate is swept, so the sweep reaches its
        whole-force-path comparison with the fp32 stack and records either
        the candidate or ``None``.
        """
        import contextlib
        import io
        from unittest import (
            mock,
        )

        from deepmd.pt_expt.kernels.triton.sezm import (
            sweep_tile_configs,
        )

        tc = self.tile_configs
        config = (64, 64, 32, 4, 1)
        specs = {"fp16x3": sweep_tile_configs._SWEEP_SPECS["fp16x3"]}
        with (
            mock.patch.object(tc, "_builtin_tables", return_value={}),
            mock.patch.dict(sweep_tile_configs._SWEEP_SPECS, specs, clear=True),
            mock.patch.object(sweep_tile_configs, "_FP16X3_GEMM_CANDIDATES", (config,)),
            mock.patch.object(sweep_tile_configs, "_FP16X3_PIN_CANDIDATES", (config,)),
            mock.patch.object(sweep_tile_configs, "_FP16X3_FINITE_EDGES", ()),
            contextlib.redirect_stdout(io.StringIO()) as report,
        ):
            registered = sweep_tile_configs.tune_missing_configs(
                [(32, 2, 1, 1, False)], level=3, device="cuda", n_edge=16384
            )
        self.assertIn("[stack whole force path:", report.getvalue())
        key = (32, 2)
        self.assertEqual(sorted(registered), ["stack_fp16x3"])
        self.assertIn(registered["stack_fp16x3"][key], (None, (config,) * 4))
        self.assertTrue(tc.has_tile_config("stack_fp16x3", key))


class TestParityTileConfigs(_TileConfigRuntimeIsolation):
    """Launch tables of the parity weights, resolved without a GPU."""

    def test_blackwell_table_covers_the_preset_parity_shapes(self):
        from deepmd.utils.model_preset_data import (
            _DPA45_GRADES,
        )

        expected = set()
        for grade in _DPA45_GRADES.values():
            descriptor = grade["descriptor"]
            focus_dim = descriptor.get("focus_dim") or descriptor["channels"]
            expected.update((focus_dim, lmax) for lmax in descriptor["l_schedule"])
        table = self.tile_configs._match_builtin_tables(
            "NVIDIA RTX PRO 6000 Blackwell Server Edition"
        )
        self.assertLessEqual(expected, set(table["stack_fp32_parity"]))

    @unittest.skipUnless(TRITON_AVAILABLE, "the sweep module requires Triton")
    def test_tune_missing_configs_routes_by_parity(self):
        from dataclasses import (
            replace,
        )
        from unittest import (
            mock,
        )

        from deepmd.pt_expt.kernels.triton.sezm import (
            sweep_tile_configs,
        )

        calls: list[str] = []

        def fake_sweep(group, family):
            def run(cf, lmax, **kwargs):
                calls.append(group)
                return {family: {(cf, lmax): (4, 2, 1)}}

            return run

        specs = sweep_tile_configs._SWEEP_SPECS
        fake_specs = {
            "fp32": replace(specs["fp32"], sweep=fake_sweep("fp32", "stack_fp32")),
            "fp32_parity": replace(
                specs["fp32_parity"],
                sweep=fake_sweep("fp32_parity", "stack_fp32_parity"),
            ),
        }

        def tune(shape_keys):
            with (
                mock.patch.object(
                    self.tile_configs, "_builtin_tables", return_value={}
                ),
                mock.patch.dict(specs, fake_specs, clear=True),
                mock.patch.object(torch.cuda, "get_device_name", return_value="test"),
            ):
                return sweep_tile_configs.tune_missing_configs(
                    shape_keys, level=2, device="cuda"
                )

        self.assertEqual(sorted(tune([(48, 2, 2, 1, False)])), ["stack_fp32"])
        self.assertEqual(calls, ["fp32"])
        # The plain record of a key does not cover the parity weights of it.
        calls.clear()
        self.assertEqual(sorted(tune([(48, 2, 2, 1, True)])), ["stack_fp32_parity"])
        self.assertEqual(calls, ["fp32_parity"])
        calls.clear()
        self.assertEqual(tune([(48, 2, 2, 1, True), (48, 2, 2, 1, False)]), {})
        self.assertEqual(calls, [])

    def test_fp16x3_parity_resolves_only_through_its_own_family(self):
        from unittest import (
            mock,
        )

        key = (48, 2)
        plain = ((64, 64, 32, 4, 1),) * 4
        parity = ((64, 128, 32, 4, 3),) * 4
        configs = self.tile_configs.stack_fp16x3_configs
        with mock.patch.object(self.tile_configs, "_builtin_tables", return_value={}):
            self.tile_configs.register_tile_configs("stack_fp16x3", {key: plain})
            # The validation of the plain layout does not cover the parity launch.
            self.assertEqual(configs(*key), plain)
            self.assertIsNone(configs(*key, True))
            self.tile_configs.register_tile_configs(
                "stack_fp16x3_parity", {key: parity}
            )
            self.assertEqual(configs(*key, True), parity)
            self.assertEqual(configs(*key), plain)

    @unittest.skipUnless(TRITON_AVAILABLE, "the sweep module requires Triton")
    def test_tune_missing_configs_routes_fp16x3_by_parity(self):
        from dataclasses import (
            replace,
        )
        from unittest import (
            mock,
        )

        from deepmd.pt_expt.kernels.triton.sezm import (
            sweep_tile_configs,
        )

        calls: list[str] = []

        def fake_sweep(group, family):
            def run(cf, lmax, **kwargs):
                calls.append(group)
                return {family: {(cf, lmax): (4, 2, 1)}}

            return run

        specs = sweep_tile_configs._SWEEP_SPECS
        fake_specs = {
            group: replace(
                specs[group], sweep=fake_sweep(group, specs[group].sentinel_family)
            )
            for group in ("fp16x3", "fp16x3_parity")
        }

        def tune(shape_keys, level):
            with (
                mock.patch.object(
                    self.tile_configs, "_builtin_tables", return_value={}
                ),
                mock.patch.dict(specs, fake_specs, clear=True),
                mock.patch.object(torch.cuda, "get_device_name", return_value="test"),
            ):
                return sweep_tile_configs.tune_missing_configs(
                    shape_keys, level=level, device="cuda"
                )

        # The fp16x3 stack is a level-3 feature, and each layout is swept apart.
        self.assertEqual(tune([(48, 2, 2, 1, True)], 2), {})
        self.assertEqual(sorted(tune([(48, 2, 2, 1, False)], 3)), ["stack_fp16x3"])
        self.assertEqual(calls, ["fp16x3"])
        calls.clear()
        self.assertEqual(
            sorted(tune([(48, 2, 2, 1, True)], 3)), ["stack_fp16x3_parity"]
        )
        self.assertEqual(calls, ["fp16x3_parity"])

    def test_value_path_selects_fp16x3_by_weight_layout(self):
        import os
        from unittest import (
            mock,
        )

        from deepmd.pt_expt.kernels.triton.sezm.so2_stack_fp16x3 import (
            mixing_stack_fp16x3,
        )
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            make_triton_value_path,
        )

        key = (32, 2)
        config = ((64, 64, 32, 4, 1),) * 4

        def selects_fp16x3(parity):
            # The convolution reads the inference level when it is built.
            with mock.patch.dict(os.environ, {"DP_TRITON_INFER": "3"}):
                conv = _build_so2_conv(key[1], key[0], parity=parity)
                entry = make_triton_value_path(conv)
            if entry is None:
                self.skipTest("the fused value path is unavailable")
            return entry._stack_op is mixing_stack_fp16x3

        with mock.patch.object(self.tile_configs, "_builtin_tables", return_value={}):
            self.assertFalse(selects_fp16x3(False))
            self.assertFalse(selects_fp16x3(True))
            # A validated plain entry does not cover the parity launch.
            self.tile_configs.register_tile_configs("stack_fp16x3", {key: config})
            self.assertTrue(selects_fp16x3(False))
            self.assertFalse(selects_fp16x3(True))
            self.tile_configs.register_tile_configs(
                "stack_fp16x3_parity", {key: config}
            )
            self.assertTrue(selects_fp16x3(True))


@_GPU_KERNELS
class TestSeZMTritonRotMixBwdFused(unittest.TestCase):
    """Cross-check the fused rotate+mix backward against the unfused pair.

    The fused kernel replaces ``_rotate_mix_bwd_*`` + ``_segment_sum`` and
    must not materialize ``gxe``.  ``grad_wigner``/``grad_kc`` use the same
    per-edge math but are scheduled differently (shared-row broadcast vs
    per-edge tile), so all three outputs are compared at fp32-rounding
    tolerance; ``grad_x`` additionally changes its per-segment
    accumulation order.  The dispatch checks count the launches of every
    backward operator, so the fused path is proven to run the fused kernel
    alone.
    """

    CASES: typing.ClassVar[list[tuple]] = [
        # (lmax, channels, n_focus, rank)
        (1, 32, 1, 0),
        (2, 32, 1, 1),
        (3, 64, 2, 1),  # production shape (C_wide = 128, lmax = 3)
        (4, 64, 1, 1),
        # non-power-of-two C_wide exercises the PADDED channel lanes
        (2, 24, 2, 1),  # C_wide = 48
        (1, 40, 1, 0),
        # rank 2 exercises the rank-indexed cb/cb and flattened kc addressing
        (2, 32, 1, 2),
    ]

    # Launch counts the dispatch checks compare (see ``_record_backward``).
    FUSED_ONLY: typing.ClassVar[dict] = {"fused": 1, "bwd": 0, "segment_sum": 0}
    UNFUSED_PAIR: typing.ClassVar[dict] = {"fused": 0, "bwd": 1, "segment_sum": 1}

    N_NODE = 512
    N_EDGE = 20000

    def _inputs(self, lmax, channels, n_focus, rank, wigner_lmax=None):
        """Random operands; ``wigner_lmax`` builds a wider Wigner cache.

        A block below the working degree of its descriptor receives Wigner
        matrices built at the working degree and reads their leading
        ``(lmax + 1) ** 2`` rows and columns; ``wigner_lmax > lmax`` builds
        such a cache, higher-degree blocks populated.
        """
        generator = torch.Generator(device="cuda").manual_seed(1234 + lmax)
        dim = (lmax + 1) ** 2
        c_wide = channels * n_focus
        row = (3 * lmax + 1) * channels
        x = torch.randn(self.N_NODE, dim, c_wide, device="cuda", generator=generator)
        src = torch.randint(
            0, self.N_NODE, (self.N_EDGE,), device="cuda", generator=generator
        )
        grad_u = (
            torch.randn(n_focus, self.N_EDGE, row, device="cuda", generator=generator)
            * 0.3
        )
        if rank == 0:
            kc = (
                torch.randn(
                    self.N_EDGE, lmax + 1, c_wide, device="cuda", generator=generator
                )
                * 0.2
            )
            cb = torch.zeros(1, c_wide, device="cuda")
        else:
            # rank-R factorized kernel: kc is (E, KSZ * rank) flattened and
            # cb is (rank, C_wide); the kernels index both by the leading
            # rank, so undersized rank-1 buffers would read/write out of
            # bounds (the reference reshape rejects the element count).
            ksz = (lmax + 1) ** 2 + lmax**2
            kc = (
                torch.randn(self.N_EDGE, ksz * rank, device="cuda", generator=generator)
                * 0.2
            )
            cb = torch.randn(rank, c_wide, device="cuda", generator=generator) * 0.1
        # Structural block-diagonal Wigner-D values (zeros elsewhere), so
        # the gw comparison covers exactly the stored entries.
        wigner = _block_diagonal_wigner(
            self.N_EDGE,
            lmax if wigner_lmax is None else wigner_lmax,
            "cuda",
            torch.float32,
            generator,
        )
        return grad_u, x, src, wigner, kc, cb

    def _csr(self, src):
        """Source-segment CSR view ``(order, row_ptr)`` of ``src``."""
        src_order = torch.argsort(src)
        boundaries = torch.arange(self.N_NODE + 1, device=src.device, dtype=src.dtype)
        return src_order, torch.searchsorted(src.index_select(0, src_order), boundaries)

    def test_fused_matches_unfused_across_family(self):
        from deepmd.pt_expt.kernels.triton.sezm import so2_value_path as vp

        for lmax, channels, n_focus, rank in self.CASES:
            with self.subTest(case=(lmax, channels, n_focus, rank)):
                grad_u, x, src, wigner, kc, cb = self._inputs(
                    lmax, channels, n_focus, rank
                )
                order, row_ptr = self._csr(src)

                gxe, gw_ref, gkc_ref = vp._rotate_mix_bwd_op(
                    grad_u, x, src, wigner, kc, cb, lmax, n_focus, rank
                )
                gx_ref = vp._segment_sum_op(gxe, order, row_ptr)

                # The fused kernel supports rank <= 1 (the dispatch
                # contract keeps rank >= 2 on the unfused pair), so rank 2
                # checks the unfused kernels against the eager reference.
                # The Wigner gradient is compared on the structural block
                # diagonal: the kernel promises only those entries, while
                # the dense reference also returns off-block ones.
                if rank > 1:
                    gxe_e, gw_e, gkc_e = vp._rotate_mix_backward_reference(
                        grad_u, x, src, wigner, kc, cb, lmax, n_focus, rank
                    )
                    torch.testing.assert_close(gkc_ref, gkc_e, atol=1e-5, rtol=1e-5)
                    mask = _block_mask(lmax, "cuda")
                    torch.testing.assert_close(
                        gw_ref * mask, gw_e * mask, atol=1e-5, rtol=1e-5
                    )
                    gx_e = torch.zeros(
                        self.N_NODE,
                        (lmax + 1) ** 2,
                        channels * n_focus,
                        device="cuda",
                    ).index_add_(0, src, gxe_e)
                    torch.testing.assert_close(gx_ref, gx_e, atol=1e-4, rtol=1e-4)
                    continue

                gx_fused, gw_fused, gkc_fused = vp._rotate_mix_bwd_fused_op(
                    grad_u,
                    x,
                    src,
                    wigner,
                    kc,
                    cb,
                    order,
                    row_ptr,
                    lmax,
                    n_focus,
                    rank,
                )

                gw_scale = gw_ref.abs().max().item()
                torch.testing.assert_close(
                    gw_fused, gw_ref, atol=1e-6 * max(gw_scale, 1.0), rtol=1e-5
                )
                gkc_scale = gkc_ref.abs().max().item()
                torch.testing.assert_close(
                    gkc_fused, gkc_ref, atol=1e-6 * max(gkc_scale, 1.0), rtol=1e-5
                )
                scale = gx_ref.abs().max().item()
                torch.testing.assert_close(
                    gx_fused, gx_ref, atol=1e-5 * max(scale, 1.0), rtol=1e-5
                )

    def _record_backward(self, run):
        """Run ``run()`` while counting the rotate-mix backward launches.

        Returns ``(counts, result)``: launch counts keyed by ``fused`` (the
        fused backward), ``bwd`` (the per-edge backward) and
        ``segment_sum``, and the value of ``run()``.  The fused path must
        launch the fused kernel alone -- the pair it replaces is the HBM
        round-trip the fusion exists to remove -- so every dispatch check
        compares whole count dicts, both sides.
        """
        from deepmd.pt_expt.kernels.triton.sezm import so2_value_path as vp

        counts = {"fused": 0, "bwd": 0, "segment_sum": 0}

        def counting(name, key):
            original = getattr(vp, name)

            def recorder(*args, **kwargs):
                counts[key] += 1
                return original(*args, **kwargs)

            return mock.patch.object(vp, name, side_effect=recorder)

        with contextlib.ExitStack() as stack:
            for name, key in (
                ("_rotate_mix_bwd_fused_op", "fused"),
                ("_rotate_mix_bwd_op", "bwd"),
                ("_segment_sum_op", "segment_sum"),
            ):
                stack.enter_context(counting(name, key))
            result = run()
        torch.cuda.synchronize()
        return counts, result

    def _clear_and_restore_levels(self):
        """Clear both Triton level variables; restore the prior values on exit.

        The override is registered as a cleanup, so the configured
        environment survives even when an assertion fails mid-test.
        """
        import os

        saved = {
            name: os.environ.get(name)
            for name in ("DP_TRITON_INFER", "DP_TRITON_TRAIN")
        }

        def restore():
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

        for name in saved:
            os.environ.pop(name, None)
        self.addCleanup(restore)

    def test_autograd_branch_follows_forward_level(self):
        """The autograd backward dispatches on the level the forward was given.

        The level argument stands in for the per-block value captured at
        construction; the ambient environment is cleared to zero throughout
        so the check proves the argument (not the environment) governs.
        """
        from deepmd.pt_expt.kernels.triton.sezm import so2_value_path as vp

        # Scope the override: the cleared levels are restored even when an
        # assertion fails, so later tests keep the configured environment.
        self._clear_and_restore_levels()
        lmax, channels, n_focus, rank = 3, 32, 2, 1
        grad_u, x, src, wigner, kc, cb = self._inputs(lmax, channels, n_focus, rank)
        src_order, src_rowptr = self._csr(src)

        grads, launches = {}, {}
        for level in (0, 1):
            xg = x.clone().requires_grad_(True)
            wg = wigner.clone().requires_grad_(True)
            kg = kc.clone().requires_grad_(True)
            out = vp._rotate_mix_op(
                xg, src, src_order, src_rowptr, wg, kg, cb, lmax, n_focus, rank, level
            )
            launches[level], grads[level] = self._record_backward(
                lambda: torch.autograd.grad(
                    out, [xg, wg, kg], grad_u, retain_graph=True
                )
            )
        # The counting stand-ins prove the selection happened: level 1
        # launches the fused kernel and nothing else, level 0 the unfused
        # pair.  Gradient equality alone could pass with both levels on one
        # path, or with the fused path also running the pair it replaces.
        self.assertEqual(launches[0], self.UNFUSED_PAIR)
        self.assertEqual(launches[1], self.FUSED_ONLY)
        # All three agree at fp32 rounding level: grad_x by accumulation
        # order, gw/gkc by instruction scheduling of the same math.
        scale = grads[0][0].abs().max().item()
        torch.testing.assert_close(
            grads[1][0], grads[0][0], atol=1e-5 * max(scale, 1.0), rtol=1e-5
        )
        for i in (1, 2):
            s_i = grads[0][i].abs().max().item()
            torch.testing.assert_close(
                grads[1][i], grads[0][i], atol=1e-6 * max(s_i, 1.0), rtol=1e-5
            )

    def test_low_precision_operands_keep_the_unfused_pair(self):
        """Low-precision operands never reach the fused backward.

        The forward registers a CUDA autocast rule to BF16, so an autocast
        region hands this backward low-precision operands.  The fused kernel
        types each product at the operand precision, unlike the per-edge
        kernel it replaces outside the edge-block win list (the production
        ``C_wide = 128, lmax = 3`` key among them), which upcasts every
        operand first; under BF16 or FP16 the two no longer agree at
        fp32-rounding level.  The backward therefore serves fp32 operands
        only.  Every other precision keeps the unfused pair it selected
        before the fused kernel existed -- for operands an autocast region
        cast and for operands that are already low precision alike.
        """
        from deepmd.pt_expt.kernels.triton.sezm import so2_value_path as vp

        self._clear_and_restore_levels()
        # (lmax, channels, n_focus, rank): the production shape (C_wide = 128,
        # served by the per-edge kernel), a C_wide = 64 shape (the edge-block
        # kernel where the device table lists it) and the rank-0 arm.
        for case in ((3, 64, 2, 1), (2, 32, 1, 1), (3, 32, 1, 0)):
            lmax, channels, n_focus, rank = case
            grad_u, x, src, wigner, kc, cb = self._inputs(*case)
            src_order, src_rowptr = self._csr(src)

            def forward(xg, wg, kg, basis):
                return vp._rotate_mix_op(
                    xg,
                    src,
                    src_order,
                    src_rowptr,
                    wg,
                    kg,
                    basis,
                    lmax,
                    n_focus,
                    rank,
                    1,
                )

            def pair(cotangent, xg, wg, kg, basis):
                """The unfused pair, launched directly."""
                grad_x_edge, grad_wigner, grad_kc = vp._rotate_mix_bwd_op(
                    cotangent, xg, src, wg, kg, basis, lmax, n_focus, rank
                )
                return (
                    vp._segment_sum_op(grad_x_edge, src_order, src_rowptr),
                    grad_wigner,
                    grad_kc,
                )

            # Control: fp32 operands at level 1 do take the fused path.
            leaves = tuple(t.clone().requires_grad_(True) for t in (x, wigner, kc))
            out = forward(*leaves, cb)
            counts, _grads = self._record_backward(
                lambda: torch.autograd.grad(out, list(leaves), grad_u)
            )
            self.assertEqual(counts, self.FUSED_ONLY, "precondition: fp32 fuses")

            for dtype in (torch.bfloat16, torch.float16):
                with self.subTest(case=case, dtype=dtype, entry="operands"):
                    low = tuple(t.to(dtype) for t in (x, wigner, kc))
                    basis, cotangent = cb.to(dtype), grad_u.to(dtype)

                    # Why the gate exists: on the same low-precision values the
                    # fused kernel and the per-edge kernel disagree far beyond
                    # fp32 rounding (about 4e-3 relative under BF16 and 5e-4
                    # under FP16, against 1e-7 in fp32).  Should this ever
                    # fail, the fused kernel has started to upcast and the
                    # fp32 gate in ``_rotate_mix_backward`` can be lifted.
                    with mock.patch.object(
                        vp, "rotate_mix_bwd_block_config", return_value=None
                    ):
                        reference = pair(cotangent, *low, basis)
                    fused = vp._rotate_mix_bwd_fused_op(
                        cotangent,
                        low[0],
                        src,
                        low[1],
                        low[2],
                        basis,
                        src_order,
                        src_rowptr,
                        lmax,
                        n_focus,
                        rank,
                    )
                    magnitude = max(float(t.float().abs().max()) for t in reference)
                    discrepancy = max(
                        float((a.float() - b.float()).abs().max())
                        for a, b in zip(fused, reference, strict=True)
                    )
                    self.assertGreater(discrepancy, 1e-4 * magnitude)

                    low_leaves = tuple(t.requires_grad_(True) for t in low)
                    out = forward(*low_leaves, basis)
                    counts, grads = self._record_backward(
                        lambda: torch.autograd.grad(out, list(low_leaves), cotangent)
                    )
                    self.assertEqual(counts, self.UNFUSED_PAIR)
                    for got, want in zip(
                        grads, pair(cotangent, *low_leaves, basis), strict=True
                    ):
                        self.assertEqual(got.dtype, dtype)
                        self.assertTrue(bool(torch.isfinite(got).all()))
                        self.assertTrue(torch.equal(got, want))

            # The real entry: inside a CUDA autocast region the forward's
            # registered rule hands the backward BF16 operands.
            with self.subTest(case=case, entry="autocast"):
                leaves = tuple(t.clone().requires_grad_(True) for t in (x, wigner, kc))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = forward(*leaves, cb)
                self.assertEqual(
                    out.dtype, torch.bfloat16, "precondition: autocast did cast"
                )
                counts, grads = self._record_backward(
                    lambda: torch.autograd.grad(out, list(leaves), grad_u.to(out.dtype))
                )
                self.assertEqual(counts, self.UNFUSED_PAIR)
                for got in grads:
                    self.assertEqual(got.dtype, torch.float32)
                    self.assertTrue(bool(torch.isfinite(got).all()))

    @_GPU_KERNELS
    def test_traced_force_loss_keeps_the_unfused_path(self):
        """Traced force loss: the backward runs as a plain compiled function.

        The tracers compile the backward with grad mode disabled and hand
        it a cotangent that is still part of the outer graph --
        ``autograd.grad(create_graph=True)`` cannot emulate this (the
        engine re-enables grad inside an eager double backward), so the
        check drives the backward function directly under ``no_grad``
        with a requiring cotangent, exactly the shape the tracer
        executes.  The fused operator registers no next-derivative
        formula, so a requiring cotangent must keep the unfused pair.
        """
        from types import (
            SimpleNamespace,
        )

        from deepmd.pt_expt.kernels.triton.sezm import so2_value_path as vp

        self._clear_and_restore_levels()
        lmax, channels, n_focus, rank = 3, 32, 2, 1
        grad_u, x, src, wigner, kc, cb = self._inputs(lmax, channels, n_focus, rank)
        src_order, src_rowptr = self._csr(src)

        xg = x.clone().requires_grad_(True)
        wg = wigner.clone().requires_grad_(True)
        kg = kc.clone().requires_grad_(True)
        out = vp._rotate_mix_op(
            xg, src, src_order, src_rowptr, wg, kg, cb, lmax, n_focus, rank, 1
        )

        holder = []
        ctx = SimpleNamespace(
            save_for_backward=lambda *ts: holder.append(ts),
            # The unfused path reads the tracer's training requirements
            # from the context (all tensor inputs require grad here).
            needs_input_grad=(
                True,
                True,
                False,
                False,
                True,
                True,
                True,
                False,
                False,
                False,
                False,
            ),
        )
        vp._rotate_mix_setup_context(
            ctx,
            (xg, src, src_order, src_rowptr, wg, kg, cb, lmax, n_focus, rank, 1),
            out,
        )
        ctx.saved_tensors = holder[0]
        cot = grad_u.clone().requires_grad_(True)

        def _backward():
            with torch.no_grad():
                return vp._rotate_mix_backward(ctx, cot)

        counts, grads = self._record_backward(_backward)
        self.assertEqual(
            counts, self.UNFUSED_PAIR, "a requiring cotangent must keep the pair"
        )
        ref = torch.autograd.grad(out, [xg, wg, kg], grad_u, retain_graph=True)
        # The backward returns one gradient per forward input: x, wigner
        # and kc live at positions 0, 4 and 5 of the 11-tuple.
        scale = ref[0].abs().max().item()
        torch.testing.assert_close(
            grads[0], ref[0], atol=1e-5 * max(scale, 1.0), rtol=1e-5
        )
        for got, want in ((grads[4], ref[1]), (grads[5], ref[2])):
            s_i = want.abs().max().item()
            torch.testing.assert_close(got, want, atol=1e-6 * max(s_i, 1.0), rtol=1e-5)

    def test_higher_order_backward_preserved_at_level_one(self):
        """At level 1, ``create_graph=True`` keeps the supported path.

        The fused operator registers only a fake (meta) implementation and
        no next-derivative formula; the backward of the backward must
        therefore route through the unfused backward + segment-sum pair
        even with the level-1 selection active.  The counting stand-ins
        assert the fused backward never launches during the first order,
        and the second-order results agree with a level-0 run.
        """
        from deepmd.pt_expt.kernels.triton.sezm import so2_value_path as vp

        lmax, channels, n_focus, rank = 3, 32, 2, 1
        grad_u, x, src, wigner, kc, cb = self._inputs(lmax, channels, n_focus, rank)
        src_order, src_rowptr = self._csr(src)

        second, launches = {}, {}
        for level in (0, 1):
            xg = x.clone().requires_grad_(True)
            wg = wigner.clone().requires_grad_(True)
            kg = kc.clone().requires_grad_(True)
            out = vp._rotate_mix_op(
                xg, src, src_order, src_rowptr, wg, kg, cb, lmax, n_focus, rank, level
            )
            launches[level], (g1,) = self._record_backward(
                lambda: torch.autograd.grad(
                    out, xg, grad_u, create_graph=True, retain_graph=True
                )
            )
            second[level] = torch.autograd.grad(g1.sum(), [wg, kg])
        self.assertEqual(launches[0], self.UNFUSED_PAIR)
        self.assertEqual(launches[1], self.UNFUSED_PAIR)
        for i in (0, 1):
            s_i = second[0][i].abs().max().item()
            torch.testing.assert_close(
                second[1][i],
                second[0][i],
                atol=1e-6 * max(s_i, 1.0),
                rtol=1e-5,
            )

    def test_rank_above_one_falls_back_at_level_one(self):
        """``rank > 1`` never takes the fused path, level or not.

        The rank guard stands even with the level-1 selection active; the
        counting stand-ins assert the unfused chain, and the rank>1 chain
        is not bitwise deterministic across runs, so agreement between the
        two levels is checked at fp32-rounding tolerance.
        """
        from deepmd.pt_expt.kernels.triton.sezm import so2_value_path as vp

        lmax, channels, n_focus, rank = 3, 32, 2, 2
        grad_u, x, src, wigner, kc, cb = self._inputs(lmax, channels, n_focus, rank)
        src_order, src_rowptr = self._csr(src)

        grads, launches = {}, {}
        for level in (0, 1):
            xg = x.clone().requires_grad_(True)
            out = vp._rotate_mix_op(
                xg,
                src,
                src_order,
                src_rowptr,
                wigner,
                kc,
                cb,
                lmax,
                n_focus,
                rank,
                level,
            )
            launches[level], (grads[level],) = self._record_backward(
                lambda: torch.autograd.grad(out, xg, grad_u, retain_graph=True)
            )
        self.assertEqual(launches[0], self.UNFUSED_PAIR)
        self.assertEqual(launches[1], self.UNFUSED_PAIR)
        s_i = grads[0].abs().max().item()
        torch.testing.assert_close(
            grads[1], grads[0], atol=1e-6 * max(s_i, 1.0), rtol=1e-5
        )

    def test_backward_retains_construction_level_across_env_restore(self):
        """The wrapper's captured level governs the backward, not ambient env.

        A module constructed with ``DP_TRITON_INFER=1`` keeps its Triton
        forward after the environment is restored to the default; its
        backward must retain the same selection instead of rereading the
        (now zero) ambient level and silently falling back.  The forward
        hands the backward the training level in training mode and the
        inference level otherwise, so each mode is checked against both
        captured levels: the level of the other mode must not leak in.
        The Wigner cache is one degree wider than the block, so the entry
        the model calls is checked handing a wider cache to the fused
        kernel, and the fused and unfused selections of each mode must
        agree on it.
        """
        from types import (
            SimpleNamespace,
        )

        from deepmd.pt_expt.kernels.triton.sezm import so2_value_path as vp

        # Scope the ambient-env restore once: the cleared levels come back
        # even when a subTest assertion fails.
        self._clear_and_restore_levels()
        lmax, channels, n_focus, rank = 3, 32, 2, 0
        grad_u, x, src, wigner, kc, cb = self._inputs(
            lmax, channels, n_focus, rank, wigner_lmax=lmax + 1
        )
        src_order, src_rowptr = self._csr(src)
        edge_cache = SimpleNamespace(
            src=src,
            D_full=wigner,
            csr_cache={"src": (src_order, src_rowptr)},
        )
        radial_feat = kc
        node_grads = {}

        # (mode, captured training level, captured inference level)
        for training, train_level, infer_level in (
            (False, 0, 1),
            (False, 0, 0),
            (True, 1, 0),
            (True, 0, 1),
        ):
            with self.subTest(
                training=training,
                triton_train_level=train_level,
                triton_infer_level=infer_level,
            ):
                conv = SimpleNamespace(
                    radial_hidden_proj=None,
                    radial_degree_mixer=None,
                    lmax=lmax,
                    n_focus=n_focus,
                    training=training,
                    triton_infer_level=infer_level,
                    triton_train_level=train_level,
                )
                wrapper = vp._TritonRotateMix(conv)
                xg = x.clone().requires_grad_(True)
                out, _rad = wrapper(xg, edge_cache, radial_feat)
                counts, grads = self._record_backward(
                    lambda: torch.autograd.grad(
                        out, xg, grad_u.reshape(out.shape), retain_graph=True
                    )
                )
                # An ordinary first-order backward runs with grad mode off and
                # a cotangent outside the graph in both modes, so the mode's
                # own level selects the fused kernel.
                selected = train_level if training else infer_level
                self.assertEqual(
                    counts, self.FUSED_ONLY if selected >= 1 else self.UNFUSED_PAIR
                )
                node_grads[(training, train_level, infer_level)] = grads[0]

        for fused_key, unfused_key in (
            ((False, 0, 1), (False, 0, 0)),
            ((True, 1, 0), (True, 0, 1)),
        ):
            fused, unfused = node_grads[fused_key], node_grads[unfused_key]
            scale = unfused.abs().max().item()
            torch.testing.assert_close(
                fused, unfused, atol=1e-5 * max(scale, 1.0), rtol=1e-5
            )

    def test_fused_serves_a_wider_wigner_cache(self):
        """A Wigner cache built at a higher degree serves the same way.

        A block below the working degree of its descriptor receives Wigner
        matrices of the working degree and reads their leading
        ``(lmax + 1) ** 2`` rows and columns.  The fused kernel addresses
        the cache by its strides like the other rotate-mix kernels, so the
        higher-degree blocks around the leading one must change nothing:
        every gradient equals the unfused pair's, and the Wigner gradient
        stays zero outside the leading block.
        """
        from deepmd.pt_expt.kernels.triton.sezm import so2_value_path as vp

        for case in self.CASES:
            lmax, channels, n_focus, rank = case
            if rank > 1:
                continue
            with self.subTest(case=case):
                grad_u, x, src, wigner, kc, cb = self._inputs(
                    *case, wigner_lmax=lmax + 1
                )
                src_order, src_rowptr = self._csr(src)
                dim = (lmax + 1) ** 2
                # Preconditions: the cache is wider, its higher-degree
                # blocks are populated and the model's structural zeros
                # separate them from the leading block.
                self.assertEqual(wigner.shape[1:], ((lmax + 2) ** 2,) * 2)
                self.assertGreater(float(wigner[:, dim:, dim:].abs().max()), 0.0)
                self.assertEqual(float(wigner[:, :dim, dim:].abs().max()), 0.0)

                gxe, gw_ref, gkc_ref = vp._rotate_mix_bwd_op(
                    grad_u, x, src, wigner, kc, cb, lmax, n_focus, rank
                )
                gx_ref = vp._segment_sum_op(gxe, src_order, src_rowptr)
                gx_fused, gw_fused, gkc_fused = vp._rotate_mix_bwd_fused_op(
                    grad_u,
                    x,
                    src,
                    wigner,
                    kc,
                    cb,
                    src_order,
                    src_rowptr,
                    lmax,
                    n_focus,
                    rank,
                )

                self.assertEqual(gw_fused.shape, wigner.shape)
                self.assertEqual(float(gw_fused[:, dim:, :].abs().max()), 0.0)
                self.assertEqual(float(gw_fused[:, :, dim:].abs().max()), 0.0)
                self.assertTrue(bool(torch.isfinite(gw_fused).all()))
                for got, want, tol in (
                    (gw_fused, gw_ref, 1e-6),
                    (gkc_fused, gkc_ref, 1e-6),
                    (gx_fused, gx_ref, 1e-5),
                ):
                    scale = want.abs().max().item()
                    torch.testing.assert_close(
                        got, want, atol=tol * max(scale, 1.0), rtol=1e-5
                    )
                # An independent anchor: the eager reference slices the
                # leading block of the cache itself.  Its Wigner gradient is
                # dense, so the comparison is masked to the structural blocks;
                # its node gradient is scattered with float atomics.
                gxe_eager, gw_eager, gkc_eager = vp._rotate_mix_backward_reference(
                    grad_u, x, src, wigner, kc, cb, lmax, n_focus, rank
                )
                mask = torch.zeros_like(wigner, dtype=torch.bool)
                mask[:, :dim, :dim] = _block_mask(lmax, "cuda")
                gx_eager = torch.zeros_like(x).index_add_(0, src, gxe_eager)
                for got, want, tol in (
                    (gw_fused * mask, gw_eager * mask, 1e-5),
                    (gkc_fused, gkc_eager, 1e-5),
                    (gx_fused, gx_eager, 1e-4),
                ):
                    scale = want.abs().max().item()
                    torch.testing.assert_close(
                        got, want, atol=tol * max(scale, 1.0), rtol=tol
                    )

    def test_symbolic_make_fx_force_graph_takes_the_fused_path(self):
        """Symbolic FX captures the forward and the fused backward.

        The tracer traces the backward with grad mode disabled and a
        cotangent outside the outer graph, so the traced force graph is
        where the fused operator must appear and the per-edge backward and
        the segment sum must not.  Tracing and replaying the graph on real
        tensors checks both operators' fake (shape) implementations -- the
        forward's eleven-input one and the fused backward's -- against the
        kernels for all three gradients.
        """
        from deepmd.pt_expt.kernels.triton.sezm import so2_value_path as vp

        self._clear_and_restore_levels()
        for case in ((3, 64, 2, 1), (2, 24, 2, 1), (1, 40, 1, 0)):
            lmax, channels, n_focus, rank = case
            with self.subTest(case=case):
                grad_u, x, src, wigner, kc, cb = self._inputs(*case)
                src_order, src_rowptr = self._csr(src)

                def forward_and_grad(x_in, wigner_in, kc_in):
                    x_req = x_in.detach().requires_grad_(True)
                    w_req = wigner_in.detach().requires_grad_(True)
                    k_req = kc_in.detach().requires_grad_(True)
                    out = vp._rotate_mix_op(
                        x_req,
                        src,
                        src_order,
                        src_rowptr,
                        w_req,
                        k_req,
                        cb,
                        lmax,
                        n_focus,
                        rank,
                        1,
                    )
                    return (
                        out,
                        *torch.autograd.grad(out, (x_req, w_req, k_req), grad_u),
                    )

                eager = forward_and_grad(x, wigner, kc)
                traced = make_fx(
                    forward_and_grad,
                    tracing_mode="symbolic",
                    _allow_non_fake_inputs=True,
                )(x, wigner, kc)
                targets = [
                    node.target
                    for node in traced.graph.nodes
                    if node.op == "call_function"
                ]
                ops = torch.ops.sezm_triton
                self.assertIn(ops.so2_rotate_mix.default, targets)
                self.assertIn(ops.so2_rotate_mix_bwd_fused.default, targets)
                self.assertNotIn(ops.so2_rotate_mix_bwd.default, targets)
                self.assertNotIn(ops.segment_sum.default, targets)
                # out, grad_x, grad_wigner, grad_kc
                for got, want, tol in zip(
                    traced(x, wigner, kc), eager, (1e-5, 1e-5, 1e-6, 1e-6), strict=True
                ):
                    scale = want.abs().max().item()
                    torch.testing.assert_close(
                        got, want, atol=tol * max(scale, 1.0), rtol=1e-5
                    )


if __name__ == "__main__":
    unittest.main()
