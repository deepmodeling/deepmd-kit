# SPDX-License-Identifier: LGPL-3.0-or-later
"""Independent SO(2) values and differentiated operands for either message layout."""

from types import (
    SimpleNamespace,
)

import torch

from deepmd.dpmodel.descriptor.dpa4.equivariant.layout import (
    compact_degree_kernel_size,
)
from deepmd.execution.kernels.dpa4.topology import (
    edge_csr,
)
from tests.python.execution.kernels.probes.conditioning import (
    grad_chain,
)

# Competition-head constants of the deployed configuration.
SOFTMAX_TAU = 1.0
LABEL_SMOOTHING = 0.02
NORM_EPS = 1e-7

LEAF_NAMES = (
    "x",
    "wigner",
    "kernel",
    "basis",
    "compete_w",
    "compete_b",
    "norm_scale",
    "w0",
    "w1",
    "gw",
)


def _block_diagonal_mask(lmax: int, device: torch.device) -> torch.Tensor:
    """Structural support of the Wigner-D matrix, one block per degree."""
    dim = (lmax + 1) ** 2
    mask = torch.zeros(dim, dim, device=device, dtype=torch.float64)
    for degree in range(lmax + 1):
        base, width = degree * degree, 2 * degree + 1
        mask[base : base + width, base : base + width] = 1.0
    return mask


def _pack_wigner_rows(wigner: torch.Tensor, lmax: int) -> torch.Tensor:
    """Pack the m=0 and m=+-1 rows consumed by the reduced rotation."""
    m0, mm, mp = [], [], []
    for degree in range(lmax + 1):
        start, end = degree * degree, (degree + 1) ** 2
        row0 = start + degree
        m0.append(wigner[:, row0, start:end])
        if degree >= 1:
            mm.append(wigner[:, row0 - 1, start:end])
            mp.append(wigner[:, row0 + 1, start:end])
    return torch.cat(m0 + mm + mp, dim=1)


class _ValuePathCase:
    """One block shape with operands shared by every evaluation of it.

    The operands are drawn once in float64 and cast per evaluation, so the
    eager reference, the fused operator and the float64 ground truth all see
    the same numbers and the only difference between them is the arithmetic
    that consumes them. ``seed`` selects the draw, so a comparison can be
    repeated over independent operands.
    """

    def __init__(
        self,
        lmax: int,
        n_focus: int,
        focus_dim: int,
        layers: int,
        rank: int,
        compete: bool,
        norm: bool,
        *,
        seed: int,
        n_node: int = 512,
        n_edge: int = 2048,
        parity: bool = False,
        two_source: bool = False,
        backend: str = "cuda",
    ) -> None:
        device = torch.device("cuda")
        generator = torch.Generator(device=device).manual_seed(seed)
        self.lmax, self.n_focus, self.focus_dim = lmax, n_focus, focus_dim
        self.rank, self.compete, self.norm = rank, compete, norm
        self.n_edge, self.device = n_edge, device
        self.parity, self.backend = parity, backend

        dim = (lmax + 1) ** 2
        c_wide = n_focus * focus_dim
        m0, m1 = (lmax + 1) * focus_dim, 2 * lmax * focus_dim
        if parity:
            m1 //= 2
        n_gated = layers - 1
        double = {"device": device, "dtype": torch.float64, "generator": generator}

        self.mask = _block_diagonal_mask(lmax, device)
        self.src = torch.randint(
            0, n_node, (n_edge,), device=device, generator=generator
        )
        # The operator reads only the structural non-zeros of the rotation, so
        # the operand is masked to that support and the dense reference then
        # agrees with it by construction.
        wigner = torch.randn(n_edge, dim, dim, **double) * self.mask
        if rank == 0:
            kernel = torch.randn(n_edge, lmax + 1, c_wide, **double)
            basis = torch.zeros(1, device=device, dtype=torch.float64)
        else:
            width = compact_degree_kernel_size(lmax, 1) * rank
            kernel = 0.3 * torch.randn(n_edge, width, **double)
            basis = torch.randn(rank, c_wide, **double)
        head = (
            torch.randn(n_node, dim, c_wide, **double),
            wigner,
            kernel,
            basis,
            0.05 * torch.randn(focus_dim, n_focus, **double),
            0.05 * torch.randn(n_focus, **double),
        )

        # Match the fan-in and fan-out scaling of the SO(2) maps. A fixed
        # entry variance amplifies the residuals with every wide projection.
        def weights(depth: int, rows: int, columns: int) -> torch.Tensor:
            draws = torch.randn(depth, n_focus, rows, columns, **double)
            return draws / (rows + columns) ** 0.5

        tail = (
            weights(n_gated + 1, m0, m0),
            weights(n_gated + 1, m1, m1),
            weights(n_gated, focus_dim, lmax * focus_dim),
        )
        self.requires_grad = (
            True,
            True,
            True,
            rank > 0,
            compete,
            compete,
            norm,
            True,
            True,
            True,
        )
        self.cotangent = torch.randn(
            n_edge, n_focus, (3 * lmax + 1) * focus_dim, **double
        )
        # A force loss differentiates the node features, the rotation and the
        # radial kernel again: their producers sit on the coordinate graph.
        # The Wigner cotangent lives on the same structural support.
        self.second_cotangents = (
            (0, torch.randn(head[0].shape, **double)),
            (1, torch.randn(wigner.shape, **double) * self.mask),
            (2, torch.randn(kernel.shape, **double)),
        )
        norm_scale = 1.0 + 0.1 * torch.randn(n_focus, focus_dim, **double)
        self.operands = (*head, norm_scale, *tail)

        self.csr = edge_csr(self.src, n_node)
        self.leaf_names = LEAF_NAMES
        self.dst = None
        if two_source:
            # Paired one- and two-source evaluations share all earlier draws.
            self.dst = torch.randint(
                0, n_node, (n_edge,), device=device, generator=generator
            )
            self.dst_csr = edge_csr(self.dst, n_node)
            self.leaf_names = (*LEAF_NAMES, "x_dst")
            self.operands = (*self.operands, torch.randn(head[0].shape, **double))
            self.requires_grad = (*self.requires_grad, True)
            self.second_cotangents = (
                *self.second_cotangents,
                (len(LEAF_NAMES), torch.randn(head[0].shape, **double)),
            )

    @property
    def active_names(self) -> list[str]:
        """Names of the leaves this shape differentiates."""
        return [
            name
            for name, active in zip(self.leaf_names, self.requires_grad, strict=True)
            if active
        ]

    def quantity_names(self, second: bool) -> list[str]:
        """Labels of every quantity the evaluation reports."""
        names = ["fwd"] + [f"d/d {name}" for name in self.active_names]
        if second:
            names += [f"d2/d {name}" for name in self.active_names]
            names.append("d2/d cotangent")
        return names

    def restrict(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """Restrict a Wigner gradient to the structural block diagonal."""
        if name.endswith("wigner"):
            return tensor * self.mask
        return tensor

    def evaluate(
        self,
        *,
        fused: bool,
        dtype: torch.dtype,
        amp: bool,
        second: bool,
        dense_zero: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """
        Run one evaluation of the value path and its differentiated forms.

        Parameters
        ----------
        fused : bool
            Whether to call the selected fused backend or the eager reference.
        dtype : torch.dtype
            Working precision of the leaves.
        amp : bool
            Whether to run inside bfloat16 autocast. The operator's autocast
            rule casts every floating-point input, so the reference is fed the
            same casts explicitly and both sides run one numerical regime.
        second : bool
            Whether to evaluate the second-order projection.
        dense_zero : bool
            Whether the fused CUDA operator receives the ``|m| = 1`` weight in
            its dense block-diagonal form with zero cross blocks, the dense
            layout of the same map.

        Returns
        -------
        tuple of torch.Tensor
            The output and its first (and optionally second) order gradients.
        """
        from deepmd.execution.kernels.device.nv.dpa4.cuda.so2_value import (
            _value_train_op,
        )
        from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_rotate_mix import (
            _rotate_mix_message,
            _rotate_mix_reference,
        )
        from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_stack import (
            _mixing_stack_op,
            _mixing_stack_reference,
        )

        leaves = tuple(
            operand.to(dtype).clone().requires_grad_(active)
            for operand, active in zip(self.operands, self.requires_grad, strict=True)
        )
        targets = [leaf for leaf in leaves if leaf.requires_grad]
        inputs = tuple(leaf.to(torch.bfloat16) for leaf in leaves) if amp else leaves
        x, wigner, kernel, basis, compete_w, compete_b, norm_scale, w0, w1, gw = inputs[
            : len(LEAF_NAMES)
        ]
        destination = () if self.dst is None else (inputs[-1], self.dst, *self.dst_csr)
        kernel_flat = kernel.flatten(1) if self.rank > 0 else kernel
        basis_flat = basis.reshape(-1) if self.rank > 0 else basis

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            if dense_zero or (self.parity and not fused):
                zero = torch.zeros_like(w1)
                w1 = torch.cat(
                    [torch.cat([w1, zero], dim=-1), torch.cat([zero, w1], dim=-1)],
                    dim=-2,
                )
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
                    *destination,
                )
            else:
                if fused:
                    conv = SimpleNamespace(
                        lmax=self.lmax,
                        n_focus=self.n_focus,
                        two_source_message=self.dst is not None,
                    )
                    cache = SimpleNamespace(
                        src=self.src,
                        dst=self.dst,
                        D_full=wigner,
                        destination_message=None if self.dst is None else inputs[-1],
                        csr_cache={"src": self.csr},
                    )
                    if self.dst is not None:
                        cache.csr_cache["dst"] = self.dst_csr
                    u0 = _rotate_mix_message(
                        conv, x, cache, kernel_flat, basis_flat, self.rank
                    )
                else:
                    # Materialize the two-source message independently of both
                    # fused gathers and their CSR reductions.
                    src = self.src
                    if self.dst is not None:
                        x = x.index_select(0, src) + inputs[-1].index_select(
                            0, self.dst
                        )
                        src = torch.arange(self.n_edge, device=self.device)
                    u0 = _rotate_mix_reference(
                        x,
                        src,
                        wigner,
                        kernel_flat,
                        basis_flat,
                        self.lmax,
                        self.n_focus,
                        self.rank,
                    )
                stack = _mixing_stack_op if fused else _mixing_stack_reference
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

    def _head_logits(
        self,
        u0: torch.Tensor,
        compete_w: torch.Tensor,
        compete_b: torch.Tensor,
        norm_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Pre-temperature head logits from the scalar gate rows.

        The head runs in the operator's accumulator precision (float32, or
        float64 for a float64 pass); with the competition norm active the
        gate rows pass through a per-focus RMS normalization with learnable
        scales first, mirroring ``ScalarRMSNorm``.
        """
        acc = torch.float64 if u0.dtype == torch.float64 else torch.float32
        gate = u0[:, :, : self.focus_dim].permute(1, 0, 2).to(acc)
        if self.norm:
            inv_rms = torch.rsqrt(gate.square().mean(dim=-1, keepdim=True) + NORM_EPS)
            gate = gate * inv_rms * norm_scale.to(acc)
        return torch.einsum("efi,if->ef", gate, compete_w.to(acc)) + compete_b.to(acc)

    def _competition(
        self,
        u0: torch.Tensor,
        compete_w: torch.Tensor,
        compete_b: torch.Tensor,
        norm_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Label-smoothed cross-focus softmax over the scalar rows."""
        if not self.compete:
            return torch.ones(
                self.n_edge, self.n_focus, device=self.device, dtype=u0.dtype
            )
        logits = self._head_logits(u0, compete_w, compete_b, norm_scale)
        weights = torch.softmax(logits / SOFTMAX_TAU, dim=1)
        smoothed = weights * (1.0 - LABEL_SMOOTHING) + LABEL_SMOOTHING / self.n_focus
        return smoothed.to(u0.dtype)

    def _second_targets(
        self,
        targets: list[torch.Tensor],
        leaves: tuple[torch.Tensor, ...],
    ) -> list[tuple[int, torch.Tensor]]:
        """Map the second-order cotangents onto positions in ``targets``.

        The lookup is by identity: ``list.index`` would compare tensors
        elementwise.
        """
        positions = {id(leaf): index for index, leaf in enumerate(targets)}
        return [
            (positions[id(leaves[leaf_index])], cotangent)
            for leaf_index, cotangent in self.second_cotangents
        ]
