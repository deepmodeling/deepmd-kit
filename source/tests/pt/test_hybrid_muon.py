# SPDX-License-Identifier: LGPL-3.0-or-later
import bisect
import copy
import json
import math
import socket
import tempfile
import unittest
from datetime import (
    timedelta,
)
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)
from unittest.mock import (
    Mock,
    patch,
)

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from deepmd.pt.optimizer.hybrid_muon import (
    FLASH_MIN_DIM,
    MAGMA_MIN_SCALE,
    TRITON_AVAILABLE,
    DDPPhysMuonBudgetHook,
    HybridMuonOptimizer,
    _batched_newton_schulz_orth,
    _compute_muon_nesterov_updates,
    _ddp_physmuon_budget_comm_hook,
    _GramNewtonSchulzOrthogonalizer,
    _newton_schulz_orth,
    get_adam_route,
)
from deepmd.pt.optimizer.hybrid_muon_integration import (
    HybridMuonStepController,
    hybrid_muon_kwargs,
    install_ddp_hooks,
    load_hybrid_muon_state,
)
from deepmd.pt.utils import (
    env,
)


def _bf16_matmul_supported(device: torch.device) -> bool:
    """Check if bf16 matmul is reliably supported on the given device."""
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False
        # bf16 requires compute capability >= 8.0 (Ampere+) for native support
        # or >= 7.0 (Volta) with tensor cores, but may have precision issues
        if hasattr(torch.cuda, "is_bf16_supported"):
            return torch.cuda.is_bf16_supported()
        # Fallback: check compute capability directly
        cap = torch.cuda.get_device_capability(device)
        return cap[0] >= 8
    # CPU bf16 support: available on x86 with AVX-512 BF16 or ARM with BF16 extension
    # Since it's hard to detect reliably, try a small matmul and check for errors
    try:
        a = torch.randn(4, 4, dtype=torch.bfloat16, device=device)
        _ = torch.mm(a, a.T)
        return True
    except (RuntimeError, TypeError):
        return False


def _fp16_matmul_supported(device: torch.device) -> bool:
    """Check if float16 matmul is reliably supported on the given device."""
    try:
        a = torch.randn(4, 4, dtype=torch.float16, device=device)
        _ = torch.mm(a, a.T)
        return True
    except (RuntimeError, TypeError):
        return False


BF16_SUPPORTED = _bf16_matmul_supported(env.DEVICE)
FP16_SUPPORTED = _fp16_matmul_supported(env.DEVICE)


@unittest.skipIf(not BF16_SUPPORTED, "bf16 matmul not supported on this device")
class TestNewtonSchulzOrthogonalization(unittest.TestCase):
    """Test Newton-Schulz orthogonalization algorithm."""

    def setUp(self) -> None:
        self.device = env.DEVICE

    def test_orthogonalization(self) -> None:
        """Test that NS produces approximately orthogonal output."""
        torch.manual_seed(42)
        G = torch.randn(4, 4, dtype=torch.float32, device=self.device)
        X = _newton_schulz_orth(G)

        # X @ X.T should be approximately identity
        # Note: NS uses bf16 internally, 5 iterations gives ~0.1-0.3 error
        XXT = X.float() @ X.float().T
        diag = torch.diag(XXT)
        self.assertTrue(
            torch.allclose(
                diag, torch.ones(4, dtype=torch.float32, device=self.device), atol=0.5
            ),
            f"Diagonal not close to 1: {diag}",
        )
        off_diag_norm = (XXT - torch.diag(diag)).norm()
        self.assertLess(
            off_diag_norm, 1.5, f"Off-diagonal norm too large: {off_diag_norm}"
        )

    def test_invalid_input(self) -> None:
        """Test that 1D input raises error."""
        G_1d = torch.randn(10, dtype=torch.float32, device=self.device)
        with self.assertRaises((ValueError, RuntimeError, IndexError)):
            _newton_schulz_orth(G_1d)


@unittest.skipIf(not BF16_SUPPORTED, "bf16 matmul not supported on this device")
class TestHybridMuonOptimizer(unittest.TestCase):
    """Test HybridMuonOptimizer class."""

    def setUp(self) -> None:
        self.device = env.DEVICE

    def test_weight_decay(self) -> None:
        """Test weight decay reduces parameter norm."""
        torch.manual_seed(42)
        model = torch.nn.Linear(10, 10, device=self.device)
        optimizer = HybridMuonOptimizer(model.parameters(), lr=0.02, weight_decay=0.1)

        initial_norm = model.weight.norm().item()
        for _ in range(10):
            optimizer.zero_grad()
            x = torch.randn(4, 10, device=self.device)
            model(x).sum().backward()
            optimizer.step()

        self.assertLess(model.weight.norm().item(), initial_norm)

    def test_muon_adam_separation(self) -> None:
        """Test Muon for 2D params, Adam for 1D params."""
        torch.manual_seed(42)
        model = torch.nn.Linear(10, 10, device=self.device)
        optimizer = HybridMuonOptimizer(model.parameters(), lr=0.02)

        x = torch.randn(4, 10, device=self.device)
        model(x).sum().backward()
        optimizer.step()

        # 2D weight uses Muon (momentum_buffer)
        self.assertIn("momentum_buffer", optimizer.state[model.weight])
        self.assertNotIn("exp_avg", optimizer.state[model.weight])
        # 1D bias uses Adam (exp_avg, exp_avg_sq)
        self.assertIn("exp_avg", optimizer.state[model.bias])
        self.assertIn("exp_avg_sq", optimizer.state[model.bias])
        self.assertNotIn("momentum_buffer", optimizer.state[model.bias])

    def test_lr_adjust_modes(self) -> None:
        """Test lr_adjust modes: match-RMS (<=0) vs rectangular (>0)."""
        torch.manual_seed(42)

        model1 = torch.nn.Linear(10, 20, bias=False, device=self.device)
        model2 = torch.nn.Linear(10, 20, bias=False, device=self.device)
        model2.load_state_dict(model1.state_dict())

        opt1 = HybridMuonOptimizer(model1.parameters(), lr=0.02, lr_adjust=0.0)
        opt2 = HybridMuonOptimizer(model2.parameters(), lr=0.02, lr_adjust=10.0)

        x = torch.randn(4, 10, device=self.device)

        opt1.zero_grad()
        model1(x).sum().backward()
        opt1.step()

        opt2.zero_grad()
        model2(x).sum().backward()
        opt2.step()

        self.assertFalse(
            torch.allclose(model1.weight, model2.weight),
            "Different lr_adjust modes should produce different updates",
        )

    def test_enable_gram_defaults_to_true(self) -> None:
        """Test enable_gram is enabled by default."""
        model = torch.nn.Linear(10, 20, bias=False, device=self.device)
        optimizer = HybridMuonOptimizer(model.parameters(), lr=0.02)
        self.assertTrue(optimizer.param_groups[0]["enable_gram"])

    def test_enable_gram_square_falls_back_to_standard(self) -> None:
        """Test square matrices keep using the standard path when Gram is enabled."""
        torch.manual_seed(42)
        model_standard = torch.nn.Linear(10, 10, device=self.device)
        model_gram = torch.nn.Linear(10, 10, device=self.device)
        model_gram.load_state_dict(model_standard.state_dict())

        opt_standard = HybridMuonOptimizer(
            model_standard.parameters(),
            lr=0.02,
            enable_gram=False,
            flash_muon=False,
        )
        opt_gram = HybridMuonOptimizer(
            model_gram.parameters(),
            lr=0.02,
            enable_gram=True,
            flash_muon=False,
        )

        x = torch.randn(4, 10, device=self.device)
        opt_standard.zero_grad()
        model_standard(x).sum().backward()
        opt_standard.step()

        opt_gram.zero_grad()
        model_gram(x).sum().backward()
        opt_gram.step()

        self.assertTrue(
            torch.allclose(
                model_standard.weight, model_gram.weight, atol=1e-6, rtol=1e-6
            )
        )
        self.assertTrue(
            torch.allclose(model_standard.bias, model_gram.bias, atol=1e-6, rtol=1e-6)
        )

    @unittest.skipIf(
        not FP16_SUPPORTED,
        "float16 matmul not supported on this device",
    )
    def test_enable_gram_rectangular_step_runs(self) -> None:
        """Test a rectangular Muon step runs successfully with Gram enabled."""
        torch.manual_seed(42)
        model = torch.nn.Linear(10, 20, bias=False, device=self.device)
        optimizer = HybridMuonOptimizer(
            model.parameters(),
            lr=0.02,
            enable_gram=True,
            flash_muon=False,
        )
        initial_weight = model.weight.detach().clone()

        x = torch.randn(4, 10, device=self.device)
        optimizer.zero_grad()
        model(x).sum().backward()
        optimizer.step()

        self.assertFalse(torch.allclose(initial_weight, model.weight))
        self.assertIn("momentum_buffer", optimizer.state[model.weight])

    def test_slice_mode_uses_muon_for_3d_weight(self) -> None:
        """Test muon_mode='slice' + name rules route params as expected."""
        torch.manual_seed(42)

        class ToySliceModule(torch.nn.Module):
            def __init__(self, device: torch.device) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(2, 6, 4, dtype=torch.float32, device=device)
                )
                self.adam_scale = torch.nn.Parameter(
                    torch.ones(2, 6, dtype=torch.float32, device=device)
                )
                self.adam_stack = torch.nn.ParameterList(
                    [
                        torch.nn.Parameter(
                            torch.ones(2, 6, dtype=torch.float32, device=device)
                        )
                    ]
                )
                self.adamw_layer_scale = torch.nn.Parameter(
                    torch.ones(2, 6, dtype=torch.float32, device=device)
                )
                # Contains "bias" (case-insensitive) but not prefix.
                self.gateBiAsScale = torch.nn.Parameter(
                    torch.ones(2, 6, dtype=torch.float32, device=device)
                )
                # pt_expt uses the exact leaf name "b" for affine biases.
                self.b = torch.nn.Parameter(
                    torch.ones(2, 6, dtype=torch.float32, device=device)
                )
                # Module name contains "bias", but parameter leaf is "weight".
                self.bias_proj = torch.nn.Linear(4, 6, bias=False, device=device)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = torch.einsum("bi,foi->bfo", x, self.weight)
                y = y * self.adam_scale.unsqueeze(0)
                y = y * self.adam_stack[0].unsqueeze(0)
                y = y * self.adamw_layer_scale.unsqueeze(0)
                y = y * self.gateBiAsScale.unsqueeze(0)
                y = y + self.b.unsqueeze(0)
                y = y + self.bias_proj(x).unsqueeze(1)
                return y.sum()

        model = ToySliceModule(self.device)
        optimizer = HybridMuonOptimizer(
            model.parameters(),
            lr=0.02,
            muon_mode="slice",
            named_parameters=tuple(model.named_parameters()),
        )

        x = torch.randn(4, 4, device=self.device)
        model(x).backward()
        optimizer.step()

        # 3D weight → Muon (slice mode)
        self.assertIn("momentum_buffer", optimizer.state[model.weight])
        self.assertNotIn("exp_avg", optimizer.state[model.weight])
        # adam_ prefix → Adam (no weight decay)
        self.assertIn("exp_avg", optimizer.state[model.adam_scale])
        self.assertNotIn("momentum_buffer", optimizer.state[model.adam_scale])
        self.assertIn("exp_avg", optimizer.state[model.adam_stack[0]])
        self.assertNotIn("momentum_buffer", optimizer.state[model.adam_stack[0]])
        # adamw_ prefix → AdamW (decoupled weight decay)
        self.assertIn("exp_avg", optimizer.state[model.adamw_layer_scale])
        self.assertNotIn("momentum_buffer", optimizer.state[model.adamw_layer_scale])
        # Contains "bias" (case-insensitive) → Adam
        self.assertIn("exp_avg", optimizer.state[model.gateBiAsScale])
        self.assertNotIn("momentum_buffer", optimizer.state[model.gateBiAsScale])
        # Exact pt_expt leaf "b" → Adam even when matrix-shaped
        self.assertIn("exp_avg", optimizer.state[model.b])
        self.assertNotIn("momentum_buffer", optimizer.state[model.b])
        self.assertTrue(
            any(
                entry["param"] is model.b
                for entry in optimizer._routing[0]["adam_no_decay"]
            )
        )
        self.assertFalse(
            any(
                entry["param"] is model.b
                for entry in optimizer._routing[0]["adam_decay"]
            )
        )
        # Module name "bias_proj" but leaf is "weight" → Muon
        self.assertIn("momentum_buffer", optimizer.state[model.bias_proj.weight])
        self.assertNotIn("exp_avg", optimizer.state[model.bias_proj.weight])

    def test_adam_patterns_route_matrices_to_adamw(self) -> None:
        """Matrices whose name contains an ``adam_patterns`` entry leave Muon."""
        torch.manual_seed(42)

        class ToyModel(torch.nn.Module):
            def __init__(self, device: torch.device) -> None:
                super().__init__()
                self.descriptor = torch.nn.Linear(4, 6, bias=False, device=device)
                self.fitting_net = torch.nn.Linear(6, 3, device=device)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fitting_net(self.descriptor(x)).sum()

        model = ToyModel(self.device)
        optimizer = HybridMuonOptimizer(
            model.parameters(),
            lr=0.02,
            weight_decay=0.01,
            named_parameters=tuple(model.named_parameters()),
            adam_patterns=["Fitting_Net"],
        )
        model(torch.randn(4, 4, device=self.device)).backward()
        optimizer.step()

        # The matching matrix takes the AdamW path, its vector plain Adam.
        self.assertIn("exp_avg", optimizer.state[model.fitting_net.weight])
        self.assertNotIn("momentum_buffer", optimizer.state[model.fitting_net.weight])
        routes = optimizer._routing[0]
        self.assertTrue(
            any(e["param"] is model.fitting_net.weight for e in routes["adam_decay"])
        )
        self.assertTrue(
            any(e["param"] is model.fitting_net.bias for e in routes["adam_no_decay"])
        )
        # A matrix outside the patterns stays on Muon.
        self.assertIn("momentum_buffer", optimizer.state[model.descriptor.weight])
        self.assertNotIn("exp_avg", optimizer.state[model.descriptor.weight])

    def test_2d_mode_routes_3d_weight_to_adam(self) -> None:
        """Test muon_mode='2d' routes 3D matrix weights to Adam."""
        torch.manual_seed(42)

        class Toy2DModeModule(torch.nn.Module):
            def __init__(self, device: torch.device) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(2, 6, 4, dtype=torch.float32, device=device)
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.einsum("bi,foi->bfo", x, self.weight).sum()

        model = Toy2DModeModule(self.device)
        optimizer = HybridMuonOptimizer(
            model.parameters(),
            lr=0.02,
            muon_mode="2d",
            named_parameters=tuple(model.named_parameters()),
        )

        x = torch.randn(4, 4, device=self.device)
        model(x).backward()
        optimizer.step()

        self.assertIn("exp_avg", optimizer.state[model.weight])
        self.assertNotIn("momentum_buffer", optimizer.state[model.weight])

    def test_2d_mode_singleton_3d_routes_to_muon(self) -> None:
        """Test muon_mode='2d' treats singleton-expanded matrix as 2D."""
        torch.manual_seed(42)

        class ToySingleton2DModeModule(torch.nn.Module):
            def __init__(self, device: torch.device) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(1, 6, 4, dtype=torch.float32, device=device)
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.einsum("bi,foi->bfo", x, self.weight).sum()

        model = ToySingleton2DModeModule(self.device)
        optimizer = HybridMuonOptimizer(
            model.parameters(),
            lr=0.02,
            muon_mode="2d",
            named_parameters=tuple(model.named_parameters()),
        )

        x = torch.randn(4, 4, device=self.device)
        model(x).backward()
        optimizer.step()

        self.assertIn("momentum_buffer", optimizer.state[model.weight])
        self.assertNotIn("exp_avg", optimizer.state[model.weight])

    def test_magma_muon_slice_state_and_range(self) -> None:
        """Test magma_muon creates bounded per-slice scores on Muon path."""
        torch.manual_seed(42)

        class ToyMagmaSlice(torch.nn.Module):
            def __init__(self, device: torch.device) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(2, 6, 4, dtype=torch.float32, device=device)
                )
                self.adam_scale = torch.nn.Parameter(
                    torch.ones(2, 6, dtype=torch.float32, device=device)
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = torch.einsum("bi,foi->bfo", x, self.weight)
                y = y * self.adam_scale.unsqueeze(0)
                return y.sum()

        model = ToyMagmaSlice(self.device)
        optimizer = HybridMuonOptimizer(
            model.parameters(),
            lr=0.02,
            muon_mode="slice",
            named_parameters=tuple(model.named_parameters()),
            magma_muon=True,
        )

        x = torch.randn(4, 4, device=self.device)
        optimizer.zero_grad()
        model(x).backward()
        optimizer.step()

        score = optimizer.state[model.weight]["magma_score"]
        self.assertEqual(score.shape, (2,))
        self.assertTrue(torch.all(score >= 0.0))
        self.assertTrue(torch.all(score <= 1.0))
        scale = MAGMA_MIN_SCALE + (1.0 - MAGMA_MIN_SCALE) * score
        self.assertTrue(torch.all(scale >= MAGMA_MIN_SCALE))
        self.assertTrue(torch.all(scale <= 1.0))
        self.assertNotIn("magma_score", optimizer.state[model.adam_scale])

    def test_magma_muon_only_affects_muon_path(self) -> None:
        """Test Magma damping changes Muon updates but keeps Adam path unchanged."""
        torch.manual_seed(42)

        class ToyMagmaMixed(torch.nn.Module):
            def __init__(self, device: torch.device) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(2, 6, 4, dtype=torch.float32, device=device)
                )
                self.adam_scale = torch.nn.Parameter(
                    torch.ones(2, 6, dtype=torch.float32, device=device)
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = torch.einsum("bi,foi->bfo", x, self.weight)
                y = y * self.adam_scale.unsqueeze(0)
                return y.sum()

        model1 = ToyMagmaMixed(self.device)
        model2 = ToyMagmaMixed(self.device)
        model2.load_state_dict(model1.state_dict())

        opt_off = HybridMuonOptimizer(
            model1.parameters(),
            lr=0.02,
            muon_mode="slice",
            named_parameters=tuple(model1.named_parameters()),
            magma_muon=False,
        )
        opt_on = HybridMuonOptimizer(
            model2.parameters(),
            lr=0.02,
            muon_mode="slice",
            named_parameters=tuple(model2.named_parameters()),
            magma_muon=True,
        )

        x = torch.randn(4, 4, device=self.device)
        opt_off.zero_grad()
        model1(x).backward()
        opt_off.step()
        opt_on.zero_grad()
        model2(x).backward()
        opt_on.step()

        self.assertFalse(torch.allclose(model1.weight, model2.weight))
        self.assertTrue(
            torch.allclose(model1.adam_scale, model2.adam_scale, atol=1e-7, rtol=1e-7)
        )


@unittest.skipIf(not BF16_SUPPORTED, "bf16 matmul not supported on this device")
class TestHybridMuonOptimizerStateDict(unittest.TestCase):
    """Test optimizer state dict save/load."""

    def setUp(self) -> None:
        self.device = env.DEVICE

    def test_state_dict_save_load(self) -> None:
        """Test saving and loading optimizer state."""
        torch.manual_seed(42)
        model = torch.nn.Linear(10, 10, device=self.device)
        optimizer = HybridMuonOptimizer(model.parameters(), lr=0.02)

        for _ in range(3):
            optimizer.zero_grad()
            x = torch.randn(4, 10, device=self.device)
            model(x).sum().backward()
            optimizer.step()

        state_dict = optimizer.state_dict()

        optimizer2 = HybridMuonOptimizer(model.parameters(), lr=0.02)
        optimizer2.load_state_dict(state_dict)

        # Verify state matches by param id, not iteration order
        for p in model.parameters():
            s1 = optimizer.state.get(p, {})
            s2 = optimizer2.state.get(p, {})
            self.assertEqual(len(s1), len(s2))
            for key in s1:
                if isinstance(s1[key], torch.Tensor):
                    self.assertTrue(torch.allclose(s1[key], s2[key]))
                else:
                    self.assertEqual(s1[key], s2[key])


@unittest.skipIf(not BF16_SUPPORTED, "bf16 matmul not supported on this device")
class TestFlashMuon(unittest.TestCase):
    """Test flash_muon triton-accelerated Newton-Schulz path."""

    def setUp(self) -> None:
        self.device = env.DEVICE

    def test_flash_vs_pytorch_consistency(self) -> None:
        """Test that flash and non-flash paths produce consistent results.

        On CPU (no triton), both paths are identical (PyTorch fallback).
        On CUDA with triton, results should be close (same math, bf16 rounding).
        """
        torch.manual_seed(42)
        model1 = torch.nn.Linear(32, 64, device=self.device)
        model2 = torch.nn.Linear(32, 64, device=self.device)
        model2.load_state_dict(model1.state_dict())

        opt1 = HybridMuonOptimizer(
            model1.parameters(),
            lr=0.02,
            enable_gram=False,
            flash_muon=False,
        )
        opt2 = HybridMuonOptimizer(
            model2.parameters(),
            lr=0.02,
            enable_gram=False,
            flash_muon=True,
        )

        x = torch.randn(4, 32, device=self.device)

        opt1.zero_grad()
        model1(x).sum().backward()
        opt1.step()

        opt2.zero_grad()
        model2(x).sum().backward()
        opt2.step()

        # Both paths should produce similar results
        self.assertTrue(
            torch.allclose(model1.weight, model2.weight, atol=1e-2),
            f"Flash and non-flash weight diff: {(model1.weight - model2.weight).abs().max().item():.6f}",
        )
        self.assertTrue(
            torch.allclose(model1.bias, model2.bias, atol=1e-2),
            f"Flash and non-flash bias diff: {(model1.bias - model2.bias).abs().max().item():.6f}",
        )

    @unittest.skipIf(
        not (TRITON_AVAILABLE and env.DEVICE.type == "cuda"),
        "Triton + CUDA required for flash path verification",
    )
    def test_flash_path_actually_used(self) -> None:
        """Verify that flash path is actually active when triton + CUDA available."""
        torch.manual_seed(42)
        # Use matrix large enough to exceed FLASH_MIN_DIM threshold
        dim = max(FLASH_MIN_DIM, 128)
        model = torch.nn.Linear(dim, dim * 2, device=self.device)
        optimizer = HybridMuonOptimizer(
            model.parameters(),
            lr=0.02,
            enable_gram=False,
            flash_muon=True,
        )
        # _use_flash should be True when triton is available
        self.assertTrue(optimizer._use_flash)
        # _ns_buffers should be empty before first step
        self.assertEqual(len(optimizer._ns_buffers), 0)

        x = torch.randn(4, dim, device=self.device)
        model(x).sum().backward()
        optimizer.step()

        # After step, buffers should have been allocated for the weight matrix
        self.assertGreater(len(optimizer._ns_buffers), 0)


@unittest.skipIf(not BF16_SUPPORTED, "bf16 matmul not supported on this device")
class TestColumnPadMergeEquivalence(unittest.TestCase):
    """Verify column-pad merge produces numerically identical NS orth results.

    The column-pad merge optimization zero-pads the column (large) dimension
    of rectangular matrices so that matrices with the same min_dim can share
    a single Gram NS call.  These tests verify the mathematical invariant:

        R_pad = [X | 0] @ [X | 0]^T = X @ X^T = R

    which guarantees the NS iteration is identical, and truncating the output
    to the original column count exactly recovers the unpadded result.
    """

    def setUp(self) -> None:
        self.device = env.DEVICE

    @unittest.skipIf(
        not FP16_SUPPORTED,
        "float16 matmul not supported on this device",
    )
    def test_gram_ns_column_pad_exact_equivalence(self) -> None:
        """Gram NS orth on X vs [X|0] must agree in the first n columns."""
        torch.manual_seed(123)
        gram_orth = _GramNewtonSchulzOrthogonalizer()

        for m, n, pad in [(16, 32, 32), (64, 128, 256), (64, 192, 192)]:
            with self.subTest(m=m, n=n, pad=pad):
                X = torch.randn(1, m, n, dtype=torch.float32, device=self.device)
                X_padded = torch.nn.functional.pad(X, (0, pad))  # (1, m, n+pad)

                # Call the uncompiled implementation directly so the two
                # invocations share an identical numerical path.
                out_orig = gram_orth._orthogonalize_impl(X)
                out_padded = gram_orth._orthogonalize_impl(X_padded)

                # Truncate padded output to original column count
                out_padded_trunc = out_padded[:, :, :n]
                # Padded columns must be zero
                out_padded_tail = out_padded[:, :, n:]

                self.assertTrue(
                    torch.allclose(out_orig, out_padded_trunc, atol=1e-3, rtol=1e-3),
                    f"shape ({m},{n}) pad {pad}: max diff = {(out_orig - out_padded_trunc).abs().max().item():.6f}",
                )
                self.assertTrue(
                    torch.allclose(
                        out_padded_tail,
                        torch.zeros_like(out_padded_tail),
                        atol=1e-3,
                    ),
                    f"shape ({m},{n}) pad {pad}: padded tail not zero, max = {out_padded_tail.abs().max().item():.6f}",
                )

    def test_standard_ns_column_pad_exact_equivalence(self) -> None:
        """Standard (quintic) NS orth on X vs [X|0] must agree."""
        torch.manual_seed(456)

        for m, n, pad in [(16, 32, 32), (32, 64, 64)]:
            with self.subTest(m=m, n=n, pad=pad):
                X = torch.randn(1, m, n, dtype=torch.float32, device=self.device)
                X_padded = torch.nn.functional.pad(X, (0, pad))

                out_orig = _batched_newton_schulz_orth(X)
                out_padded = _batched_newton_schulz_orth(X_padded)
                out_padded_trunc = out_padded[:, :, :n]

                self.assertTrue(
                    torch.allclose(out_orig, out_padded_trunc, atol=1e-3, rtol=1e-3),
                    f"shape ({m},{n}) pad {pad}: max diff = {(out_orig - out_padded_trunc).abs().max().item():.6f}",
                )

    @unittest.skipIf(
        not FP16_SUPPORTED,
        "float16 matmul not supported on this device",
    )
    def test_gram_ns_batch_pad_equivalence(self) -> None:
        """Batched column-padded Gram NS must agree with per-matrix Gram NS."""
        torch.manual_seed(789)
        gram_orth = _GramNewtonSchulzOrthogonalizer()
        min_dim = 64

        # Simulate two different max_dims in the same super-bucket
        shapes = [(min_dim, 128), (min_dim, 192), (min_dim, 384)]
        padded_max = max(s[1] for s in shapes)

        per_matrix_results = []
        padded_batch = []
        for m, n in shapes:
            X = torch.randn(1, m, n, dtype=torch.float32, device=self.device)
            per_matrix_results.append(gram_orth._orthogonalize_impl(X))
            padded_batch.append(torch.nn.functional.pad(X, (0, padded_max - n)))

        # Run Gram NS on the batched padded tensor
        stacked = torch.cat(padded_batch, dim=0)  # (3, 64, 384)
        batched_out = gram_orth._orthogonalize_impl(stacked)

        for i, (m, n) in enumerate(shapes):
            expected = per_matrix_results[i]
            actual = batched_out[i : i + 1, :, :n]
            self.assertTrue(
                torch.allclose(expected, actual, atol=1e-3, rtol=1e-3),
                f"shape ({m},{n}): batched-pad max diff = {(expected - actual).abs().max().item():.6f}",
            )

    @unittest.skipIf(
        not FP16_SUPPORTED,
        "float16 matmul not supported on this device",
    )
    def test_optimizer_step_column_pad_merge_e2e(self) -> None:
        """End-to-end: optimizer with mixed rectangular shapes runs correctly.

        Constructs a model with multiple rectangular weight matrices of
        different shapes (same min_dim) that trigger the column-pad merge
        path, then verifies all parameters are updated and the model produces
        finite outputs.
        """
        torch.manual_seed(42)

        class MixedRectModel(torch.nn.Module):
            """Model with rectangular weights sharing min_dim=8 but different max_dims."""

            def __init__(self, device: torch.device) -> None:
                super().__init__()
                # 3 rectangular weights: min_dim=8, max_dim varies
                self.w1 = torch.nn.Parameter(torch.randn(8, 16, device=device))
                self.w2 = torch.nn.Parameter(torch.randn(8, 32, device=device))
                self.w3 = torch.nn.Parameter(torch.randn(24, 8, device=device))
                # A square weight for the standard NS path
                self.w_sq = torch.nn.Parameter(torch.randn(16, 16, device=device))
                # 1D bias for Adam path
                self.bias = torch.nn.Parameter(torch.zeros(16, device=device))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # x: (B, 8), w1: (8, 16) -> (B, 16)
                h = x @ self.w1 + self.bias
                h = h @ self.w_sq  # (B, 16)
                h2 = x @ self.w2  # (B, 32)
                h3 = x @ self.w3.T  # (B, 24); w3: (24, 8)
                return h.sum() + h2.sum() + h3.sum()

        model = MixedRectModel(self.device)
        init_state = {k: v.detach().clone() for k, v in model.named_parameters()}

        optimizer = HybridMuonOptimizer(
            model.parameters(),
            lr=0.01,
            enable_gram=True,
            flash_muon=False,
            magma_muon=True,
            muon_mode="slice",
            named_parameters=tuple(model.named_parameters()),
        )

        x = torch.randn(4, 8, device=self.device)
        for _ in range(3):
            optimizer.zero_grad()
            model(x).backward()
            optimizer.step()

        # All params must have been updated
        for name, param in model.named_parameters():
            self.assertFalse(
                torch.allclose(param, init_state[name]),
                f"Parameter {name} was not updated after 3 steps",
            )

        # Output must be finite
        with torch.no_grad():
            out = model(x)
        self.assertTrue(
            torch.isfinite(out).all(),
            f"Model output is not finite: {out}",
        )

        # Muon params should have momentum_buffer
        for name in ["w1", "w2", "w3", "w_sq"]:
            p = getattr(model, name)
            self.assertIn(
                "momentum_buffer",
                optimizer.state[p],
                f"{name} missing momentum_buffer",
            )
        # Magma should be active on Muon params
        for name in ["w1", "w2", "w3", "w_sq"]:
            p = getattr(model, name)
            self.assertIn(
                "magma_score",
                optimizer.state[p],
                f"{name} missing magma_score",
            )
        # Bias uses Adam
        self.assertIn("exp_avg", optimizer.state[model.bias])


class _MixedRouteModel(torch.nn.Module):
    """Small model covering every optimizer route.

    ``square`` exercises the square Newton-Schulz path (weight) and the Adam
    path (bias), ``rect`` the rectangular Gram path, ``adamw_gate`` the
    name-routed AdamW path, and ``scale`` the 1D Adam path.
    """

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.square = torch.nn.Linear(32, 32, bias=True, device=device)
        self.rect = torch.nn.Linear(32, 48, bias=False, device=device)
        self.adamw_gate = torch.nn.Parameter(torch.randn(48, 16, device=device) * 0.1)
        self.scale = torch.nn.Parameter(torch.ones(16, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.square(x))
        h = torch.tanh(self.rect(h))
        return (h @ self.adamw_gate) * self.scale


class _AlternatingHeadModel(torch.nn.Module):
    """Model whose task-specific heads produce two gradient signatures."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.shared = torch.nn.Linear(32, 32, device=device)
        self.heads = torch.nn.ModuleList(
            [torch.nn.Linear(32, 16, device=device) for _ in range(2)]
        )

    def forward(self, x: torch.Tensor, head: int) -> torch.Tensor:
        return self.heads[head](torch.tanh(self.shared(x)))


@unittest.skipIf(not torch.cuda.is_available(), "CUDA graph capture needs CUDA")
class TestHybridMuonCudaGraph(unittest.TestCase):
    """The whole-step CUDA graph must be an exact execution detail.

    Every test runs a coupled trajectory -- the gradients of each step
    depend on every earlier update -- with a per-step learning-rate
    schedule, so the graph's device-resident scalars (learning rate,
    bias corrections) are exercised against the eager execution of
    the identical update.
    """

    N_STEPS = 8

    def setUp(self) -> None:
        self.device = torch.device("cuda")
        torch.manual_seed(1234)
        self.inputs = torch.randn(16, 32, device=self.device)
        self.targets = torch.randn(16, 16, device=self.device)

    def _make(self, graph_on: bool) -> tuple[torch.nn.Module, HybridMuonOptimizer]:
        torch.manual_seed(7)
        model = _MixedRouteModel(self.device)
        optimizer = HybridMuonOptimizer(
            model.parameters(),
            lr=0.02,
            weight_decay=0.01,
            named_parameters=list(model.named_parameters()),
        )
        optimizer._graph_enabled = graph_on
        return model, optimizer

    def _make_alternating(
        self, graph_on: bool
    ) -> tuple[_AlternatingHeadModel, HybridMuonOptimizer]:
        torch.manual_seed(17)
        model = _AlternatingHeadModel(self.device)
        optimizer = HybridMuonOptimizer(
            model.parameters(),
            lr=0.02,
            weight_decay=0.01,
            named_parameters=list(model.named_parameters()),
        )
        optimizer._graph_enabled = graph_on
        return model, optimizer

    def _run(
        self,
        model: torch.nn.Module,
        optimizer: HybridMuonOptimizer,
        n_steps: int,
        lr_decay: float = 0.8,
    ) -> list[torch.Tensor]:
        for step in range(n_steps):
            for group in optimizer.param_groups:
                group["lr"] = 0.02 * (lr_decay**step)
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(self.inputs) - self.targets) ** 2).mean()
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
        return [p.detach().clone() for p in model.parameters()]

    def _run_alternating(
        self,
        model: _AlternatingHeadModel,
        optimizer: HybridMuonOptimizer,
        start_step: int,
        end_step: int,
    ) -> list[torch.Tensor]:
        for step in range(start_step, end_step):
            for group in optimizer.param_groups:
                group["lr"] = 0.02 * (0.8**step)
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(self.inputs, step % 2) - self.targets) ** 2).mean()
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
        return [p.detach().clone() for p in model.parameters()]

    def test_graph_matches_eager_trajectory(self) -> None:
        """Graph and eager trajectories agree on a deterministic model."""
        eager = self._run(*self._make(graph_on=False), self.N_STEPS)
        graph_model, graph_opt = self._make(graph_on=True)
        graph = self._run(graph_model, graph_opt, self.N_STEPS)
        self.assertEqual(len(graph_opt._graphs), 1, "graph was never captured")
        # The replay re-executes the captured kernel sequence on the same
        # operands, so on a deterministic model the trajectories are
        # bitwise identical; any tolerance would hide a replay-frozen
        # scalar or state tensor.
        for pe, pg in zip(eager, graph, strict=True):
            torch.testing.assert_close(pe, pg, rtol=0.0, atol=0.0)

    def test_lr_schedule_reaches_replays(self) -> None:
        """The device learning rate follows the host schedule across replays.

        A frozen learning rate is the canonical capture bug; two schedules
        that share the capture-time value but diverge afterwards must
        produce different trajectories.
        """
        model_a, opt_a = self._make(graph_on=True)
        flat = self._run(model_a, opt_a, self.N_STEPS, lr_decay=1.0)
        model_b, opt_b = self._make(graph_on=True)
        decayed = self._run(model_b, opt_b, self.N_STEPS, lr_decay=0.5)
        max_diff = max(
            (a - b).abs().max().item() for a, b in zip(flat, decayed, strict=True)
        )
        self.assertGreater(max_diff, 1e-5)

    def test_uniform_bias_clock_advances_inside_graph(self) -> None:
        """A fixed owner set retains the group-clock fast path."""
        model, optimizer = self._make(graph_on=True)
        self._run(model, optimizer, self.N_STEPS)
        group = optimizer.param_groups[0]
        beta1, beta2 = group["adam_betas"]
        self.assertFalse(optimizer._per_parameter_adam_clock)
        self.assertAlmostEqual(
            group["beta1_pow_device"].item(), beta1**self.N_STEPS, places=6
        )
        self.assertAlmostEqual(
            group["beta2_pow_device"].item(), beta2**self.N_STEPS, places=6
        )
        for param in model.parameters():
            state = optimizer.state[param]
            if "exp_avg" in state:
                self.assertNotIn("bias_correction1", state)
                self.assertNotIn("bias_correction2", state)

    def test_legacy_bias_power_migration(self) -> None:
        """Per-parameter float powers become float32 device corrections."""
        model, optimizer = self._make(graph_on=True)
        self._run(model, optimizer, 3)
        state_dict = optimizer.state_dict()
        for group in state_dict["param_groups"]:
            group.pop("lr_device", None)
        for state in state_dict["state"].values():
            if "exp_avg" in state:
                state.pop("bias_correction1", None)
                state.pop("bias_correction2", None)
                state["beta1_pow"] = 0.9**3
                state["beta2_pow"] = 0.95**3

        _model2, optimizer2 = self._make(graph_on=True)
        optimizer2.load_state_dict(state_dict)
        optimizer2._build_param_routing()
        optimizer2._migrate_bias_corrections()
        self.assertTrue(optimizer2._per_parameter_adam_clock)
        for param, state in optimizer2.state.items():
            if "exp_avg" in state:
                self.assertEqual(state["bias_correction1"].dtype, torch.float32)
                self.assertEqual(state["bias_correction1"].device, param.device)
                self.assertAlmostEqual(
                    state["bias_correction1"].item(), 1.0 - 0.9**3, places=6
                )
                self.assertAlmostEqual(
                    state["bias_correction2"].item(), 1.0 - 0.95**3, places=6
                )

    def test_group_bias_power_migration(self) -> None:
        """Single-signature checkpoints retain the uniform fast path."""
        model, optimizer = self._make(graph_on=True)
        self._run(model, optimizer, 3)
        state_dict = optimizer.state_dict()
        for group in state_dict["param_groups"]:
            group["beta1_pow_device"] = torch.tensor(0.9**3, device=self.device)
            group["beta2_pow_device"] = torch.tensor(0.95**3, device=self.device)
        for state in state_dict["state"].values():
            state.pop("bias_correction1", None)
            state.pop("bias_correction2", None)

        model2, optimizer2 = self._make(graph_on=True)
        optimizer2.load_state_dict(state_dict)
        optimizer2._build_param_routing()
        optimizer2._migrate_bias_corrections()
        group = optimizer2.param_groups[0]
        self.assertFalse(optimizer2._per_parameter_adam_clock)
        self.assertAlmostEqual(group["beta1_pow_device"].item(), 0.9**3, places=6)
        self.assertAlmostEqual(group["beta2_pow_device"].item(), 0.95**3, places=6)
        for state in optimizer2.state.values():
            if "exp_avg" in state:
                self.assertNotIn("bias_correction1", state)
                self.assertNotIn("bias_correction2", state)

    def test_late_adam_owner_starts_at_its_first_update(self) -> None:
        """A newly active task head starts at Adam step one."""
        for use_foreach in (True, False):
            first = torch.nn.Parameter(torch.zeros(4, device=self.device))
            late = torch.nn.Parameter(torch.zeros(4, device=self.device))
            optimizer = HybridMuonOptimizer(
                [first, late],
                lr=0.1,
                weight_decay=0.0,
                use_foreach=use_foreach,
            )

            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                first.grad = torch.ones_like(first)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            late.grad = torch.ones_like(late)
            optimizer.step()

            with self.subTest(use_foreach=use_foreach):
                torch.testing.assert_close(
                    late, torch.full_like(late, -0.1), rtol=0.0, atol=1e-7
                )
                self.assertTrue(optimizer._per_parameter_adam_clock)
                self.assertAlmostEqual(
                    optimizer.state[first]["bias_correction1"].item(),
                    1.0 - 0.9**3,
                    places=6,
                )
                self.assertAlmostEqual(
                    optimizer.state[late]["bias_correction1"].item(),
                    0.1,
                    places=6,
                )

    def test_dynamic_signatures_match_eager_trajectory(self) -> None:
        """Alternating task heads use independent cached optimizer graphs."""
        n_steps = 10
        eager = self._run_alternating(
            *self._make_alternating(graph_on=False), 0, n_steps
        )
        graph_model, graph_opt = self._make_alternating(graph_on=True)
        graph = self._run_alternating(graph_model, graph_opt, 0, n_steps)

        self.assertEqual(len(graph_opt._graphs), 2)
        self.assertFalse(graph_opt._graph_warmups)
        self.assertTrue(graph_opt._per_parameter_adam_clock)
        self.assertEqual(
            sum(buffer is not None for buffer in graph_opt._static_grad_buffers),
            len(tuple(graph_model.parameters())),
        )
        for entry in graph_opt._graphs.values():
            self.assertEqual(entry.graph.pool(), graph_opt._graph_pool)
        for eager_param, graph_param in zip(eager, graph, strict=True):
            torch.testing.assert_close(eager_param, graph_param, rtol=0.0, atol=0.0)

        beta1 = graph_opt.param_groups[0]["adam_betas"][0]
        self.assertAlmostEqual(
            graph_opt.state[graph_model.shared.bias]["bias_correction1"].item(),
            1.0 - beta1**n_steps,
            places=6,
        )
        for head in graph_model.heads:
            self.assertAlmostEqual(
                graph_opt.state[head.bias]["bias_correction1"].item(),
                1.0 - beta1 ** (n_steps // 2),
                places=6,
            )

    def test_dynamic_state_dict_roundtrip_resumes_trajectory(self) -> None:
        """Alternating-head Adam clocks survive a checkpoint roundtrip."""
        n_steps = 10
        reference = self._run_alternating(
            *self._make_alternating(graph_on=True), 0, n_steps
        )

        model, optimizer = self._make_alternating(graph_on=True)
        self._run_alternating(model, optimizer, 0, 5)
        model_state = model.state_dict()
        optimizer_state = optimizer.state_dict()

        model2, optimizer2 = self._make_alternating(graph_on=True)
        model2.load_state_dict(model_state)
        optimizer2.load_state_dict(optimizer_state)
        self._run_alternating(model2, optimizer2, 5, n_steps)
        for reference_param, resumed_param in zip(
            reference, model2.parameters(), strict=True
        ):
            torch.testing.assert_close(
                reference_param, resumed_param.detach(), rtol=0.0, atol=0.0
            )

    def test_state_dict_roundtrip_resumes_trajectory(self) -> None:
        """Save/load mid-trajectory reproduces the uninterrupted run."""
        reference = self._run(*self._make(graph_on=True), self.N_STEPS)

        model, optimizer = self._make(graph_on=True)
        self._run(model, optimizer, 4)
        payload = {
            "model": model.state_dict(),
            "opt": optimizer.state_dict(),
        }

        model2, optimizer2 = self._make(graph_on=True)
        model2.load_state_dict(payload["model"])
        optimizer2.load_state_dict(payload["opt"])
        for step in range(4, self.N_STEPS):
            for group in optimizer2.param_groups:
                group["lr"] = 0.02 * (0.8**step)
            optimizer2.zero_grad(set_to_none=True)
            loss = ((model2(self.inputs) - self.targets) ** 2).mean()
            loss.backward()
            optimizer2.step()
        torch.cuda.synchronize()
        for pr, pg in zip(reference, model2.parameters(), strict=True):
            torch.testing.assert_close(pr, pg.detach(), rtol=0.0, atol=0.0)

    def test_eager_reference_path_stays_eager(self) -> None:
        """The eager reference execution never captures a graph."""
        model, optimizer = self._make(graph_on=False)
        self._run(model, optimizer, 4)
        self.assertFalse(optimizer._graphs)


@unittest.skipIf(not BF16_SUPPORTED, "bf16 matmul not supported on this device")
class TestHybridMuonPhysMuon(unittest.TestCase):
    """Tests for PhysMuon two-mode memory, gated readout, and spike guard."""

    def setUp(self) -> None:
        self.device = env.DEVICE

    @staticmethod
    def _reference_physmuon_momentum_step(
        grad: torch.Tensor,
        ref_state: dict[str, torch.Tensor | int],
        *,
        momentum: float,
        start_step: int,
        beta_fast: float,
        beta_slow: float,
        w_fast: float,
        use_gate: bool,
        w_max: float,
        gate_beta: float,
        shadow: bool,
        spike: bool,
    ) -> torch.Tensor:
        """Reference single-tensor PhysMuon two-mode momentum update."""
        if "step" not in ref_state:
            ref_state["step"] = 0
            ref_state["momentum"] = torch.zeros_like(grad)
            if shadow:
                ref_state["m_fast"] = torch.zeros_like(grad)
                ref_state["m_slow"] = torch.zeros_like(grad)
        t = int(ref_state["step"])
        ref_state["step"] = t + 1
        buf = ref_state["momentum"]
        assert isinstance(buf, torch.Tensor)
        if t < start_step and not shadow:
            buf.lerp_(grad, 1.0 - momentum)
            return torch.lerp(grad, buf, momentum)
        if "m_fast" not in ref_state:
            buf.lerp_(grad, 1.0 - momentum)
            u = torch.lerp(grad, buf, momentum)
            ref_state["m_fast"] = buf.clone()
            ref_state["m_slow"] = buf.clone()
            return u
        m_fast = ref_state["m_fast"]
        m_slow = ref_state["m_slow"]
        assert isinstance(m_fast, torch.Tensor) and isinstance(m_slow, torch.Tensor)
        if use_gate:
            gf = grad.float()
            g_norm = gf.norm().clamp_min(1e-20)
            mf = m_fast.float()
            osc = (-(gf * mf).sum() / (g_norm * mf.norm().clamp_min(1e-20))).clamp_min(
                0.0
            )
            drift = m_slow.float().norm() / g_norm
            if "osc" not in ref_state:
                ref_state["osc"] = osc.clone()
                ref_state["drift"] = drift.clone()
            else:
                ref_osc = ref_state["osc"]
                ref_drift = ref_state["drift"]
                assert isinstance(ref_osc, torch.Tensor)
                assert isinstance(ref_drift, torch.Tensor)
                ref_osc.lerp_(osc, 1.0 - gate_beta)
                ref_drift.lerp_(drift, 1.0 - gate_beta)
        m_fast.lerp_(grad, 1.0 - beta_fast)
        if not spike:
            m_slow.lerp_(grad, 1.0 - beta_slow)
        if t < start_step:
            buf.lerp_(grad, 1.0 - momentum)
            return torch.lerp(grad, buf, momentum)
        if use_gate:
            rho_f = (1.0 - beta_fast) / (1.0 + beta_fast)
            ref_osc = ref_state["osc"]
            ref_drift = ref_state["drift"]
            assert isinstance(ref_osc, torch.Tensor)
            assert isinstance(ref_drift, torch.Tensor)
            w: torch.Tensor | float = w_max * (
                1.0 - rho_f * ref_osc / ref_drift.clamp_min(1e-20)
            ).clamp(0.0, 1.0)
        else:
            w = w_fast
        m_eff = (w * m_fast + (1.0 - w) * m_slow).to(dtype=buf.dtype)
        buf.copy_(m_eff)
        return torch.lerp(grad, buf, momentum)

    def test_physmuon_disabled_is_bitwise_identical(self) -> None:
        """Default physmuon=False leaves updates and state_dict untouched."""
        torch.manual_seed(0)
        w1 = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
        b1 = torch.nn.Parameter(torch.randn(8, device=self.device))
        w2 = torch.nn.Parameter(w1.detach().clone())
        b2 = torch.nn.Parameter(b1.detach().clone())

        opt_default = HybridMuonOptimizer([w1, b1], lr=1e-2)
        opt_explicit = HybridMuonOptimizer([w2, b2], lr=1e-2, physmuon=False)

        for step in range(5):
            torch.manual_seed(100 + step)
            gw = torch.randn_like(w1)
            gb = torch.randn_like(b1)
            w1.grad, b1.grad = gw.clone(), gb.clone()
            w2.grad, b2.grad = gw.clone(), gb.clone()
            opt_default.step()
            opt_explicit.step()

        torch.testing.assert_close(w1, w2, rtol=0.0, atol=0.0)
        torch.testing.assert_close(b1, b2, rtol=0.0, atol=0.0)
        self.assertNotIn("pm_step", opt_default.param_groups[0])
        self.assertNotIn("pm_active_device", opt_default.param_groups[0])
        self.assertNotIn("pm_m_fast", opt_default.state[w1])

    def test_before_start_step_matches_baseline(self) -> None:
        """Steps before physmuon_start_step match stock HybridMuon bitwise."""
        for shadow in (True, False):
            with self.subTest(shadow=shadow):
                torch.manual_seed(11)
                p_base = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
                p_pm = torch.nn.Parameter(p_base.detach().clone())

                opt_base = HybridMuonOptimizer(
                    [p_base], lr=1e-2, magma_muon=True, enable_gram=False
                )
                opt_pm = HybridMuonOptimizer(
                    [p_pm],
                    lr=1e-2,
                    magma_muon=True,
                    enable_gram=False,
                    physmuon=True,
                    physmuon_start_step=5,
                    physmuon_shadow=shadow,
                )

                # With shadow=False, step == start_step also equals baseline
                # because both modes are seeded from live momentum on that step.
                n_equal_steps = 5 if shadow else 6
                for step in range(n_equal_steps):
                    torch.manual_seed(200 + step)
                    g = torch.randn_like(p_base)
                    p_base.grad = g.clone()
                    p_pm.grad = g.clone()
                    opt_base.step()
                    opt_pm.step()
                    torch.testing.assert_close(p_base, p_pm, rtol=0.0, atol=0.0)

                # One step further: two-mode memory takes effect and diverges.
                torch.manual_seed(300)
                g = torch.randn_like(p_base)
                p_base.grad = g.clone()
                p_pm.grad = g.clone()
                opt_base.step()
                opt_pm.step()
                self.assertGreater((p_base - p_pm).abs().max().item(), 1e-6)

    def test_exact_math_parity_with_reference(self) -> None:
        """PhysMuon modes, gate stats, and effective memory match reference."""
        configs = [
            {"use_gate": True, "w_fast": 0.3, "shadow": True, "start_step": 4},
            {"use_gate": False, "w_fast": 0.3, "shadow": True, "start_step": 4},
            {"use_gate": False, "w_fast": 0.0, "shadow": True, "start_step": 4},
            {"use_gate": True, "w_fast": 0.3, "shadow": False, "start_step": 4},
        ]
        for cfg in configs:
            with self.subTest(**cfg):
                torch.manual_seed(42)
                p = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
                opt = HybridMuonOptimizer(
                    [p],
                    lr=1e-2,
                    momentum=0.95,
                    weight_decay=0.0,
                    enable_gram=False,
                    magma_muon=False,
                    physmuon=True,
                    physmuon_start_step=cfg["start_step"],
                    physmuon_beta_fast=0.90,
                    physmuon_beta_slow=0.995,
                    physmuon_w_fast=cfg["w_fast"],
                    physmuon_gate=cfg["use_gate"],
                    physmuon_w_max=0.3,
                    physmuon_gate_beta=0.9,
                    physmuon_shadow=cfg["shadow"],
                )
                ref_state: dict[str, torch.Tensor | int] = {}
                for step in range(12):
                    torch.manual_seed(500 + step)
                    g = torch.randn_like(p)
                    # Inject occasional sign reversals to exercise the osc gate.
                    if step % 3 == 1:
                        g = -g
                    p.grad = g.clone()
                    opt.step()
                    self._reference_physmuon_momentum_step(
                        g.clone(),
                        ref_state,
                        momentum=0.95,
                        start_step=cfg["start_step"],
                        beta_fast=0.90,
                        beta_slow=0.995,
                        w_fast=cfg["w_fast"],
                        use_gate=cfg["use_gate"],
                        w_max=0.3,
                        gate_beta=0.9,
                        shadow=cfg["shadow"],
                        spike=False,
                    )
                    st = opt.state[p]
                    torch.testing.assert_close(
                        st["momentum_buffer"],
                        ref_state["momentum"],
                        rtol=1e-6,
                        atol=1e-6,
                    )
                    if "m_fast" in ref_state:
                        torch.testing.assert_close(
                            st["pm_m_fast"], ref_state["m_fast"], rtol=1e-6, atol=1e-6
                        )
                        torch.testing.assert_close(
                            st["pm_m_slow"], ref_state["m_slow"], rtol=1e-6, atol=1e-6
                        )
                    if cfg["use_gate"] and "osc" in ref_state:
                        torch.testing.assert_close(
                            st["pm_osc"], ref_state["osc"], rtol=1e-6, atol=1e-6
                        )
                        torch.testing.assert_close(
                            st["pm_drift"], ref_state["drift"], rtol=1e-6, atol=1e-6
                        )

    def test_spike_guard_matches_bisect_reference_and_protects_slow_mode(self) -> None:
        """GPU-resident spike guard matches bisect median and shields m_slow."""
        torch.manual_seed(7)
        p = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
        window = 10
        spike_k = 5.0
        opt = HybridMuonOptimizer(
            [p],
            lr=1e-2,
            weight_decay=0.0,
            enable_gram=False,
            magma_muon=False,
            physmuon=True,
            physmuon_start_step=0,
            physmuon_beta_fast=0.90,
            physmuon_beta_slow=0.995,
            physmuon_gate=False,
            physmuon_w_fast=0.3,
            physmuon_shadow=True,
            physmuon_spike_guard=spike_k,
            physmuon_spike_window=window,
        )

        # Synthetic pre-clip norms: warmup (10 steps around 1.0), finite spike,
        # NaN spike, inf spike, then more normal steps cycling the FIFO window.
        norms = [1.0 + 0.05 * (i % 4) for i in range(12)]
        norms += [25.0, float("nan"), float("inf"), 1.1, 1.2, 50.0, 0.9, 1.0]

        ref_sorted: list[float] = []
        ref_fifo: list[float] = []
        ref_frozen = 0

        for step, norm_val in enumerate(norms):
            torch.manual_seed(700 + step)
            g = torch.randn_like(p)
            if math.isnan(norm_val):
                # Also verify NaN in grad does not poison m_slow when gated.
                g_in = torch.full_like(p, float("nan"))
            else:
                g_in = g

            # Reference bisect decision
            ref_spike = not math.isfinite(norm_val)
            if len(ref_sorted) >= min(100, window) and not ref_spike:
                med = ref_sorted[len(ref_sorted) // 2]
                ref_spike = med > 0.0 and norm_val > spike_k * med
            if math.isfinite(norm_val):
                bisect.insort(ref_sorted, norm_val)
                ref_fifo.append(norm_val)
                if len(ref_fifo) > window:
                    ref_sorted.pop(bisect.bisect_left(ref_sorted, ref_fifo.pop(0)))
            ref_frozen += int(ref_spike)

            prev_m_slow = (
                opt.state[p]["pm_m_slow"].clone()
                if "pm_m_slow" in opt.state[p]
                else None
            )
            prev_m_fast = (
                opt.state[p]["pm_m_fast"].clone()
                if "pm_m_fast" in opt.state[p]
                else None
            )

            p.grad = g_in
            # Exercise both set_pre_clip_grad_norm() and step(grad_norm=...).
            if step % 2 == 0:
                opt.set_pre_clip_grad_norm(
                    torch.tensor(norm_val, dtype=torch.float32, device=self.device)
                )
                opt.step()
            else:
                opt.step(grad_norm=norm_val)

            self.assertEqual(
                int(opt.param_groups[0]["pm_spike_frozen_steps"].item()), ref_frozen
            )
            if ref_spike and prev_m_slow is not None:
                # Slow mode must be strictly untouched (even on NaN gradient).
                torch.testing.assert_close(
                    opt.state[p]["pm_m_slow"], prev_m_slow, rtol=0.0, atol=0.0
                )
                self.assertTrue(torch.isfinite(opt.state[p]["pm_m_slow"]).all())
                if math.isfinite(norm_val):
                    # On finite spikes, fast mode still updates as normal.
                    assert prev_m_fast is not None
                    self.assertGreater(
                        (opt.state[p]["pm_m_fast"] - prev_m_fast).abs().max().item(),
                        1e-6,
                    )
                else:
                    # Restore finite weights/fast mode after testing NaN protection
                    # so subsequent steps stay finite.
                    with torch.no_grad():
                        p.zero_()
                        opt.state[p]["pm_m_fast"].zero_()
                        opt.state[p]["momentum_buffer"].zero_()

        self.assertEqual(ref_frozen, 4)

    def test_state_dict_roundtrip_across_switch_and_spike_guard(self) -> None:
        """Checkpoint save/load reproduces uninterrupted PhysMuon trajectory."""
        for shadow in (True, False):
            for split_step in (4, 9):
                with self.subTest(shadow=shadow, split_step=split_step):
                    torch.manual_seed(99)
                    init_w = torch.randn(8, 8, device=self.device)
                    init_b = torch.randn(8, device=self.device)

                    def make_opt(
                        w0: torch.Tensor, b0: torch.Tensor
                    ) -> tuple[list[torch.nn.Parameter], HybridMuonOptimizer]:
                        w = torch.nn.Parameter(w0.clone())
                        b = torch.nn.Parameter(b0.clone())
                        opt = HybridMuonOptimizer(
                            [w, b],
                            lr=1e-2,
                            weight_decay=1e-3,
                            enable_gram=False,
                            physmuon=True,
                            physmuon_start_step=6,
                            physmuon_gate=True,
                            physmuon_shadow=shadow,
                            physmuon_spike_guard=4.0,
                            physmuon_spike_window=8,
                        )
                        return [w, b], opt

                    ref_params, ref_opt = make_opt(init_w, init_b)
                    res_params, res_opt = make_opt(init_w, init_b)

                    grads = []
                    for step in range(14):
                        torch.manual_seed(900 + step)
                        scale = 12.0 if step == 11 else 1.0
                        grads.append(
                            (
                                torch.randn_like(init_w) * scale,
                                torch.randn_like(init_b) * scale,
                            )
                        )

                    for step, (gw, gb) in enumerate(grads):
                        ref_params[0].grad, ref_params[1].grad = gw.clone(), gb.clone()
                        ref_opt.step()

                        if step < split_step:
                            res_params[0].grad = gw.clone()
                            res_params[1].grad = gb.clone()
                            res_opt.step()

                    payload = {
                        "w": res_params[0].detach().clone(),
                        "b": res_params[1].detach().clone(),
                        "opt": res_opt.state_dict(),
                    }
                    res2_params, res2_opt = make_opt(payload["w"], payload["b"])
                    res2_opt.load_state_dict(payload["opt"])

                    for step in range(split_step, len(grads)):
                        gw, gb = grads[step]
                        res2_params[0].grad = gw.clone()
                        res2_params[1].grad = gb.clone()
                        res2_opt.step()

                    for pr, p2 in zip(ref_params, res2_params, strict=True):
                        torch.testing.assert_close(pr, p2, rtol=0.0, atol=0.0)

    def test_legacy_hybrid_muon_checkpoint_loads_into_physmuon(self) -> None:
        """Loading a stock HybridMuon checkpoint into physmuon=True works cleanly."""
        torch.manual_seed(123)
        w = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
        opt_old = HybridMuonOptimizer([w], lr=1e-2, enable_gram=False, physmuon=False)
        for step in range(4):
            torch.manual_seed(1000 + step)
            w.grad = torch.randn_like(w)
            opt_old.step()
        saved_state = opt_old.state_dict()
        saved_momentum = opt_old.state[w]["momentum_buffer"].clone()

        w_new = torch.nn.Parameter(w.detach().clone())
        opt_new = HybridMuonOptimizer(
            [w_new],
            lr=1e-2,
            enable_gram=False,
            physmuon=True,
            physmuon_start_step=4,
            physmuon_gate=True,
            physmuon_shadow=True,
        )
        opt_new.load_state_dict(saved_state)
        opt_new.param_groups[0]["pm_step"] = 4
        self.assertTrue(opt_new.param_groups[0]["physmuon"])
        self.assertEqual(opt_new.param_groups[0]["physmuon_start_step"], 4)

        w_new.grad = torch.randn_like(w_new)
        opt_new.step()
        self.assertIn("pm_m_fast", opt_new.state[w_new])
        self.assertIn("pm_m_slow", opt_new.state[w_new])
        self.assertIn("pm_osc", opt_new.state[w_new])
        self.assertIn("pm_drift", opt_new.state[w_new])
        # Both modes were seeded from saved_momentum (not zeroed).
        expected_fast = torch.lerp(saved_momentum, w_new.grad, 1.0 - 0.90)
        torch.testing.assert_close(
            opt_new.state[w_new]["pm_m_fast"], expected_fast, rtol=1e-6, atol=1e-6
        )

    def test_bucketed_foreach_matches_per_tensor_physmuon(self) -> None:
        """Bucketed multi-tensor PhysMuon fast path matches per-tensor path."""
        for use_gate in (True, False):
            for spike_guard in (0.0, 4.0):
                with self.subTest(use_gate=use_gate, spike_guard=spike_guard):
                    torch.manual_seed(55)
                    init = [
                        torch.randn(8, 8, device=self.device),
                        torch.randn(8, 8, device=self.device),
                        torch.randn(8, 8, device=self.device),
                        torch.randn(4, 16, device=self.device),  # same numel=64!
                        torch.randn(6, 6, device=self.device),  # singleton bucket
                    ]
                    p_vec = [torch.nn.Parameter(x.clone()) for x in init]
                    p_ref = [torch.nn.Parameter(x.clone()) for x in init]
                    kw = {
                        "lr": 1e-2,
                        "weight_decay": 1e-3,
                        "enable_gram": False,
                        "magma_muon": True,
                        "physmuon": True,
                        "physmuon_start_step": 4,
                        "physmuon_gate": use_gate,
                        "physmuon_shadow": True,
                        "physmuon_spike_guard": spike_guard,
                        "physmuon_spike_window": 6,
                    }
                    opt_vec = HybridMuonOptimizer(p_vec, use_foreach=True, **kw)
                    opt_ref = HybridMuonOptimizer(p_ref, use_foreach=False, **kw)
                    for step in range(12):
                        torch.manual_seed(1400 + step)
                        scale = 15.0 if step == 9 else 1.0
                        for pv, pr in zip(p_vec, p_ref, strict=True):
                            g = torch.randn_like(pv) * scale
                            if step % 3 == 1:
                                g = -g
                            pv.grad = g.clone()
                            pr.grad = g.clone()
                        opt_vec.step()
                        opt_ref.step()
                    for pv, pr in zip(p_vec, p_ref, strict=True):
                        torch.testing.assert_close(pv, pr, rtol=1e-6, atol=1e-6)
                        for key in ("momentum_buffer", "pm_m_fast", "pm_m_slow"):
                            torch.testing.assert_close(
                                opt_vec.state[pv][key],
                                opt_ref.state[pr][key],
                                rtol=1e-6,
                                atol=1e-6,
                            )

    def test_adam_routed_parameters_untouched_by_physmuon(self) -> None:
        """Adam-prefixed and adam_patterns 2D/3D params stay bitwise identical."""
        torch.manual_seed(31)
        muon_w1 = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
        adam_pref1 = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
        adamw_pref1 = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
        pat_w1 = torch.nn.Parameter(torch.randn(4, 8, 8, device=self.device))

        muon_w2 = torch.nn.Parameter(muon_w1.detach().clone())
        adam_pref2 = torch.nn.Parameter(adam_pref1.detach().clone())
        adamw_pref2 = torch.nn.Parameter(adamw_pref1.detach().clone())
        pat_w2 = torch.nn.Parameter(pat_w1.detach().clone())

        named1 = [
            ("trunk.linear.weight", muon_w1),
            ("descriptor.adam_radial", adam_pref1),
            ("fitting.adamw_head", adamw_pref1),
            ("equiv_block.lmax_weight", pat_w1),
        ]
        named2 = [
            ("trunk.linear.weight", muon_w2),
            ("descriptor.adam_radial", adam_pref2),
            ("fitting.adamw_head", adamw_pref2),
            ("equiv_block.lmax_weight", pat_w2),
        ]

        opt_base = HybridMuonOptimizer(
            [p for _, p in named1],
            lr=1e-2,
            weight_decay=1e-2,
            enable_gram=False,
            named_parameters=named1,
            adam_patterns=("equiv_block",),
            physmuon=False,
        )
        opt_pm = HybridMuonOptimizer(
            [p for _, p in named2],
            lr=1e-2,
            weight_decay=1e-2,
            enable_gram=False,
            named_parameters=named2,
            adam_patterns=("equiv_block",),
            physmuon=True,
            physmuon_start_step=3,
            physmuon_gate=True,
            physmuon_shadow=True,
        )

        for step in range(8):
            torch.manual_seed(1200 + step)
            grads = [torch.randn_like(p) for _, p in named1]
            for (_, p1), (_, p2), g in zip(named1, named2, grads, strict=True):
                p1.grad = g.clone()
                p2.grad = g.clone()
            opt_base.step()
            opt_pm.step()

        # All Adam-routed 2D/3D params must match baseline bitwise and hold no pm state.
        for p1, p2 in (
            (adam_pref1, adam_pref2),
            (adamw_pref1, adamw_pref2),
            (pat_w1, pat_w2),
        ):
            torch.testing.assert_close(p1, p2, rtol=0.0, atol=0.0)
            self.assertNotIn("pm_m_fast", opt_pm.state[p2])
            self.assertNotIn("pm_m_slow", opt_pm.state[p2])

        # The Muon-routed matrix receives PhysMuon state and diverges after start_step.
        self.assertIn("pm_m_fast", opt_pm.state[muon_w2])
        self.assertIn("pm_m_slow", opt_pm.state[muon_w2])
        self.assertGreater((muon_w1 - muon_w2).abs().max().item(), 1e-6)

    def test_invalid_physmuon_hyperparams_raise(self) -> None:
        """Invalid PhysMuon parameters are rejected eagerly."""
        p = torch.nn.Parameter(torch.randn(4, 4, device=self.device))
        bad_kwargs = [
            {"physmuon_start_step": -1},
            {"physmuon_beta_fast": 1.0},
            {"physmuon_beta_slow": -0.1},
            {"physmuon_gate_beta": 1.5},
            {"physmuon_w_fast": 1.2},
            {"physmuon_w_max": -0.2},
            {"physmuon_budget_lam": -0.1},
            {"physmuon_budget_lam": float("nan")},
            {"physmuon_budget_lam": float("inf")},
            {"physmuon_budget_clamp": 0.5},
            {"physmuon_budget_clamp": float("nan")},
            {"physmuon_budget_clamp": float("inf")},
            {"physmuon_budget_beta": -0.1},
            {"physmuon_budget_beta": 1.0},
            {"physmuon_budget_beta": float("nan")},
            {"physmuon_spike_guard": -1.0},
            {"physmuon_spike_guard": float("nan")},
            {"physmuon_spike_guard": float("inf")},
            {"physmuon_spike_window": 0},
        ]
        for kw in bad_kwargs:
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    HybridMuonOptimizer([p], physmuon=True, **kw)

    def test_no_shadow_initial_slow_mode_ignores_spike_and_nan(self) -> None:
        """With shadow=False, a spike or NaN on start_step does not pollute pm_m_slow."""
        for spike_kind in ("finite_spike", "nan_spike", "normal"):
            torch.manual_seed(303)
            w = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
            opt = HybridMuonOptimizer(
                [w],
                lr=0.01,
                momentum=0.9,
                weight_decay=0.0,
                enable_gram=False,
                physmuon=True,
                physmuon_start_step=3,
                physmuon_shadow=False,
                physmuon_spike_guard=5.0,
                physmuon_spike_window=3,
            )
            # Warm up 3 pre-switch steps with norm=1.0 so the guard is ready at step 3.
            for _ in range(3):
                w.grad = torch.ones_like(w) * 0.1
                opt.set_pre_clip_grad_norm(1.0)
                opt.step()
            pre_buf = opt.state[w]["momentum_buffer"].clone()

            if spike_kind == "finite_spike":
                w.grad = torch.ones_like(w) * 100.0
                opt.set_pre_clip_grad_norm(100.0)
            elif spike_kind == "nan_spike":
                w.grad = torch.full_like(w, float("nan"))
                opt.set_pre_clip_grad_norm(float("nan"))
            else:
                w.grad = torch.ones_like(w) * 0.1
                opt.set_pre_clip_grad_norm(1.0)
            opt.step()

            slow = opt.state[w]["pm_m_slow"]
            if spike_kind in ("finite_spike", "nan_spike"):
                self.assertTrue(torch.isfinite(slow).all())
                torch.testing.assert_close(slow, pre_buf, rtol=0.0, atol=0.0)
                self.assertEqual(
                    int(opt.param_groups[0]["pm_spike_frozen_steps"].item()), 1
                )
            else:
                torch.testing.assert_close(
                    slow, opt.state[w]["momentum_buffer"], rtol=0.0, atol=0.0
                )
                self.assertEqual(
                    int(opt.param_groups[0]["pm_spike_frozen_steps"].item()), 0
                )

    def test_bucketed_foreach_matches_per_tensor_physmuon_bf16(self) -> None:
        """BF16 gated readout matches bit-for-bit between bucketed and scalar paths."""
        torch.manual_seed(404)
        base = [
            torch.randn(8, 8, dtype=torch.bfloat16, device=self.device),
            torch.randn(8, 8, dtype=torch.bfloat16, device=self.device),
            torch.randn(4, 16, dtype=torch.bfloat16, device=self.device),
        ]
        params_b = [torch.nn.Parameter(t.clone()) for t in base]
        params_s = [torch.nn.Parameter(t.clone()) for t in base]
        opt_b = HybridMuonOptimizer(
            params_b,
            lr=0.02,
            weight_decay=0.01,
            enable_gram=False,
            use_foreach=True,
            physmuon=True,
            physmuon_start_step=2,
            physmuon_gate=True,
            physmuon_shadow=True,
        )
        opt_s = HybridMuonOptimizer(
            params_s,
            lr=0.02,
            weight_decay=0.01,
            enable_gram=False,
            use_foreach=False,
            physmuon=True,
            physmuon_start_step=2,
            physmuon_gate=True,
            physmuon_shadow=True,
        )
        for step in range(8):
            torch.manual_seed(500 + step)
            grads = [torch.randn_like(t) for t in base]
            for pb, ps, g in zip(params_b, params_s, grads, strict=True):
                pb.grad = g.clone()
                ps.grad = g.clone()
            opt_b.step()
            opt_s.step()
        for pb, ps in zip(params_b, params_s, strict=True):
            torch.testing.assert_close(pb, ps, rtol=0.0, atol=0.0)
            for key in ("momentum_buffer", "pm_m_fast", "pm_m_slow"):
                torch.testing.assert_close(
                    opt_b.state[pb][key], opt_s.state[ps][key], rtol=0.0, atol=0.0
                )

    def test_spike_guard_records_norm_on_adam_only_step(self) -> None:
        """A nonempty step with no active Muon entries still updates the spike ring."""
        torch.manual_seed(606)
        w = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
        b = torch.nn.Parameter(torch.zeros(8, device=self.device))
        opt = HybridMuonOptimizer(
            [w, b],
            lr=0.01,
            enable_gram=False,
            physmuon=True,
            physmuon_start_step=0,
            physmuon_spike_guard=5.0,
            physmuon_spike_window=1,
        )
        # Step 0: Muon + Adam with large norm 100.
        w.grad = torch.ones_like(w)
        b.grad = torch.ones_like(b)
        opt.set_pre_clip_grad_norm(100.0)
        opt.step()
        self.assertEqual(int(opt.param_groups[0]["pm_spike_count"].item()), 1)

        # Step 1: Adam-only step (w.grad is None) with norm 1.0 must overwrite the window.
        w.grad = None
        b.grad = torch.ones_like(b)
        opt.set_pre_clip_grad_norm(1.0)
        opt.step()
        self.assertEqual(int(opt.param_groups[0]["pm_spike_count"].item()), 1)
        self.assertAlmostEqual(
            float(opt.param_groups[0]["pm_spike_ring"][0].item()), 1.0, places=5
        )

        # Step 2: Muon step with norm 10.0 > 5 * 1.0 must now be flagged and freeze slow mode.
        slow_before = opt.state[w]["pm_m_slow"].clone()
        w.grad = torch.ones_like(w) * 10.0
        b.grad = torch.ones_like(b)
        opt.set_pre_clip_grad_norm(10.0)
        opt.step()
        self.assertEqual(int(opt.param_groups[0]["pm_spike_frozen_steps"].item()), 1)
        torch.testing.assert_close(
            opt.state[w]["pm_m_slow"], slow_before, rtol=0.0, atol=0.0
        )

    def test_finalize_physmuon_state_load_wrapper_sync_and_preservation(self) -> None:
        """Wrapper-boundary migration preserves ZeRO-1 opt-in and saved PhysMuon state."""
        torch.manual_seed(707)
        # Part A: Baseline (physmuon=False) -> ZeRO-like wrapper resume with physmuon=True.
        w_base = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
        opt_base = HybridMuonOptimizer(
            [w_base], lr=0.01, enable_gram=False, physmuon=False
        )
        for _ in range(4):
            w_base.grad = torch.randn_like(w_base)
            opt_base.step()
        base_sd = opt_base.state_dict()

        w_pm = torch.nn.Parameter(w_base.detach().clone())
        opt_pm = HybridMuonOptimizer(
            [w_pm],
            lr=0.01,
            enable_gram=False,
            physmuon=True,
            physmuon_start_step=4,
            physmuon_beta_slow=0.99,
            physmuon_spike_guard=8.0,
            physmuon_spike_window=10,
        )
        # Simulate ZeroRedundancyOptimizer.load_state_dict bypassing HybridMuonOptimizer.load_state_dict.
        wrapper_groups = [dict(opt_pm.param_groups[0])]
        prior_cfgs = opt_pm.snapshot_physmuon_configs()
        for k, v in base_sd["param_groups"][0].items():
            if k != "params":
                wrapper_groups[0][k] = v
                opt_pm.param_groups[0][k] = v
        opt_pm.state[w_pm] = {
            k: v.clone() if torch.is_tensor(v) else v
            for k, v in base_sd["state"][0].items()
        }
        opt_pm.finalize_physmuon_state_load(
            prior_cfgs, wrapper_param_groups=wrapper_groups, resume_step=4
        )
        # Simulate ZeroRedundancyOptimizer._local_step syncing wrapper -> inner before step().
        for k, v in wrapper_groups[0].items():
            if k != "params":
                opt_pm.param_groups[0][k] = v
        self.assertTrue(opt_pm.param_groups[0]["physmuon"])
        self.assertEqual(opt_pm.param_groups[0]["physmuon_beta_slow"], 0.99)
        self.assertEqual(opt_pm.param_groups[0]["pm_step"], 4)
        self.assertEqual(wrapper_groups[0]["pm_step"], 4)
        w_pm.grad = torch.randn_like(w_pm)
        opt_pm.set_pre_clip_grad_norm(1.0)
        opt_pm.step()
        self.assertIn("pm_m_slow", opt_pm.state[w_pm])
        self.assertEqual(opt_pm.param_groups[0]["pm_step"], 5)

        # Part B: Already-enabled PhysMuon checkpoint preserves saved settings & counters.
        pm_sd = opt_pm.state_dict()
        w_res = torch.nn.Parameter(w_pm.detach().clone())
        opt_res = HybridMuonOptimizer(
            [w_res],
            lr=0.01,
            enable_gram=False,
            physmuon=True,
            physmuon_beta_slow=0.95,  # different from checkpoint's 0.99
        )
        wrapper_groups_2 = [dict(opt_res.param_groups[0])]
        prior_cfgs_2 = opt_res.snapshot_physmuon_configs()
        for k, v in pm_sd["param_groups"][0].items():
            if k != "params":
                wrapper_groups_2[0][k] = v
                opt_res.param_groups[0][k] = v
        opt_res.finalize_physmuon_state_load(
            prior_cfgs_2, wrapper_param_groups=wrapper_groups_2, resume_step=99
        )
        self.assertEqual(opt_res.param_groups[0]["physmuon_beta_slow"], 0.99)
        self.assertEqual(wrapper_groups_2[0]["physmuon_beta_slow"], 0.99)
        self.assertEqual(opt_res.param_groups[0]["pm_step"], 5)
        self.assertEqual(wrapper_groups_2[0]["pm_step"], 5)
        self.assertEqual(int(opt_res.param_groups[0]["pm_spike_count"].item()), 1)

    def test_compute_global_grad_norm_readonly_and_overflow_safe(self) -> None:
        """compute_global_grad_norm is read-only, overflow-safe, and handles mixed dtypes."""
        # Empty gradient list returns a finite CPU zero even under fake default devices.
        norm_empty = HybridMuonOptimizer.compute_global_grad_norm([], stable=True)
        self.assertEqual(norm_empty.device.type, "cpu")
        self.assertEqual(float(norm_empty.item()), 0.0)

        p1 = torch.nn.Parameter(
            torch.zeros(4, 4, dtype=torch.float32, device=self.device)
        )
        p2 = torch.nn.Parameter(
            torch.zeros(4, 4, dtype=torch.bfloat16, device=self.device)
        )
        p1.grad = torch.full((4, 4), 1e25, dtype=torch.float32, device=self.device)
        p2.grad = torch.ones((4, 4), dtype=torch.bfloat16, device=self.device)
        g1_before = p1.grad.clone()
        norm_mixed = HybridMuonOptimizer.compute_global_grad_norm([p1, p2], stable=True)
        self.assertTrue(torch.isfinite(norm_mixed))
        self.assertAlmostEqual(float(norm_mixed.item()), 4e25, delta=1e21)
        torch.testing.assert_close(p1.grad, g1_before, rtol=0.0, atol=0.0)

        # Same-dtype fast path overflow-safe check.
        p3 = torch.nn.Parameter(
            torch.zeros(4, 4, dtype=torch.float32, device=self.device)
        )
        p3.grad = torch.full((4, 4), 1e25, dtype=torch.float32, device=self.device)
        norm_same = HybridMuonOptimizer.compute_global_grad_norm([p1, p3], stable=True)
        self.assertTrue(torch.isfinite(norm_same))

        # Non-finite propagation checks (NaN and Inf).
        p3.grad[0, 0] = float("nan")
        norm_nan = HybridMuonOptimizer.compute_global_grad_norm([p1, p3], stable=True)
        self.assertFalse(bool(torch.isfinite(norm_nan).item()))
        p3.grad[0, 0] = float("inf")
        norm_inf = HybridMuonOptimizer.compute_global_grad_norm([p1, p3], stable=True)
        self.assertFalse(bool(torch.isfinite(norm_inf).item()))

    def test_budget_exact_math_parity_gram_and_square(self) -> None:
        """Change 2 output budget matches exact weighted-NS math on Gram and square paths."""
        torch.manual_seed(808)
        shapes = [(8, 8), (8, 16), (16, 8), (3, 8, 12)]
        init_tensors = [torch.randn(sh, device=self.device) for sh in shapes]

        p_bud = [torch.nn.Parameter(t.clone()) for t in init_tensors]
        p_nobud = [torch.nn.Parameter(t.clone()) for t in init_tensors]
        p_base = [torch.nn.Parameter(t.clone()) for t in init_tensors]

        lam, clamp, beta = 0.5, 2.0, 0.90
        opt_bud = HybridMuonOptimizer(
            p_bud,
            lr=0.02,
            weight_decay=0.0,
            enable_gram=True,
            magma_muon=False,
            physmuon=True,
            physmuon_start_step=2,
            physmuon_gate=False,
            physmuon_w_fast=0.3,
            physmuon_shadow=True,
            physmuon_budget=True,
            physmuon_budget_lam=lam,
            physmuon_budget_clamp=clamp,
            physmuon_budget_beta=beta,
        )
        opt_nobud = HybridMuonOptimizer(
            p_nobud,
            lr=0.02,
            weight_decay=0.0,
            enable_gram=True,
            magma_muon=False,
            physmuon=True,
            physmuon_start_step=2,
            physmuon_gate=False,
            physmuon_w_fast=0.3,
            physmuon_shadow=True,
            physmuon_budget=False,
        )
        opt_base = HybridMuonOptimizer(
            p_base,
            lr=0.02,
            weight_decay=0.0,
            enable_gram=True,
            magma_muon=False,
            physmuon=False,
        )

        # Pre-switch steps (0, 1): shadow budget tracks EMAs while updates stay bitwise baseline.
        heat_ref: list[list[torch.Tensor] | None] = [None] * len(shapes)
        for step in range(2):
            torch.manual_seed(900 + step)
            fluct_bud: dict[torch.nn.Parameter, tuple[torch.Tensor, torch.Tensor]] = {}
            fluct_nobud: dict[
                torch.nn.Parameter, tuple[torch.Tensor, torch.Tensor]
            ] = {}
            for i, sh in enumerate(shapes):
                g = torch.randn(sh, device=self.device)
                p_bud[i].grad = g.clone()
                p_nobud[i].grad = g.clone()
                p_base[i].grad = g.clone()
                bs = 1 if len(sh) == 2 else sh[0]
                rows, cols = sh[-2], sh[-1]
                r_raw = torch.linspace(1.0, 16.0, rows, device=self.device).unsqueeze(
                    0
                ).expand(bs, rows) * (1.0 + 0.1 * step)
                c_raw = torch.linspace(16.0, 1.0, cols, device=self.device).unsqueeze(
                    0
                ).expand(bs, cols) * (1.0 + 0.2 * step)
                fluct_bud[p_bud[i]] = (r_raw.clone(), c_raw.clone())
                fluct_nobud[p_nobud[i]] = (r_raw.clone(), c_raw.clone())
                if heat_ref[i] is None:
                    heat_ref[i] = [r_raw.clone(), c_raw.clone()]
                else:
                    heat_ref[i][0] = torch.lerp(heat_ref[i][0], r_raw, 1.0 - beta)
                    heat_ref[i][1] = torch.lerp(heat_ref[i][1], c_raw, 1.0 - beta)
            opt_bud.observe_grad_fluctuations(fluct_bud)
            opt_nobud.observe_grad_fluctuations(fluct_nobud)
            opt_bud.step()
            opt_nobud.step()
            opt_base.step()

        # Before start_step, all three trajectories must be bit-for-bit identical.
        for pb, pn, p0 in zip(p_bud, p_nobud, p_base, strict=True):
            torch.testing.assert_close(pb, p0, rtol=0.0, atol=0.0)
            torch.testing.assert_close(pn, p0, rtol=0.0, atol=0.0)

        # Step 2 (switch step): compare against exact weighted-NS reference on every shape.
        torch.manual_seed(902)
        p_before = [p.detach().clone() for p in p_bud]
        fluct_bud = {}
        raw_grads = []
        for i, sh in enumerate(shapes):
            g = torch.randn(sh, device=self.device)
            raw_grads.append(g)
            p_bud[i].grad = g.clone()
            p_nobud[i].grad = g.clone()
            bs = 1 if len(sh) == 2 else sh[0]
            rows, cols = sh[-2], sh[-1]
            r_raw = (
                torch.linspace(1.0, 25.0, rows, device=self.device)
                .unsqueeze(0)
                .expand(bs, rows)
            )
            c_raw = (
                torch.linspace(25.0, 1.0, cols, device=self.device)
                .unsqueeze(0)
                .expand(bs, cols)
            )
            fluct_bud[p_bud[i]] = (r_raw.clone(), c_raw.clone())
            assert heat_ref[i] is not None
            heat_ref[i][0] = torch.lerp(heat_ref[i][0], r_raw, 1.0 - beta)
            heat_ref[i][1] = torch.lerp(heat_ref[i][1], c_raw, 1.0 - beta)

        # Snapshot pre-step fast/slow modes to compute exact Nesterov input u.
        pre_mf = [opt_bud.state[p]["pm_m_fast"].clone() for p in p_bud]
        pre_ms = [opt_bud.state[p]["pm_m_slow"].clone() for p in p_bud]
        opt_bud.observe_grad_fluctuations(fluct_bud)
        opt_bud.step()
        opt_nobud.step()

        gram_orth = opt_bud._get_gram_orthogonalizer()
        for i, sh in enumerate(shapes):
            assert heat_ref[i] is not None
            torch.testing.assert_close(
                opt_bud.state[p_bud[i]]["pm_budget_row"],
                heat_ref[i][0],
                rtol=1e-6,
                atol=1e-6,
            )
            torch.testing.assert_close(
                opt_bud.state[p_bud[i]]["pm_budget_col"],
                heat_ref[i][1],
                rtol=1e-6,
                atol=1e-6,
            )
            bs = 1 if len(sh) == 2 else sh[0]
            rows, cols = sh[-2], sh[-1]
            mf = torch.lerp(pre_mf[i], raw_grads[i], 1.0 - 0.90)
            ms = torch.lerp(pre_ms[i], raw_grads[i], 1.0 - 0.995)
            m_eff = 0.3 * mf + 0.7 * ms
            u = torch.lerp(raw_grads[i], m_eff, 0.95).reshape(bs, rows, cols)

            hr, hc = heat_ref[i]
            bi = (
                (
                    (hr / hr.mean(-1, keepdim=True).clamp_min(1e-30)).clamp_min(1e-30)
                    ** lam
                )
                .clamp(1.0 / clamp, clamp)
                .rsqrt()
            )
            ai = (
                (
                    (hc / hc.mean(-1, keepdim=True).clamp_min(1e-30)).clamp_min(1e-30)
                    ** lam
                )
                .clamp(1.0 / clamp, clamp)
                .rsqrt()
            )
            u_in = (u.float() * bi[:, :, None] * ai[:, None, :]).to(u.dtype)
            scale = 0.18 * (max(rows, cols) ** 0.5)
            if rows != cols:
                transposed = rows > cols
                mat = u_in.transpose(-2, -1) if transposed else u_in
                orth = gram_orth(mat)
                if transposed:
                    orth = orth.transpose(-2, -1)
                d = orth.float() * bi[:, :, None] * ai[:, None, :]
                d = d * (
                    orth.float().norm(dim=(-2, -1), keepdim=True)
                    / (d.norm(dim=(-2, -1), keepdim=True) + 1e-12)
                )
                delta = (d.to(orth.dtype) * scale).reshape(sh)
            else:
                orth = _batched_newton_schulz_orth(u_in) * scale
                d = orth.float() * bi[:, :, None] * ai[:, None, :]
                d = d * (
                    orth.float().norm(dim=(-2, -1), keepdim=True)
                    / (d.norm(dim=(-2, -1), keepdim=True) + 1e-12)
                )
                delta = d.to(orth.dtype).reshape(sh)
            expected_p = p_before[i] - 0.02 * delta
            torch.testing.assert_close(p_bud[i], expected_p, rtol=2e-4, atol=2e-4)
            # Budget scaling must genuinely alter the post-switch update vs. budget=False.
            self.assertGreater((p_bud[i] - p_nobud[i]).abs().max().item(), 1e-4)

    def test_budget_spike_nan_immunity_and_state_dict_roundtrip(self) -> None:
        """Budget EMAs skip spike/non-finite steps and round-trip bit-for-bit across resume."""
        torch.manual_seed(809)
        w = torch.nn.Parameter(torch.randn(8, 12, device=self.device))
        opt = HybridMuonOptimizer(
            [w],
            lr=0.01,
            weight_decay=0.0,
            enable_gram=True,
            magma_muon=False,
            physmuon=True,
            physmuon_start_step=0,
            physmuon_budget=True,
            physmuon_spike_guard=5.0,
            physmuon_spike_window=3,
        )
        # 3 normal steps warm up spike guard and populate pm_budget_row/col.
        for step in range(3):
            w.grad = torch.ones_like(w) * (0.1 + 0.01 * step)
            opt.set_pre_clip_grad_norm(1.0)
            r_raw = torch.linspace(1.0, 8.0, 8, device=self.device).unsqueeze(0)
            c_raw = torch.linspace(12.0, 1.0, 12, device=self.device).unsqueeze(0)
            opt.observe_grad_fluctuations({w: (r_raw, c_raw)})
            opt.step()

        row_before = opt.state[w]["pm_budget_row"].clone()
        col_before = opt.state[w]["pm_budget_col"].clone()

        # Flagged finite spike step must NOT update budget EMAs.
        w.grad = torch.ones_like(w) * 100.0
        opt.set_pre_clip_grad_norm(100.0)
        opt.observe_grad_fluctuations(
            {
                w: (
                    torch.full((1, 8), 1e10, device=self.device),
                    torch.full((1, 12), 1e10, device=self.device),
                )
            }
        )
        opt.step()
        torch.testing.assert_close(
            opt.state[w]["pm_budget_row"], row_before, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            opt.state[w]["pm_budget_col"], col_before, rtol=0.0, atol=0.0
        )

        # Non-finite fluctuation observation on a normal-norm step must also be ignored.
        w.grad = torch.ones_like(w) * 0.1
        opt.set_pre_clip_grad_norm(1.0)
        bad_r = torch.ones((1, 8), device=self.device)
        bad_r[0, 0] = float("nan")
        opt.observe_grad_fluctuations(
            {w: (bad_r, torch.ones((1, 12), device=self.device))}
        )
        opt.step()
        torch.testing.assert_close(
            opt.state[w]["pm_budget_row"], row_before, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            opt.state[w]["pm_budget_col"], col_before, rtol=0.0, atol=0.0
        )

        # state_dict round-trip (forcing 0-D pm_budget_init onto CPU like ZeRO-1).
        sd = copy.deepcopy(opt.state_dict())
        w_res = torch.nn.Parameter(w.detach().clone())
        opt_res = HybridMuonOptimizer(
            [w_res],
            lr=0.01,
            weight_decay=0.0,
            enable_gram=True,
            magma_muon=False,
            physmuon=True,
            physmuon_start_step=0,
            physmuon_budget=True,
            physmuon_spike_guard=5.0,
            physmuon_spike_window=3,
        )
        opt_res.load_state_dict(sd)
        opt_res.state[w_res]["pm_budget_init"] = opt_res.state[w_res][
            "pm_budget_init"
        ].cpu()

        for step in range(4):
            torch.manual_seed(950 + step)
            g = torch.randn_like(w)
            r_raw = torch.rand((1, 8), device=self.device) + 0.1
            c_raw = torch.rand((1, 12), device=self.device) + 0.1
            w.grad = g.clone()
            w_res.grad = g.clone()
            opt.set_pre_clip_grad_norm(1.0)
            opt_res.set_pre_clip_grad_norm(1.0)
            opt.observe_grad_fluctuations({w: (r_raw.clone(), c_raw.clone())})
            opt_res.observe_grad_fluctuations({w_res: (r_raw.clone(), c_raw.clone())})
            opt.step()
            opt_res.step()

        torch.testing.assert_close(w, w_res, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            opt.state[w]["pm_budget_row"],
            opt_res.state[w_res]["pm_budget_row"],
            rtol=0.0,
            atol=0.0,
        )


@unittest.skipIf(not torch.cuda.is_available(), "CUDA graph capture needs CUDA")
class TestHybridMuonPhysMuonCudaGraph(unittest.TestCase):
    """PhysMuon whole-step CUDA graph parity with eager execution."""

    def setUp(self) -> None:
        self.device = torch.device("cuda")
        torch.manual_seed(2026)
        self.inputs = torch.randn(16, 32, device=self.device)
        self.targets = torch.randn(16, 16, device=self.device)

    def _run_trajectory(
        self,
        *,
        graph_on: bool,
        shadow: bool,
        spike_guard: float,
        budget: bool = False,
    ) -> tuple[list[torch.Tensor], HybridMuonOptimizer]:
        torch.manual_seed(77)
        model = _MixedRouteModel(self.device)
        opt = HybridMuonOptimizer(
            model.parameters(),
            lr=0.02,
            weight_decay=0.01,
            named_parameters=list(model.named_parameters()),
            physmuon=True,
            physmuon_start_step=4,
            physmuon_gate=True,
            physmuon_shadow=shadow,
            physmuon_budget=budget,
            physmuon_spike_guard=spike_guard,
            physmuon_spike_window=6,
        )
        opt._graph_enabled = graph_on
        before_switch = None
        for step in range(12):
            for group in opt.param_groups:
                group["lr"] = 0.02 * (0.9**step)
            opt.zero_grad(set_to_none=True)
            loss = ((model(self.inputs) - self.targets) ** 2).mean()
            loss.backward()
            if spike_guard > 0.0:
                norm_val = 100.0 if step == 9 else 1.0
                opt.set_pre_clip_grad_norm(
                    torch.tensor(norm_val, dtype=torch.float32, device=self.device)
                )
            if budget:
                fluct: dict[
                    torch.nn.Parameter, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
                ] = {}
                for _, param in model.named_parameters():
                    if param.ndim >= 2:
                        bs = 1 if param.ndim == 2 else param.shape[0]
                        rows, cols = param.shape[-2], param.shape[-1]
                        r_var = (
                            torch.linspace(1.0, 10.0 + step, rows, device=self.device)
                            .unsqueeze(0)
                            .expand(bs, rows)
                        )
                        c_var = (
                            torch.linspace(10.0 + step, 1.0, cols, device=self.device)
                            .unsqueeze(0)
                            .expand(bs, cols)
                        )
                        valid = torch.tensor(step % 3 != 0, device=self.device)
                        fluct[param] = (r_var, c_var, valid)
                opt.observe_grad_fluctuations(fluct)
            opt.step()
            if graph_on and shadow and step >= 3:
                (capture,) = opt._graphs.values()
                if step == 3:
                    before_switch = capture.graph
                else:
                    self.assertIs(capture.graph, before_switch)
        torch.cuda.synchronize()
        return [p.detach().clone() for p in model.parameters()], opt

    def test_physmuon_shadow_graph_matches_eager_without_recapture(self) -> None:
        """Shadow mode crosses start_step on one captured graph, bitwise identical."""
        eager_params, _ = self._run_trajectory(
            graph_on=False, shadow=True, spike_guard=5.0
        )
        graph_params, graph_opt = self._run_trajectory(
            graph_on=True, shadow=True, spike_guard=5.0
        )
        self.assertEqual(len(graph_opt._graphs), 1)
        self.assertEqual(
            int(graph_opt.param_groups[0]["pm_spike_frozen_steps"].item()), 1
        )
        for pe, pg in zip(eager_params, graph_params, strict=True):
            torch.testing.assert_close(pe, pg, rtol=0.0, atol=0.0)

    def test_physmuon_no_shadow_graph_matches_eager(self) -> None:
        """Non-shadow mode cleanly transitions at start_step and recaptures."""
        eager_params, _ = self._run_trajectory(
            graph_on=False, shadow=False, spike_guard=0.0
        )
        graph_params, graph_opt = self._run_trajectory(
            graph_on=True, shadow=False, spike_guard=0.0
        )
        self.assertEqual(len(graph_opt._graphs), 1)
        for pe, pg in zip(eager_params, graph_params, strict=True):
            torch.testing.assert_close(pe, pg, rtol=0.0, atol=0.0)

    def test_physmuon_budget_graph_matches_eager_without_recapture(self) -> None:
        """Shadow + output budget crosses start_step on one captured graph, bitwise exact."""
        eager_params, eager_opt = self._run_trajectory(
            graph_on=False, shadow=True, spike_guard=5.0, budget=True
        )
        graph_params, graph_opt = self._run_trajectory(
            graph_on=True, shadow=True, spike_guard=5.0, budget=True
        )
        self.assertEqual(len(graph_opt._graphs), 1)
        self.assertEqual(
            int(graph_opt.param_groups[0]["pm_spike_frozen_steps"].item()), 1
        )
        for pe, pg in zip(eager_params, graph_params, strict=True):
            torch.testing.assert_close(pe, pg, rtol=0.0, atol=0.0)
        # Verify budget EMAs genuinely advanced inside the captured graph replay.
        budget_states = [st for st in graph_opt.state.values() if "pm_budget_row" in st]
        self.assertGreater(len(budget_states), 0)
        for st in budget_states:
            self.assertEqual(float(st["pm_budget_init"].item()), 1.0)
            self.assertGreater((st["pm_budget_row"] - 1.0).abs().max().item(), 0.5)
        # Eager and graph budget EMAs must also match bit-for-bit.
        for pe_st, pg_st in zip(
            [st for st in eager_opt.state.values() if "pm_budget_row" in st],
            budget_states,
            strict=True,
        ):
            torch.testing.assert_close(
                pe_st["pm_budget_row"], pg_st["pm_budget_row"], rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                pe_st["pm_budget_col"], pg_st["pm_budget_col"], rtol=0.0, atol=0.0
            )


def _ddp(module: torch.nn.Module, rank: int, **kwargs):
    device = next(module.parameters()).device
    device_ids = [rank] if device.type == "cuda" else None
    return DDP(module, device_ids=device_ids, **kwargs)


class _BudgetPair(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.active = torch.nn.Parameter(torch.ones(2, 2, 3))
        self.other = torch.nn.Parameter(torch.ones_like(self.active))

    def forward(self, gradient, use_active=True, zero_pad=False):
        if not zero_pad:
            weight = self.active if use_active else self.other
            return (weight * gradient).sum()
        if use_active:
            return (self.active * gradient).sum() + 0.0 * self.other.sum()
        return 0.0 * self.active.sum() + (self.other * gradient).sum()


def _zero_unused_budget(rank):
    from torch.distributed.optim import (
        ZeroRedundancyOptimizer,
    )

    torch.manual_seed(0)
    ddp = _ddp(_BudgetPair(), rank, find_unused_parameters=True)
    torch.manual_seed(0)
    ref_ddp = _ddp(_BudgetPair(), rank, find_unused_parameters=True)
    a, b = ddp.module.active, ddp.module.other
    ref_a, ref_b = ref_ddp.module.active, ref_ddp.module.other
    opt_kwargs = {
        "optimizer_class": HybridMuonOptimizer,
        "muon_mode": "slice",
        "physmuon": True,
        "physmuon_budget": True,
        "physmuon_shadow": False,
        "physmuon_start_step": 1,
    }
    opt = ZeroRedundancyOptimizer(
        [{"params": [a], "muon_mode": "flat"}, {"params": [b]}],
        **opt_kwargs,
    )
    ref_opt = ZeroRedundancyOptimizer(
        [{"params": [ref_a], "muon_mode": "flat"}, {"params": [ref_b]}],
        **opt_kwargs,
    )
    opt.optim.set_param_names(ddp.named_parameters())
    ref_opt.optim.set_param_names(ref_ddp.named_parameters())
    owned = [p for group in opt.optim.param_groups for p in group["params"]]
    ref_owned = [p for group in ref_opt.optim.param_groups for p in group["params"]]
    assert len(owned) == len(ref_owned) == 1
    assert (owned[0] is a) == (ref_owned[0] is ref_a)
    owners = [None, None]
    dist.all_gather_object(owners, owned[0] is a)
    assert sorted(owners) == [False, True]

    with unittest.TestCase().assertRaisesRegex(
        ValueError, r"ZeroRedundancyOptimizer.*full_param_groups"
    ):
        HybridMuonOptimizer.register_ddp_budget_hook(ddp, opt.optim)
    hook = install_ddp_hooks(ddp, opt)
    ref_hook = install_ddp_hooks(ref_ddp, ref_opt)
    controller = HybridMuonStepController(opt, hook)
    ref_controller = HybridMuonStepController(ref_opt, ref_hook)
    channel = torch.arange(1, 13, dtype=a.dtype, device=a.device).reshape_as(a)
    for step in range(4):
        controller.begin_update(step)
        opt.zero_grad(set_to_none=True)
        # First two backwards leave the entire owner of b empty. Steps 2 and 3
        # exercise partial participation (each rank uses only one parameter).
        use_active = step < 2 or rank == 0
        scale = float(1 + 2 * rank)
        ddp(channel * scale, use_active).backward()
        if step < 2 and owned[0] is b:
            assert all(p.grad is None for p in owned)
        controller.prepare_step(ddp.parameters())
        if step >= 2:
            assert owned[0].grad is not None
            _, _, valid = opt.optim._pending_fluctuations[owned[0]]
            assert valid.ndim == 0 and valid.device == owned[0].device
            assert valid.item()
        opt.step()
        controller.finish_update()

        # Explicit zero-padded reference: when b is globally active (step >= 2),
        # the locally unused rank contributes an explicit 0 * param term through DDP.
        ref_controller.begin_update(step)
        ref_opt.zero_grad(set_to_none=True)
        ref_ddp(channel * scale, use_active, zero_pad=(step >= 2)).backward()
        ref_controller.prepare_step(ref_ddp.parameters())
        ref_opt.step()
        ref_controller.finish_update()

        for group in opt.param_groups + opt.optim.param_groups:
            assert group["pm_step"] == step + 1
        _assert_exact(a, ref_a)
        _assert_exact(b, ref_b)
        if owned[0] is a and step >= 1:
            squared = channel.square().reshape(1, 4, 3)
            state = opt.optim.state[a]
            ref_state = ref_opt.optim.state[ref_a]
            assert state["pm_budget_init"].item() == 1
            if step == 1:
                # Local gradients are x and 3x; the population variance is x^2.
                _assert_exact(state["pm_budget_row"], squared.mean(-1))
                _assert_exact(state["pm_budget_col"], squared.mean(-2))
            elif step == 2:
                # Local gradients are x and 0; variance is x^2 / 4, blended at beta=0.95.
                expected_a = 0.9625 * squared
                torch.testing.assert_close(
                    state["pm_budget_row"], expected_a.mean(-1), rtol=1e-6, atol=1e-6
                )
                torch.testing.assert_close(
                    state["pm_budget_col"], expected_a.mean(-2), rtol=1e-6, atol=1e-6
                )
            for key in ("pm_budget_row", "pm_budget_col", "pm_budget_init"):
                _assert_exact(state[key], ref_state[key])
        if owned[0] is b:
            if step < 2:
                assert "pm_budget_row" not in opt.optim.state.get(b, {})
            else:
                state = opt.optim.state[b]
                ref_state = ref_opt.optim.state[ref_b]
                assert state["pm_budget_init"].item() == 1
                # Local gradients on b are 0 and 3x; population variance is (1.5x)^2 = 2.25x^2.
                expected_b = 2.25 * channel.square()
                torch.testing.assert_close(
                    state["pm_budget_row"], expected_b.mean(-1), rtol=1e-6, atol=1e-6
                )
                torch.testing.assert_close(
                    state["pm_budget_col"], expected_b.mean(-2), rtol=1e-6, atol=1e-6
                )
                for key in ("pm_budget_row", "pm_budget_col", "pm_budget_init"):
                    _assert_exact(state[key], ref_state[key])


class _ElementMoE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from deepmd.pt_expt.utils.network import (
            ExpertLayer,
        )

        self.layer = ExpertLayer(2, 2, bias=False, n_elements=3)

    def forward(self, inputs, element_types, gradient):
        from deepmd.dpmodel.utils.expert_linear import (
            ChunkWeights,
        )

        weights = ChunkWeights(
            self.layer.element_weight.index_select(0, element_types), None, 2
        )
        return (self.layer(inputs, weights) * gradient.reshape(-1, 2)).sum()


def _element_budget(rank):
    from deepmd.pt_expt.train.element_rows import (
        ElementRowReduction,
    )

    ddp = _ddp(
        _ElementMoE().to(torch.get_default_device()),
        rank,
        find_unused_parameters=True,
    )
    p = ddp.module.layer.element_weight
    opt = HybridMuonOptimizer(
        ddp.parameters(),
        named_parameters=ddp.named_parameters(),
        physmuon=True,
        physmuon_budget=True,
        physmuon_shadow=False,
        physmuon_start_step=1,
        physmuon_budget_beta=0.0,
    )
    assert get_adam_route("element_weight") == "muon"
    rows = ElementRowReduction([([p], [1, 2, 3])], p.device)
    hook = install_ddp_hooks(ddp, opt, base_hook=rows.hook)
    assert hook is not None
    ctrl = HybridMuonStepController(opt, hook)
    # First inactive, then active with an in-place full reduction, then active
    # with disjoint row selection and a third row unseen by either rank.
    for step in range(3):
        ctrl.begin_update(step)
        opt.zero_grad(set_to_none=True)
        inputs = torch.eye(2, dtype=p.dtype).repeat(3, 1)
        if step < 2:
            types = torch.arange(3)
            gradient = torch.full((3, 2, 2), float(rank + 1), dtype=p.dtype)
        else:
            types = torch.tensor([rank])
            gradient = (
                torch.tensor([[[2.0, 0.0], [0.0, 0.0]]], dtype=p.dtype)
                if rank == 0
                else torch.tensor([[[0.0, 0.0], [4.0, 0.0]]], dtype=p.dtype)
            )
        inputs = inputs[: types.numel() * 2]
        rows.observe(types)
        ddp(inputs, types, gradient).backward()
        dense = torch.zeros((2, *p.shape), dtype=p.dtype)
        if step < 2:
            dense[0].fill_(1.0)
            dense[1].fill_(2.0)
        else:
            dense[0, 0] = torch.tensor([[2.0, 0.0], [0.0, 0.0]])
            dense[1, 1] = torch.tensor([[0.0, 0.0], [4.0, 0.0]])
        _assert_exact(p.grad, dense.mean(0))
        ctrl.prepare_step(ddp.parameters())
        if step:
            row, col, valid = opt._pending_fluctuations[p]
            variance = dense.float().var(0, unbiased=False)
            assert valid.item()
            _assert_exact(row, variance.mean(-1))
            _assert_exact(col, variance.mean(-2))
        opt.step()
        ctrl.finish_update()
        state = opt.state[p]
        assert "pm_budget_row" in state  # Routed through Muon.
        assert state["pm_budget_init"].item() == float(step > 0)
        if step:
            # The stored budget floors zero heat at 1e-30.
            _assert_exact(state["pm_budget_row"], row.clamp_min(1e-30))
            _assert_exact(state["pm_budget_col"], col.clamp_min(1e-30))


def _assert_exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _fp16_source(params, *, zero=False):
    from torch.distributed.optim import (
        ZeroRedundancyOptimizer,
    )

    options = {
        "physmuon": True,
        "physmuon_budget": True,
        "physmuon_beta_slow": 0.8125,
        "physmuon_start_step": 0,
        "use_foreach": False,
    }
    if zero:
        opt = ZeroRedundancyOptimizer(
            params, optimizer_class=HybridMuonOptimizer, **options
        )
    else:
        opt = HybridMuonOptimizer(params, **options)
    for p in params:
        p.grad = torch.eye(2, dtype=p.dtype) if p.ndim == 2 else torch.ones_like(p)
    target = getattr(opt, "optim", opt)
    heat = torch.tensor([[1e-12, 9e-12]], dtype=torch.float32)
    target.observe_grad_fluctuations(
        {p: (heat, heat.flip(-1)) for p in params if p.ndim == 2}
    )
    opt.step()
    for state in target.state.values():
        if "pm_drift" in state:
            state["pm_drift"].fill_(1e5)
            state["pm_osc"].fill_(0.12345678)
    return opt


def _check_fp16_resume(*, zero):
    from torch.distributed.optim import (
        ZeroRedundancyOptimizer,
    )

    params = [
        torch.nn.Parameter(torch.eye(2, dtype=torch.float16)),
        torch.nn.Parameter(torch.zeros(2, dtype=torch.float16)),
    ]
    source = _fp16_source(params, zero=zero)
    restored_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
    if zero:
        (owner,) = source.optim.param_groups[0]["params"]
        assert owner is params[dist.get_rank()]
        source.consolidate_state_dict(to=0)
        saved = [copy.deepcopy(source.state_dict()) if dist.get_rank() == 0 else None]
        dist.broadcast_object_list(saved, src=0)
        resumed = ZeroRedundancyOptimizer(
            restored_params, optimizer_class=HybridMuonOptimizer, use_foreach=False
        )
        load_hybrid_muon_state(
            resumed,
            saved[0],
            load_fn=resumed.load_state_dict,
            current_config={"physmuon": True, "physmuon_budget": True},
            restart_training=True,
            resume_step=9,
        )
    else:
        resumed = HybridMuonOptimizer(restored_params, use_foreach=False)
        resumed.load_state_dict(copy.deepcopy(source.state_dict()))

    uninterrupted = getattr(source, "optim", source)
    restored = getattr(resumed, "optim", resumed)
    assert len(restored.state) == (1 if zero else 2)
    for p, q in zip(params, restored_params, strict=True):
        if p in uninterrupted.state and p.ndim == 2:
            for key in (
                "pm_drift",
                "pm_osc",
                "pm_budget_row",
                "pm_budget_col",
                "pm_budget_init",
                "magma_score",
            ):
                assert restored.state[q][key].dtype == torch.float32
                _assert_exact(restored.state[q][key], uninterrupted.state[p][key])
            assert restored.state[q]["pm_drift"].item() == 1e5
            _assert_exact(
                restored.state[q]["pm_budget_row"], torch.tensor([[1e-12, 9e-12]])
            )
        if p in uninterrupted.state and p.ndim == 1:
            for key in ("exp_avg", "exp_avg_sq"):
                assert restored.state[q][key].dtype == torch.float32
                _assert_exact(restored.state[q][key], uninterrupted.state[p][key])
            if zero:
                for index, beta in enumerate(
                    uninterrupted.param_groups[0]["adam_betas"], 1
                ):
                    name = f"bias_correction{index}"
                    assert restored.state[q][name].dtype == torch.float32
                    _assert_exact(
                        restored.state[q][name],
                        1.0 - uninterrupted.param_groups[0][f"beta{index}_pow_device"],
                    )
            else:
                assert "bias_correction1" not in restored.state[q]
        grad = [[1.0, -2.0], [3.0, 4.0]] if p.ndim == 2 else [1.0, -2.0]
        p.grad = torch.tensor(grad, dtype=p.dtype)
        q.grad = p.grad.clone()
    # First resumed update has gradients and no new fluctuation observations.
    source.step()
    resumed.step()
    for p, q in zip(params, restored_params, strict=True):
        _assert_exact(q, p)
        if p in uninterrupted.state:
            if p.ndim == 2:
                assert restored.state[q].keys() == uninterrupted.state[p].keys()
            else:
                for key in ("exp_avg", "exp_avg_sq"):
                    _assert_exact(restored.state[q][key], uninterrupted.state[p][key])
            for key, value in uninterrupted.state[p].items():
                _assert_exact(restored.state[q][key], value)
    assert (
        restored.param_groups[0]["pm_step"]
        == uninterrupted.param_groups[0]["pm_step"]
        == 2
    )


def _zero_fp16_resume(rank):
    _check_fp16_resume(zero=True)


def _load_budget_off(wrapper, opt, checkpoint, load_fn, *, physmuon=True):
    load_hybrid_muon_state(
        opt,
        checkpoint,
        load_fn=load_fn,
        current_config={"physmuon": physmuon, "physmuon_budget": False},
        resume_step=9,
        restart_training=True,
    )
    group = opt.param_groups[0]
    assert group["physmuon"] == physmuon and not group["physmuon_budget"]
    assert group["physmuon_beta_slow"] == 0.8125
    assert group["pm_step"] == 1
    assert install_ddp_hooks(wrapper, opt) is None


def _fsdp_budget_off(rank):
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        set_optimizer_state_dict,
    )
    from torch.distributed.device_mesh import (
        init_device_mesh,
    )
    from torch.distributed.fsdp import (
        fully_shard,
    )

    model = torch.nn.Linear(2, 2, dtype=torch.float16)
    checkpoint = (
        _fp16_source(list(model.parameters())).state_dict() if rank == 0 else {}
    )
    model = fully_shard(model, mesh=init_device_mesh("cpu", (2,)))
    original = [p.full_tensor().detach().clone() for p in model.parameters()]

    def load_fn(state):
        set_optimizer_state_dict(
            model,
            opt,
            optim_state_dict=state,
            options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
        )

    for enabled in (True, False):
        opt = HybridMuonOptimizer(
            model.parameters(), use_foreach=False, physmuon=enabled
        )
        opt.set_param_names(model.named_parameters())
        _load_budget_off(model, opt, checkpoint, load_fn, physmuon=enabled)
        for p, before in zip(model.parameters(), original, strict=True):
            _assert_exact(p.full_tensor(), before)
        # Missing fast/slow slots have independent storage on each shard.
        moments = opt.state[model.weight]
        assert (
            moments["pm_m_fast"].to_local().data_ptr()
            != moments["pm_m_slow"].to_local().data_ptr()
        )
        _assert_exact(moments["pm_budget_row"], torch.tensor([[1e-12, 9e-12]]))
        assert moments["pm_drift"].full_tensor().item() == 1e5
        for key in ("exp_avg", "exp_avg_sq"):
            assert opt.state[model.bias][key].dtype == torch.float32


def _fsdp_empty_checkpoint(rank):
    from torch.distributed.device_mesh import (
        init_device_mesh,
    )
    from torch.distributed.fsdp import (
        fully_shard,
    )

    model = torch.nn.Linear(2, 2, bias=False)
    checkpoint = (
        HybridMuonOptimizer(model.parameters(), lr=0.123, physmuon=True).state_dict()
        if rank == 0
        else {}
    )
    model = fully_shard(model, mesh=init_device_mesh("cpu", (2,)))
    opt = HybridMuonOptimizer(model.parameters(), physmuon=True, use_foreach=False)
    before = model.weight.full_tensor().detach().clone()
    loader = Mock(side_effect=AssertionError("DCP should not distribute empty moments"))
    load_hybrid_muon_state(
        opt,
        checkpoint,
        load_fn=loader,
        current_config={"physmuon": True},
        resume_step=12,
        restart_training=True,
    )
    loader.assert_not_called()
    _assert_exact(model.weight.full_tensor(), before)
    assert not opt.state
    assert opt.param_groups[0]["lr"] == 0.123
    assert opt.param_groups[0]["pm_step"] == 12
    model(torch.ones(2)).sum().backward()
    opt.step()
    assert opt.param_groups[0]["pm_step"] == 13


def _fsdp_fallback_norm(rank):
    from torch.distributed.device_mesh import (
        init_device_mesh,
    )
    from torch.distributed.fsdp import (
        fully_shard,
    )

    model = fully_shard(
        torch.nn.Linear(2, 4, bias=False), mesh=init_device_mesh("cpu", (2,))
    )
    opt = HybridMuonOptimizer(
        model.parameters(),
        physmuon=True,
        physmuon_spike_guard=2.0,
        use_foreach=False,
    )
    ctrl = HybridMuonStepController(opt)
    inputs = torch.tensor([1.0, 2.0])
    outputs = torch.tensor([1.0, 2.0, 3.0, 4.0])
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        ctrl.begin_update()
        (model(inputs) * outputs * (1 + 2 * rank) * (1 + step)).sum().backward()
        expected = torch.linalg.vector_norm(
            torch.outer(outputs, inputs).double() * (2 * (1 + step))
        )
        if step:
            ctrl.prepare_step(model.parameters(), pre_clip_norm=None)
            torch.testing.assert_close(opt._pending_grad_norm, expected)
        else:
            assert opt._pending_grad_norm is None
        opt.step()
        ctrl.finish_update()
        group = opt.param_groups[0]
        torch.testing.assert_close(group["pm_spike_norm_in"], expected)
        torch.testing.assert_close(group["pm_spike_ring"][step], expected)


def _distributed_worker(rank, rendezvous, scenario):
    torch.set_num_threads(1)
    torch.set_default_device("cpu")
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        scenario(rank)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
class TestPhysMuonDistributed(unittest.TestCase):
    def _spawn(self, scenario):
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = (Path(tmp) / "store").as_uri()
            torch.multiprocessing.spawn(
                _distributed_worker, (rendezvous, scenario), nprocs=2
            )

    def test_zero_empty_owner_and_partial_observation(self):
        self._spawn(_zero_unused_budget)

    def test_element_rows_and_budget_share_ddp_hook(self):
        self._spawn(_element_budget)

    def test_zero_fp16_checkpoint_precision(self):
        self._spawn(_zero_fp16_resume)

    def test_fsdp2_restart_with_budget_disabled(self):
        self._spawn(_fsdp_budget_off)

    def test_fsdp2_empty_checkpoint(self):
        self._spawn(_fsdp_empty_checkpoint)

    def test_fsdp2_direct_and_controller_fallback_norm(self):
        self._spawn(_fsdp_fallback_norm)


def _cuda_distributed_worker(rank, port, scenario):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.set_default_device(f"cuda:{rank}")
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        scenario(rank)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(
    dist.is_available()
    and dist.is_nccl_available()
    and torch.cuda.is_available()
    and torch.cuda.device_count() >= 2,
    "requires >=2 CUDA GPUs and NCCL",
)
class TestPhysMuonCudaDistributed(unittest.TestCase):
    def _spawn_cuda(self, scenario):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        torch.multiprocessing.spawn(
            _cuda_distributed_worker, (port, scenario), nprocs=2
        )

    def test_cuda_zero_empty_owner_and_partial_observation(self):
        self._spawn_cuda(_zero_unused_budget)

    def test_cuda_element_rows_and_budget_share_ddp_hook(self):
        self._spawn_cuda(_element_budget)

    def test_cuda_zero_fp16_checkpoint_precision(self):
        self._spawn_cuda(_zero_fp16_resume)


class TestPhysMuonIntegration(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_default_device, torch.get_default_device())
        torch.set_default_device("cpu")

    def test_trainer_switch_step(self):
        def start(**config):
            return hybrid_muon_kwargs(config, 80, ["embedding"])["physmuon_start_step"]

        self.assertEqual(start(physmuon_start_ratio=0.3125), 25)
        self.assertEqual(start(physmuon_start_step=0, physmuon_start_ratio=2), 0)
        for ratio in (-0.1, 1.1, float("nan")):
            with self.subTest(ratio=ratio), self.assertRaisesRegex(ValueError, "ratio"):
                start(physmuon_start_ratio=ratio)
        with self.assertRaisesRegex(ValueError, "start_step"):
            start(physmuon_start_step=-1)

    def test_hook_selection(self):
        wrapper = Mock(spec=DDP)
        wrapper.process_group = object()
        wrapper.module = torch.nn.Linear(2, 2, bias=False)
        p = wrapper.module.weight
        self.assertIsNone(install_ddp_hooks(wrapper, HybridMuonOptimizer([p])))
        wrapper.register_comm_hook.assert_not_called()
        element_hook = Mock()
        adam = torch.optim.Adam([p])
        self.assertIsNone(install_ddp_hooks(wrapper, adam, base_hook=element_hook))
        wrapper.register_comm_hook.assert_called_once_with(None, element_hook)

        opt = HybridMuonOptimizer([p], physmuon=True, physmuon_budget=True)
        with (
            patch.object(dist, "is_initialized", return_value=False),
            patch.object(dist, "get_world_size") as size,
        ):
            with self.assertRaisesRegex(ValueError, "DistributedDataParallel"):
                install_ddp_hooks(wrapper, opt)
            size.assert_not_called()
        with (
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(dist, "get_world_size", return_value=2),
        ):
            for base in (None, element_hook):
                wrapper.register_comm_hook.reset_mock()
                hook = install_ddp_hooks(wrapper, opt, base_hook=base)
                wrapper.register_comm_hook.assert_called_once_with(
                    state=hook, hook=_ddp_physmuon_budget_comm_hook
                )
                if base is not None:
                    self.assertIs(hook.base_hook, base)

    def test_committed_step_across_skipped_attempt(self):
        p = torch.nn.Parameter(torch.ones(2, 2))
        opt = HybridMuonOptimizer([p], physmuon=True)
        opt.param_groups[0]["pm_step"] = 12
        hook = Mock()
        ctrl = HybridMuonStepController(opt, hook, start_step=10)
        hook.set_step.assert_called_once_with(12)
        ctrl.begin_update(12)
        opt.set_pre_clip_grad_norm(99.0)
        ctrl.finish_update(applied=False)
        self.assertIsNone(opt._pending_grad_norm)
        self.assertEqual(opt._pending_fluctuations, {})
        for training_step, intended in ((13, 12), (None, 13)):
            ctrl.begin_update(training_step)
            hook.set_step.assert_called_with(intended)
            self.assertEqual(opt.param_groups[0]["pm_step"], intended)
            p.grad = torch.ones_like(p)
            opt.step()
            ctrl.finish_update()
            self.assertEqual(ctrl.step, intended + 1)
            self.assertEqual(opt.param_groups[0]["pm_step"], intended + 1)

    def test_load_without_restart(self):
        p = torch.nn.Parameter(torch.ones(2))
        opt = HybridMuonOptimizer([p], physmuon=True)
        loader = Mock(wraps=opt.load_state_dict)
        options = {
            "load_fn": loader,
            "current_config": {"physmuon": True},
            "resume_step": 9,
            "restart_training": False,
        }
        load_hybrid_muon_state(opt, None, **options)
        loader.assert_not_called()
        legacy = HybridMuonOptimizer([p])
        p.grad = torch.ones_like(p)
        legacy.step()
        load_hybrid_muon_state(opt, legacy.state_dict(), **options)
        loader.assert_called_once()
        _assert_exact(opt.state[p]["exp_avg"], legacy.state[p]["exp_avg"])
        self.assertNotIn("pm_step", opt.param_groups[0])

    def test_direct_fp16_checkpoint_precision(self):
        _check_fp16_resume(zero=False)

    def test_fp16_legacy_adam_clocks(self):
        p = torch.nn.Parameter(torch.ones(2, dtype=torch.float16))
        source = HybridMuonOptimizer([p])
        p.grad = torch.ones_like(p)
        source.step()
        saved = source.state_dict()
        # The exported corrections are independent of the live group clock.
        state = saved["state"][0]
        for idx in (1, 2):
            key = f"bias_correction{idx}"
            self.assertNotIn(key, source.state[p])
            _assert_exact(
                state.pop(key), 1.0 - source.param_groups[0][f"beta{idx}_pow_device"]
            )
        power = torch.tensor(0.9999, dtype=torch.float32)
        for fields, expected in (
            (
                {"bias_correction1": 0.00012345, "bias_correction2": 0.98765},
                (0.00012345, 0.98765),
            ),
            ({"beta1_pow": power, "beta2_pow": power}, (1.0 - power, 1.0 - power)),
            ({"bias_correction1": 1, "bias_correction2": 1}, (1, 1)),
        ):
            with self.subTest(keys=fields):
                saved["state"][0] = {**state, **fields}
                opt = HybridMuonOptimizer([p])
                opt.load_state_dict(saved)
                opt._migrate_bias_corrections()
                for idx, value in enumerate(expected, 1):
                    _assert_exact(
                        opt.state[p][f"bias_correction{idx}"],
                        torch.as_tensor(value, dtype=torch.float32),
                    )

    def test_restart_respects_group_disables(self):
        p, q = [torch.nn.Parameter(torch.ones(2, 2)) for _ in range(2)]
        groups = [{"params": [p]}, {"params": [q]}]
        checkpoint = HybridMuonOptimizer(
            groups, physmuon=True, physmuon_budget=True
        ).state_dict()
        for saved in (None, checkpoint):
            for key in ("physmuon", "physmuon_budget"):
                with self.subTest(has_state=saved is not None, key=key):
                    opt = HybridMuonOptimizer(
                        [{"params": [p]}, {"params": [q], key: False}],
                        physmuon=True,
                        physmuon_budget=True,
                    )
                    load_hybrid_muon_state(
                        opt,
                        saved,
                        load_fn=opt.load_state_dict,
                        current_config={"physmuon": True, "physmuon_budget": True},
                        resume_step=12,
                        restart_training=True,
                    )
                    self.assertEqual([g[key] for g in opt.param_groups], [True, False])

    def test_disable_budget_on_restart(self):
        model = torch.nn.Linear(2, 2, bias=False, dtype=torch.float16)
        checkpoint = _fp16_source([model.weight]).state_dict()
        opt = HybridMuonOptimizer(model.parameters())
        _load_budget_off(model, opt, checkpoint, opt.load_state_dict)
        for kwargs, enabled in (({}, True), ({"physmuon_budget": False}, False)):
            with self.subTest(options=kwargs):
                opt = HybridMuonOptimizer(model.parameters(), **kwargs)
                opt.load_state_dict(checkpoint)
                group = opt.param_groups[0]
                self.assertEqual(group["physmuon_budget"], enabled)
                self.assertTrue(group["physmuon"])
                self.assertEqual(group["physmuon_beta_slow"], 0.8125)
                self.assertEqual(group["pm_step"], 1)

    def test_two_step_single_ema_nesterov(self):
        for foreach in (False, True):
            with self.subTest(foreach=foreach):
                buffers = [torch.zeros(2), torch.zeros(2)]
                for grad, expected_m, expected_u in (
                    ([1.0, 0.0], [0.5, 0.0], [0.75, 0.0]),
                    ([0.0, 1.0], [0.25, 0.5], [0.125, 0.75]),
                ):
                    updates = _compute_muon_nesterov_updates(
                        [torch.tensor(grad) for _ in buffers], buffers, 0.5, foreach
                    )
                    for m, u in zip(buffers, updates, strict=True):
                        _assert_exact(m, torch.tensor(expected_m))
                        _assert_exact(u, torch.tensor(expected_u))

    def test_fallback_and_external_norm_range(self):
        p = torch.nn.Parameter(torch.zeros(1))
        opt = HybridMuonOptimizer([p], physmuon=True, physmuon_spike_guard=2.0)
        p.grad = torch.full_like(p, 2e19)
        opt.step()
        group = opt.param_groups[0]
        _assert_exact(group["pm_spike_norm_in"], p.grad[0].double())
        _assert_exact(group["pm_spike_ring"][0], p.grad[0].double())
        p.grad.fill_(1.0)
        large = torch.tensor(4e38, dtype=torch.float64)
        opt.step(grad_norm=large)
        _assert_exact(group["pm_spike_norm_in"], large)
        _assert_exact(group["pm_spike_ring"][1], large)
        for index, nonfinite in enumerate((math.inf, math.nan), 1):
            opt.step(grad_norm=nonfinite)
            self.assertEqual(group["pm_spike_frozen_steps"].item(), index)
            self.assertEqual(group["pm_spike_count"].item(), 2)
            _assert_exact(group["pm_spike_ring"][1], large)

    def test_fake_bucket_offsets_strides_and_fp16_subtraction(self):
        for transpose in (False, True):
            with self.subTest(transpose=transpose):
                buf = torch.full((40,), -1234.0, dtype=torch.float16)[3:35]
                view = buf[4:28].view(2, 3, 4)
                if transpose:
                    view = view.transpose(0, 1)
                view.fill_(60000.0)
                delta = torch.arange(view.numel()).reshape(view.shape) * 32
                view.sub_(delta)
                local = view.float().clone()
                p = torch.nn.Parameter(torch.zeros_like(view))
                module = torch.nn.Module()
                module.register_parameter("weight", p)
                opt = HybridMuonOptimizer(
                    [p], muon_mode="flat", physmuon=True, physmuon_budget=True
                )

                def reduce_to_mean(state, bucket):
                    # An out-of-place reducer can return a different storage offset.
                    mean = torch.full((48,), -3210.0, dtype=buf.dtype)[9:41]
                    mean[4:28].fill_(-20000.0)
                    future = torch.futures.Future()
                    future.set_result(mean)
                    return future

                hook = DDPPhysMuonBudgetHook(
                    SimpleNamespace(module=module, process_group=None),
                    opt,
                    full_param_groups=[{"params": [p]}],
                    base_hook=reduce_to_mean,
                    register=False,
                )
                bucket = SimpleNamespace(
                    buffer=lambda: buf, parameters=lambda: [p], gradients=lambda: [view]
                )
                # A fake bucket does not run AccumulateGrad. Deliver the use marker
                # through autograd, with a zero placeholder as the negative control.
                for used in (False, True):
                    hook.set_step(0)
                    if used:
                        p.sum().backward()
                    else:
                        p.grad = torch.zeros_like(p)
                    _ddp_physmuon_budget_comm_hook(hook, bucket).wait()
                    with (
                        patch.object(dist, "get_world_size", return_value=1),
                        patch.object(dist, "all_reduce"),
                    ):
                        hook.sync_to_optimizer()
                    row, col, valid = opt._pending_fluctuations[p]
                    self.assertEqual(valid.item(), used)
                    if used:
                        sq = (local + 20000.0).reshape(1, -1, 4).square()
                        _assert_exact(row, sq.mean(-1))
                        _assert_exact(col, sq.mean(-2))

    def test_unnamed_parameter_budget_hook_matches_optimizer_routing(self):
        module = torch.nn.Module()
        p = torch.nn.Parameter(torch.ones(2, 2))
        module.register_parameter("adamw_weight", p)
        opt = HybridMuonOptimizer([p], physmuon=True, physmuon_budget=True)
        hook = DDPPhysMuonBudgetHook(
            SimpleNamespace(module=module, process_group=None),
            opt,
            full_param_groups=[{"params": [p]}],
            register=False,
        )
        self.assertEqual(hook._tracked_params, [p])

        # Once set_param_names is used (even for a non-owning shard with 0 local names),
        # non-owned parameters fall back to module.<subpath> so collective slots match.
        opt.set_param_names(())
        hook_named = DDPPhysMuonBudgetHook(
            SimpleNamespace(module=module, process_group=None),
            opt,
            full_param_groups=[{"params": [p]}],
            register=False,
        )
        self.assertEqual(hook_named._tracked_params, [])

    def test_explicit_budget_opt_in_on_restart(self):
        p = torch.nn.Parameter(torch.eye(2))
        src_off = HybridMuonOptimizer(
            [p],
            physmuon=True,
            physmuon_budget=False,
            physmuon_start_step=0,
            physmuon_beta_slow=0.8125,
        )
        p.grad = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        src_off.step()
        saved_mom = src_off.state[p]["momentum_buffer"].clone()
        saved_fast = src_off.state[p]["pm_m_fast"].clone()
        saved_slow = src_off.state[p]["pm_m_slow"].clone()
        ckpt_off = copy.deepcopy(src_off.state_dict())

        # Direct constructor opt-in applies requested budget settings while keeping moments/step.
        q1 = torch.nn.Parameter(p.detach().clone())
        opt_direct = HybridMuonOptimizer(
            [q1],
            physmuon=True,
            physmuon_budget=True,
            physmuon_budget_lam=0.25,
            physmuon_budget_clamp=3.0,
            physmuon_budget_beta=0.8,
        )
        opt_direct.load_state_dict(copy.deepcopy(ckpt_off))
        g1 = opt_direct.param_groups[0]
        self.assertTrue(g1["physmuon"])
        self.assertTrue(g1["physmuon_budget"])
        self.assertEqual(g1["physmuon_beta_slow"], 0.8125)
        self.assertEqual(g1["physmuon_budget_lam"], 0.25)
        self.assertEqual(g1["physmuon_budget_clamp"], 3.0)
        self.assertEqual(g1["physmuon_budget_beta"], 0.8)
        self.assertEqual(g1["pm_step"], 1)
        _assert_exact(opt_direct.state[q1]["momentum_buffer"], saved_mom)
        _assert_exact(opt_direct.state[q1]["pm_m_fast"], saved_fast)
        _assert_exact(opt_direct.state[q1]["pm_m_slow"], saved_slow)

        # Trainer helper opt-in (even with omitted physmuon) turns budget on and applies budget hparams.
        q2 = torch.nn.Parameter(p.detach().clone())
        opt_helper = HybridMuonOptimizer([q2])
        load_hybrid_muon_state(
            opt_helper,
            copy.deepcopy(ckpt_off),
            load_fn=opt_helper.load_state_dict,
            current_config={
                "physmuon_budget": True,
                "physmuon_budget_lam": 0.25,
                "physmuon_budget_clamp": 3.0,
                "physmuon_budget_beta": 0.8,
            },
            resume_step=1,
            restart_training=True,
        )
        g2 = opt_helper.param_groups[0]
        self.assertTrue(g2["physmuon"])
        self.assertTrue(g2["physmuon_budget"])
        self.assertTrue(opt_helper.needs_grad_fluctuations)
        self.assertEqual(g2["physmuon_budget_lam"], 0.25)
        self.assertEqual(g2["physmuon_budget_clamp"], 3.0)
        self.assertEqual(g2["physmuon_budget_beta"], 0.8)
        self.assertEqual(g2["pm_step"], 1)

        # When checkpoint already had physmuon_budget=True, saved budget hparams are retained.
        src_on = HybridMuonOptimizer(
            [p],
            physmuon=True,
            physmuon_budget=True,
            physmuon_budget_lam=0.75,
            physmuon_budget_clamp=4.0,
            physmuon_budget_beta=0.9,
        )
        p.grad = torch.ones_like(p)
        src_on.step()
        ckpt_on = copy.deepcopy(src_on.state_dict())
        q3 = torch.nn.Parameter(p.detach().clone())
        opt_keep = HybridMuonOptimizer(
            [q3],
            physmuon=True,
            physmuon_budget=True,
            physmuon_budget_lam=0.25,
            physmuon_budget_clamp=2.5,
            physmuon_budget_beta=0.8,
        )
        opt_keep.load_state_dict(ckpt_on)
        g3 = opt_keep.param_groups[0]
        self.assertEqual(g3["physmuon_budget_lam"], 0.75)
        self.assertEqual(g3["physmuon_budget_clamp"], 4.0)
        self.assertEqual(g3["physmuon_budget_beta"], 0.9)

    def test_restart_json_round_trip_preserves_omitted_vs_false(self):
        from dargs.dargs import (
            ArgumentTypeError,
        )

        from deepmd.utils.argcheck import (
            normalize,
        )

        def round_trip_out_json(backend: str, **opt_overrides):
            cfg = {
                "model": {
                    "type_map": ["H"],
                    "descriptor": {"type": "se_e2_a", "sel": [2]},
                    "fitting_net": {},
                },
                "training": {
                    "numb_steps": 10,
                    "training_data": {"systems": ["water"]},
                },
                "optimizer": {"type": "HybridMuon", **opt_overrides},
            }
            norm1 = normalize(cfg, backend=backend)
            # Simulate CLI writing out.json and user restarting from out.json.
            dumped_text = json.dumps(norm1, indent=4)
            on_disk = json.loads(dumped_text)
            norm2 = normalize(copy.deepcopy(on_disk), backend=backend)
            return on_disk["optimizer"], norm2["optimizer"]

        p = torch.nn.Parameter(torch.eye(2))
        ckpt_on = HybridMuonOptimizer(
            [p], physmuon=True, physmuon_budget=True, physmuon_budget_lam=0.75
        ).state_dict()
        ckpt_off = HybridMuonOptimizer(
            [p], physmuon=False, physmuon_budget=False
        ).state_dict()

        for backend in ("pt", "pt_expt"):
            with self.subTest(backend=backend):
                # 1. Omitted switches stay genuinely absent in out.json and after re-normalization.
                disk_omit, rt_omit = round_trip_out_json(backend)
                self.assertNotIn("physmuon", disk_omit)
                self.assertNotIn("physmuon_budget", disk_omit)
                self.assertNotIn("physmuon", rt_omit)
                self.assertNotIn("physmuon_budget", rt_omit)

                fresh_kw = hybrid_muon_kwargs(rt_omit, 10, [])
                self.assertNotIn("physmuon", fresh_kw)
                self.assertNotIn("physmuon_budget", fresh_kw)
                fresh_opt = HybridMuonOptimizer([p], **fresh_kw)
                self.assertFalse(fresh_opt.param_groups[0]["physmuon"])
                self.assertFalse(fresh_opt.param_groups[0]["physmuon_budget"])

                # Restoring ckpt_on from round-tripped out.json retains (True, True, lam=0.75).
                opt_on = HybridMuonOptimizer([p], **fresh_kw)
                load_hybrid_muon_state(
                    opt_on,
                    copy.deepcopy(ckpt_on),
                    load_fn=opt_on.load_state_dict,
                    current_config=rt_omit,
                    resume_step=4,
                    restart_training=True,
                )
                self.assertTrue(opt_on.param_groups[0]["physmuon"])
                self.assertTrue(opt_on.param_groups[0]["physmuon_budget"])
                self.assertEqual(opt_on.param_groups[0]["physmuon_budget_lam"], 0.75)

                # Restoring ckpt_off from round-tripped out.json retains (False, False).
                opt_off = HybridMuonOptimizer([p], **fresh_kw)
                load_hybrid_muon_state(
                    opt_off,
                    copy.deepcopy(ckpt_off),
                    load_fn=opt_off.load_state_dict,
                    current_config=rt_omit,
                    resume_step=4,
                    restart_training=True,
                )
                self.assertFalse(opt_off.param_groups[0]["physmuon"])
                self.assertFalse(opt_off.param_groups[0]["physmuon_budget"])

                # 2. Otherwise identical input with explicit physmuon_budget=False disables budget.
                disk_bf, rt_bf = round_trip_out_json(backend, physmuon_budget=False)
                self.assertNotIn("physmuon", disk_bf)
                self.assertIs(disk_bf["physmuon_budget"], False)
                opt_bf = HybridMuonOptimizer([p], **hybrid_muon_kwargs(rt_bf, 10, []))
                load_hybrid_muon_state(
                    opt_bf,
                    copy.deepcopy(ckpt_on),
                    load_fn=opt_bf.load_state_dict,
                    current_config=rt_bf,
                    resume_step=4,
                    restart_training=True,
                )
                self.assertTrue(opt_bf.param_groups[0]["physmuon"])
                self.assertFalse(opt_bf.param_groups[0]["physmuon_budget"])

                # 3. Otherwise identical input with explicit physmuon=False disables both.
                disk_pf, rt_pf = round_trip_out_json(backend, physmuon=False)
                self.assertIs(disk_pf["physmuon"], False)
                self.assertNotIn("physmuon_budget", disk_pf)
                opt_pf = HybridMuonOptimizer([p], **hybrid_muon_kwargs(rt_pf, 10, []))
                load_hybrid_muon_state(
                    opt_pf,
                    copy.deepcopy(ckpt_on),
                    load_fn=opt_pf.load_state_dict,
                    current_config=rt_pf,
                    resume_step=4,
                    restart_training=True,
                )
                self.assertFalse(opt_pf.param_groups[0]["physmuon"])
                self.assertFalse(opt_pf.param_groups[0]["physmuon_budget"])

                # 4. Off-to-on budget opt-in across out.json round trip, plus group hparam precedence.
                _, rt_bt = round_trip_out_json(
                    backend, physmuon_budget=True, physmuon_budget_lam=0.35
                )
                q = torch.nn.Parameter(torch.eye(2))
                opt_grp = HybridMuonOptimizer(
                    [
                        {"params": [p]},
                        {"params": [q], "physmuon_budget_lam": 0.25},
                    ],
                    **hybrid_muon_kwargs(rt_bt, 10, []),
                )
                ckpt_two = HybridMuonOptimizer(
                    [{"params": [p]}, {"params": [q]}],
                    physmuon=True,
                    physmuon_budget=False,
                ).state_dict()
                load_hybrid_muon_state(
                    opt_grp,
                    ckpt_two,
                    load_fn=opt_grp.load_state_dict,
                    current_config=rt_bt,
                    resume_step=4,
                    restart_training=True,
                )
                self.assertTrue(opt_grp.param_groups[0]["physmuon"])
                self.assertTrue(opt_grp.param_groups[0]["physmuon_budget"])
                self.assertEqual(opt_grp.param_groups[0]["physmuon_budget_lam"], 0.35)
                self.assertEqual(opt_grp.param_groups[1]["physmuon_budget_lam"], 0.25)

                # 5. Explicit null in JSON is rejected rather than treated as omitted.
                with self.assertRaises(ArgumentTypeError):
                    round_trip_out_json(backend, physmuon=None)
                with self.assertRaises(ArgumentTypeError):
                    round_trip_out_json(backend, physmuon_budget=None)


if __name__ == "__main__":
    unittest.main()
