# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit, CUDA-graph, distributed, and integration tests for PhysMuonOptimizer."""

from __future__ import (
    annotations,
)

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
    HybridMuonOptimizer,
    _batched_newton_schulz_orth,
    _compute_muon_nesterov_updates,
    get_adam_route,
)
from deepmd.pt.optimizer.phys_muon import (
    PhysMuonOptimizer,
    _ddp_budget_comm_hook,
    _DDPBudgetHook,
)


def _assert_exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class TestPhysMuonOptimizer(unittest.TestCase):
    """Core numerical parity, spike guard, budget, routing, and serialization tests."""

    def setUp(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _reference_two_mode_step(
        grad: torch.Tensor,
        ref: dict[str, torch.Tensor | int],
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
        t = int(ref.get("t", 0))
        ref["t"] = t + 1
        if "momentum" not in ref:
            ref["momentum"] = torch.zeros_like(grad)
        buf = ref["momentum"]
        assert isinstance(buf, torch.Tensor)

        if not shadow:
            if t < start_step:
                buf.lerp_(grad, 1.0 - momentum)
                return torch.lerp(grad, buf, momentum)
            if "m_fast" not in ref:
                prev_buf = buf.clone()
                buf.lerp_(grad, 1.0 - momentum)
                ref["m_fast"] = buf.clone()
                ref["m_slow"] = prev_buf if spike else buf.clone()
                return torch.lerp(grad, buf, momentum)

        if "m_fast" not in ref:
            ref["m_fast"] = buf.clone()
            ref["m_slow"] = buf.clone()
        m_fast = ref["m_fast"]
        m_slow = ref["m_slow"]
        assert isinstance(m_fast, torch.Tensor)
        assert isinstance(m_slow, torch.Tensor)

        if use_gate:
            gf, mf, ms = grad.float(), m_fast.float(), m_slow.float()
            g_s = gf.abs().amax().clamp_min(1e-20)
            mf_s = mf.abs().amax().clamp_min(1e-20)
            ms_s = ms.abs().amax().clamp_min(1e-20)
            g_u_norm = (gf / g_s).norm().clamp_min(1e-20 / g_s)
            mf_u_norm = (mf / mf_s).norm().clamp_min(1e-20 / mf_s)
            ms_u_norm = (ms / ms_s).norm()
            denom = g_u_norm * mf_u_norm
            osc = (-((gf / g_s) * (mf / mf_s)).sum() / denom).clamp_min(0.0)
            drift = ((ms_s / g_s) * (ms_u_norm / g_u_norm)).clamp_max(1e30)
            if "osc" not in ref:
                ref["osc"] = osc.clone()
                ref["drift"] = drift.clone()
            else:
                assert isinstance(ref["osc"], torch.Tensor)
                assert isinstance(ref["drift"], torch.Tensor)
                ref["osc"].lerp_(osc, 1.0 - gate_beta)
                ref["drift"].lerp_(drift, 1.0 - gate_beta)

        m_fast.lerp_(grad, 1.0 - beta_fast)
        if not spike:
            m_slow.lerp_(grad, 1.0 - beta_slow)

        if t < start_step:
            buf.lerp_(grad, 1.0 - momentum)
            return torch.lerp(grad, buf, momentum)
        if use_gate:
            rho_f = (1.0 - beta_fast) / (1.0 + beta_fast)
            assert isinstance(ref["osc"], torch.Tensor)
            assert isinstance(ref["drift"], torch.Tensor)
            w: torch.Tensor | float = w_max / (
                1.0 + rho_f * ref["osc"] / ref["drift"].clamp_min(1e-20)
            )
        else:
            w = w_fast
        m_eff = (w * m_fast + (1.0 - w) * m_slow).to(dtype=buf.dtype)
        buf.copy_(m_eff)
        return torch.lerp(grad, buf, momentum)

    def test_before_start_step_matches_hybrid_muon(self) -> None:
        """Steps before start_step match stock HybridMuonOptimizer bitwise."""
        for shadow in (True, False):
            with self.subTest(shadow=shadow):
                torch.manual_seed(11)
                p_base = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
                p_pm = torch.nn.Parameter(p_base.detach().clone())

                opt_base = HybridMuonOptimizer(
                    [p_base], lr=1e-2, magma_muon=True, enable_gram=False
                )
                opt_pm = PhysMuonOptimizer(
                    [p_pm],
                    lr=1e-2,
                    magma_muon=True,
                    enable_gram=False,
                    start_step=5,
                    shadow=shadow,
                )

                n_equal_steps = 5 if shadow else 6
                for step in range(n_equal_steps):
                    torch.manual_seed(200 + step)
                    g = torch.randn_like(p_base)
                    p_base.grad = g.clone()
                    p_pm.grad = g.clone()
                    opt_base.step()
                    opt_pm.step()
                    _assert_exact(p_base, p_pm)

                torch.manual_seed(300)
                g = torch.randn_like(p_base)
                p_base.grad = g.clone()
                p_pm.grad = g.clone()
                opt_base.step()
                opt_pm.step()
                self.assertGreater((p_base - p_pm).abs().max().item(), 1e-6)

    def test_exact_math_parity_with_reference(self) -> None:
        """Modes, gate stats, and effective momentum match reference formulas."""
        configs = [
            {"use_gate": True, "w_fast": 0.3, "shadow": True, "start_step": 4},
            {"use_gate": False, "w_fast": 0.3, "shadow": True, "start_step": 4},
            {"use_gate": False, "w_fast": 0.0, "shadow": True, "start_step": 4},
            {"use_gate": True, "w_fast": 0.3, "shadow": False, "start_step": 4},
        ]
        for cfg in configs:
            with self.subTest(**cfg):
                torch.manual_seed(42)
                p = torch.nn.Parameter(torch.randn(6, 6, device=self.device))
                opt = PhysMuonOptimizer(
                    [p],
                    lr=1e-2,
                    momentum=0.95,
                    weight_decay=0.0,
                    enable_gram=False,
                    magma_muon=False,
                    start_step=cfg["start_step"],
                    beta_fast=0.90,
                    beta_slow=0.995,
                    w_fast=cfg["w_fast"],
                    gate=cfg["use_gate"],
                    w_max=0.3,
                    gate_beta=0.9,
                    shadow=cfg["shadow"],
                )
                ref: dict[str, torch.Tensor | int] = {}
                for step in range(12):
                    torch.manual_seed(500 + step)
                    g = torch.randn_like(p)
                    if step % 3 == 1:
                        g = -g
                    p.grad = g.clone()
                    opt.step()
                    self._reference_two_mode_step(
                        g.clone(),
                        ref,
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
                        st["momentum_buffer"], ref["momentum"], rtol=1e-6, atol=1e-6
                    )
                    if "m_fast" in ref:
                        torch.testing.assert_close(
                            st["pm_m_fast"], ref["m_fast"], rtol=1e-6, atol=1e-6
                        )
                        torch.testing.assert_close(
                            st["pm_m_slow"], ref["m_slow"], rtol=1e-6, atol=1e-6
                        )
                    if cfg["use_gate"] and "osc" in ref:
                        torch.testing.assert_close(
                            st["pm_osc"], ref["osc"], rtol=1e-6, atol=1e-6
                        )
                        torch.testing.assert_close(
                            st["pm_drift"], ref["drift"], rtol=1e-6, atol=1e-6
                        )

    def test_rational_gate_and_extreme_gradient_overflow_safety(self) -> None:
        """[0/1] Padé rational gate stays smooth > 0 and scale-invariant across 1e-18..1e30."""
        from deepmd.pt.optimizer.phys_muon import (
            _compute_gate_stats,
            _compute_gate_weight,
        )

        # Where a clipped linear gate collapses to 0 (rho_f * osc / drift = 2.0),
        # the [0/1] Padé rational gate yields w_max / (1 + 2.0) = w_max / 3.
        w_val = _compute_gate_weight(
            torch.tensor(1.0, device=self.device),
            torch.tensor(0.25, device=self.device),
            w_max=0.3,
            rho_f=0.5,
        )
        torch.testing.assert_close(
            w_val, torch.tensor(0.1, device=self.device), rtol=1e-6, atol=1e-6
        )

        # Exact scale invariance from 1e-18 to 1e30 (no underflow at 1e-11..1e-18, no overflow at 1e30).
        for s in (1e-18, 1e-15, 1e-11, 1.0, 1e30):
            gf = torch.full((4, 4), s, dtype=torch.float32, device=self.device)
            osc_s, drift_s = _compute_gate_stats(gf, -gf, 2.0 * gf, dim=None)
            torch.testing.assert_close(
                osc_s, torch.tensor(1.0, device=self.device), rtol=1e-5, atol=1e-5
            )
            torch.testing.assert_close(
                drift_s, torch.tensor(2.0, device=self.device), rtol=1e-5, atol=1e-5
            )

        for foreach in (False, True):
            with self.subTest(foreach=foreach):
                params = [
                    torch.nn.Parameter(torch.eye(4, device=self.device))
                    for _ in range(2)
                ]
                opt = PhysMuonOptimizer(
                    params,
                    lr=1e-3,
                    weight_decay=0.0,
                    enable_gram=False,
                    magma_muon=False,
                    start_step=0,
                    gate=True,
                    shadow=True,
                    use_foreach=foreach,
                )
                for scale in (1e30, -1e30, 1e-15, -1e-15, 1e-45, 0.0, 1.0):
                    for p in params:
                        p.grad = torch.full_like(p, scale)
                    opt.step()
                    for p in params:
                        st = opt.state[p]
                        self.assertTrue(torch.isfinite(p).all())
                        self.assertTrue(torch.isfinite(st["pm_osc"]).all())
                        self.assertTrue(torch.isfinite(st["pm_drift"]).all())

    def test_spike_guard_matches_bisect_reference_and_protects_slow_mode(self) -> None:
        """Device-resident spike guard matches bisect median and freezes m_slow."""
        torch.manual_seed(7)
        p = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
        window = 10
        spike_k = 5.0
        opt = PhysMuonOptimizer(
            [p],
            lr=1e-2,
            weight_decay=0.0,
            enable_gram=False,
            magma_muon=False,
            start_step=0,
            beta_fast=0.90,
            beta_slow=0.995,
            gate=False,
            w_fast=0.3,
            shadow=True,
            spike_guard=spike_k,
            spike_window=window,
        )

        norms = [1.0 + 0.05 * (i % 4) for i in range(12)]
        norms += [25.0, float("nan"), float("inf"), 1.1, 1.2, 50.0, 0.9, 1.0]

        ref_sorted: list[float] = []
        ref_fifo: list[float] = []
        ref_frozen = 0

        for step, norm_val in enumerate(norms):
            torch.manual_seed(700 + step)
            g = torch.randn_like(p)
            g_in = torch.full_like(p, float("nan")) if math.isnan(norm_val) else g

            ref_spike = not math.isfinite(norm_val)
            if len(ref_sorted) >= min(100, window) and not ref_spike:
                med = ref_sorted[len(ref_sorted) // 2]
                ref_spike = med > 0.0 and norm_val > spike_k * med
            if math.isfinite(norm_val):
                if len(ref_fifo) == window:
                    old = ref_fifo.pop(0)
                    del ref_sorted[bisect.bisect_left(ref_sorted, old)]
                ref_fifo.append(norm_val)
                bisect.insort(ref_sorted, norm_val)
            if ref_spike:
                ref_frozen += 1

            prev_slow = (
                opt.state[p]["pm_m_slow"].clone()
                if p in opt.state and "pm_m_slow" in opt.state[p]
                else None
            )
            p.grad = g_in.clone()
            opt.set_pre_clip_grad_norm(
                torch.tensor(norm_val, dtype=torch.float64, device=self.device)
            )
            opt.step()

            if ref_spike and prev_slow is not None:
                _assert_exact(opt.state[p]["pm_m_slow"], prev_slow)
                self.assertTrue(torch.isfinite(opt.state[p]["pm_m_slow"]).all())
            self.assertEqual(
                int(opt.param_groups[0]["pm_spike_frozen_steps"].item()), ref_frozen
            )

        self.assertEqual(ref_frozen, 4)

    def test_no_shadow_initial_slow_mode_ignores_spike_and_nan(self) -> None:
        """With shadow=False, a spike or NaN on start_step does not poison pm_m_slow."""
        for norm_val, fill_nan in ((100.0, False), (float("nan"), True)):
            with self.subTest(norm_val=norm_val, fill_nan=fill_nan):
                torch.manual_seed(13)
                p = torch.nn.Parameter(torch.randn(6, 6, device=self.device))
                opt = PhysMuonOptimizer(
                    [p],
                    lr=1e-2,
                    weight_decay=0.0,
                    enable_gram=False,
                    magma_muon=False,
                    start_step=3,
                    shadow=False,
                    spike_guard=5.0,
                    spike_window=3,
                )
                for step in range(3):
                    p.grad = torch.ones_like(p) * (step + 1)
                    opt.step(grad_norm=1.0)
                pre_switch_buf = opt.state[p]["momentum_buffer"].clone()
                p.grad = (
                    torch.full_like(p, float("nan"))
                    if fill_nan
                    else torch.full_like(p, 500.0)
                )
                opt.step(grad_norm=norm_val)
                _assert_exact(opt.state[p]["pm_m_slow"], pre_switch_buf)
                self.assertTrue(torch.isfinite(opt.state[p]["pm_m_slow"]).all())

    def test_spike_guard_records_norm_on_adam_only_step(self) -> None:
        """Spike guard still advances its ring when a step only updates Adam params."""
        torch.manual_seed(17)
        w = torch.nn.Parameter(torch.randn(6, 6, device=self.device))
        b = torch.nn.Parameter(torch.randn(6, device=self.device))
        opt = PhysMuonOptimizer(
            [w, b], lr=1e-2, start_step=0, spike_guard=5.0, spike_window=4
        )
        for _ in range(4):
            w.grad = None
            b.grad = torch.ones_like(b)
            opt.step(grad_norm=1.0)
        self.assertEqual(int(opt.param_groups[0]["pm_spike_count"].item()), 4)
        self.assertEqual(opt.param_groups[0]["pm_step"], 4)

    def test_bucketed_foreach_matches_scalar_across_dtypes(self) -> None:
        """Bucketed foreach path matches scalar path in FP32, BF16, and FP64."""
        dtypes = [torch.float32, torch.float64]
        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        for dtype in dtypes:
            for use_gate in (True, False):
                with self.subTest(dtype=dtype, use_gate=use_gate):
                    torch.manual_seed(23)
                    p1 = [
                        torch.nn.Parameter(
                            torch.randn(8, 8, device=self.device, dtype=dtype)
                        )
                        for _ in range(3)
                    ]
                    p2 = [torch.nn.Parameter(p.detach().clone()) for p in p1]
                    common = {
                        "lr": 1e-2,
                        "weight_decay": 0.0,
                        "enable_gram": False,
                        "magma_muon": False,
                        "start_step": 2,
                        "gate": use_gate,
                        "spike_guard": 10.0,
                        "spike_window": 4,
                    }
                    opt_foreach = PhysMuonOptimizer(p1, use_foreach=True, **common)
                    opt_scalar = PhysMuonOptimizer(p2, use_foreach=False, **common)
                    for step in range(8):
                        torch.manual_seed(900 + step)
                        grads = [torch.randn_like(p) for p in p1]
                        for a, b, g in zip(p1, p2, grads, strict=True):
                            a.grad = g.clone()
                            b.grad = g.clone()
                        opt_foreach.step(grad_norm=1.0)
                        opt_scalar.step(grad_norm=1.0)
                    for a, b in zip(p1, p2, strict=True):
                        _assert_exact(a, b)
                        for key in ("momentum_buffer", "pm_m_fast", "pm_m_slow"):
                            _assert_exact(
                                opt_foreach.state[a][key], opt_scalar.state[b][key]
                            )

    def test_adam_routed_parameters_untouched(self) -> None:
        """1D, bias, adam_, adamw_, and adam_patterns parameters stay on Adam/AdamW."""
        torch.manual_seed(31)
        named = [
            ("layer.weight", torch.nn.Parameter(torch.randn(8, 8, device=self.device))),
            ("layer.bias", torch.nn.Parameter(torch.randn(8, device=self.device))),
            (
                "net.adam_scale",
                torch.nn.Parameter(torch.randn(8, 8, device=self.device)),
            ),
            (
                "net.adamw_proj",
                torch.nn.Parameter(torch.randn(8, 8, device=self.device)),
            ),
            (
                "radial.embedding.w",
                torch.nn.Parameter(torch.randn(8, 8, device=self.device)),
            ),
        ]
        named_base = [(n, torch.nn.Parameter(p.detach().clone())) for n, p in named]
        opt_pm = PhysMuonOptimizer(
            [p for _, p in named],
            named_parameters=named,
            adam_patterns=("radial.embedding",),
            start_step=0,
        )
        opt_base = HybridMuonOptimizer(
            [p for _, p in named_base],
            named_parameters=named_base,
            adam_patterns=("radial.embedding",),
        )
        for step in range(5):
            torch.manual_seed(1100 + step)
            for (_, p_pm), (_, p_base) in zip(named, named_base, strict=True):
                g = torch.randn_like(p_pm)
                p_pm.grad = g.clone()
                p_base.grad = g.clone()
            opt_pm.step()
            opt_base.step()

        # Muon parameter diverges; every Adam/AdamW-routed parameter matches bitwise.
        self.assertGreater((named[0][1] - named_base[0][1]).abs().max().item(), 1e-6)
        for (_, p_pm), (_, p_base) in zip(named[1:], named_base[1:], strict=True):
            _assert_exact(p_pm, p_base)
            self.assertNotIn("pm_m_fast", opt_pm.state[p_pm])

    def test_zero_gradient_step0_stays_finite(self) -> None:
        """Zero gradients with zero initial modes must not underflow osc denom to NaN."""
        for use_foreach in (True, False):
            with self.subTest(use_foreach=use_foreach):
                p1 = torch.nn.Parameter(torch.eye(4, device=self.device))
                p2 = torch.nn.Parameter(torch.eye(4, device=self.device))
                opt = PhysMuonOptimizer(
                    [p1, p2], lr=1e-3, start_step=0, gate=True, use_foreach=use_foreach
                )
                p1.grad = torch.zeros_like(p1)
                p2.grad = torch.zeros_like(p2)
                opt.step()
                for p in (p1, p2):
                    self.assertTrue(torch.isfinite(p).all())
                    self.assertTrue(torch.isfinite(opt.state[p]["pm_osc"]).all())

    def test_invalid_hyperparams_raise(self) -> None:
        p = torch.nn.Parameter(torch.randn(4, 4, device=self.device))
        bad_cases = [
            {"start_step": -1},
            {"beta_fast": -0.1},
            {"beta_fast": 1.0},
            {"beta_slow": 1.0},
            {"gate_beta": 1.0},
            {"w_fast": -0.1},
            {"w_fast": 1.1},
            {"w_max": 1.5},
            {"budget_lam": -0.1},
            {"budget_clamp": 0.5},
            {"budget_beta": 1.0},
            {"spike_guard": -1.0},
            {"spike_window": 0},
        ]
        for kwargs in bad_cases:
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                PhysMuonOptimizer([p], **kwargs)

    def test_hybrid_muon_checkpoint_migrates_into_physmuon(self) -> None:
        """Loading a HybridMuon checkpoint into PhysMuon seeds modes from momentum_buffer."""
        torch.manual_seed(55)
        p_hm = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
        b_hm = torch.nn.Parameter(torch.randn(8, device=self.device))
        opt_hm = HybridMuonOptimizer([p_hm, b_hm], lr=1e-2)
        for step in range(3):
            torch.manual_seed(1300 + step)
            p_hm.grad = torch.randn_like(p_hm)
            b_hm.grad = torch.randn_like(b_hm)
            opt_hm.step()

        saved_mom = opt_hm.state[p_hm]["momentum_buffer"].clone()
        ckpt = copy.deepcopy(opt_hm.state_dict())

        p_pm = torch.nn.Parameter(p_hm.detach().clone())
        b_pm = torch.nn.Parameter(b_hm.detach().clone())
        opt_pm = PhysMuonOptimizer(
            [p_pm, b_pm],
            lr=1e-2,
            start_step=3,
            beta_slow=0.98,
            budget=True,
            budget_lam=0.25,
        )
        opt_pm.load_checkpoint_state(
            ckpt,
            load_fn=opt_pm.load_state_dict,
            resume_step=3,
            restart_training=True,
        )
        g = opt_pm.param_groups[0]
        self.assertEqual(g["pm_step"], 3)
        self.assertEqual(g["start_step"], 3)
        self.assertEqual(g["beta_slow"], 0.98)
        self.assertTrue(g["budget"])
        self.assertEqual(g["budget_lam"], 0.25)
        _assert_exact(opt_pm.state[p_pm]["momentum_buffer"], saved_mom)

        # First step seeds pm_m_fast / pm_m_slow from restored momentum_buffer.
        p_pm.grad = torch.ones_like(p_pm)
        b_pm.grad = torch.ones_like(b_pm)
        opt_pm.step()
        self.assertEqual(g["pm_step"], 4)
        self.assertIn("pm_m_fast", opt_pm.state[p_pm])
        self.assertIn("pm_m_slow", opt_pm.state[p_pm])

    def test_state_dict_roundtrip_across_switch_and_spike_guard(self) -> None:
        """Resuming a PhysMuon checkpoint matches uninterrupted training bitwise."""
        torch.manual_seed(61)
        p_full = torch.nn.Parameter(torch.randn(8, 8, device=self.device))
        p_res = torch.nn.Parameter(p_full.detach().clone())
        opts = {
            "lr": 1e-2,
            "start_step": 4,
            "spike_guard": 5.0,
            "spike_window": 4,
            "enable_gram": False,
        }
        opt_full = PhysMuonOptimizer([p_full], **opts)
        opt_res = PhysMuonOptimizer([p_res], **opts)

        for step in range(10):
            torch.manual_seed(1500 + step)
            g = torch.randn_like(p_full)
            gn = 50.0 if step == 6 else 1.0
            p_full.grad = g.clone()
            opt_full.step(grad_norm=gn)
            if step == 5:
                saved = copy.deepcopy(opt_res.state_dict())
                p_res = torch.nn.Parameter(p_res.detach().clone())
                opt_res = PhysMuonOptimizer([p_res], **opts)
                opt_res.load_state_dict(saved)
            p_res.grad = g.clone()
            opt_res.step(grad_norm=gn)

        _assert_exact(p_full, p_res)
        self.assertEqual(
            opt_full.param_groups[0]["pm_step"], opt_res.param_groups[0]["pm_step"]
        )
        _assert_exact(
            opt_full.param_groups[0]["pm_spike_ring"],
            opt_res.param_groups[0]["pm_spike_ring"],
        )

    def test_budget_exact_math_parity_gram_and_square(self) -> None:
        """Output budget pre/post scaling preserves Frobenius norm on Gram and square NS."""
        for enable_gram, shape in ((True, (6, 10)), (False, (8, 8))):
            with self.subTest(enable_gram=enable_gram, shape=shape):
                torch.manual_seed(77)
                p = torch.nn.Parameter(torch.randn(*shape, device=self.device))
                p0 = p.detach().clone()
                opt = PhysMuonOptimizer(
                    [p],
                    lr=1e-2,
                    momentum=0.95,
                    weight_decay=0.0,
                    lr_adjust=0.0,
                    lr_adjust_coeff=0.18,
                    enable_gram=enable_gram,
                    flash_muon=False,
                    magma_muon=False,
                    start_step=0,
                    gate=False,
                    w_fast=0.3,
                    budget=True,
                    budget_lam=0.5,
                    budget_clamp=2.0,
                    budget_beta=0.0,
                )
                g = torch.randn(*shape, device=self.device)
                row_var = torch.linspace(1.0, 4.0, shape[0], device=self.device).view(
                    1, shape[0]
                )
                col_var = torch.linspace(2.0, 5.0, shape[1], device=self.device).view(
                    1, shape[1]
                )
                p.grad = g.clone()
                opt.observe_grad_fluctuations({p: (row_var, col_var)})
                opt.step()

                # Independent reference calculation.
                mf = (1.0 - 0.90) * g
                ms = (1.0 - 0.995) * g
                m_eff = 0.3 * mf + 0.7 * ms
                u = torch.lerp(g, m_eff, 0.95)
                bi = ((row_var / row_var.mean()).pow(0.5).clamp(0.5, 2.0)).rsqrt()
                ai = ((col_var / col_var.mean()).pow(0.5).clamp(0.5, 2.0)).rsqrt()
                u_pre = (u.float().unsqueeze(0) * bi[:, :, None] * ai[:, None, :]).to(
                    u.dtype
                )
                orth = _batched_newton_schulz_orth(u_pre)
                d = orth.float() * bi[:, :, None] * ai[:, None, :]
                post = (
                    d
                    * (
                        orth.float().norm(dim=(-2, -1), keepdim=True)
                        / (d.norm(dim=(-2, -1), keepdim=True) + 1e-12)
                    )
                ).to(orth.dtype)
                scale = 0.18 * math.sqrt(float(max(shape)))
                expected_p = p0 - 1e-2 * (post.squeeze(0) * scale)
                torch.testing.assert_close(p, expected_p, rtol=1e-3, atol=1e-3)

    def test_budget_spike_nan_immunity_and_roundtrip(self) -> None:
        """Spike and NaN steps leave budget EMAs unchanged; state_dict round-trips."""
        torch.manual_seed(83)
        p = torch.nn.Parameter(torch.randn(6, 8, device=self.device))
        opt = PhysMuonOptimizer(
            [p],
            lr=1e-2,
            start_step=0,
            budget=True,
            budget_beta=0.9,
            spike_guard=5.0,
            spike_window=3,
        )
        rv = torch.full((1, 6), 2.0, device=self.device)
        cv = torch.full((1, 8), 3.0, device=self.device)
        for _ in range(3):
            p.grad = torch.ones_like(p)
            opt.observe_grad_fluctuations({p: (rv, cv)})
            opt.step(grad_norm=1.0)
        saved_r = opt.state[p]["pm_budget_row"].clone()
        saved_c = opt.state[p]["pm_budget_col"].clone()

        # Spike step and NaN observation step must leave budget EMAs untouched.
        p.grad = torch.ones_like(p)
        opt.observe_grad_fluctuations({p: (rv * 100.0, cv * 100.0)})
        opt.step(grad_norm=50.0)
        _assert_exact(opt.state[p]["pm_budget_row"], saved_r)
        _assert_exact(opt.state[p]["pm_budget_col"], saved_c)

        p.grad = torch.ones_like(p)
        opt.observe_grad_fluctuations(
            {p: (torch.full_like(rv, float("nan")), cv * 10.0)}
        )
        opt.step(grad_norm=1.0)
        _assert_exact(opt.state[p]["pm_budget_row"], saved_r)
        _assert_exact(opt.state[p]["pm_budget_col"], saved_c)

        # Round-trip preserves budget EMAs.
        ckpt = copy.deepcopy(opt.state_dict())
        q = torch.nn.Parameter(p.detach().clone())
        opt2 = PhysMuonOptimizer(
            [q], lr=1e-2, start_step=0, budget=True, budget_beta=0.9
        )
        opt2.load_state_dict(ckpt)
        _assert_exact(opt2.state[q]["pm_budget_row"], saved_r)
        _assert_exact(opt2.state[q]["pm_budget_col"], saved_c)

    def test_compute_global_grad_norm_readonly_and_overflow_safe(self) -> None:
        """compute_global_grad_norm does not mutate grads and avoids float32 overflow."""
        p = torch.nn.Parameter(torch.zeros(4, device=self.device))
        p.grad = torch.full((4,), 2e19, device=self.device)
        orig = p.grad.clone()
        norm = PhysMuonOptimizer.compute_global_grad_norm([p])
        _assert_exact(p.grad, orig)
        torch.testing.assert_close(
            norm,
            torch.tensor(4e19, dtype=torch.float64, device=self.device),
            rtol=1e-6,
            atol=0.0,
        )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for graph tests")
class TestPhysMuonCudaGraph(unittest.TestCase):
    """Whole-step CUDA graph parity and zero-recapture verification."""

    def _run_parity(self, *, shadow: bool, budget: bool) -> None:
        torch.manual_seed(99)
        p_graph = [
            torch.nn.Parameter(torch.randn(16, 8, device="cuda")),
            torch.nn.Parameter(torch.randn(8, 8, device="cuda")),
            torch.nn.Parameter(torch.randn(8, device="cuda")),
        ]
        p_eager = [torch.nn.Parameter(p.detach().clone()) for p in p_graph]
        kwargs = {
            "lr": 1e-2,
            "start_step": 4,
            "shadow": shadow,
            "budget": budget,
            "spike_guard": 10.0,
            "spike_window": 3,
        }
        opt_graph = PhysMuonOptimizer(p_graph, **kwargs)
        opt_eager = PhysMuonOptimizer(p_eager, **kwargs)
        opt_eager._graph_enabled = False

        capture_count = 0
        orig_capture = opt_graph._capture_cuda_graph

        def counting_capture(*args, **kw):
            nonlocal capture_count
            capture_count += 1
            return orig_capture(*args, **kw)

        opt_graph._capture_cuda_graph = counting_capture  # type: ignore[method-assign]

        for step in range(9):
            torch.manual_seed(1700 + step)
            grads = [torch.randn_like(p) for p in p_graph]
            for pg, pe, g in zip(p_graph, p_eager, grads, strict=True):
                pg.grad = g.clone()
                pe.grad = g.clone()
            if budget:
                obs_g = {
                    p_graph[0]: (
                        torch.full((1, 16), 1.0 + step, device="cuda"),
                        torch.full((1, 8), 2.0 + step, device="cuda"),
                    ),
                    p_graph[1]: (
                        torch.full((1, 8), 1.5 + step, device="cuda"),
                        torch.full((1, 8), 2.5 + step, device="cuda"),
                    ),
                }
                obs_e = {
                    p_eager[0]: obs_g[p_graph[0]],
                    p_eager[1]: obs_g[p_graph[1]],
                }
                opt_graph.observe_grad_fluctuations(obs_g)
                opt_eager.observe_grad_fluctuations(obs_e)
            gn = 50.0 if step == 6 else 1.0
            opt_graph.step(grad_norm=gn)
            opt_eager.step(grad_norm=gn)

        for pg, pe in zip(p_graph, p_eager, strict=True):
            _assert_exact(pg, pe)
        if shadow:
            self.assertEqual(capture_count, 1)
            self.assertEqual(len(opt_graph._graphs), 1)
        else:
            self.assertEqual(len(opt_graph._graphs), 1)

    def test_shadow_graph_matches_eager_without_recapture(self) -> None:
        self._run_parity(shadow=True, budget=False)

    def test_no_shadow_graph_matches_eager(self) -> None:
        self._run_parity(shadow=False, budget=False)

    def test_budget_graph_matches_eager_without_recapture(self) -> None:
        self._run_parity(shadow=True, budget=True)


# ---------------------------------------------------------------------------
# Distributed (Gloo / 2-GPU NCCL: ZeRO-1, MoE ElementRowReduction, FP16, FSDP2)
# ---------------------------------------------------------------------------


def _ddp(
    module: torch.nn.Module, rank: int, *, find_unused_parameters: bool = False
) -> DDP:
    dev = next(module.parameters()).device
    return DDP(
        module,
        device_ids=[rank] if dev.type == "cuda" else None,
        find_unused_parameters=find_unused_parameters,
    )


def _zero_unused_budget(rank: int) -> None:
    from torch.distributed.optim import (
        ZeroRedundancyOptimizer,
    )

    class TwoMat(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = torch.nn.Parameter(torch.eye(4, 3))
            self.w2 = torch.nn.Parameter(torch.eye(4, 3))

        def forward(
            self,
            scale_a: torch.Tensor | None,
            scale_b: torch.Tensor | None,
        ) -> torch.Tensor:
            out = torch.zeros((), device=self.w1.device, dtype=self.w1.dtype)
            if scale_a is not None:
                out = out + (self.w1 * scale_a).sum()
            if scale_b is not None:
                out = out + (self.w2 * scale_b).sum()
            return out

    dev = torch.get_default_device()
    channel = torch.arange(1, 13, dtype=torch.float32, device=dev).reshape(4, 3)
    m = _ddp(TwoMat().to(dev), rank, find_unused_parameters=True)
    ref_m = _ddp(TwoMat().to(dev), rank, find_unused_parameters=True)
    with torch.no_grad():
        ref_m.module.w1.copy_(m.module.w1)
        ref_m.module.w2.copy_(m.module.w2)

    pm_kwargs = {
        "lr": 1e-2,
        "shadow": False,
        "start_step": 1,
        "budget": True,
        "budget_beta": 0.95,
        "enable_gram": False,
        "magma_muon": False,
        "use_foreach": False,
    }
    opt = ZeroRedundancyOptimizer(
        m.parameters(), optimizer_class=PhysMuonOptimizer, **pm_kwargs
    )
    ref_opt = ZeroRedundancyOptimizer(
        ref_m.parameters(), optimizer_class=PhysMuonOptimizer, **pm_kwargs
    )
    opt.optim.attach_trainer(m, outer_optimizer=opt)
    ref_opt.optim.attach_trainer(ref_m, outer_optimizer=ref_opt)
    assert opt.optim._budget_hook is not None and ref_opt.optim._budget_hook is not None

    a, b = m.module.w1, m.module.w2
    ref_a, ref_b = ref_m.module.w1, ref_m.module.w2
    owned = opt.optim.param_groups[0]["params"]

    # Step 0 (before start_step): only `a` used on both ranks -> `b` shard is empty.
    # Step 1 (switch step): only `a` used on both ranks (grads x and 3x).
    # Step 2 (split use): rank 0 uses `a` (grad x), rank 1 uses `b` (grad 3x).
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        ref_opt.zero_grad(set_to_none=True)
        scale = channel * float(1 + 2 * rank)
        if step < 2:
            m(scale, None).backward()
            ref_m(scale, None).backward()
        else:
            m(scale if rank == 0 else None, scale if rank == 1 else None).backward()
            # Explicit zero-padded reference where both ranks touch both parameters via DDP.
            ref_m(
                scale if rank == 0 else torch.zeros_like(scale),
                scale if rank == 1 else torch.zeros_like(scale),
            ).backward()

        opt.step()
        ref_opt.step()

        for group in opt.param_groups + opt.optim.param_groups:
            assert group["pm_step"] == step + 1
        _assert_exact(a, ref_a)
        _assert_exact(b, ref_b)
        if owned[0] is a and step >= 1:
            squared = channel.square().reshape(1, 4, 3)
            st = opt.optim.state[a]
            ref_st = ref_opt.optim.state[ref_a]
            assert st["pm_budget_init"].item() == 1.0
            if step == 1:
                _assert_exact(st["pm_budget_row"], squared.mean(-1))
                _assert_exact(st["pm_budget_col"], squared.mean(-2))
            elif step == 2:
                expected_a = 0.9625 * squared
                torch.testing.assert_close(
                    st["pm_budget_row"], expected_a.mean(-1), rtol=1e-6, atol=1e-6
                )
                torch.testing.assert_close(
                    st["pm_budget_col"], expected_a.mean(-2), rtol=1e-6, atol=1e-6
                )
            for key in ("pm_budget_row", "pm_budget_col", "pm_budget_init"):
                _assert_exact(st[key], ref_st[key])
        if owned[0] is b:
            if step < 2:
                assert "pm_budget_row" not in opt.optim.state.get(b, {})
            else:
                st = opt.optim.state[b]
                ref_st = ref_opt.optim.state[ref_b]
                assert st["pm_budget_init"].item() == 1.0
                expected_b = 2.25 * channel.square().reshape(1, 4, 3)
                torch.testing.assert_close(
                    st["pm_budget_row"], expected_b.mean(-1), rtol=1e-6, atol=1e-6
                )
                torch.testing.assert_close(
                    st["pm_budget_col"], expected_b.mean(-2), rtol=1e-6, atol=1e-6
                )
                for key in ("pm_budget_row", "pm_budget_col", "pm_budget_init"):
                    _assert_exact(st[key], ref_st[key])


class _ElementMoE(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from deepmd.pt_expt.utils.network import (
            ExpertLayer,
        )

        self.layer = ExpertLayer(2, 2, bias=False, n_elements=3)

    def forward(
        self, inputs: torch.Tensor, element_types: torch.Tensor, gradient: torch.Tensor
    ) -> torch.Tensor:
        from deepmd.dpmodel.utils.expert_linear import (
            ChunkWeights,
        )

        weights = ChunkWeights(
            self.layer.element_weight.index_select(0, element_types), None, 2
        )
        return (self.layer(inputs, weights) * gradient.reshape(-1, 2)).sum()


def _element_budget(rank: int) -> None:
    from deepmd.pt_expt.train.element_rows import (
        ElementRowReduction,
    )

    ddp = _ddp(
        _ElementMoE().to(torch.get_default_device()),
        rank,
        find_unused_parameters=True,
    )
    p = ddp.module.layer.element_weight
    opt = PhysMuonOptimizer(
        ddp.parameters(),
        named_parameters=ddp.named_parameters(),
        budget=True,
        shadow=False,
        start_step=1,
        budget_beta=0.0,
    )
    assert get_adam_route("element_weight") == "muon"
    rows = ElementRowReduction([([p], [1, 2, 3])], p.device)
    opt.attach_trainer(ddp, base_comm_hook=rows.hook)
    assert opt._budget_hook is not None
    for step in range(3):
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
        opt.step()
        st = opt.state[p]
        assert "pm_budget_row" in st
        assert st["pm_budget_init"].item() == float(step > 0)
        if step:
            variance = dense.float().var(0, unbiased=False)
            _assert_exact(st["pm_budget_row"], variance.mean(-1).clamp_min(1e-30))
            _assert_exact(st["pm_budget_col"], variance.mean(-2).clamp_min(1e-30))


def _fp16_source(params: list[torch.nn.Parameter], *, zero: bool = False):
    from torch.distributed.optim import (
        ZeroRedundancyOptimizer,
    )

    options = {
        "budget": True,
        "beta_slow": 0.8125,
        "start_step": 0,
        "use_foreach": False,
    }
    if zero:
        opt = ZeroRedundancyOptimizer(
            params, optimizer_class=PhysMuonOptimizer, **options
        )
    else:
        opt = PhysMuonOptimizer(params, **options)
    for p in params:
        p.grad = torch.eye(2, dtype=p.dtype) if p.ndim == 2 else torch.ones_like(p)
    target = getattr(opt, "optim", opt)
    heat = torch.tensor([[1e-12, 9e-12]], dtype=torch.float32, device=params[0].device)
    target.observe_grad_fluctuations(
        {p: (heat, heat.flip(-1)) for p in params if p.ndim == 2}
    )
    opt.step()
    for state in target.state.values():
        if "pm_drift" in state:
            state["pm_drift"].fill_(1e5)
            state["pm_osc"].fill_(0.12345678)
    return opt


def _check_fp16_resume(*, zero: bool) -> None:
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
            restored_params,
            optimizer_class=PhysMuonOptimizer,
            budget=True,
            use_foreach=False,
        )
        resumed.optim.load_checkpoint_state(
            saved[0],
            outer_optimizer=resumed,
            load_fn=resumed.load_state_dict,
            restart_training=True,
            resume_step=9,
        )
    else:
        resumed = PhysMuonOptimizer(restored_params, budget=True, use_foreach=False)
        resumed.load_state_dict(copy.deepcopy(source.state_dict()))

    src_target = getattr(source, "optim", source)
    res_target = getattr(resumed, "optim", resumed)
    for src_p, res_p in zip(params, restored_params, strict=True):
        if res_p in res_target.state and "pm_budget_row" in res_target.state[res_p]:
            _assert_exact(
                res_target.state[res_p]["pm_budget_row"],
                src_target.state[src_p]["pm_budget_row"],
            )
            _assert_exact(
                res_target.state[res_p]["pm_drift"],
                src_target.state[src_p]["pm_drift"],
            )
        if res_p in res_target.state and "exp_avg" in res_target.state[res_p]:
            assert res_target.state[res_p]["exp_avg"].dtype == torch.float32
            assert res_target.state[res_p]["exp_avg_sq"].dtype == torch.float32

    # First post-resume step must match uninterrupted training bitwise.
    for p_s, p_r in zip(params, restored_params, strict=True):
        g = torch.eye(2, dtype=p_s.dtype) if p_s.ndim == 2 else torch.ones_like(p_s)
        p_s.grad = g.clone()
        p_r.grad = g.clone()
    source.step()
    resumed.step()
    for p_s, p_r in zip(params, restored_params, strict=True):
        _assert_exact(p_r, p_s)


def _zero_fp16_resume(rank: int) -> None:
    del rank
    _check_fp16_resume(zero=True)


def _fsdp_budget_off(rank: int) -> None:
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

    opt = PhysMuonOptimizer(model.parameters(), use_foreach=False, budget=False)
    opt.set_param_names(model.named_parameters())

    def load_fn(state: dict) -> None:
        set_optimizer_state_dict(
            model,
            opt,
            optim_state_dict=state,
            options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
        )

    opt.attach_trainer(
        model,
        state_dict=checkpoint,
        load_fn=load_fn,
        resume_step=9,
        restart_training=True,
    )
    group = opt.param_groups[0]
    assert not group["budget"]
    assert group["beta_slow"] == 0.8125
    assert group["pm_step"] == 1
    assert opt._budget_hook is None
    for p, before in zip(model.parameters(), original, strict=True):
        _assert_exact(p.full_tensor(), before)
    moments = opt.state[model.weight]
    assert (
        moments["pm_m_fast"].to_local().data_ptr()
        != moments["pm_m_slow"].to_local().data_ptr()
    )
    _assert_exact(moments["pm_budget_row"], torch.tensor([[1e-12, 9e-12]]))
    assert moments["pm_drift"].full_tensor().item() == 1e5
    for key in ("exp_avg", "exp_avg_sq"):
        assert opt.state[model.bias][key].dtype == torch.float32


def _fsdp_empty_checkpoint(rank: int) -> None:
    from torch.distributed.device_mesh import (
        init_device_mesh,
    )
    from torch.distributed.fsdp import (
        fully_shard,
    )

    model = torch.nn.Linear(2, 2, bias=False)
    checkpoint = (
        PhysMuonOptimizer(model.parameters(), lr=0.123).state_dict()
        if rank == 0
        else {}
    )
    model = fully_shard(model, mesh=init_device_mesh("cpu", (2,)))
    opt = PhysMuonOptimizer(model.parameters(), use_foreach=False)
    before = model.weight.full_tensor().detach().clone()
    loader = Mock(side_effect=AssertionError("DCP should not distribute empty moments"))
    opt.load_checkpoint_state(
        checkpoint,
        load_fn=loader,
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


def _fsdp_fallback_norm(rank: int) -> None:
    from torch.distributed.device_mesh import (
        init_device_mesh,
    )
    from torch.distributed.fsdp import (
        fully_shard,
    )

    mesh = init_device_mesh("cpu", (2,))
    model = fully_shard(
        torch.nn.Sequential(
            torch.nn.Linear(2, 4, bias=True),
            torch.nn.Linear(4, 4, bias=False),
        ),
        mesh=mesh,
    )
    opt = PhysMuonOptimizer(model.parameters(), spike_guard=2.0, use_foreach=False)
    opt.attach_trainer(model)
    inputs = torch.tensor([1.0, 2.0])
    outputs = torch.tensor([1.0, 2.0, 3.0, 4.0])
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        (model(inputs) * outputs * (1 + 2 * rank) * (1 + step)).sum().backward()
        full_grads = [
            p.grad.full_tensor().double().reshape(-1)
            for p in model.parameters()
            if p.grad is not None
        ]
        expected = torch.linalg.vector_norm(torch.cat(full_grads))
        real_all_reduce = dist.all_reduce
        reduce_calls = 0

        def counting_all_reduce(*args, **kwargs):
            nonlocal reduce_calls
            reduce_calls += 1
            return real_all_reduce(*args, **kwargs)

        with patch.object(dist, "all_reduce", side_effect=counting_all_reduce):
            fused = PhysMuonOptimizer.compute_global_grad_norm(model.parameters())
        assert reduce_calls == 2, f"expected 2 fused collectives, got {reduce_calls}"
        torch.testing.assert_close(fused, expected)
        opt.step()
        group = opt.param_groups[0]
        torch.testing.assert_close(group["pm_spike_norm_in"], expected)
        torch.testing.assert_close(group["pm_spike_ring"][step], expected)


def _distributed_worker(rank: int, rendezvous: str, scenario) -> None:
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
    def _spawn(self, scenario) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = (Path(tmp) / "store").as_uri()
            torch.multiprocessing.spawn(
                _distributed_worker, (rendezvous, scenario), nprocs=2
            )

    def test_zero_empty_owner_and_partial_observation(self) -> None:
        self._spawn(_zero_unused_budget)

    def test_element_rows_and_budget_share_ddp_hook(self) -> None:
        self._spawn(_element_budget)

    def test_zero_fp16_checkpoint_precision(self) -> None:
        self._spawn(_zero_fp16_resume)

    def test_fsdp2_restart_with_budget_disabled(self) -> None:
        self._spawn(_fsdp_budget_off)

    def test_fsdp2_empty_checkpoint(self) -> None:
        self._spawn(_fsdp_empty_checkpoint)

    def test_fsdp2_direct_and_controller_fallback_norm(self) -> None:
        self._spawn(_fsdp_fallback_norm)


def _cuda_distributed_worker(rank: int, port: int, scenario) -> None:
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
    def _spawn_cuda(self, scenario) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        torch.multiprocessing.spawn(
            _cuda_distributed_worker, (port, scenario), nprocs=2
        )

    def test_cuda_zero_empty_owner_and_partial_observation(self) -> None:
        self._spawn_cuda(_zero_unused_budget)

    def test_cuda_element_rows_and_budget_share_ddp_hook(self) -> None:
        self._spawn_cuda(_element_budget)

    def test_cuda_zero_fp16_checkpoint_precision(self) -> None:
        self._spawn_cuda(_zero_fp16_resume)


class TestPhysMuonIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(torch.set_default_device, torch.get_default_device())
        torch.set_default_device("cpu")

    def test_trainer_switch_step(self) -> None:
        from deepmd.dpmodel.utils.learning_rate import (
            make_learning_rate_schedule,
        )

        def start(**config: object) -> int:
            return PhysMuonOptimizer.kwargs_from_config(
                config, num_steps=80, adam_patterns=["embedding"]
            )["start_step"]

        self.assertEqual(start(), 16)
        self.assertEqual(start(start_ratio=0.3125), 25)
        self.assertEqual(start(start_step=0, start_ratio=2), 0)
        for ratio in (-0.1, 1.1, float("nan")):
            with self.subTest(ratio=ratio), self.assertRaisesRegex(ValueError, "ratio"):
                start(start_ratio=ratio)
        with self.assertRaisesRegex(ValueError, "start_step"):
            start(start_step=-1)
        for bad_lr in (0.0, -1e-4, float("nan"), float("inf")):
            with (
                self.subTest(start_lr=bad_lr),
                self.assertRaisesRegex(ValueError, "start_lr"),
            ):
                start(start_lr=bad_lr)

        # WSD 2M example (4.5e-4 -> 1e-6, decay_phase_ratio=0.65): delayed until lr <= 7e-5.
        wsd_lr = make_learning_rate_schedule(
            {
                "type": "wsd",
                "start_lr": 4.5e-4,
                "stop_lr": 1e-6,
                "warmup_ratio": 0.003,
                "warmup_start_factor": 0.2,
                "decay_phase_ratio": 0.65,
                "decay_type": "cosine",
            },
            2_000_000,
        )
        wsd_step = PhysMuonOptimizer.kwargs_from_config(
            {}, num_steps=2_000_000, lr_schedule=wsd_lr
        )["start_step"]
        self.assertGreater(wsd_step, 1_600_000)
        self.assertLessEqual(wsd_lr.value(wsd_step), 7e-5)
        self.assertGreater(wsd_lr.value(wsd_step - 1), 7e-5)

        # Low-LR Stage-2 schedule (5e-5 -> 1e-6): switches immediately at start_ratio=0.2.
        low_lr = make_learning_rate_schedule(
            {"type": "cosine", "start_lr": 5e-5, "stop_lr": 1e-6},
            1000,
        )
        self.assertEqual(
            PhysMuonOptimizer.kwargs_from_config(
                {}, num_steps=1000, lr_schedule=low_lr
            )["start_step"],
            200,
        )

        # Schedule that never drops <= start_lr warns and keeps single-EMA (num_steps),
        # unless start_lr=None disables the LR gate or start_step is set explicitly.
        high_lr = make_learning_rate_schedule(
            {"type": "cosine", "start_lr": 5e-4, "stop_lr": 1e-4},
            1000,
        )
        with self.assertLogs("deepmd.dpmodel.train.schedule", level="WARNING") as cm:
            never_step = PhysMuonOptimizer.kwargs_from_config(
                {}, num_steps=1000, lr_schedule=high_lr
            )["start_step"]
        self.assertEqual(never_step, 1000)
        self.assertTrue(any("start_lr" in msg for msg in cm.output))
        self.assertEqual(
            PhysMuonOptimizer.kwargs_from_config(
                {"start_lr": None}, num_steps=1000, lr_schedule=high_lr
            )["start_step"],
            200,
        )

    def test_hook_selection(self) -> None:
        wrapper = Mock(spec=DDP)
        wrapper.process_group = object()
        wrapper.module = torch.nn.Linear(2, 2, bias=False)
        wrapper.named_parameters = wrapper.module.named_parameters
        p = wrapper.module.weight
        hm = HybridMuonOptimizer([p])
        hm.attach_trainer(wrapper)
        wrapper.register_comm_hook.assert_not_called()

        pm_off = PhysMuonOptimizer([p], budget=False)
        pm_off.attach_trainer(wrapper)
        wrapper.register_comm_hook.assert_not_called()
        self.assertIsNone(pm_off._budget_hook)

        element_hook = Mock()
        hm.attach_trainer(wrapper, base_comm_hook=element_hook)
        wrapper.register_comm_hook.assert_called_once_with(None, element_hook)

        opt = PhysMuonOptimizer([p], budget=True)
        with (
            patch.object(dist, "is_initialized", return_value=False),
            patch.object(dist, "get_world_size") as size,
        ):
            with self.assertRaisesRegex(ValueError, "DistributedDataParallel"):
                opt.attach_trainer(wrapper)
            size.assert_not_called()
        with (
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(dist, "get_world_size", return_value=2),
        ):
            for base in (None, element_hook):
                wrapper.register_comm_hook.reset_mock()
                opt.attach_trainer(wrapper, base_comm_hook=base)
                self.assertIsNotNone(opt._budget_hook)
                wrapper.register_comm_hook.assert_called_once_with(
                    state=opt._budget_hook, hook=_ddp_budget_comm_hook
                )
                if base is not None:
                    self.assertIs(opt._budget_hook.base_hook, base)

    def test_committed_step_across_skipped_attempt(self) -> None:
        model = torch.nn.Linear(2, 2, bias=False)
        opt = PhysMuonOptimizer(model.parameters())
        opt.param_groups[0]["pm_step"] = 12
        opt.attach_trainer(model)
        hook = Mock()
        opt._budget_hook = hook
        # Forward + aborted attempt (no step): next training forward reuses step 12.
        model(torch.ones(1, 2))
        hook.set_step.assert_called_with(12)
        opt.set_pre_clip_grad_norm(99.0)
        model(torch.ones(1, 2)).sum().backward()
        self.assertIsNone(opt._pending_grad_norm)
        hook.set_step.assert_called_with(12)
        self.assertEqual(opt.param_groups[0]["pm_step"], 12)
        opt.step()
        self.assertEqual(opt._committed_step, 13)
        self.assertEqual(opt.param_groups[0]["pm_step"], 13)
        hook.set_step.assert_called_with(13)

    def test_direct_fp16_checkpoint_precision(self) -> None:
        _check_fp16_resume(zero=False)

    def test_fp16_legacy_adam_clocks(self) -> None:
        p = torch.nn.Parameter(torch.ones(2, dtype=torch.float16))
        source = HybridMuonOptimizer([p])
        p.grad = torch.ones_like(p)
        source.step()
        saved = source.state_dict()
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

    def test_budget_toggles_and_group_hparams_on_restart(self) -> None:
        p = torch.nn.Parameter(torch.eye(2))
        src_off = PhysMuonOptimizer([p], budget=False, start_step=0, beta_slow=0.8125)
        p.grad = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        src_off.step()
        saved_mom = src_off.state[p]["momentum_buffer"].clone()
        saved_fast = src_off.state[p]["pm_m_fast"].clone()
        saved_slow = src_off.state[p]["pm_m_slow"].clone()
        ckpt_off = copy.deepcopy(src_off.state_dict())

        # Off -> On: adopts requested budget hparams while keeping moments and pm_step.
        q1 = torch.nn.Parameter(p.detach().clone())
        opt_on = PhysMuonOptimizer(
            [q1], budget=True, budget_lam=0.25, budget_clamp=3.0, budget_beta=0.8
        )
        opt_on.load_state_dict(copy.deepcopy(ckpt_off))
        g1 = opt_on.param_groups[0]
        self.assertTrue(g1["budget"])
        self.assertEqual(g1["beta_slow"], 0.8125)
        self.assertEqual(g1["budget_lam"], 0.25)
        self.assertEqual(g1["budget_clamp"], 3.0)
        self.assertEqual(g1["budget_beta"], 0.8)
        self.assertEqual(g1["pm_step"], 1)
        _assert_exact(opt_on.state[q1]["momentum_buffer"], saved_mom)
        _assert_exact(opt_on.state[q1]["pm_m_fast"], saved_fast)
        _assert_exact(opt_on.state[q1]["pm_m_slow"], saved_slow)

        # On -> On: preserves saved budget hparams; On -> Off: disables budget cleanly.
        src_on = PhysMuonOptimizer(
            [p], budget=True, budget_lam=0.75, budget_clamp=4.0, budget_beta=0.9
        )
        p.grad = torch.ones_like(p)
        src_on.step()
        ckpt_on = copy.deepcopy(src_on.state_dict())

        q2 = torch.nn.Parameter(p.detach().clone())
        opt_keep = PhysMuonOptimizer(
            [q2], budget=True, budget_lam=0.25, budget_clamp=2.5, budget_beta=0.8
        )
        opt_keep.load_state_dict(copy.deepcopy(ckpt_on))
        self.assertTrue(opt_keep.param_groups[0]["budget"])
        self.assertEqual(opt_keep.param_groups[0]["budget_lam"], 0.75)

        q3 = torch.nn.Parameter(p.detach().clone())
        opt_off = PhysMuonOptimizer([q3], budget=False)
        opt_off.load_state_dict(copy.deepcopy(ckpt_on))
        self.assertFalse(opt_off.param_groups[0]["budget"])
        self.assertEqual(opt_off.param_groups[0]["pm_step"], 1)

    def test_two_step_single_ema_nesterov(self) -> None:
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

    def test_fallback_and_external_norm_range(self) -> None:
        p = torch.nn.Parameter(torch.zeros(1))
        opt = PhysMuonOptimizer([p], spike_guard=2.0)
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

    def test_fake_bucket_offsets_strides_and_fp16_subtraction(self) -> None:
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
                opt = PhysMuonOptimizer([p], muon_mode="flat", budget=True)

                def reduce_to_mean(state, bucket):
                    mean = torch.full((48,), -3210.0, dtype=buf.dtype)[9:41]
                    mean[4:28].fill_(-20000.0)
                    future = torch.futures.Future()
                    future.set_result(mean)
                    return future

                hook = _DDPBudgetHook(
                    SimpleNamespace(module=module, process_group=None),
                    opt,
                    full_param_groups=[{"params": [p]}],
                    base_hook=reduce_to_mean,
                    register=False,
                )
                bucket = SimpleNamespace(
                    buffer=lambda: buf, parameters=lambda: [p], gradients=lambda: [view]
                )
                for used in (False, True):
                    hook.set_step(0)
                    if used:
                        p.sum().backward()
                    else:
                        p.grad = torch.zeros_like(p)
                    _ddp_budget_comm_hook(hook, bucket).wait()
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

    def test_unnamed_parameter_budget_hook_matches_optimizer_routing(self) -> None:
        module = torch.nn.Module()
        p = torch.nn.Parameter(torch.ones(2, 2))
        module.register_parameter("adamw_weight", p)
        opt = PhysMuonOptimizer([p], budget=True)
        hook = _DDPBudgetHook(
            SimpleNamespace(module=module, process_group=None),
            opt,
            full_param_groups=[{"params": [p]}],
            register=False,
        )
        self.assertEqual(hook._tracked_params, [p])

        opt.set_param_names(())
        hook_named = _DDPBudgetHook(
            SimpleNamespace(module=module, process_group=None),
            opt,
            full_param_groups=[{"params": [p]}],
            register=False,
        )
        self.assertEqual(hook_named._tracked_params, [])
        hook.close()
        self.assertEqual(hook._grad_handles, [])
        hook._locally_used.clear()
        p.sum().backward()
        self.assertEqual(hook._locally_used, set())

    def test_budget_staging_skips_inactive_parameters(self) -> None:
        a = torch.nn.Parameter(torch.randn(4, 4))
        b = torch.nn.Parameter(torch.randn(4, 4))
        opt = PhysMuonOptimizer([a, b], budget=True, start_step=0, use_foreach=False)
        a.grad = torch.ones_like(a)
        b.grad = None
        opt.observe_grad_fluctuations({a: (torch.ones(1, 4), torch.ones(1, 4))})
        opt.step()
        self.assertIn("pm_budget_row", opt.state[a])
        self.assertNotIn("pm_budget_row", opt.state.get(b, {}))
        self.assertNotIn("pm_budget_col", opt.state.get(b, {}))
        self.assertNotIn("pm_budget_init", opt.state.get(b, {}))

    def test_argcheck_normalize_and_out_json_round_trip(self) -> None:
        from deepmd.utils.argcheck import (
            normalize,
        )

        for backend in ("pt", "pt_expt"):
            with self.subTest(backend=backend):
                base_cfg = {
                    "model": {
                        "type_map": ["H"],
                        "descriptor": {"type": "se_e2_a", "sel": [2]},
                        "fitting_net": {},
                    },
                    "training": {
                        "numb_steps": 10,
                        "training_data": {"systems": ["water"]},
                    },
                }
                # HybridMuon schema stays completely free of PhysMuon keys.
                hm = normalize(
                    {**copy.deepcopy(base_cfg), "optimizer": {"type": "HybridMuon"}},
                    backend=backend,
                )["optimizer"]
                self.assertNotIn("beta_fast", hm)
                self.assertNotIn("budget", hm)

                # PhysMuon normalizes cleanly and survives out.json round trip.
                pm_in = {
                    **copy.deepcopy(base_cfg),
                    "optimizer": {
                        "type": "PhysMuon",
                        "budget": True,
                        "budget_lam": 0.75,
                    },
                }
                norm1 = normalize(pm_in, backend=backend)
                reloaded = json.loads(json.dumps(norm1, indent=4))
                norm2 = normalize(reloaded, backend=backend)
                self.assertEqual(norm2["optimizer"]["type"], "PhysMuon")
                self.assertIs(norm2["optimizer"]["budget"], True)
                self.assertEqual(norm2["optimizer"]["budget_lam"], 0.75)

                # Reading a normalized input without the switch resolves
                # budget='auto' against the current topology (False on 1 rank,
                # True on >= 2 DDP ranks), never inheriting a stale True on 1 rank.
                p = torch.nn.Parameter(torch.eye(2, device="cpu"))
                saved = PhysMuonOptimizer([p], budget=True).state_dict()
                omitted = normalize(
                    {**copy.deepcopy(base_cfg), "optimizer": {"type": "PhysMuon"}},
                    backend=backend,
                )
                config = json.loads(json.dumps(omitted))["optimizer"]
                self.assertEqual(config["budget"], "auto")
                self.assertEqual(config["spike_guard"], 10.0)
                self.assertEqual(config["start_ratio"], 0.2)
                self.assertEqual(config["start_lr"], 7e-5)
                opt = PhysMuonOptimizer(
                    [p], **PhysMuonOptimizer.kwargs_from_config(config)
                )
                opt.load_state_dict(saved)
                self.assertFalse(opt.param_groups[0]["budget"])

                ddp_wrapper = Mock(spec=DDP)
                ddp_wrapper.process_group = object()
                with (
                    patch.object(dist, "is_initialized", return_value=True),
                    patch.object(dist, "get_world_size", return_value=2),
                ):
                    ddp_kwargs = PhysMuonOptimizer.kwargs_from_config(
                        config, wrapper=ddp_wrapper
                    )
                    ddp_unnorm = PhysMuonOptimizer.kwargs_from_config(
                        {}, wrapper=ddp_wrapper
                    )
                self.assertTrue(ddp_kwargs["budget"])
                self.assertTrue(ddp_unnorm["budget"])
                with self.assertRaisesRegex(ValueError, "budget"):
                    PhysMuonOptimizer.kwargs_from_config({"budget": "invalid"})


if __name__ == "__main__":
    unittest.main()
