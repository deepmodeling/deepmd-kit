# SPDX-License-Identifier: LGPL-3.0-or-later
"""PhysMuon optimizer built on HybridMuon's routing, Newton-Schulz, and CUDA-graph engine.

References
----------
.. [1] Y. Hu, H. Xiang, X. Gong, and H. Yu, "A Physical Response-and-Memory
       Model for Muon Optimization," arXiv:2608.22994, 2026.
       https://arxiv.org/abs/2608.22994
       https://github.com/Hyyu-Lab/PhysMuon
"""

from __future__ import (
    annotations,
)

import math
from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
)

import torch
import torch.distributed as dist
from torch.nn.parallel import (
    DistributedDataParallel,
)

from deepmd.dpmodel.train.schedule import (
    resolve_phys_muon_budget,
    resolve_phys_muon_start_step,
)

from .hybrid_muon import (
    HybridMuonOptimizer,
    _compute_muon_nesterov_updates,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Mapping,
        Sequence,
    )

PHYSMUON_EPS: float = 1e-20
PHYSMUON_DRIFT_MAX: float = 1e30
PHYSMUON_BUDGET_EPS: float = 1e-30
PHYSMUON_BUDGET_NORM_EPS: float = 1e-12
PHYSMUON_SPIKE_WARMUP: int = 100

_PHYSMUON_CONFIG_KEYS: tuple[str, ...] = (
    "start_step",
    "beta_fast",
    "beta_slow",
    "w_fast",
    "gate",
    "w_max",
    "gate_beta",
    "shadow",
    "budget",
    "budget_lam",
    "budget_clamp",
    "budget_beta",
    "spike_guard",
    "spike_window",
)
_PHYSMUON_BUDGET_HPARAM_KEYS: tuple[str, ...] = (
    "budget_lam",
    "budget_clamp",
    "budget_beta",
)
_PHYSMUON_GROUP_RUNTIME_KEYS: tuple[str, ...] = (
    "pm_step",
    "pm_active_device",
    "pm_spike_norm_in",
    "pm_spike_ring",
    "pm_spike_pos",
    "pm_spike_count",
    "pm_spike_frozen_steps",
)
_PHYSMUON_BUDGET_PARAM_KEYS: tuple[str, ...] = (
    "pm_budget_row",
    "pm_budget_col",
    "pm_budget_init",
)
_PHYSMUON_PARAM_RUNTIME_KEYS: tuple[str, ...] = (
    "pm_m_fast",
    "pm_m_slow",
    "pm_osc",
    "pm_drift",
    *_PHYSMUON_BUDGET_PARAM_KEYS,
)

BudgetObservation = (
    tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
)


@dataclass(slots=True)
class _PhysMuonGroupContext:
    """Per-group transient state shared across Muon pre/post-orthogonalization hooks."""

    is_spike: torch.Tensor | None = None
    budget_scales: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )


def _ensure_gate_state(state: dict[str, Any], device: torch.device) -> None:
    """Ensure ``pm_osc`` and ``pm_drift`` are float32 tensors on ``device``."""
    for key in ("pm_osc", "pm_drift"):
        tensor = state[key]
        if tensor.device != device or tensor.dtype != torch.float32:
            state[key] = tensor.to(device=device, dtype=torch.float32)


def _compute_gate_stats(
    gf: torch.Tensor,
    mff: torch.Tensor,
    msf: torch.Tensor,
    *,
    dim: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute overflow-safe FP32 gate oscillation and drift ratios."""
    keepdim = dim is not None
    # Use aten.clamp.default / aten.where / aten.reciprocal so FSDP2 DTensor
    # propagation succeeds across PyTorch >= 2.6 (where clamp_min / clamp.Tensor
    # lack DTensor sharding rules).
    g_scale_keep = torch.linalg.vector_norm(
        gf, ord=float("inf"), dim=dim, keepdim=keepdim
    ).clamp(min=PHYSMUON_EPS)
    mf_scale_keep = torch.linalg.vector_norm(
        mff, ord=float("inf"), dim=dim, keepdim=keepdim
    ).clamp(min=PHYSMUON_EPS)
    ms_scale_keep = torch.linalg.vector_norm(
        msf, ord=float("inf"), dim=dim, keepdim=keepdim
    ).clamp(min=PHYSMUON_EPS)
    gf_u = gf / g_scale_keep
    mff_u = mff / mf_scale_keep
    msf_u = msf / ms_scale_keep
    g_u_norm = torch.linalg.vector_norm(gf_u, ord=2.0, dim=dim)
    mf_u_norm = torch.linalg.vector_norm(mff_u, ord=2.0, dim=dim)
    ms_u_norm = torch.linalg.vector_norm(msf_u, ord=2.0, dim=dim)
    g_scale = g_scale_keep.squeeze(dim) if dim is not None else g_scale_keep
    mf_scale = mf_scale_keep.squeeze(dim) if dim is not None else mf_scale_keep
    ms_scale = ms_scale_keep.squeeze(dim) if dim is not None else ms_scale_keep
    g_floor = g_scale.reciprocal() * PHYSMUON_EPS
    mf_floor = mf_scale.reciprocal() * PHYSMUON_EPS
    g_u_denom = torch.where(g_u_norm >= g_floor, g_u_norm, g_floor)
    mf_u_denom = torch.where(mf_u_norm >= mf_floor, mf_u_norm, mf_floor)
    denom = g_u_denom * mf_u_denom
    osc = (-(gf_u * mff_u).sum(dim=dim) / denom).clamp(min=0.0)
    drift = ((ms_scale / g_scale) * (ms_u_norm / g_u_denom)).clamp(
        max=PHYSMUON_DRIFT_MAX
    )
    return osc, drift


def _compute_gate_weight(
    osc: torch.Tensor,
    drift: torch.Tensor,
    w_max: float,
    rho_f: float,
) -> torch.Tensor:
    """Compute per-tensor [0/1] Padé rational oscillation-gated readout weight."""
    return (
        1.0 + rho_f * osc / drift.clamp(min=PHYSMUON_EPS)
    ).reciprocal() * w_max


def _blend_two_mode(
    m_fast: torch.Tensor,
    m_slow: torch.Tensor,
    weight: torch.Tensor | float,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """Blend fast and slow modes with consistent precision across foreach and scalar paths."""
    if isinstance(weight, torch.Tensor):
        work_dtype = torch.promote_types(m_fast.dtype, torch.float32)
        w = weight.to(dtype=work_dtype)
        return (
            w * m_fast.to(dtype=work_dtype) + (1.0 - w) * m_slow.to(dtype=work_dtype)
        ).to(dtype=target_dtype)
    return (weight * m_fast + (1.0 - weight) * m_slow).to(dtype=target_dtype)


def _compute_budget_inv_sqrt(
    heat: torch.Tensor,
    lam: float,
    clamp: float,
) -> torch.Tensor:
    """Compute diagonal output-budget metric factors ``g^{-1/2}`` or ``h^{-1/2}``.

    Parameters
    ----------
    heat : torch.Tensor
        Row or column gradient-fluctuation EMA with shape ``(batch_size, dim)``.
    lam : float
        Metric exponent ``>= 0``.
    clamp : float
        Symmetric clamp bound ``>= 1`` keeping metrics in ``[1 / clamp, clamp]``.

    Returns
    -------
    torch.Tensor
        Inverse square root factors with shape ``(batch_size, dim)``.
    """
    mean = heat.mean(dim=-1, keepdim=True).clamp_min(PHYSMUON_BUDGET_EPS)
    metric = (heat / mean).clamp_min(PHYSMUON_BUDGET_EPS).pow(lam)
    return metric.clamp(1.0 / clamp, clamp).rsqrt()


def _apply_budget_post_scale(
    orth_slice: torch.Tensor,
    bi: torch.Tensor,
    ai: torch.Tensor,
    active_mask: torch.Tensor,
) -> torch.Tensor:
    """Apply post-NS output-budget weighting ``B^{-1/2} P A^{-1/2}`` preserving Frobenius norm."""
    p_fp32 = orth_slice.float()
    d_fp32 = p_fp32 * bi[:, :, None] * ai[:, None, :]
    p_norm = p_fp32.norm(dim=(-2, -1), keepdim=True)
    d_norm = d_fp32.norm(dim=(-2, -1), keepdim=True)
    scaled = (d_fp32 * (p_norm / (d_norm + PHYSMUON_BUDGET_NORM_EPS))).to(
        dtype=orth_slice.dtype
    )
    return torch.where(active_mask, scaled, orth_slice)


def _update_spike_guard(group: dict[str, Any]) -> torch.Tensor:
    """Evaluate and update the device-resident running-median spike guard.

    Returns a 0-dim float32 tensor equal to ``1.0`` when the current step is
    flagged (non-finite norm or exceeding ``K`` times the positive running
    median after ``min(100, spike_window)`` finite steps) and ``0.0``
    otherwise. Pure tensor operations keep the guard CUDA-graph safe.
    """
    spike_k = float(group["spike_guard"])
    window = int(group["spike_window"])
    warmup = min(PHYSMUON_SPIKE_WARMUP, window)
    v = group["pm_spike_norm_in"]
    ring = group["pm_spike_ring"]
    pos = group["pm_spike_pos"]
    count = group["pm_spike_count"]
    frozen = group["pm_spike_frozen_steps"]

    finite = torch.isfinite(v)
    sorted_ring = torch.sort(ring).values
    med_idx = (count // 2).clamp(max=window - 1)
    med = sorted_ring.index_select(0, med_idx.reshape(1)).squeeze(0)
    ready = count >= warmup
    is_spike = (~finite) | (ready & (med > 0.0) & (v > spike_k * med))

    pos_idx = pos.reshape(1)
    cur_val = ring.index_select(0, pos_idx).squeeze(0)
    write_val = torch.where(finite, v, cur_val)
    ring.scatter_(0, pos_idx, write_val.reshape(1))

    finite_i64 = finite.to(torch.int64)
    pos.copy_((pos + finite_i64) % window)
    count.copy_(torch.clamp(count + finite_i64, max=window))
    frozen.add_(is_spike.to(torch.int64))
    return is_spike.to(torch.float32)


def _validate_physmuon_group(group: dict[str, Any]) -> None:
    """Validate PhysMuon hyperparameters for a parameter group."""
    if int(group.get("start_step", 0)) < 0:
        raise ValueError(f"start_step must be >= 0, got {group['start_step']}.")
    for key in ("beta_fast", "beta_slow", "gate_beta"):
        val = float(group.get(key, 0.0))
        if not math.isfinite(val) or not (0.0 <= val < 1.0):
            raise ValueError(f"{key} must be in [0, 1), got {val}.")
    for key in ("w_fast", "w_max"):
        val = float(group.get(key, 0.0))
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"{key} must be in [0, 1], got {val}.")
    budget_lam = float(group.get("budget_lam", 0.5))
    if not math.isfinite(budget_lam) or budget_lam < 0.0:
        raise ValueError(f"budget_lam must be finite and >= 0, got {budget_lam}.")
    budget_clamp = float(group.get("budget_clamp", 2.0))
    if not math.isfinite(budget_clamp) or budget_clamp < 1.0:
        raise ValueError(f"budget_clamp must be finite and >= 1, got {budget_clamp}.")
    budget_beta = float(group.get("budget_beta", 0.95))
    if not math.isfinite(budget_beta) or not (0.0 <= budget_beta < 1.0):
        raise ValueError(f"budget_beta must be in [0, 1), got {budget_beta}.")
    spike_guard = float(group.get("spike_guard", 0.0))
    if not math.isfinite(spike_guard) or spike_guard < 0.0:
        raise ValueError(f"spike_guard must be finite and >= 0, got {spike_guard}.")
    if int(group.get("spike_window", 1000)) < 1:
        raise ValueError(f"spike_window must be >= 1, got {group['spike_window']}.")


class PhysMuonOptimizer(HybridMuonOptimizer):
    """PhysMuon optimizer extending HybridMuon's Muon route with two-mode memory.

    Reuses :class:`HybridMuonOptimizer` for parameter routing, Adam/AdamW
    updates, Gram/Flash/Standard Newton-Schulz orthogonalization, Magma-lite
    damping, and whole-step CUDA graph replay, while replacing the Muon
    momentum stage with:

    - Two-timescale relaxation memory (``beta_fast``, ``beta_slow``) activated
      at ``start_step`` with optional step-0 background tracking (``shadow``).
    - Per-tensor oscillation-gated readout (``gate``, ``w_max``, ``gate_beta``)
      or fixed-weight readout (``w_fast``).
    - Optional fluctuation-calibrated output budget (``budget``, ``budget_lam``,
      ``budget_clamp``, ``budget_beta``) using cross-rank gradient variances.
    - Optional device-resident running-median spike guard (``spike_guard``,
      ``spike_window``) that freezes the slow mode and budget EMAs on spike or
      non-finite steps without host synchronization.
    """

    _GROUP_TENSOR_DTYPES: ClassVar[dict[str, torch.dtype]] = {
        **HybridMuonOptimizer._GROUP_TENSOR_DTYPES,
        "pm_active_device": torch.float32,
        "pm_spike_norm_in": torch.float64,
        "pm_spike_ring": torch.float64,
        "pm_spike_pos": torch.int64,
        "pm_spike_count": torch.int64,
        "pm_spike_frozen_steps": torch.int64,
    }
    _FP32_STATE_KEYS: ClassVar[frozenset[str]] = (
        HybridMuonOptimizer._FP32_STATE_KEYS
        | frozenset(
            ("pm_budget_row", "pm_budget_col", "pm_budget_init", "pm_drift", "pm_osc")
        )
    )
    _REPLICATED_STATE_KEYS: ClassVar[frozenset[str]] = (
        HybridMuonOptimizer._REPLICATED_STATE_KEYS | frozenset(("pm_drift", "pm_osc"))
    )
    _PARAMETER_MOMENT_KEYS: ClassVar[frozenset[str]] = (
        HybridMuonOptimizer._PARAMETER_MOMENT_KEYS
        | frozenset(("pm_m_fast", "pm_m_slow"))
    )

    @classmethod
    def kwargs_from_config(
        cls,
        optimizer_params: Mapping[str, Any],
        *,
        num_steps: int = 0,
        lr_schedule: Any | None = None,
        wrapper: torch.nn.Module | None = None,
        rank: int = 0,
        adam_patterns: Sequence[str] = (),
        use_foreach: bool | None = None,
    ) -> dict[str, Any]:
        """Resolve PhysMuon constructor kwargs against the configured training horizon."""
        get = optimizer_params.get
        budget_supported = (
            wrapper is not None
            and dist.is_available()
            and dist.is_initialized()
            and isinstance(wrapper, DistributedDataParallel)
            and dist.get_world_size(wrapper.process_group) >= 2
        )
        return {
            **HybridMuonOptimizer.kwargs_from_config(
                optimizer_params,
                adam_patterns=adam_patterns,
                use_foreach=use_foreach,
            ),
            "start_step": resolve_phys_muon_start_step(
                optimizer_params,
                num_steps,
                lr_schedule=lr_schedule,
                rank=rank,
            ),
            "beta_fast": float(get("beta_fast", 0.90)),
            "beta_slow": float(get("beta_slow", 0.995)),
            "w_fast": float(get("w_fast", 0.3)),
            "gate": bool(get("gate", True)),
            "w_max": float(get("w_max", 0.3)),
            "gate_beta": float(get("gate_beta", 0.9)),
            "shadow": bool(get("shadow", True)),
            "budget": resolve_phys_muon_budget(
                get("budget", "auto"),
                supported=budget_supported,
            ),
            "budget_lam": float(get("budget_lam", 0.5)),
            "budget_clamp": float(get("budget_clamp", 2.0)),
            "budget_beta": float(get("budget_beta", 0.95)),
            "spike_guard": float(get("spike_guard", 0.0)),
            "spike_window": int(get("spike_window", 1000)),
        }

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 5e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.001,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        lr_adjust: float = 0.0,
        lr_adjust_coeff: float = 0.18,
        muon_mode: str = "slice",
        named_parameters: Iterable[tuple[str, torch.Tensor]] | None = None,
        enable_gram: bool = True,
        flash_muon: bool = True,
        magma_muon: bool = True,
        use_foreach: bool | None = None,
        adam_patterns: Sequence[str] = (),
        start_step: int = 0,
        beta_fast: float = 0.90,
        beta_slow: float = 0.995,
        w_fast: float = 0.3,
        gate: bool = True,
        w_max: float = 0.3,
        gate_beta: float = 0.9,
        shadow: bool = True,
        budget: bool = False,
        budget_lam: float = 0.5,
        budget_clamp: float = 2.0,
        budget_beta: float = 0.95,
        spike_guard: float = 0.0,
        spike_window: int = 1000,
    ) -> None:
        self._physmuon_defaults: dict[str, Any] = {
            "start_step": int(start_step),
            "beta_fast": float(beta_fast),
            "beta_slow": float(beta_slow),
            "w_fast": float(w_fast),
            "gate": bool(gate),
            "w_max": float(w_max),
            "gate_beta": float(gate_beta),
            "shadow": bool(shadow),
            "budget": bool(budget),
            "budget_lam": float(budget_lam),
            "budget_clamp": float(budget_clamp),
            "budget_beta": float(budget_beta),
            "spike_guard": float(spike_guard),
            "spike_window": int(spike_window),
        }
        super().__init__(
            params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            adam_betas=adam_betas,
            lr_adjust=lr_adjust,
            lr_adjust_coeff=lr_adjust_coeff,
            muon_mode=muon_mode,
            named_parameters=named_parameters,
            enable_gram=enable_gram,
            flash_muon=flash_muon,
            magma_muon=magma_muon,
            use_foreach=use_foreach,
            adam_patterns=adam_patterns,
        )
        self.defaults.update(self._physmuon_defaults)

        self._pending_grad_norm: torch.Tensor | float | None = None
        self._pending_fluctuations: (
            Mapping[torch.nn.Parameter, BudgetObservation] | None
        ) = None
        self._budget_inputs: dict[
            int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._wrapper: torch.nn.Module | None = None
        self._outer_optimizer: torch.optim.Optimizer | None = None
        self._budget_hook: _DDPBudgetHook | None = None
        self._forward_hook_handle: Any | None = None
        self._committed_step: int = 0

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Register a parameter group and validate its PhysMuon hyperparameters."""
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        for key, value in self._physmuon_defaults.items():
            group.setdefault(key, value)
        _validate_physmuon_group(group)

    @property
    def _needs_pre_clip_grad_norm(self) -> bool:
        """Return whether any group enables the spike guard."""
        return any(
            float(group.get("spike_guard", 0.0)) > 0.0 for group in self.param_groups
        )

    @property
    def _needs_grad_fluctuations(self) -> bool:
        """Return whether any group enables the fluctuation-calibrated output budget."""
        return any(bool(group.get("budget", False)) for group in self.param_groups)

    def _should_track_grad_fluctuations(self, step: int | None = None) -> bool:
        """Return whether the next step should capture cross-rank gradient fluctuations."""
        for group in self.param_groups:
            if not group.get("budget", False):
                continue
            if group.get("shadow", True):
                return True
            t = int(group.get("pm_step", 0)) if step is None else step
            if t >= int(group["start_step"]):
                return True
        return False

    def set_pre_clip_grad_norm(self, grad_norm: torch.Tensor | float | None) -> None:
        """Stage the pre-clip global gradient norm for the next ``step()``."""
        self._pending_grad_norm = grad_norm

    def observe_grad_fluctuations(
        self,
        fluctuations: Mapping[torch.nn.Parameter, BudgetObservation],
    ) -> None:
        """Stage per-parameter ``(row_var, col_var[, valid])`` observations for ``step()``."""
        self._pending_fluctuations = fluctuations

    @staticmethod
    def compute_global_grad_norm(
        parameters: Iterable[torch.nn.Parameter],
        *,
        stable: bool = True,
    ) -> torch.Tensor:
        """Compute the model-wide L2 gradient norm without modifying gradients."""
        grads = [p.grad.detach() for p in parameters if p.grad is not None]
        if not grads:
            return torch.zeros((), dtype=torch.float64, device="cpu")
        if not stable:
            return torch.nn.utils.get_total_norm(grads, error_if_nonfinite=False)
        return PhysMuonOptimizer._compute_scaled_grad_norm(grads)

    @staticmethod
    def _sum_scaled_sq(
        tensors: list[torch.Tensor],
        scale: torch.Tensor,
        device: torch.device,
        homogeneous_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        """Sum ``||t / scale||_2^2`` in float64 across local tensors."""
        non_empty = [t for t in tensors if t.numel() > 0]
        if not non_empty:
            return torch.zeros((), device=device, dtype=torch.float64)
        if homogeneous_dtype is not None and all(t.device == device for t in non_empty):
            scaled_norms = torch._foreach_norm(
                torch._foreach_div(
                    non_empty, scale.to(device=device, dtype=homogeneous_dtype)
                ),
                2.0,
            )
            return torch.stack(scaled_norms).double().square().sum()
        total = torch.zeros((), device=device, dtype=torch.float64)
        for t in non_empty:
            scaled = t.to(dtype=torch.float64) / scale.to(device=t.device)
            total = total + (scaled * scaled).sum().to(device=device)
        return total

    @classmethod
    def _compute_dtensor_scaled_grad_norm(
        cls, grads: Sequence[torch.Tensor]
    ) -> torch.Tensor | None:
        """Compute scaled global L2 norm for DTensors on one mesh in two collectives."""
        from torch.distributed.tensor import (
            DTensor,
            Replicate,
            Shard,
        )

        if not all(isinstance(g, DTensor) for g in grads):
            return None
        mesh = grads[0].device_mesh
        shard_dim: int | None = None
        sharded_locals: list[torch.Tensor] = []
        replicated_locals: list[torch.Tensor] = []
        for g in grads:
            if g.device_mesh != mesh:
                return None
            if any(not isinstance(p, (Shard, Replicate)) for p in g.placements):
                return None
            g_shard_dims = [
                dim for dim, p in enumerate(g.placements) if isinstance(p, Shard)
            ]
            if len(g_shard_dims) > 1:
                return None
            if len(g_shard_dims) == 1:
                if shard_dim is None:
                    shard_dim = g_shard_dims[0]
                elif shard_dim != g_shard_dims[0]:
                    return None
                sharded_locals.append(g.to_local())
            else:
                replicated_locals.append(g.to_local())

        all_locals = sharded_locals + replicated_locals
        device = all_locals[0].device
        first_dtype = all_locals[0].dtype
        homogeneous_dtype = (
            first_dtype if all(t.dtype == first_dtype for t in all_locals) else None
        )

        non_empty = [t for t in all_locals if t.numel() > 0]
        if not non_empty:
            local_max = torch.zeros((), device=device, dtype=torch.float64)
        elif homogeneous_dtype is not None and all(
            t.device == device for t in non_empty
        ):
            local_max = (
                torch.stack(torch._foreach_norm(non_empty, float("inf")))
                .max()
                .to(dtype=torch.float64)
            )
        else:
            local_max = torch.stack(
                [
                    torch.linalg.vector_norm(t, ord=float("inf")).to(
                        device=device, dtype=torch.float64
                    )
                    for t in non_empty
                ]
            ).max()

        group = mesh.get_group(shard_dim) if shard_dim is not None else None
        scale = local_max.clone()
        if group is not None:
            dist.all_reduce(scale, op=dist.ReduceOp.MAX, group=group)
        scale = torch.where(scale > 0, scale, scale.new_ones(()))

        sharded_sq = cls._sum_scaled_sq(
            sharded_locals, scale, device, homogeneous_dtype
        )
        if group is not None:
            dist.all_reduce(sharded_sq, op=dist.ReduceOp.SUM, group=group)
        replicated_sq = cls._sum_scaled_sq(
            replicated_locals, scale, device, homogeneous_dtype
        )
        return scale * torch.sqrt(sharded_sq + replicated_sq)

    @classmethod
    def _compute_scaled_grad_norm(cls, grads: Sequence[torch.Tensor]) -> torch.Tensor:
        """Scale before squaring; fuse collectives for sharded DTensors when possible."""
        first = grads[0]
        if all(
            g.device == first.device
            and g.dtype == first.dtype
            and not hasattr(g, "full_tensor")
            for g in grads
        ):
            scale = torch.stack(torch._foreach_norm(grads, float("inf"))).max()
            scale = torch.where(scale > 0, scale, scale.new_ones(()))
            scaled = torch._foreach_norm(torch._foreach_div(grads, scale), 2.0)
            return scale.double() * torch.linalg.vector_norm(
                torch.stack(scaled).double()
            )

        dtensor_norm = cls._compute_dtensor_scaled_grad_norm(grads)
        if dtensor_norm is not None:
            return dtensor_norm

        def scalar_norm(g: torch.Tensor, order: float) -> torch.Tensor:
            norm = torch.linalg.vector_norm(g, ord=order)
            if hasattr(norm, "full_tensor"):
                norm = norm.full_tensor()
            return norm.to(device=first.device, dtype=torch.float64)

        scale = torch.stack([scalar_norm(g, float("inf")) for g in grads]).max()
        scale = torch.where(scale > 0, scale, scale.new_ones(()))
        scaled = [scalar_norm(g.double() / scale.to(g.device), 2.0) for g in grads]
        return scale * torch.linalg.vector_norm(torch.stack(scaled))

    def _snapshot_pre_load_state(self) -> list[dict[str, Any]]:
        """Snapshot current PhysMuon group hyperparameters before checkpoint load."""
        return [
            {key: group.get(key, self.defaults[key]) for key in _PHYSMUON_CONFIG_KEYS}
            for group in self.param_groups
        ]

    def _on_training_forward(self, module: torch.nn.Module, _inputs: Any) -> None:
        """Reset step-local hook buffers at the start of every training forward pass."""
        if not module.training:
            return
        self._pending_grad_norm = None
        self._pending_fluctuations = None
        if self._budget_hook is not None:
            self._budget_hook.set_step(self._committed_step)
        outer_groups = (
            self._outer_optimizer.param_groups
            if self._outer_optimizer is not None
            else self.param_groups
        )
        for outer, inner in zip(outer_groups, self.param_groups, strict=True):
            inner["pm_step"] = outer["pm_step"] = self._committed_step

    def _attach_runtime_hooks(
        self,
        wrapper: torch.nn.Module,
        *,
        outer_optimizer: torch.optim.Optimizer | None = None,
        base_comm_hook: Callable | None = None,
        base_comm_state: Any = None,
    ) -> None:
        """Bind DDP budget hook and training forward pre-hook to ``wrapper``."""
        if self._forward_hook_handle is not None:
            self._forward_hook_handle.remove()
            self._forward_hook_handle = None
        if self._budget_hook is not None:
            self._budget_hook.close()
            self._budget_hook = None
        self._wrapper = wrapper
        self._outer_optimizer = outer_optimizer
        self._committed_step = (
            int(self.param_groups[0].get("pm_step", 0)) if self.param_groups else 0
        )
        if self._needs_grad_fluctuations:
            if (
                not (dist.is_available() and dist.is_initialized())
                or not isinstance(wrapper, DistributedDataParallel)
                or dist.get_world_size(wrapper.process_group) < 2
            ):
                raise ValueError(
                    "PhysMuon budget=True requires DistributedDataParallel with "
                    "world_size >= 2 (ZeRO stage 0 or 1)."
                )
            self._budget_hook = _DDPBudgetHook(
                wrapper,
                self if outer_optimizer is None else outer_optimizer,
                base_hook=base_comm_hook,
                base_state=base_comm_state,
            )
            self._budget_hook.set_step(self._committed_step)
        else:
            self._budget_hook = None
            if base_comm_hook is not None:
                wrapper.register_comm_hook(base_comm_state, base_comm_hook)
        self._forward_hook_handle = wrapper.register_forward_pre_hook(
            self._on_training_forward
        )

    def _finalize_state_load(
        self,
        prior_configs: Sequence[dict[str, Any]] | None = None,
        *,
        wrapper_param_groups: list[dict[str, Any]] | None = None,
        resume_step: int | None = None,
        has_saved_state: bool = True,
    ) -> None:
        """Reconcile restored checkpoints (PhysMuon or HybridMuon) with current settings.

        When loading a ``HybridMuonOptimizer`` checkpoint or a model-only
        checkpoint, adopts this optimizer's PhysMuon settings and seeds
        ``pm_step`` from ``resume_step``. When resuming an existing
        ``PhysMuonOptimizer`` checkpoint, preserves saved training dynamics and
        step counters while honoring this run's topology-dependent ``budget``
        setting.
        """
        configs = (
            self._snapshot_pre_load_state()
            if prior_configs is None
            else list(prior_configs)
        )
        for idx, (group, prior_cfg) in enumerate(
            zip(self.param_groups, configs, strict=True)
        ):
            full_group = (
                group if wrapper_param_groups is None else wrapper_param_groups[idx]
            )
            saved_is_physmuon = has_saved_state and (
                "beta_fast" in group or "pm_step" in group
            )
            saved_budget = (
                bool(group.get("budget", False)) if saved_is_physmuon else False
            )
            want_budget = bool(prior_cfg["budget"])

            if not saved_is_physmuon:
                group.update(prior_cfg)
                for rkey in _PHYSMUON_GROUP_RUNTIME_KEYS:
                    group.pop(rkey, None)
                    if wrapper_param_groups is not None:
                        full_group.pop(rkey, None)
                for p in group["params"]:
                    st = self.state.get(p)
                    if st:
                        for rkey in _PHYSMUON_PARAM_RUNTIME_KEYS:
                            st.pop(rkey, None)
            else:
                for key in _PHYSMUON_CONFIG_KEYS:
                    if key not in group:
                        group[key] = prior_cfg[key]
                group["budget"] = want_budget
                if not saved_budget and want_budget:
                    for bkey in _PHYSMUON_BUDGET_HPARAM_KEYS:
                        group[bkey] = prior_cfg[bkey]
                    for p in group["params"]:
                        st = self.state.get(p)
                        if st:
                            for rkey in _PHYSMUON_BUDGET_PARAM_KEYS:
                                st.pop(rkey, None)

            _validate_physmuon_group(group)
            if resume_step is not None and "pm_step" not in group:
                group["pm_step"] = int(resume_step)

        super()._finalize_state_load(wrapper_param_groups=wrapper_param_groups)
        self._committed_step = (
            int(self.param_groups[0].get("pm_step", 0)) if self.param_groups else 0
        )
        self._pending_grad_norm = None
        self._pending_fluctuations = None
        self._budget_inputs.clear()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load a PhysMuon or HybridMuon state dict while preserving FP32 state."""
        prior_configs = self._snapshot_pre_load_state()
        with self._state_dict_template_mode():
            super().load_state_dict(state_dict)
        if not self._defer_state_finalize:
            self._finalize_state_load(prior_configs)

    # ------------------------------------------------------------------
    # Group tensors, budget staging, and Muon pipeline hooks
    # ------------------------------------------------------------------

    def _ensure_group_tensors(
        self, group: dict[str, Any], device: torch.device
    ) -> None:
        """Materialize PhysMuon device scalars and spike-guard ring buffers."""
        super()._ensure_group_tensors(group, device)
        group["pm_step"] = int(group.get("pm_step", 0))
        if "pm_active_device" not in group:
            group["pm_active_device"] = torch.zeros(
                (), dtype=torch.float32, device=device
            )
        elif (
            group["pm_active_device"].device != device
            or group["pm_active_device"].dtype != torch.float32
        ):
            group["pm_active_device"] = group["pm_active_device"].to(
                device=device, dtype=torch.float32
            )

        if float(group.get("spike_guard", 0.0)) <= 0.0:
            return

        window = int(group.get("spike_window", 1000))
        ring = group.get("pm_spike_ring")
        if ring is None or ring.ndim != 1 or ring.numel() != window:
            group["pm_spike_ring"] = torch.full(
                (window,), float("inf"), dtype=torch.float64, device=device
            )
            group["pm_spike_pos"] = torch.zeros((), dtype=torch.int64, device=device)
            group["pm_spike_count"] = torch.zeros((), dtype=torch.int64, device=device)
            group["pm_spike_frozen_steps"] = torch.zeros(
                (), dtype=torch.int64, device=device
            )
        elif ring.device != device or ring.dtype != torch.float64:
            group["pm_spike_ring"] = ring.to(device=device, dtype=torch.float64)

        for key in ("pm_spike_pos", "pm_spike_count", "pm_spike_frozen_steps"):
            if key not in group:
                group[key] = torch.zeros((), dtype=torch.int64, device=device)
            elif group[key].device != device or group[key].dtype != torch.int64:
                group[key] = group[key].to(device=device, dtype=torch.int64)

        if "pm_spike_norm_in" not in group:
            group["pm_spike_norm_in"] = torch.zeros(
                (), dtype=torch.float64, device=device
            )
        elif (
            group["pm_spike_norm_in"].device != device
            or group["pm_spike_norm_in"].dtype != torch.float64
        ):
            group["pm_spike_norm_in"] = group["pm_spike_norm_in"].to(
                device=device, dtype=torch.float64
            )

    def _stage_budget_fluctuations(
        self,
        route: dict[str, Any],
        pending_by_id: dict[int, BudgetObservation] | None,
    ) -> None:
        """Ensure persistent budget EMAs/staging buffers and copy pending observations."""
        for entry in route["muon_params"]:
            p = entry["param"]
            if p.grad is None:
                continue
            bs, rows, cols = entry["batch_size"], entry["rows"], entry["cols"]
            dev = p.device
            state = self.state[p]

            row_ema = state.get("pm_budget_row")
            col_ema = state.get("pm_budget_col")
            init_flag = state.get("pm_budget_init")
            if (
                row_ema is None
                or col_ema is None
                or tuple(row_ema.shape) != (bs, rows)
                or tuple(col_ema.shape) != (bs, cols)
            ):
                state["pm_budget_row"] = torch.ones(
                    (bs, rows), dtype=torch.float32, device=dev
                )
                state["pm_budget_col"] = torch.ones(
                    (bs, cols), dtype=torch.float32, device=dev
                )
                state["pm_budget_init"] = torch.zeros(
                    (), dtype=torch.float32, device=dev
                )
            else:
                if row_ema.device != dev or row_ema.dtype != torch.float32:
                    state["pm_budget_row"] = row_ema.to(device=dev, dtype=torch.float32)
                if col_ema.device != dev or col_ema.dtype != torch.float32:
                    state["pm_budget_col"] = col_ema.to(device=dev, dtype=torch.float32)
                if init_flag is None or init_flag.ndim != 0:
                    state["pm_budget_init"] = torch.ones(
                        (), dtype=torch.float32, device=dev
                    )
                elif init_flag.device != dev or init_flag.dtype != torch.float32:
                    state["pm_budget_init"] = init_flag.to(
                        device=dev, dtype=torch.float32
                    )

            staged = self._budget_inputs.get(id(p))
            if (
                staged is None
                or tuple(staged[0].shape) != (bs, rows)
                or tuple(staged[1].shape) != (bs, cols)
                or staged[0].device != dev
            ):
                staged = (
                    torch.zeros((bs, rows), dtype=torch.float32, device=dev),
                    torch.zeros((bs, cols), dtype=torch.float32, device=dev),
                    torch.zeros((), dtype=torch.float32, device=dev),
                )
                self._budget_inputs[id(p)] = staged

            raw_r_buf, raw_c_buf, has_obs_buf = staged
            if pending_by_id is not None and id(p) in pending_by_id:
                observation = pending_by_id[id(p)]
                raw_r, raw_c = observation[:2]
                raw_r_buf.copy_(
                    raw_r.detach().to(device=dev, dtype=torch.float32).reshape(bs, rows)
                )
                raw_c_buf.copy_(
                    raw_c.detach().to(device=dev, dtype=torch.float32).reshape(bs, cols)
                )
                if len(observation) == 3:
                    has_obs_buf.copy_(observation[2])
                else:
                    has_obs_buf.fill_(1.0)
            else:
                has_obs_buf.fill_(0.0)

    def _before_muon_group(self, group: dict[str, Any]) -> _PhysMuonGroupContext:
        """Evaluate the spike guard once per group before checking active Muon entries."""
        is_spike = (
            _update_spike_guard(group)
            if float(group.get("spike_guard", 0.0)) > 0.0
            else None
        )
        return _PhysMuonGroupContext(is_spike=is_spike)

    def _compute_group_muon_updates(
        self,
        group: dict[str, Any],
        active_entries: list[tuple[dict[str, Any], torch.Tensor]],
        muon_grads: list[torch.Tensor],
        muon_momentum_buffers: list[torch.Tensor],
        group_ctx: Any,
    ) -> list[torch.Tensor]:
        """Compute two-mode Nesterov updates and optional output-budget pre-scaling."""
        ctx: _PhysMuonGroupContext = group_ctx
        muon_updates = self._compute_two_mode_nesterov_updates(
            group=group,
            active_entries=active_entries,
            muon_grads=muon_grads,
            muon_momentum_buffers=muon_momentum_buffers,
            is_spike=ctx.is_spike,
        )
        if group.get("budget", False):
            muon_updates, ctx.budget_scales = self._update_and_apply_budget_pre_scale(
                group=group,
                active_entries=active_entries,
                muon_updates=muon_updates,
                is_spike=ctx.is_spike,
            )
        return muon_updates

    def _postprocess_muon_orth(
        self,
        entry: dict[str, Any],
        orth_slice: torch.Tensor,
        group_ctx: Any,
    ) -> torch.Tensor:
        """Apply optional post-NS output-budget weighting with Frobenius norm preservation."""
        ctx: _PhysMuonGroupContext = group_ctx
        budget_entry = ctx.budget_scales.get(id(entry["param"]))
        if budget_entry is None:
            return orth_slice
        bi, ai, budget_active = budget_entry
        return _apply_budget_post_scale(orth_slice, bi, ai, budget_active)

    def _update_and_apply_budget_pre_scale(
        self,
        *,
        group: dict[str, Any],
        active_entries: list[tuple[dict[str, Any], torch.Tensor]],
        muon_updates: list[torch.Tensor],
        is_spike: torch.Tensor | None,
    ) -> tuple[
        list[torch.Tensor],
        dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ]:
        """Update fluctuation EMAs in-place and pre-scale NS inputs ``B^{-1/2} U A^{-1/2}``."""
        lam = float(group.get("budget_lam", 0.5))
        clamp = float(group.get("budget_clamp", 2.0))
        beta = float(group.get("budget_beta", 0.95))
        pm_active = group["pm_active_device"] > 0.5

        scaled_updates: list[torch.Tensor] = []
        budget_scales: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for idx, (entry, _) in enumerate(active_entries):
            p = entry["param"]
            bs, rows, cols = entry["batch_size"], entry["rows"], entry["cols"]
            state = self.state[p]
            raw_r, raw_c, has_obs = self._budget_inputs[id(p)]
            row_ema = state["pm_budget_row"]
            col_ema = state["pm_budget_col"]
            init_flag = state["pm_budget_init"]

            raw_finite = torch.isfinite(raw_r).all() & torch.isfinite(raw_c).all()
            valid = (has_obs > 0.5) & raw_finite
            if not group.get("shadow", True):
                valid = valid & pm_active
            if is_spike is not None:
                valid = valid & (is_spike < 0.5)

            safe_r = torch.where(valid, raw_r.clamp_min(PHYSMUON_BUDGET_EPS), row_ema)
            safe_c = torch.where(valid, raw_c.clamp_min(PHYSMUON_BUDGET_EPS), col_ema)
            initialized = init_flag > 0.5
            cand_r = torch.where(
                initialized, torch.lerp(row_ema, safe_r, 1.0 - beta), safe_r
            )
            cand_c = torch.where(
                initialized, torch.lerp(col_ema, safe_c, 1.0 - beta), safe_c
            )
            row_ema.copy_(torch.where(valid, cand_r, row_ema))
            col_ema.copy_(torch.where(valid, cand_c, col_ema))
            init_flag.copy_(torch.where(valid, init_flag.new_ones(()), init_flag))

            budget_active = pm_active & (init_flag > 0.5)
            bi = _compute_budget_inv_sqrt(row_ema, lam, clamp)
            ai = _compute_budget_inv_sqrt(col_ema, lam, clamp)
            budget_scales[id(p)] = (bi, ai, budget_active)

            u = muon_updates[idx]
            u_scaled = (
                (u.float().reshape(bs, rows, cols) * bi[:, :, None] * ai[:, None, :])
                .to(dtype=u.dtype)
                .reshape(u.shape)
            )
            scaled_updates.append(torch.where(budget_active, u_scaled, u))

        return scaled_updates, budget_scales

    def _compute_two_mode_nesterov_updates(
        self,
        *,
        group: dict[str, Any],
        active_entries: list[tuple[dict[str, Any], torch.Tensor]],
        muon_grads: list[torch.Tensor],
        muon_momentum_buffers: list[torch.Tensor],
        is_spike: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        """Update fast/slow relaxation modes and return Nesterov Muon updates.

        Writes the effective momentum back into ``momentum_buffer`` so
        Magma-lite measures alignment against the active memory on each step.
        """
        momentum = float(group["momentum"])
        beta_fast = float(group["beta_fast"])
        beta_slow = float(group["beta_slow"])
        use_gate = bool(group.get("gate", True))
        w_max = float(group.get("w_max", 0.3))
        w_fixed = float(group.get("w_fast", 0.3))
        gate_beta = float(group.get("gate_beta", 0.9))
        shadow = bool(group.get("shadow", True))
        rho_f = (1.0 - beta_fast) / (1.0 + beta_fast)

        if not shadow and int(group["pm_step"]) < int(group["start_step"]):
            return _compute_muon_nesterov_updates(
                gradients=muon_grads,
                momentum_buffers=muon_momentum_buffers,
                momentum=momentum,
                use_foreach=self._use_foreach,
            )

        active_mask = group["pm_active_device"] > 0.5
        n_entries = len(active_entries)
        muon_updates: list[torch.Tensor | None] = [None] * n_entries

        buckets: dict[tuple[torch.device, torch.dtype, int], list[int]] = {}
        scalar_indices: list[int] = []
        for idx, ((entry, _), grad, buf) in enumerate(
            zip(active_entries, muon_grads, muon_momentum_buffers, strict=True)
        ):
            state = self.state[entry["param"]]
            if not shadow and "pm_m_fast" not in state:
                prev_buf = buf.clone() if is_spike is not None else None
                buf.lerp_(grad, 1.0 - momentum)
                muon_updates[idx] = torch.lerp(grad, buf, momentum)
                state["pm_m_fast"] = buf.clone()
                state["pm_m_slow"] = (
                    torch.where(is_spike > 0.5, prev_buf, buf)
                    if prev_buf is not None
                    else buf.clone()
                )
                continue

            if "pm_m_fast" not in state:
                state["pm_m_fast"] = buf.clone()
                state["pm_m_slow"] = buf.clone()
            elif (
                state["pm_m_fast"].device != buf.device
                or state["pm_m_fast"].dtype != buf.dtype
            ):
                state["pm_m_fast"] = state["pm_m_fast"].to(
                    device=buf.device, dtype=buf.dtype
                )
                state["pm_m_slow"] = state["pm_m_slow"].to(
                    device=buf.device, dtype=buf.dtype
                )

            if self._use_foreach and n_entries > 1 and grad.dtype == buf.dtype:
                key = (buf.device, buf.dtype, buf.numel())
                buckets.setdefault(key, []).append(idx)
            else:
                scalar_indices.append(idx)

        for (_dev, dtype, _numel), idxs in buckets.items():
            if len(idxs) == 1:
                scalar_indices.append(idxs[0])
                continue
            self._update_two_mode_bucket(
                idxs=idxs,
                dtype=dtype,
                active_entries=active_entries,
                muon_grads=muon_grads,
                muon_momentum_buffers=muon_momentum_buffers,
                muon_updates=muon_updates,
                momentum=momentum,
                beta_fast=beta_fast,
                beta_slow=beta_slow,
                use_gate=use_gate,
                w_max=w_max,
                w_fixed=w_fixed,
                gate_beta=gate_beta,
                shadow=shadow,
                rho_f=rho_f,
                active_mask=active_mask,
                is_spike=is_spike,
            )

        for idx in scalar_indices:
            self._update_two_mode_single(
                idx=idx,
                active_entries=active_entries,
                muon_grads=muon_grads,
                muon_momentum_buffers=muon_momentum_buffers,
                muon_updates=muon_updates,
                momentum=momentum,
                beta_fast=beta_fast,
                beta_slow=beta_slow,
                use_gate=use_gate,
                w_max=w_max,
                w_fixed=w_fixed,
                gate_beta=gate_beta,
                shadow=shadow,
                rho_f=rho_f,
                active_mask=active_mask,
                is_spike=is_spike,
            )

        return [u for u in muon_updates if u is not None]

    def _update_two_mode_bucket(
        self,
        *,
        idxs: list[int],
        dtype: torch.dtype,
        active_entries: list[tuple[dict[str, Any], torch.Tensor]],
        muon_grads: list[torch.Tensor],
        muon_momentum_buffers: list[torch.Tensor],
        muon_updates: list[torch.Tensor | None],
        momentum: float,
        beta_fast: float,
        beta_slow: float,
        use_gate: bool,
        w_max: float,
        w_fixed: float,
        gate_beta: float,
        shadow: bool,
        rho_f: float,
        active_mask: torch.Tensor,
        is_spike: torch.Tensor | None,
    ) -> None:
        """Vectorized two-mode update for tensors sharing ``(device, dtype, numel)``."""
        gs = [muon_grads[i] for i in idxs]
        bufs = [muon_momentum_buffers[i] for i in idxs]
        states = [self.state[active_entries[i][0]["param"]] for i in idxs]
        mfs = [st["pm_m_fast"] for st in states]
        mss = [st["pm_m_slow"] for st in states]

        g_b = torch.stack([g.reshape(-1) for g in gs], dim=0)
        mf_b = torch.stack([m.reshape(-1) for m in mfs], dim=0)
        ms_b = torch.stack([m.reshape(-1) for m in mss], dim=0)

        weight: torch.Tensor | float = w_fixed
        if use_gate:
            osc, drift = _compute_gate_stats(
                g_b.float(), mf_b.float(), ms_b.float(), dim=1
            )
            osc_cur, drift_cur = self._update_gate_stats_bucket(
                states, bufs, osc, drift, gate_beta
            )
            weight = _compute_gate_weight(osc_cur, drift_cur, w_max, rho_f).unsqueeze(1)

        mf_next = torch.lerp(mf_b, g_b, 1.0 - beta_fast)
        ms_cand = torch.lerp(ms_b, g_b, 1.0 - beta_slow)
        ms_next = (
            ms_cand if is_spike is None else torch.where(is_spike > 0.5, ms_b, ms_cand)
        )

        torch._foreach_copy_(
            mfs,
            [src.view_as(dst) for src, dst in zip(mf_next.unbind(0), mfs, strict=True)],
        )
        torch._foreach_copy_(
            mss,
            [src.view_as(dst) for src, dst in zip(ms_next.unbind(0), mss, strict=True)],
        )

        m_two_b = _blend_two_mode(mf_next, ms_next, weight, dtype)
        if shadow:
            buf_b = torch.stack([b.reshape(-1) for b in bufs], dim=0)
            m_single_b = torch.lerp(buf_b, g_b, 1.0 - momentum)
            m_eff_b = torch.where(active_mask, m_two_b, m_single_b)
        else:
            m_eff_b = m_two_b

        torch._foreach_copy_(
            bufs,
            [
                src.view_as(dst)
                for src, dst in zip(m_eff_b.unbind(0), bufs, strict=True)
            ],
        )
        upd_b = torch.lerp(g_b, m_eff_b, momentum)
        for idx, src, g in zip(idxs, upd_b.unbind(0), gs, strict=True):
            muon_updates[idx] = src.view_as(g)

    @staticmethod
    def _update_gate_stats_bucket(
        states: list[dict[str, Any]],
        bufs: list[torch.Tensor],
        osc: torch.Tensor,
        drift: torch.Tensor,
        gate_beta: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update per-parameter FP32 gate EMAs for a bucket of parameters."""
        if all("pm_osc" in st for st in states):
            osc_states: list[torch.Tensor] = []
            drift_states: list[torch.Tensor] = []
            for st, buf in zip(states, bufs, strict=True):
                _ensure_gate_state(st, buf.device)
                osc_states.append(st["pm_osc"])
                drift_states.append(st["pm_drift"])
            torch._foreach_lerp_(osc_states, list(osc.unbind(0)), 1.0 - gate_beta)
            torch._foreach_lerp_(drift_states, list(drift.unbind(0)), 1.0 - gate_beta)
            return torch.stack(osc_states), torch.stack(drift_states)

        osc_states = []
        drift_states = []
        for st, buf, o_val, d_val in zip(
            states, bufs, osc.unbind(0), drift.unbind(0), strict=True
        ):
            if "pm_osc" not in st:
                st["pm_osc"] = o_val.detach().clone()
                st["pm_drift"] = d_val.detach().clone()
            else:
                _ensure_gate_state(st, buf.device)
                st["pm_osc"].lerp_(o_val, 1.0 - gate_beta)
                st["pm_drift"].lerp_(d_val, 1.0 - gate_beta)
            osc_states.append(st["pm_osc"])
            drift_states.append(st["pm_drift"])
        return torch.stack(osc_states), torch.stack(drift_states)

    def _update_two_mode_single(
        self,
        *,
        idx: int,
        active_entries: list[tuple[dict[str, Any], torch.Tensor]],
        muon_grads: list[torch.Tensor],
        muon_momentum_buffers: list[torch.Tensor],
        muon_updates: list[torch.Tensor | None],
        momentum: float,
        beta_fast: float,
        beta_slow: float,
        use_gate: bool,
        w_max: float,
        w_fixed: float,
        gate_beta: float,
        shadow: bool,
        rho_f: float,
        active_mask: torch.Tensor,
        is_spike: torch.Tensor | None,
    ) -> None:
        """Single-tensor two-mode update (also used under FSDP2 DTensor)."""
        entry, _ = active_entries[idx]
        grad = muon_grads[idx]
        buf = muon_momentum_buffers[idx]
        state = self.state[entry["param"]]
        m_fast = state["pm_m_fast"]
        m_slow = state["pm_m_slow"]

        weight: torch.Tensor | float = w_fixed
        if use_gate:
            osc, drift = _compute_gate_stats(
                grad.float(), m_fast.float(), m_slow.float(), dim=None
            )
            if "pm_osc" not in state:
                state["pm_osc"] = osc.detach().clone()
                state["pm_drift"] = drift.detach().clone()
            else:
                _ensure_gate_state(state, buf.device)
                state["pm_osc"].lerp_(osc, 1.0 - gate_beta)
                state["pm_drift"].lerp_(drift, 1.0 - gate_beta)
            weight = _compute_gate_weight(
                state["pm_osc"], state["pm_drift"], w_max, rho_f
            )

        m_fast.lerp_(grad, 1.0 - beta_fast)
        if is_spike is None:
            m_slow.lerp_(grad, 1.0 - beta_slow)
        else:
            m_slow_next = torch.lerp(m_slow, grad, 1.0 - beta_slow)
            m_slow.copy_(torch.where(is_spike > 0.5, m_slow, m_slow_next))

        m_two = _blend_two_mode(m_fast, m_slow, weight, buf.dtype)
        if shadow:
            m_single = torch.lerp(buf, grad, 1.0 - momentum)
            buf.copy_(torch.where(active_mask, m_two, m_single))
        else:
            buf.copy_(m_two)
        muon_updates[idx] = torch.lerp(grad, buf, momentum)

    # ------------------------------------------------------------------
    # step()
    # ------------------------------------------------------------------

    @torch.no_grad()
    def step(
        self,
        closure: Callable[[], torch.Tensor] | None = None,
        grad_norm: torch.Tensor | float | None = None,
    ) -> torch.Tensor | None:
        """Perform a single PhysMuon optimization step.

        Parameters
        ----------
        closure : callable, optional
            A closure that reevaluates the model and returns the loss.
        grad_norm : torch.Tensor | float, optional
            Optional pre-clip global gradient norm for the spike guard. If
            omitted, uses any norm staged via :meth:`set_pre_clip_grad_norm`
            or computes the global L2 norm of the live gradients.

        Returns
        -------
        torch.Tensor | None
            The loss value if closure is provided, otherwise None.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self._budget_hook is not None and self._pending_fluctuations is None:
            self._budget_hook.sync_to_optimizer(self)

        ext_grad_norm = grad_norm if grad_norm is not None else self._pending_grad_norm
        self._pending_grad_norm = None
        if (
            ext_grad_norm is None
            and self._needs_pre_clip_grad_norm
            and self._wrapper is not None
        ):
            ext_grad_norm = self.compute_global_grad_norm(self._wrapper.parameters())
        pending_fluct = self._pending_fluctuations
        self._pending_fluctuations = None
        pending_fluct_by_id = (
            {id(k): v for k, v in pending_fluct.items()}
            if pending_fluct is not None
            else None
        )

        self._build_param_routing()
        self._migrate_bias_corrections()

        signature, grads = self._collect_gradients()
        if signature:
            self._prepare_adam_clock(signature)

        if self._graph_params:
            device = self._graph_params[0].device
        elif isinstance(ext_grad_norm, torch.Tensor):
            device = ext_grad_norm.device
        else:
            device = torch.device("cpu")

        force_eager = False
        norm = ext_grad_norm
        for group, route in zip(self.param_groups, self._routing, strict=True):
            group_device = group["params"][0].device if group["params"] else device
            self._ensure_group_tensors(group, group_device)
            group["lr_device"].fill_(float(group["lr"]))
            if signature and group.get("budget", False):
                self._stage_budget_fluctuations(route, pending_fluct_by_id)
            t = int(group["pm_step"])
            start_step = int(group["start_step"])
            group["pm_active_device"].fill_(1.0 if t >= start_step else 0.0)
            if not group.get("shadow", True) and t in (start_step, start_step + 1):
                force_eager = True
            if float(group.get("spike_guard", 0.0)) > 0.0:
                if norm is None and grads:
                    norm = self._compute_scaled_grad_norm(grads)
                if norm is not None:
                    if isinstance(norm, torch.Tensor):
                        if hasattr(norm, "full_tensor"):
                            norm = norm.full_tensor()
                        group["pm_spike_norm_in"].copy_(norm.detach().reshape(()))
                    else:
                        group["pm_spike_norm_in"].fill_(norm)
                    if not signature:
                        _update_spike_guard(group)

        if force_eager:
            self._clear_cuda_graphs()
        if signature:
            if force_eager or not self._graph_supported(device):
                self._step_impl(None)
            else:
                self._run_graph_step(signature, grads, device)
        for group in self.param_groups:
            group["pm_step"] += 1
        if self.param_groups:
            self._committed_step = int(self.param_groups[0]["pm_step"])
            if self._outer_optimizer is not None:
                for outer, inner in zip(
                    self._outer_optimizer.param_groups, self.param_groups, strict=True
                ):
                    outer["pm_step"] = inner["pm_step"]
        if self._budget_hook is not None:
            self._budget_hook.set_step(self._committed_step)
        return loss


class _DDPBudgetHook:
    """Internal DDP comm hook measuring cross-rank per-channel gradient variance."""

    def __init__(
        self,
        ddp_module: DistributedDataParallel,
        optimizer: torch.optim.Optimizer,
        *,
        full_param_groups: Sequence[dict[str, Any]] | None = None,
        base_hook: Callable | None = None,
        base_state: Any = None,
        register: bool = True,
    ) -> None:
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import (
            allreduce_hook,
        )

        target = getattr(optimizer, "optim", optimizer)
        if not isinstance(target, PhysMuonOptimizer):
            raise TypeError(
                f"_DDPBudgetHook requires PhysMuonOptimizer, got {type(target).__name__}."
            )
        self.optimizer: PhysMuonOptimizer = target
        self.process_group = ddp_module.process_group
        self.base_hook = allreduce_hook if base_hook is None else base_hook
        self.base_state = self.process_group if base_hook is None else base_state
        self._step: int | None = None
        self._tracked_params: list[torch.nn.Parameter] = []
        self._tracked_specs: dict[int, tuple[int, int, int]] = {}
        self._raw: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._locally_used: set[int] = set()
        self._slots: list[tuple[int, int, int]] = []

        names = {id(p): name for name, p in ddp_module.module.named_parameters()}
        groups = (
            optimizer.param_groups if full_param_groups is None else full_param_groups
        )
        if full_param_groups is None:
            supplied = {id(p) for group in groups for p in group["params"]}
            if any(
                p.requires_grad and id(p) not in supplied
                for p in ddp_module.module.parameters()
            ):
                raise ValueError(
                    "The budget hook needs all trainable DDP parameters. Pass the "
                    "outer ZeroRedundancyOptimizer or supply full_param_groups."
                )

        offset = 0
        for param, spec in self.optimizer._iter_muon_param_specs(
            groups, module_param_names=names
        ):
            batch, rows, cols = spec
            col = offset + batch * rows
            count = col + batch * cols
            self._slots.append((offset, col, count))
            offset = count + 1
            self._tracked_specs[id(param)] = spec
            self._tracked_params.append(param)
        self._packed_size = offset
        self._packed: torch.Tensor | None = None
        self._all_count_indices: torch.Tensor | None = None

        if register:
            ddp_module.register_comm_hook(state=self, hook=_ddp_budget_comm_hook)
        # DDP buckets hold zero placeholders for locally unused parameters.
        self._grad_handles: list[Any] = [
            param.register_post_accumulate_grad_hook(self._mark_used)
            for param in self._tracked_params
        ]

    def close(self) -> None:
        """Remove registered gradient hooks from tracked parameters."""
        for handle in self._grad_handles:
            handle.remove()
        self._grad_handles.clear()

    def _mark_used(self, param: torch.Tensor) -> None:
        if param.grad is not None:
            self._locally_used.add(id(param))

    def set_step(self, step: int | None) -> None:
        """Start a backward with a shared zero-based committed-update index."""
        self._step = step
        self._raw.clear()
        self._locally_used.clear()

    def _tracking(self) -> bool:
        if self._step is None:
            return self.optimizer._should_track_grad_fluctuations()
        return self.optimizer._should_track_grad_fluctuations(self._step)

    def sync_to_optimizer(self, optimizer: PhysMuonOptimizer | None = None) -> None:
        """Reduce one fixed layout across ranks and stage locally owned observations."""
        target = self.optimizer if optimizer is None else optimizer
        used, self._locally_used = self._locally_used, set()
        raw, self._raw = self._raw, {}
        if not self._tracking() or not self._tracked_params:
            return

        device = self._tracked_params[0].device
        if self._packed is None or self._packed.device != device:
            self._packed = torch.empty(
                self._packed_size, device=device, dtype=torch.float32
            )
            self._all_count_indices = torch.tensor(
                [count for _, _, count in self._slots],
                dtype=torch.long,
                device=device,
            )
        packed = self._packed
        packed.zero_()

        dsts: list[torch.Tensor] = []
        srcs: list[torch.Tensor] = []
        used_counts: list[int] = []
        for param, (row, col, count) in zip(
            self._tracked_params, self._slots, strict=True
        ):
            pid = id(param)
            if pid in raw:
                r, c = raw[pid]
                dsts.append(packed[row:col])
                srcs.append(r.reshape(-1))
                dsts.append(packed[col:count])
                srcs.append(c.reshape(-1))
            if pid in used:
                used_counts.append(count)
        if dsts:
            torch._foreach_copy_(dsts, srcs)
        if len(used_counts) == len(self._slots) and self._all_count_indices is not None:
            packed.index_fill_(0, self._all_count_indices, 1.0)
        elif used_counts:
            packed.index_fill_(
                0, torch.tensor(used_counts, dtype=torch.long, device=device), 1.0
            )
        world = dist.get_world_size(self.process_group)
        dist.all_reduce(packed, group=self.process_group)
        owned = {id(p) for group in target.param_groups for p in group["params"]}
        observations = {}
        for param, (row, col, count) in zip(
            self._tracked_params, self._slots, strict=True
        ):
            if id(param) in owned and param.grad is not None:
                batch, rows, cols = self._tracked_specs[id(param)]
                observations[param] = (
                    packed[row:col].view(batch, rows),
                    packed[col:count].view(batch, cols),
                    packed[count] > 0,
                )
        # Channel observations are views into ``packed``; divide after reading counts.
        packed.div_(world)
        target.observe_grad_fluctuations(observations)


def _ddp_budget_comm_hook(
    state: _DDPBudgetHook,
    bucket: dist.GradBucket,
) -> torch.futures.Future[torch.Tensor]:
    """Measure local deviations around the reduced result of the underlying DDP hook."""
    if not state._tracking():
        return state.base_hook(state.base_state, bucket)

    buf = bucket.buffer()
    params = bucket.parameters()
    grads = bucket.gradients()
    tracked_items: list[
        tuple[
            int,
            tuple[int, int, int],
            int,
            int,
            torch.Tensor | None,
            torch.Tensor | None,
        ]
    ] = []
    needs_buf_clone = False
    buf_offset = buf.storage_offset()
    buf_numel = buf.numel()

    for param, grad_view in zip(params, grads, strict=True):
        spec = state._tracked_specs.get(id(param))
        if spec is None:
            continue
        numel = param.numel()
        aliases_buffer = (
            grad_view.dtype == buf.dtype
            and grad_view.untyped_storage().data_ptr()
            == buf.untyped_storage().data_ptr()
        )
        rel_offset = grad_view.storage_offset() - buf_offset if aliases_buffer else -1
        if grad_view.is_contiguous() and 0 <= rel_offset <= buf_numel - numel:
            needs_buf_clone = True
            tracked_items.append((id(param), spec, rel_offset, numel, None, None))
        else:
            tracked_items.append(
                (
                    id(param),
                    spec,
                    rel_offset,
                    numel,
                    grad_view.detach().clone(),
                    grad_view,
                )
            )

    local_buf = buf.detach().clone() if needs_buf_clone else None
    fut = state.base_hook(state.base_state, bucket)
    if not tracked_items:
        return fut

    def _after(f: torch.futures.Future[torch.Tensor]) -> torch.Tensor:
        mean = f.value()
        with torch.no_grad():
            for pid, spec, offset, numel, local_g, mean_view in tracked_items:
                if local_g is None:
                    assert local_buf is not None
                    diff = (
                        local_buf[offset : offset + numel].float()
                        - mean[offset : offset + numel].float()
                    ).view(spec)
                else:
                    assert mean_view is not None
                    if offset >= 0:
                        mean_view = mean.as_strided(
                            mean_view.shape,
                            mean_view.stride(),
                            mean.storage_offset() + offset,
                        )
                    diff = (local_g.float() - mean_view.float()).reshape(spec)
                sq = diff * diff
                state._raw[pid] = (sq.mean(dim=-1), sq.mean(dim=-2))
        return mean

    return fut.then(_after)


# PEP 563 stringifies annotations, which trips ``DDP._check_comm_hook`` unless
# the runtime annotation objects match ``GradBucket`` and ``Future[Tensor]``.
if hasattr(dist, "GradBucket"):
    _ddp_budget_comm_hook.__annotations__["bucket"] = dist.GradBucket
    _ddp_budget_comm_hook.__annotations__["return"] = torch.futures.Future[torch.Tensor]
