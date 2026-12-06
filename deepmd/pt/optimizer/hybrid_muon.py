# SPDX-License-Identifier: LGPL-3.0-or-later
"""
HybridMuon optimizer for DeePMD-kit PyTorch backend.

HybridMuon is a hybrid optimizer that automatically combines Muon and Adam.
Routing is controlled by parameter dimensionality, parameter names, and
``muon_mode``:

- Parameters whose final effective name segment is ``b``, contains ``bias``,
  or starts with ``adam_`` (case-insensitive): Adam.
- Parameters whose final effective name segment starts with ``adamw_``
  (case-insensitive): Adam with decoupled weight decay (AdamW-style).
  The final effective segment means the last non-numeric segment in the full
  parameter path (split by ``"."``), so trailing ParameterList indices are
  ignored.
- 1D parameters (biases, norms, scales): Adam (no weight decay).
- ``muon_mode="2d"``:
  - Matrix parameters with effective rank 2 (after dropping singleton dims)
    use Muon.
  - Effective rank >2 parameters use Adam with decoupled weight decay fallback.
- ``muon_mode="flat"``:
  - >=2D matrix parameters use flattened matrix-view routing:
    ``(rows, cols) = (prod(effective_shape[:-1]), effective_shape[-1])``.
- ``muon_mode="slice"``:
  - Effective rank 2 matrix parameters: same as ``"2d"``.
  - Effective rank >=3 matrix parameters: treat leading axes as batch and apply Muon
    independently on each ``(..., m, n)`` slice (no cross-slice mixing).
  - Routing shape is computed on effective shape (singleton dims removed).

This is different from PyTorch's torch.optim.Muon, which ONLY supports 2D parameters
and requires manual configuration of AdamW for 1D parameters. HybridMuon provides
automatic routing based on parameter dimensionality.

Algorithm
---------
For Muon-routed parameters, the update is:

    1. Momentum update (Nesterov):
       m_t = beta * m_{t-1} + (1 - beta) * g_t
       update = beta * m_t + (1 - beta) * g_t

    2. Orthogonalization:
       - Standard path (hybrid two-stage Newton-Schulz, DeepSeek-V4 style):
         X_0 = G / ||G||_F
         A_k = X_k @ X_k^T
         X_{k+1} = a*X_k + (b*A_k + c*A_k^2) @ X_k
         * Fast stage: ``NS_STEPS_FAST`` iters with ``NS_COEFF_FAST``
           (3.4445, -4.7750, 2.0315) — drives singular values near 1.
         * Polish stage: ``NS_STEPS_POLISH`` iters with ``NS_COEFF_POLISH``
           (2.0, -1.5, 0.5) — exact Newton iteration stabilizes sigma at 1.
       - Gram path (when ``enable_gram=True`` and the matrix is rectangular):
         X_0 = G / ||G||_F
         R_k = X_k @ X_k^T
         Z_k = b*R_k + c*R_k^2
         Q_k = Z_k + a*I                              [restart]
         Q_k = Q_{k-1} @ (Z_k + a*I)                 [accumulation]
         RZ_k = a*R_k + R_k @ Z_k
         R_{k+1} = a*RZ_k + Z_k @ RZ_k
         X_out = Q_last @ X_restart
         Uses float32 normalization followed by float16 iteration with
         five Polar-Express coefficient tuples (kept unchanged; the
         Polar-Express recipe already tight-calibrates sigma→1 on its final
         step and does not accept an extra Newton polish cleanly).

    3. Scaling: scale = coeff * sqrt(max(m, n))  [match-RMS mode]
                scale = sqrt(max(1, m/n))        [rectangular mode]

    4. Parameter update: theta -= lr * scale * orth(update)

For Adam-routed parameters, standard Adam moments are used.
AdamW behavior (decoupled weight decay) is applied only on >=2D Adam paths.

Dtype Behavior
--------------
- Standard Newton-Schulz path: bfloat16 iterations
- Gram Newton-Schulz path: float32 normalization + float16 iterations
- NS output directly applied to parameters after casting back to the input dtype
- Adam state (exp_avg, exp_avg_sq): always float32 for numerical stability
- Muon momentum buffer: follows gradient dtype (grad -> buffer -> update)
- Adam gradients: cast to float32 for update computation

References
----------
.. [1] Keller Jordan, "Muon: An optimizer for hidden layers in neural networks."
       https://kellerjordan.github.io/posts/muon/
       https://github.com/KellerJordan/Muon
.. [2] Moonshot team, "Muon is Scalable for LLM Training," arXiv:2502.16982, 2025.
       https://arxiv.org/abs/2502.16982
.. [3] Moonlight GitHub Repository.
       https://github.com/MoonshotAI/Moonlight
.. [4] Flash-Muon: Triton-accelerated symmetric matmul for Newton-Schulz.
       https://github.com/lintianyang/flash-muon (MIT License, Tianyang Lin)
.. [5] Magma: Momentum-Aligned Gradient Masking for Stable Optimizer Updates.
       arXiv:2602.15322, 2026.
       https://arxiv.org/abs/2602.15322
       Implements block-wise momentum-gradient alignment scoring with EMA smoothing
       and soft scaling for improved stability under heavy-tailed gradient noise.
       HybridMuon uses a stabilized variant (Magma-lite) with sigmoid range stretching
       and continuous soft scaling [0.1, 1.0] instead of Bernoulli masking, optimized
       for MLIP force-field training.
.. [6] Dao-AILab, "gram-newton-schulz."
       https://github.com/Dao-AILab/gram-newton-schulz
.. [7] DeepSeek-AI, "DeepSeek-V4: Towards Highly Efficient Million-Token
       Context Intelligence," 2026. Section 2.4 introduces the two-stage
       hybrid Newton-Schulz (8 fast + 2 polish iterations) and uses
       gamma=0.18 for update-RMS rescaling with AdamW ε=1e-20.
.. [8] Y. Hu, H. Xiang, X. Gong, and H. Yu, "A Physical Response-and-Memory
       Model for Muon Optimization," arXiv:2608.22994, 2026.
       https://arxiv.org/abs/2608.22994
       https://github.com/Hyyu-Lab/PhysMuon
       Extends Muon with the two-timescale relaxation memory and optional
       fluctuation-calibrated output budget from [8] together with the
       extensions from the reference implementation (Hyyu-Lab/PhysMuon):
       oscillation-gated readout, step-0 background tracking, and an optional
       running-median spike guard for heavy-tailed gradients.
"""

from __future__ import (
    annotations,
)

import math
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
import torch._dynamo.config as _dynamo_config
import torch.distributed as dist
from torch.optim.optimizer import (
    Optimizer,
)

DYNAMO_CACHE_SIZE_LIMIT = 64
_dynamo_config.cache_size_limit = max(
    int(_dynamo_config.cache_size_limit),
    DYNAMO_CACHE_SIZE_LIMIT,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Mapping,
        Sequence,
    )

# ============================================================================
# Triton availability detection
# ============================================================================

# Two-stage probe:
#   1. ``import triton`` succeeds (package is installed).
#   2. ``triton.runtime.driver.active`` resolves to a usable backend driver.
#
# Stage 2 is required because ``@triton.autotune(...)`` eagerly calls
# ``driver.active.get_benchmarker()`` inside ``Autotuner.__init__``; on
# CPU-only / driver-less hosts this raises ``RuntimeError: 0 active drivers``
# at *module import time*, breaking non-training entry points.
TRITON_AVAILABLE = False
try:
    import triton
    import triton.language as tl

    try:
        # Touching ``driver.active`` forces the lazy proxy to initialize the
        # backend driver. ``get_current_target`` is the lightest public call
        # that exercises the same path as ``Autotuner.__init__``.
        triton.runtime.driver.active.get_current_target()
        TRITON_AVAILABLE = True
    except Exception:
        # No usable runtime driver (no CUDA/ROCm/XPU, or a mis-configured
        # one): fall back to the pure-PyTorch Newton-Schulz path.
        TRITON_AVAILABLE = False
except ImportError:
    pass

# ============================================================================
# Constants
# ============================================================================

# --- Newton-Schulz two-stage iteration schedule (DeepSeek-V4 §2.4) ---
# Fast stage drives singular values close to 1 rapidly; polish stage uses
# exact Newton iteration (a=2, b=-1.5, c=0.5) to stabilize sigma precisely at 1.
# Only the Standard / Flash NS paths use this schedule. The Gram (Polar-
# Express) path is a different orthogonalization recipe and keeps its own
# pre-calibrated 5-step schedule in POLAR_EXPRESS_COEFFICIENTS below.
NS_STEPS_FAST: int = 8
NS_STEPS_POLISH: int = 2
NS_COEFF_FAST: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
NS_COEFF_POLISH: tuple[float, float, float] = (2.0, -1.5, 0.5)

# --- Numerical stability epsilons ---
# NS_EPS: guards Frobenius-norm clamp so X_0 = G / ||G||_F stays finite.
#   Normal gradients satisfy ||G||_F >> 1e-7, so this never bites in practice.
# ADAM_EPS: Adam denominator ε in ``sqrt(v_hat) + ε``. DeepSeek-V4 uses
#   ε=1e-20 so the Adam update is driven by the second-moment estimate rather
#   than the floor ε. For MLIP training (SeZM) this matters for ``adam_``
#   parameters whose gradient scale spans many orders of magnitude across
#   training (e.g. ``adam_ffn_layer_scales`` starting at 1e-3 vs
#   ``adam_type_embedding`` at O(1)).
NS_EPS: float = 1e-7
ADAM_EPS: float = 1e-20
# Polar Express coefficients with the safety scaling used in the reference repo
_GRAM_NS_UNMODIFIED_POLAR_EXPRESS_COEFFICIENTS: tuple[
    tuple[float, float, float], ...
] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)
GRAM_NS_SAFETY_FACTOR: float = 1.05
POLAR_EXPRESS_COEFFICIENTS: tuple[tuple[float, float, float], ...] = tuple(
    (
        a / GRAM_NS_SAFETY_FACTOR,
        b / GRAM_NS_SAFETY_FACTOR**3,
        c / GRAM_NS_SAFETY_FACTOR**5,
    )
    for a, b, c in _GRAM_NS_UNMODIFIED_POLAR_EXPRESS_COEFFICIENTS
)
# Minimum matrix dimension for flash path to be beneficial.
# Below this threshold, triton kernel launch overhead dominates over compute,
# and cuBLAS (via torch.mm/addmm) is faster for small matrices.
FLASH_MIN_DIM: int = 1024
# Magma-lite constants (Muon path update damping only)
MAGMA_TAU: float = 2.0
MAGMA_EMA_DECAY: float = 0.9
MAGMA_MIN_SCALE: float = 0.1
MAGMA_EPS: float = 1e-12
MAGMA_SIGMOID_MIN: float = 1.0 / (1.0 + math.exp(1.0 / MAGMA_TAU))
MAGMA_SIGMOID_MAX: float = 1.0 / (1.0 + math.exp(-1.0 / MAGMA_TAU))
CUDA_GRAPH_WARMUP_STEPS: int = 2
# PhysMuon constants (two-mode relaxation memory, output budget, gated readout, spike guard)
PHYSMUON_EPS: float = 1e-20
PHYSMUON_BUDGET_EPS: float = 1e-30
PHYSMUON_BUDGET_NORM_EPS: float = 1e-12
PHYSMUON_SPIKE_WARMUP: int = 100
_PHYSMUON_CONFIG_KEYS: tuple[str, ...] = (
    "physmuon",
    "physmuon_start_step",
    "physmuon_beta_fast",
    "physmuon_beta_slow",
    "physmuon_w_fast",
    "physmuon_gate",
    "physmuon_w_max",
    "physmuon_gate_beta",
    "physmuon_shadow",
    "physmuon_budget",
    "physmuon_budget_lam",
    "physmuon_budget_clamp",
    "physmuon_budget_beta",
    "physmuon_spike_guard",
    "physmuon_spike_window",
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
_PHYSMUON_PARAM_RUNTIME_KEYS: tuple[str, ...] = (
    "pm_m_fast",
    "pm_m_slow",
    "pm_osc",
    "pm_drift",
    "pm_budget_row",
    "pm_budget_col",
    "pm_budget_init",
)
_PHYSMUON_BUDGET_PARAM_KEYS: tuple[str, ...] = (
    "pm_budget_row",
    "pm_budget_col",
    "pm_budget_init",
)


_GROUP_TENSOR_DTYPES = {
    "lr_device": torch.float32,
    "beta1_pow_device": torch.float32,
    "beta2_pow_device": torch.float32,
    "pm_active_device": torch.float32,
    "pm_spike_norm_in": torch.float64,
    "pm_spike_ring": torch.float64,
    "pm_spike_pos": torch.int64,
    "pm_spike_count": torch.int64,
    "pm_spike_frozen_steps": torch.int64,
}
_FP32_PARAMETER_STATE = frozenset(
    (
        "exp_avg",
        "exp_avg_sq",
        "beta1_pow",
        "beta2_pow",
        "bias_correction1",
        "bias_correction2",
        "magma_score",
        "pm_budget_row",
        "pm_budget_col",
        "pm_budget_init",
        "pm_drift",
        "pm_osc",
    )
)


_ProtectedState = dict[torch.Tensor, dict[str, torch.Tensor | float | int]]


def split_physmuon_state(
    state_dict: dict[str, Any], param_groups: Sequence[dict[str, Any]]
) -> tuple[dict[str, Any], _ProtectedState]:
    """Remove protected values before PyTorch casts state to the parameter dtype."""
    states = state_dict["state"].copy()
    protected = {}
    for saved, live in zip(state_dict["param_groups"], param_groups, strict=True):
        powers = (saved.get("beta1_pow_device"), saved.get("beta2_pow_device"))
        group_clock = [
            1.0 - power for power in powers if isinstance(power, torch.Tensor)
        ]
        for index, param in zip(saved["params"], live["params"], strict=True):
            state = states.get(index)
            if state and (keys := _FP32_PARAMETER_STATE.intersection(state)):
                remaining = state.copy()
                values = {key: remaining.pop(key) for key in keys}
                # Direct checkpoints also carry the owner's corrections. Keep the
                # original multiply-by-beta arithmetic when the saved clocks agree.
                if (
                    len(group_clock) == 2
                    and "beta1_pow" not in values
                    and "beta2_pow" not in values
                ):
                    corrections = (
                        values.get("bias_correction1"),
                        values.get("bias_correction2"),
                    )
                    if all(
                        isinstance(value, torch.Tensor)
                        and torch.equal(value, expected.to(value.device))
                        for value, expected in zip(
                            corrections, group_clock, strict=True
                        )
                    ):
                        del values["bias_correction1"], values["bias_correction2"]
                protected[param] = values
                states[index] = remaining
    return {**state_dict, "state": states}, protected


def _replicate_for(tensor: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Put a rank-identical value on the same mesh as a sharded parameter."""
    if hasattr(reference, "device_mesh") and not hasattr(tensor, "device_mesh"):
        from torch.distributed.tensor import (
            DTensor,
            Replicate,
        )

        mesh = reference.device_mesh
        return DTensor.from_local(tensor, mesh, [Replicate()] * mesh.ndim)
    return tensor


def restore_physmuon_state(optimizer: Optimizer, protected: _ProtectedState) -> None:
    """Restore values on their owner's device, keeping distributed tensor layouts."""
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param not in protected:
                continue
            for key, value in protected[param].items():
                if isinstance(value, torch.Tensor):
                    tensor = value.detach().to(
                        device=param.device, dtype=torch.float32, copy=True
                    )
                else:
                    tensor = torch.tensor(
                        value, device=param.device, dtype=torch.float32
                    )
                if key in ("pm_drift", "pm_osc", "magma_score"):
                    tensor = _replicate_for(tensor, param)
                optimizer.state[param][key] = tensor


def _compute_budget_inv_sqrt(
    heat: torch.Tensor,
    lam: float,
    clamp: float,
) -> torch.Tensor:
    """Compute ``g^{-1/2}`` or ``h^{-1/2}`` diagonal budget metric factors.

    Given row or column gradient-fluctuation EMA ``heat`` of shape
    ``(batch_size, dim)``, normalizes by the per-slice channel mean, raises
    to ``lam``, clamps to ``[1 / clamp, clamp]``, and returns the inverse
    square root.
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
    """Apply post-NS output-budget weighting ``B^{-1/2} P A^{-1/2}`` with norm preservation."""
    p_fp32 = orth_slice.float()
    d_fp32 = p_fp32 * bi[:, :, None] * ai[:, None, :]
    p_norm = p_fp32.norm(dim=(-2, -1), keepdim=True)
    d_norm = d_fp32.norm(dim=(-2, -1), keepdim=True)
    scaled = (d_fp32 * (p_norm / (d_norm + PHYSMUON_BUDGET_NORM_EPS))).to(
        dtype=orth_slice.dtype
    )
    return torch.where(active_mask, scaled, orth_slice)


_BudgetObservation = (
    tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
)


class DDPPhysMuonBudgetHook:
    """DDP communication hook measuring per-channel gradient fluctuations for Change 2.

    During DDP backward all-reduce, records each Muon-routed matrix parameter's
    rank-local squared deviation ``(g_rank - g_mean)^2`` averaged across columns
    and rows. Calling :meth:`sync_to_optimizer` before ``optimizer.step()``
    averages these vectors across ranks in one collective and stages them into
    the local ``HybridMuonOptimizer`` (compatible with both ``zero_stage=0``
    and ``zero_stage=1`` / ``ZeroRedundancyOptimizer``).
    """

    def __init__(
        self,
        ddp_module: torch.nn.parallel.DistributedDataParallel,
        optimizer: Optimizer,
        *,
        full_param_groups: Sequence[dict[str, Any]] | None = None,
        base_hook: Callable | None = None,
        base_state: Any = None,
        register: bool = True,
    ) -> None:
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import (
            allreduce_hook,
        )

        self.optimizer = getattr(optimizer, "optim", optimizer)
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
        for group in groups:
            mode = str(group.get("muon_mode", self.optimizer.defaults["muon_mode"]))
            for param in group["params"]:
                pid = id(param)
                if not param.requires_grad or pid not in names:
                    continue
                name = (
                    self.optimizer._param_name_map.get(pid, f"module.{names[pid]}")
                    if self.optimizer._has_param_names
                    else None
                )
                if get_adam_route(
                    name
                ) != "muon" or self.optimizer._matches_adam_pattern(name):
                    continue
                shape = get_effective_shape(param.shape)
                spec = get_matrix_view_shape(shape, mode)
                if spec is None:
                    continue
                batch, rows, cols = spec
                col = offset + batch * rows
                count = col + batch * cols
                self._slots.append((offset, col, count))
                offset = count + 1
                self._tracked_specs[pid] = spec
                self._tracked_params.append(param)
        self._packed_size = offset
        if register:
            ddp_module.register_comm_hook(
                state=self, hook=_ddp_physmuon_budget_comm_hook
            )
        # DDP buckets contain zero placeholders for locally unused parameters.
        for param in self._tracked_params:
            param.register_post_accumulate_grad_hook(self._mark_used)

    def _mark_used(self, param: torch.Tensor) -> None:
        if param.grad is not None:
            self._locally_used.add(id(param))

    def set_step(self, step: int | None) -> None:
        """Start a backward with a shared, zero-based committed-update count."""
        self._step = step
        self._raw.clear()
        self._locally_used.clear()

    def _tracking(self) -> bool:
        if self._step is None:
            return self.optimizer.should_track_grad_fluctuations()
        return self.optimizer.should_track_grad_fluctuations(self._step)

    def sync_to_optimizer(self, optimizer: HybridMuonOptimizer | None = None) -> None:
        """Reduce one fixed layout, then submit fully observed local parameters."""
        target = self.optimizer if optimizer is None else optimizer
        used, self._locally_used = self._locally_used, set()
        raw, self._raw = self._raw, {}
        if not self._tracking() or not self._tracked_params:
            return

        packed = torch.zeros(
            self._packed_size,
            device=self._tracked_params[0].device,
            dtype=torch.float32,
        )
        for param, (row, col, count) in zip(
            self._tracked_params, self._slots, strict=True
        ):
            pid = id(param)
            if pid in raw:
                r, c = raw[pid]
                packed[row:col].copy_(r.flatten())
                packed[col:count].copy_(c.flatten())
            if pid in used:
                packed[count] = 1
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
        # The channel observations are views. Average them after reading the counts.
        packed.div_(world)
        target.observe_grad_fluctuations(observations)


def _ddp_physmuon_budget_comm_hook(
    state: DDPPhysMuonBudgetHook,
    bucket: dist.GradBucket,
) -> torch.futures.Future[torch.Tensor]:
    """Measure local deviations around the result of the underlying DDP hook."""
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


# PEP 563 (``from __future__ import annotations``) stringifies annotations,
# which trips ``DDP._check_comm_hook`` unless the runtime annotation objects
# match ``dist.GradBucket`` and ``torch.futures.Future[torch.Tensor]``.
if hasattr(dist, "GradBucket"):
    _ddp_physmuon_budget_comm_hook.__annotations__["bucket"] = dist.GradBucket
    _ddp_physmuon_budget_comm_hook.__annotations__["return"] = torch.futures.Future[
        torch.Tensor
    ]


_GradientSignature = tuple[int, ...]


@dataclass(slots=True)
class _CudaGraphStep:
    """Captured optimizer step for one gradient-owner signature."""

    graph: torch.cuda.CUDAGraph
    static_grads: tuple[torch.Tensor, ...]


# ============================================================================
# Triton-accelerated symmetric matmul kernel (from flash-muon [4])
# ============================================================================

if TRITON_AVAILABLE:

    def _get_autotune_config():  # noqa: ANN202
        return [
            triton.Config(
                {
                    "BLOCK_SIZE_M": blk_m,
                    "BLOCK_SIZE_K": blk_k,
                    "GROUP_SIZE_M": 8,
                },
                num_stages=n_stages,
                num_warps=n_warps,
            )
            for blk_m in [32, 64, 128]
            for blk_k in [32, 64]
            for n_stages in [3, 4, 5]
            for n_warps in [4, 8]
        ]

    @triton.autotune(configs=_get_autotune_config(), key=["M", "K"])
    @triton.jit
    def _mmt_kernel(
        x,  # noqa: ANN001
        y,  # noqa: ANN001
        M,  # noqa: ANN001
        K,  # noqa: ANN001
        stride_xm,  # noqa: ANN001
        stride_xk,  # noqa: ANN001
        stride_ym,  # noqa: ANN001
        stride_yn,  # noqa: ANN001
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ) -> None:
        """Compute y = x @ x.T, exploiting symmetry (upper triangle only)."""
        pid = tl.program_id(axis=0)
        num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        # Skip lower triangle — mirror from upper triangle instead
        if pid_m > pid_n:
            return

        offs_xm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_xn = (pid_n * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = x + (offs_xm[:, None] * stride_xm + offs_k[None, :] * stride_xk)
        b_ptrs = x + (offs_xn[:, None] * stride_xm + offs_k[None, :] * stride_xk)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_M), dtype=tl.float32)
        for k in range(tl.cdiv(K, BLOCK_SIZE_K)):
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
            accumulator = tl.dot(a, tl.permute(b, (1, 0)), accumulator)
            a_ptrs += BLOCK_SIZE_K * stride_xk
            b_ptrs += BLOCK_SIZE_K * stride_xk

        c = accumulator.to(x.dtype.element_ty)
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        c_ptrs = y + stride_ym * offs_cm[:, None] + stride_yn * offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < M)
        tl.store(c_ptrs, c, mask=c_mask)

        # Transpose-and-copy: mirror upper triangle to lower
        if pid_m < pid_n:
            ct_ptrs = y + stride_ym * offs_cn[:, None] + stride_yn * offs_cm[None, :]
            ct_mask = (offs_cn[:, None] < M) & (offs_cm[None, :] < M)
            tl.store(ct_ptrs, tl.permute(c, (1, 0)), mask=ct_mask)

    def _matmul_transpose_assign(d_in: torch.Tensor, d_out: torch.Tensor) -> None:
        """Compute d_out = d_in @ d_in.T using triton symmetric matmul kernel."""
        d_in = d_in.contiguous()
        M, K = d_in.shape
        grid = lambda META: (  # noqa: E731
            triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(M, META["BLOCK_SIZE_M"]),
        )
        with torch.cuda.device(d_in.device.index):
            _mmt_kernel[grid](
                d_in,
                d_out,
                M,
                K,
                d_in.stride(0),
                d_in.stride(1),
                d_out.stride(0),
                d_out.stride(1),
            )


# ============================================================================
# Flash Newton-Schulz orthogonalization (triton-accelerated)
# ============================================================================


def _flash_newton_schulz_orth(
    G: torch.Tensor,
    buf1: torch.Tensor,
    buf2: torch.Tensor,
) -> torch.Tensor:
    """
    Orthogonalize a 2D matrix via two-stage Newton-Schulz with triton-accelerated
    symmetric matmul. Mathematically equivalent to ``_newton_schulz_orth``
    (same DeepSeek-V4 hybrid schedule: ``NS_STEPS_FAST`` fast iters followed
    by ``NS_STEPS_POLISH`` polish iters).

    Parameters
    ----------
    G : torch.Tensor
        Input 2D gradient/update matrix with shape (m, n).
    buf1 : torch.Tensor
        Pre-allocated buffer with shape (M, M) where M = min(m, n), in bfloat16.
    buf2 : torch.Tensor
        Pre-allocated buffer with shape (M, M) where M = min(m, n), in bfloat16.

    Returns
    -------
    torch.Tensor
        Orthogonalized matrix in bfloat16 with shape (m, n).
    """
    # === Step 1. Cast to bf16 and transpose tall matrices ===
    X = G.to(dtype=torch.bfloat16)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)

    # === Step 2. Normalize Frobenius norm to at most 1 ===
    X = X / X.norm(dim=(-2, -1), keepdim=True).clamp(min=NS_EPS)

    # === Step 3. Fast stage: drive sigma close to 1 ===
    fast_a, fast_b, fast_c = NS_COEFF_FAST
    for _ in range(NS_STEPS_FAST):
        _matmul_transpose_assign(X, buf1)  # buf1 = X @ X.T = A
        _matmul_transpose_assign(buf1, buf2)  # buf2 = A @ A.T = A² (A symmetric)
        B = fast_b * buf1 + fast_c * buf2
        X = fast_a * X + B @ X

    # === Step 4. Polish stage: exact Newton iteration around sigma=1 ===
    polish_a, polish_b, polish_c = NS_COEFF_POLISH
    for _ in range(NS_STEPS_POLISH):
        _matmul_transpose_assign(X, buf1)
        _matmul_transpose_assign(buf1, buf2)
        B = polish_b * buf1 + polish_c * buf2
        X = polish_a * X + B @ X

    # === Step 5. Transpose back if needed ===
    if transposed:
        X = X.transpose(-2, -1)

    return X


def _newton_schulz_orth(
    G: torch.Tensor,
) -> torch.Tensor:
    """
    Orthogonalize a 2D matrix via two-stage Newton-Schulz iteration.

    Mathematical formulation:
        X_0 = G / ||G||_F
        X_{k+1} = a*X_k + (b*A_k + c*A_k^2) @ X_k,  where A_k = X_k @ X_k^T

    Two-stage schedule (DeepSeek-V4 §2.4):
        * Fast stage (``NS_STEPS_FAST`` iters, ``NS_COEFF_FAST``):
          a=3.4445, b=-4.7750, c=2.0315 — rapid convergence to sigma ≈ 1.
        * Polish stage (``NS_STEPS_POLISH`` iters, ``NS_COEFF_POLISH``):
          a=2, b=-1.5, c=0.5 — exact Newton iteration pinning sigma to 1.
    """
    # === Step 1. Cast to bf16 and transpose tall matrices ===
    X = G.to(dtype=torch.bfloat16)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)

    # === Step 2. Normalize Frobenius norm to at most 1 ===
    X = X / X.norm(dim=(-2, -1), keepdim=True).clamp(min=NS_EPS)

    # === Step 3. Fast stage: drive sigma close to 1 ===
    fast_a, fast_b, fast_c = NS_COEFF_FAST
    for _ in range(NS_STEPS_FAST):
        A = torch.mm(X, X.transpose(-2, -1))
        gram_update = torch.addmm(A, A, A, beta=fast_b, alpha=fast_c)
        X = torch.addmm(X, gram_update, X, beta=fast_a, alpha=1.0)

    # === Step 4. Polish stage: exact Newton iteration around sigma=1 ===
    polish_a, polish_b, polish_c = NS_COEFF_POLISH
    for _ in range(NS_STEPS_POLISH):
        A = torch.mm(X, X.transpose(-2, -1))
        gram_update = torch.addmm(A, A, A, beta=polish_b, alpha=polish_c)
        X = torch.addmm(X, gram_update, X, beta=polish_a, alpha=1.0)

    # === Step 5. Transpose back if needed ===
    if transposed:
        X = X.transpose(-2, -1)

    return X


def _batched_newton_schulz_orth(
    G: torch.Tensor,
) -> torch.Tensor:
    """
    Orthogonalize a batch of matrices via two-stage Newton-Schulz iteration.

    Uses the same DeepSeek-V4 hybrid schedule as ``_newton_schulz_orth``:
    ``NS_STEPS_FAST`` fast iters with ``NS_COEFF_FAST`` followed by
    ``NS_STEPS_POLISH`` polish iters with ``NS_COEFF_POLISH``.

    Runs as plain eager launches: the whole optimizer step is captured into
    one CUDA graph, which absorbs the launch overhead of every iteration.

    Parameters
    ----------
    G : torch.Tensor
        Input tensor with shape (B, m, n), where B is batch size.

    Returns
    -------
    torch.Tensor
        Orthogonalized tensor in bfloat16 with shape (B, m, n).
    """
    # === Step 1. Validate and prepare matrix orientation ===
    if G.ndim != 3:
        raise ValueError("Batched Newton-Schulz expects a 3D tensor (B, m, n).")

    X = G.to(dtype=torch.bfloat16)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)

    # === Step 2. Normalize each slice by Frobenius norm ===
    X = X / X.norm(dim=(-2, -1), keepdim=True).clamp(min=NS_EPS)

    # === Step 3. Fast stage: drive sigma close to 1 ===
    fast_a, fast_b, fast_c = NS_COEFF_FAST
    for _ in range(NS_STEPS_FAST):
        A = torch.bmm(X, X.transpose(-2, -1))
        gram_update = torch.baddbmm(A, A, A, beta=fast_b, alpha=fast_c)
        X = torch.baddbmm(X, gram_update, X, beta=fast_a, alpha=1.0)

    # === Step 4. Polish stage: exact Newton iteration around sigma=1 ===
    polish_a, polish_b, polish_c = NS_COEFF_POLISH
    for _ in range(NS_STEPS_POLISH):
        A = torch.bmm(X, X.transpose(-2, -1))
        gram_update = torch.baddbmm(A, A, A, beta=polish_b, alpha=polish_c)
        X = torch.baddbmm(X, gram_update, X, beta=polish_a, alpha=1.0)

    # === Step 5. Restore original orientation ===
    if transposed:
        X = X.transpose(-2, -1)

    return X


class _GramNewtonSchulzOrthogonalizer:
    """
    Orthogonalize rectangular matrices with the fixed Gram Newton-Schulz setup
    used by HybridMuon.
    """

    def __init__(self) -> None:
        # Gram path uses NS_EPS (same numerical role as Standard NS norm clamp).
        # It intentionally does NOT share the smaller ADAM_EPS, because the
        # Polar-Express recipe normalizes before its first iteration and a
        # looser floor is safer under fp32→fp16 cast.
        self.ns_epsilon = float(NS_EPS)
        self.ns_coefficients = tuple(
            (float(a), float(b), float(c)) for a, b, c in POLAR_EXPRESS_COEFFICIENTS
        )
        self._restart_iteration_set = frozenset((2,))

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        """
        Orthogonalize a tensor of rectangular matrices.

        Runs as plain eager launches: the whole optimizer step is captured
        into one CUDA graph, which absorbs the launch overhead of every
        iteration and forbids nested graph or compiler regions inside.

        Parameters
        ----------
        X : torch.Tensor
            Input tensor with shape ``(m, n)``, ``(batch, m, n)``, or any tensor
            whose last two dimensions are matrix dimensions.

        Returns
        -------
        torch.Tensor
            Orthogonalized tensor with the same shape and dtype as ``X``.
        """
        return self._orthogonalize_impl(X)

    def _orthogonalize_impl(self, X: torch.Tensor) -> torch.Tensor:
        # === Step 1. Canonicalize leading batch dimensions ===
        original_shape = X.shape
        if X.ndim == 2:
            X = X.unsqueeze(0)
        elif X.ndim > 3:
            X = X.reshape(-1, *X.shape[-2:])

        # === Step 2. Normalize in float32 before Gram iteration ===
        original_dtype = X.dtype
        X = X.to(torch.float32)

        # === Step 3. Work on the wide-matrix orientation ===
        should_transpose = X.size(-2) > X.size(-1)
        if should_transpose:
            X = X.mT

        # === Step 4. Run Gram Newton-Schulz in float16 ===
        X = X / (X.norm(dim=(-2, -1), keepdim=True) + self.ns_epsilon)
        X = X.to(torch.float16)
        X = self._gram_newton_schulz(X)

        # === Step 5. Restore original orientation and dtype ===
        if should_transpose:
            X = X.mT

        return X.to(original_dtype).reshape(original_shape)

    def _gram_newton_schulz(self, X: torch.Tensor) -> torch.Tensor:
        # === Step 1. Initialize R_0 = X_0 @ X_0^T and the batch identity ===
        gram_matrix = torch.bmm(X, X.mT)
        batch_size = gram_matrix.size(0)
        identity = (
            torch.eye(
                gram_matrix.size(-1),
                device=X.device,
                dtype=X.dtype,
            )
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
            .contiguous()
        )
        transform = None

        identity = _replicate_for(identity, X)

        for idx, (coef_a, coef_b, coef_c) in enumerate(self.ns_coefficients):
            # === Step 2. Apply the configured restart boundary ===
            if idx in self._restart_iteration_set and idx != 0:
                X = torch.bmm(transform, X)
                gram_matrix = torch.bmm(X, X.mT)
                transform = None

            # === Step 3. Build Z_k = b * R_k + c * R_k^2 ===
            poly = torch.baddbmm(
                gram_matrix,
                gram_matrix,
                gram_matrix,
                beta=coef_b,
                alpha=coef_c,
            )
            # === Step 4. Accumulate Q_k ===
            if idx == 0 or idx in self._restart_iteration_set:
                # Q_k = Z_k + a * I
                transform = poly + coef_a * identity
            else:
                # Q_k = Q_{k-1} @ (Z_k + a * I) = a * Q_{k-1} + Q_{k-1} @ Z_k
                transform = torch.baddbmm(
                    transform,
                    transform,
                    poly,
                    beta=coef_a,
                    alpha=1.0,
                )

            if (
                idx < len(self.ns_coefficients) - 1
                and idx + 1 not in self._restart_iteration_set
            ):
                # RZ_k = a * R_k + R_k @ Z_k
                gram_poly = torch.baddbmm(
                    gram_matrix,
                    gram_matrix,
                    poly,
                    beta=coef_a,
                    alpha=1.0,
                )
                # R_{k+1} = a * RZ_k + Z_k @ RZ_k
                gram_matrix = torch.baddbmm(
                    gram_poly,
                    poly,
                    gram_poly,
                    beta=coef_a,
                    alpha=1.0,
                )

        # === Step 5. Apply the accumulated Q_last to the current X ===
        return torch.bmm(transform, X)


def _reshape_update_to_matrix_batch(
    update_tensor: torch.Tensor,
    batch_size: int,
    rows: int,
    cols: int,
) -> torch.Tensor:
    """
    View one update tensor as a batch of matrices.

    Parameters
    ----------
    update_tensor : torch.Tensor
        Update tensor for a single parameter.
    batch_size : int
        Number of matrix slices represented by the parameter.
    rows : int
        Matrix row count for each slice.
    cols : int
        Matrix column count for each slice.

    Returns
    -------
    torch.Tensor
        Tensor with shape ``(batch_size, rows, cols)``.
    """
    if update_tensor.is_contiguous():
        return update_tensor.view(batch_size, rows, cols)
    return update_tensor.reshape(batch_size, rows, cols).contiguous()


def _compute_muon_nesterov_updates(
    gradients: list[torch.Tensor],
    momentum_buffers: list[torch.Tensor],
    momentum: float,
    use_foreach: bool = False,
) -> list[torch.Tensor]:
    """
    Update Muon momentum buffers and return Nesterov updates.

    Parameters
    ----------
    gradients : list[torch.Tensor]
        Gradient tensors routed to the Muon path.
    momentum_buffers : list[torch.Tensor]
        Momentum buffers associated with ``gradients``.
    momentum : float
        Momentum coefficient.
    use_foreach : bool
        Use ``torch._foreach_*`` multi-tensor kernels when True.

    Returns
    -------
    list[torch.Tensor]
        Nesterov-style Muon updates with the same shapes as ``gradients``.
    """
    if use_foreach and len(gradients) > 1:
        # m_t = beta * m_{t-1} + (1 - beta) * g_t
        torch._foreach_lerp_(momentum_buffers, gradients, 1.0 - momentum)
        # update = lerp(g_t, m_t, beta) = beta * m_t + (1 - beta) * g_t
        return torch._foreach_lerp(gradients, momentum_buffers, momentum)
    # m_t = beta * m_{t-1} + (1 - beta) * g_t
    for momentum_buffer, grad in zip(momentum_buffers, gradients, strict=True):
        momentum_buffer.lerp_(grad, 1.0 - momentum)
    # update = beta * m_t + (1 - beta) * g_t
    return [
        torch.lerp(grad, momentum_buffer, momentum)
        for grad, momentum_buffer in zip(gradients, momentum_buffers, strict=True)
    ]


def adam_route_patterns(models: Iterable[Any]) -> list[str]:
    """
    Collect the AdamW name patterns declared by the task models.

    Parameters
    ----------
    models : Iterable[Any]
        The task models, each declaring ``adam_route_patterns``.

    Returns
    -------
    list[str]
        Sorted union of the declared patterns.
    """
    return sorted(
        {pattern for model in models for pattern in model.adam_route_patterns()}
    )


def get_adam_route(
    param_name: str | None,
) -> str:
    """
    Determine the optimizer route for a parameter based on its name.

    Parameters
    ----------
    param_name : str | None
        Parameter name. If None, fallback behavior treats parameter as
        matrix (Muon-eligible).

    Returns
    -------
    str
        ``"muon"`` if this parameter is eligible as matrix weight by name,
        ``"adam"`` for Adam path (no weight decay),
        ``"adamw"`` for AdamW path (decoupled weight decay).

    Notes
    -----
    Name-based routing rules (case-insensitive, applied to the final
    effective name segment after stripping trailing numeric ParameterList
    indices):

    1. Is ``"b"`` or contains ``"bias"`` -> ``"adam"`` (no weight decay).
    2. Starts with ``"adam_"`` -> ``"adam"`` (no weight decay).
       Typical: norm scales, radial frequencies.
    3. Starts with ``"adamw_"`` -> ``"adamw"`` (decoupled weight decay).
       Typical: LayerScale parameters.
    4. Otherwise -> ``"muon"`` (eligible for Muon).
    """
    if param_name is None:
        return "muon"
    param_name_lower = param_name.lower()
    name_segments = param_name_lower.split(".")
    leaf_name_idx = len(name_segments) - 1
    while leaf_name_idx > 0 and name_segments[leaf_name_idx].isdigit():
        leaf_name_idx -= 1
    leaf_name = name_segments[leaf_name_idx]
    if leaf_name == "b" or "bias" in leaf_name:
        return "adam"
    if leaf_name.startswith("adam_"):
        return "adam"
    if leaf_name.startswith("adamw_"):
        return "adamw"
    return "muon"


def get_effective_shape(
    shape: torch.Size | tuple[int, ...],
) -> tuple[int, ...]:
    """
    Remove singleton dimensions from a tensor shape for routing decisions.

    Parameters
    ----------
    shape
        Original tensor shape.

    Returns
    -------
    tuple[int, ...]
        Shape without dimensions equal to 1.
        If all dims are 1, returns ``(1,)``.
    """
    effective = tuple(int(dim) for dim in shape if int(dim) != 1)
    if len(effective) == 0:
        return (1,)
    return effective


def get_matrix_view_shape(
    effective_shape: tuple[int, ...],
    muon_mode: str,
) -> tuple[int, int, int] | None:
    """
    Derive Muon matrix-view shape from effective tensor shape.

    Parameters
    ----------
    effective_shape
        Shape with singleton dimensions removed.
    muon_mode
        One of {"2d", "flat", "slice"}.

    Returns
    -------
    tuple[int, int, int] | None
        ``(batch_size, rows, cols)`` when Muon is applicable, otherwise ``None``.
    """
    if len(effective_shape) < 2:
        return None

    if muon_mode == "2d":
        if len(effective_shape) != 2:
            return None
        return (1, int(effective_shape[-2]), int(effective_shape[-1]))
    if muon_mode == "flat":
        rows = int(math.prod(effective_shape[:-1]))
        cols = int(effective_shape[-1])
        return (1, rows, cols)
    if muon_mode == "slice":
        if len(effective_shape) == 2:
            return (1, int(effective_shape[-2]), int(effective_shape[-1]))
        batch_size = int(math.prod(effective_shape[:-2]))
        rows = int(effective_shape[-2])
        cols = int(effective_shape[-1])
        return (batch_size, rows, cols)
    raise ValueError(f"Invalid muon_mode '{muon_mode}'. Use '2d', 'flat', or 'slice'.")


class HybridMuonOptimizer(Optimizer):
    """
    HybridMuon optimizer with 1D Adam path and matrix Muon path.

    This optimizer applies different update rules based on parameter dimensionality,
    parameter names, and ``muon_mode``:
    - Parameters with final effective name segment equal to ``b``, containing
      ``bias``, or starting with ``adam_`` (case-insensitive): standard Adam
      update.
    - Parameters with final effective name segment starting with ``adamw_``
      (case-insensitive): Adam with decoupled weight decay (AdamW-style).
    - Matrix parameters whose full name contains one of ``adam_patterns``:
      Adam with decoupled weight decay instead of Muon.
    - 1D parameters: standard Adam update.
    - Parameters are routed by effective shape (singleton dimensions removed).
    - ``muon_mode="2d"``:
      - effective rank 2 parameters use Muon.
      - effective rank >2 parameters use Adam.
    - ``muon_mode="flat"``:
      - effective rank >=2 parameters use flattened matrix-view Muon.
    - ``muon_mode="slice"``:
      - effective rank 2 parameters use Muon.
      - effective rank >=3 parameters apply Muon independently on each trailing
        ``(m, n)`` slice.

    Naming convention for explicit Adam routing:
    - Parameters representing bias terms should use ``b`` or include ``bias``
      in their final effective name segment (case-insensitive).
    - Parameters that are not semantic bias but should still use Adam should
      use an ``adam_`` prefix in their final effective name segment
      (case-insensitive).
    - Parameters that should use Adam with decoupled weight decay should use
      an ``adamw_`` prefix in their final effective name segment
      (case-insensitive).

    This hybrid approach is effective because Muon's orthogonalization is designed
    for weight matrices, while Adam is more suitable for biases and normalization params.

    Update Rules
    ------------
    Muon (>=2D params):
        1. Momentum update: m_t = beta*m_{t-1} + (1-beta)*g_t
        2. Nesterov lookahead: update = beta*m_t + (1-beta)*g_t
        3. Newton-Schulz orthogonalization: orth = NS(update)
        4. Scaling: scale = coeff*sqrt(max(m,n)) or sqrt(max(1, m/n))
        5. Parameter update: theta -= lr * scale * orth

    Adam:
        Standard Adam with bias correction, all computations in float32.
        Decoupled weight decay is applied only to >=2D Adam-routed parameters.

    Parameters
    ----------
    params : iterable
        Iterable of parameters to optimize.
    lr : float
        Learning rate.
    momentum : float
        Momentum coefficient for Muon with default 0.95.
    weight_decay : float
        Weight decay coefficient with default 0.001.
        Applied to Muon-routed parameters and >=2D Adam-routed parameters
        with AdamW-style decoupled decay. Not applied to 1D Adam parameters.
    adam_betas : tuple[float, float]
        Adam beta coefficients with default (0.9, 0.95).
    adam_patterns : Sequence[str]
        Case-insensitive substrings of full parameter names. Matrix parameters
        whose name contains one of them take the AdamW path (decoupled weight
        decay) instead of Muon; vector parameters are on Adam regardless.
        The trainer fills this from the model's ``adam_route_patterns`` — the
        tensors that only a small part of the data constrains, such as the
        layers reading a descriptor's radial basis or the fitting network.
    lr_adjust : float
        Learning rate adjustment mode for Muon scaling and Adam learning rate.
        - If lr_adjust <= 0: use match-RMS scaling for Muon,
          scale = lr_adjust_coeff * sqrt(max(m, n)). Adam uses lr directly.
        - If lr_adjust > 0: use rectangular correction for Muon,
          scale = sqrt(max(1.0, m/n)). Adam uses lr/lr_adjust.
        Default is 0.0 (match-RMS scaling).
    lr_adjust_coeff : float
        Coefficient with default 0.18 for match-RMS scaling when
        ``lr_adjust <= 0``:
        ``scale = lr_adjust_coeff * sqrt(max(m, n))``.
        0.18 is the value calibrated by DeepSeek-V4 so that Muon's
        per-element update RMS matches AdamW's typical RMS, enabling
        reuse of AdamW learning rates across both paths. The Moonlight
        reference uses 0.2; both are empirically viable.
    muon_mode : str
        Muon routing mode with default ``"slice"``.
        - ``"2d"``: only 2D parameters are Muon candidates.
        - ``"flat"``: >=2D parameters use flattened matrix-view routing.
        - ``"slice"``: >=3D parameters use per-slice Muon routing on last two dims.
    named_parameters : iterable[tuple[str, torch.Tensor]] | None
        Optional named parameter iterable used for name-based routing.
        Parameters with final effective name segment equal to ``b``, containing
        ``bias``, or starting with ``adam_`` (case-insensitive) are forced to
        Adam (no weight decay). Parameters starting with ``adamw_`` are forced
        to AdamW-style decoupled decay path.
    enable_gram : bool
        Enable the compiled Gram Newton-Schulz path for rectangular Muon
        matrices. Square matrices continue to use the current standard
        Newton-Schulz implementation. Default is True.
    flash_muon : bool
        Enable triton-accelerated Newton-Schulz orthogonalization.
        Requires triton and CUDA. Falls back to PyTorch implementation
        when triton is unavailable or running on CPU. Ignored when
        ``enable_gram=True``.
        Default is True.
    magma_muon : bool
        Enable Magma-lite damping on Muon updates with default True.
        This computes momentum-gradient cosine alignment per Muon block,
        applies EMA smoothing, and rescales Muon updates in [0.1, 1.0].
        Adam/AdamW paths are unchanged. Empirically beneficial for
        MLIP / SeZM training under heavy-tailed gradient noise from
        conservative-force (second-order) autograd.
    physmuon : bool
        Enable the optimizer-side PhysMuon extensions on the Muon route [8]:
        two relaxation modes (change 1), oscillation-gated readout (change 3),
        step-0 background tracking (change 4), and an optional spike guard.
        When False (default), HybridMuon uses its standard single-EMA
        momentum bit-for-bit. When True, from ``physmuon_start_step`` onward
        the Muon momentum is replaced by a convex combination of a fast EMA
        (``physmuon_beta_fast``) and a slow EMA (``physmuon_beta_slow``).
        Parameter routing (including ``adam_``/``adamw_`` prefixes and
        ``adam_patterns``), Adam/AdamW paths, Newton-Schulz orthogonalization,
        Magma-lite damping, and weight decay are unchanged.
    physmuon_start_step : int
        Zero-based optimizer step at which the Muon readout switches from
        the baseline single-EMA momentum to the two-mode memory. Default 0
        when constructed directly; the DeePMD-kit trainer computes it from
        ``physmuon_start_ratio * num_steps`` unless explicitly overridden.
    physmuon_beta_fast : float
        EMA decay of the fast relaxation mode. Default 0.90.
    physmuon_beta_slow : float
        EMA decay of the slow relaxation mode. Default 0.995.
    physmuon_w_fast : float
        Fixed fast-mode readout weight used when ``physmuon_gate=False``.
        Setting ``physmuon_w_fast=0.0`` with ``physmuon_gate=False`` gives a
        staged fast-to-slow schedule (baseline momentum before
        ``physmuon_start_step``, slow mode alone afterward). Default 0.3.
    physmuon_gate : bool
        Enable oscillation-gated readout (change 3 in [8]) to adapt the
        fast-mode weight per parameter tensor as
        ``w = physmuon_w_max * clamp(1 - rho_f * o / d, 0, 1)``, where
        ``rho_f = (1 - beta_fast) / (1 + beta_fast)``, ``o`` is the EMA of
        ``max(0, -cos(g, m_fast))``, and ``d`` is the EMA of
        ``||m_slow|| / ||g||``. Default True.
    physmuon_w_max : float
        Upper bound on the gated fast-mode weight when
        ``physmuon_gate=True``. Default 0.3 (recommended for interatomic
        potentials).
    physmuon_gate_beta : float
        EMA decay for the gate oscillation and drift statistics. Default 0.9.
    physmuon_shadow : bool
        Track the fast/slow modes and gate statistics from step 0 (change 4
        in [8]). Before ``physmuon_start_step``, the parameter update stays
        identical to baseline HybridMuon while the two modes warm up in the
        background. When False, both modes are seeded from the live
        single-EMA momentum buffer at ``physmuon_start_step``. Default True.
    physmuon_budget : bool
        Enable fluctuation-calibrated output budget (change 2 in [8]). When
        True and gradient fluctuation statistics are supplied (automatically
        via :meth:`register_ddp_budget_hook` under multi-rank DDP, or manually
        via :meth:`observe_grad_fluctuations`), weights Newton-Schulz inputs
        and outputs by diagonal channel metrics ``g^{-1/2}`` and ``h^{-1/2}``
        built from row/column gradient-noise variance EMAs, preserving the
        orthogonalized Frobenius norm. Requires ``physmuon=True``. Default
        False.
    physmuon_budget_lam : float
        Exponent ``lambda >= 0`` for the output-budget channel metric
        ``(heat / mean(heat)) ** lambda``. Default 0.5.
    physmuon_budget_clamp : float
        Symmetric clamp bound ``c >= 1`` restricting the output-budget metric
        entries to ``[1 / c, c]``. Default 2.0.
    physmuon_budget_beta : float
        EMA decay in ``[0, 1)`` for the row and column gradient-fluctuation
        statistics. Default 0.95.
    physmuon_spike_guard : float
        Optional heavy-tailed gradient safeguard threshold ``K`` (``0.0``
        disables; negative values raise ``ValueError``). When ``> 0.0`` (e.g.,
        ``10.0`` on large crystal datasets with heavy-tailed force gradients
        such as MPtrj), non-finite norms are flagged immediately, and once
        ``min(100, physmuon_spike_window)`` finite norms have been recorded
        with a positive running median, any step whose pre-clip global
        gradient norm exceeds ``K`` times that median leaves the slow mode
        unchanged while the fast mode and Nesterov term proceed normally.
        Default 0.0.
    physmuon_spike_window : int
        Sliding window size (in steps) for the spike-guard running median.
        Default 1000.

    Examples
    --------
    >>> optimizer = HybridMuonOptimizer(model.parameters(), lr=5e-4)
    >>> for epoch in range(epochs):
    ...     optimizer.zero_grad()
    ...     loss.backward()
    ...     optimizer.step()
    """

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
        physmuon: bool | None = None,
        physmuon_start_step: int = 0,
        physmuon_beta_fast: float = 0.90,
        physmuon_beta_slow: float = 0.995,
        physmuon_w_fast: float = 0.3,
        physmuon_gate: bool = True,
        physmuon_w_max: float = 0.3,
        physmuon_gate_beta: float = 0.9,
        physmuon_shadow: bool = True,
        physmuon_budget: bool | None = None,
        physmuon_budget_lam: float = 0.5,
        physmuon_budget_clamp: float = 2.0,
        physmuon_budget_beta: float = 0.95,
        physmuon_spike_guard: float = 0.0,
        physmuon_spike_window: int = 1000,
    ) -> None:
        # === Step 1. Validate routing mode ===
        muon_mode = str(muon_mode).lower()
        if muon_mode not in {"2d", "flat", "slice"}:
            raise ValueError(
                f"Invalid muon_mode '{muon_mode}'. Use '2d', 'flat', or 'slice'."
            )

        # === Step 2. Register optimizer defaults ===
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "adam_betas": adam_betas,
            "lr_adjust": lr_adjust,
            "lr_adjust_coeff": lr_adjust_coeff,
            "muon_mode": muon_mode,
            "enable_gram": bool(enable_gram),
            "magma_muon": bool(magma_muon),
            "physmuon": bool(physmuon),
            "physmuon_start_step": int(physmuon_start_step),
            "physmuon_beta_fast": float(physmuon_beta_fast),
            "physmuon_beta_slow": float(physmuon_beta_slow),
            "physmuon_w_fast": float(physmuon_w_fast),
            "physmuon_gate": bool(physmuon_gate),
            "physmuon_w_max": float(physmuon_w_max),
            "physmuon_gate_beta": float(physmuon_gate_beta),
            "physmuon_shadow": bool(physmuon_shadow),
            "physmuon_budget": bool(physmuon_budget),
            "physmuon_budget_lam": float(physmuon_budget_lam),
            "physmuon_budget_clamp": float(physmuon_budget_clamp),
            "physmuon_budget_beta": float(physmuon_budget_beta),
            "physmuon_spike_guard": float(physmuon_spike_guard),
            "physmuon_spike_window": int(physmuon_spike_window),
        }
        self._requested_flags = {
            "physmuon": physmuon,
            "physmuon_budget": physmuon_budget,
        }
        self._explicit_disables: list[set[str]] = []
        self._explicit_enables: list[set[str]] = []
        self._explicit_budget_hparams: list[set[str]] = []
        self._defer_physmuon_finalize = False
        super().__init__(params, defaults)
        for group in self.param_groups:
            self._validate_physmuon_group(group)

        # Optional pre-clip global gradient norm supplied by the trainer
        # before step() (used only when physmuon_spike_guard > 0).
        self._pending_grad_norm: torch.Tensor | float | None = None
        # Optional per-parameter (row_var, col_var) fluctuation observations
        # supplied before step() when physmuon_budget=True, plus persistent
        # device staging buffers for CUDA-graph replay.
        self._pending_fluctuations: (
            Mapping[torch.nn.Parameter, _BudgetObservation] | None
        ) = None
        self._budget_inputs: dict[
            int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}

        # === Step 3. Build parameter id -> name mapping ===
        # Name patterns, like the names themselves, are routing configuration
        # of this run and stay out of ``defaults`` and the optimizer state.
        self._adam_patterns = tuple(str(p).lower() for p in adam_patterns)
        self._has_param_names = False
        self._param_name_map: dict[int, str] = {}
        if named_parameters is not None:
            self.set_param_names(named_parameters)

        # Static parameter routing: built once on first step() call.
        self._routing_built = False
        self._routing: list[dict[str, Any]] = []

        # === Step 4. Flash-Muon setup ===
        self._use_flash = flash_muon and TRITON_AVAILABLE
        # Lazily allocated NS iteration buffers, keyed by (M, device)
        self._ns_buffers: dict[
            tuple[int, torch.device],
            tuple[torch.Tensor, torch.Tensor],
        ] = {}
        self._gram_orthogonalizer: _GramNewtonSchulzOrthogonalizer | None = None

        # === Step 5. Foreach acceleration ===
        # Defaults to True for single-GPU / DDP / ZeRO-1 (plain tensors). Callers
        # that train under FSDP2 (``fully_shard``) should pass
        # ``use_foreach=False`` explicitly because several ``torch._foreach_*``
        # ops lack DTensor sharding propagation on older PyTorch builds.
        self._use_foreach = self._resolve_foreach(use_foreach)

        # === Step 6. Whole-step CUDA graphs ===
        # The optimizer update is host-bound, so each gradient-owner signature
        # is captured after its own eager warmup and replayed thereafter.
        # Signatures share one graph memory pool and one static gradient buffer
        # per parameter: task-specific graphs are mutually exclusive and run on
        # the same stream, so their temporary allocations may safely alias.
        # A fixed Adam owner set uses one clock per parameter group. The first
        # owner-set change materializes equivalent per-parameter clocks, which
        # preserve eager semantics without slowing the common single-task path.
        # Parameters that are not plain CUDA tensors execute the same update
        # eagerly.
        self._graph_enabled = True
        self._graphs: dict[_GradientSignature, _CudaGraphStep] = {}
        self._graph_warmups: dict[_GradientSignature, int] = {}
        self._graph_params: tuple[torch.Tensor, ...] = ()
        self._static_grad_buffers: list[torch.Tensor | None] = []
        self._graph_pool: Any | None = None
        self._graph_capture_stream: torch.cuda.Stream | None = None
        self._adam_ones: dict[torch.device, torch.Tensor] = {}
        self._adam_param_indices: frozenset[int] = frozenset()
        self._adam_signature: _GradientSignature | None = None
        self._per_parameter_adam_clock = False
        self._bias_corrections_migrated = False

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Remember explicit opt-ins/opt-outs before the base class fills group defaults."""
        disabled = {
            key
            for key, default in self._requested_flags.items()
            if param_group.get(key, default) is False
        }
        enabled = {
            key
            for key, default in self._requested_flags.items()
            if param_group.get(key, default) is True
        }
        budget_overrides = {
            key
            for key in (
                "physmuon_budget_lam",
                "physmuon_budget_clamp",
                "physmuon_budget_beta",
            )
            if key in param_group
        }
        super().add_param_group(param_group)
        self._explicit_disables.append(disabled)
        self._explicit_enables.append(enabled)
        self._explicit_budget_hparams.append(budget_overrides)

    def _matches_adam_pattern(self, param_name: str | None) -> bool:
        """Return whether the full parameter name contains one of ``adam_patterns``."""
        if param_name is None or not self._adam_patterns:
            return False
        lowered = param_name.lower()
        return any(pattern in lowered for pattern in self._adam_patterns)

    def set_param_names(
        self, named_parameters: Iterable[tuple[str, torch.Tensor]]
    ) -> None:
        """
        Set runtime-only parameter names used for name-based routing.

        The mapping intentionally stays outside optimizer defaults and
        ``param_groups`` so optimizer checkpoints do not persist full
        ``(name, Parameter)`` tuples. Under ZeRO-1 this avoids gathering a
        duplicate model-sized object graph during ``consolidate_state_dict``.
        """
        self._has_param_names = True
        self._param_name_map = {
            id(param): str(name) for name, param in named_parameters
        }
        self._routing_built = False

    @staticmethod
    def _validate_physmuon_group(group: dict[str, Any]) -> None:
        """Validate PhysMuon hyperparameters for a parameter group."""
        if int(group.get("physmuon_start_step", 0)) < 0:
            raise ValueError(
                f"physmuon_start_step must be >= 0, got {group['physmuon_start_step']}."
            )
        for key in ("physmuon_beta_fast", "physmuon_beta_slow", "physmuon_gate_beta"):
            val = float(group.get(key, 0.0))
            if not (0.0 <= val < 1.0):
                raise ValueError(f"{key} must be in [0, 1), got {val}.")
        for key in ("physmuon_w_fast", "physmuon_w_max"):
            val = float(group.get(key, 0.0))
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{key} must be in [0, 1], got {val}.")
        budget_lam = float(group.get("physmuon_budget_lam", 0.5))
        if not math.isfinite(budget_lam) or budget_lam < 0.0:
            raise ValueError(
                f"physmuon_budget_lam must be finite and >= 0, got {budget_lam}."
            )
        budget_clamp = float(group.get("physmuon_budget_clamp", 2.0))
        if not math.isfinite(budget_clamp) or budget_clamp < 1.0:
            raise ValueError(
                f"physmuon_budget_clamp must be finite and >= 1, got {budget_clamp}."
            )
        budget_beta = float(group.get("physmuon_budget_beta", 0.95))
        if not math.isfinite(budget_beta) or not (0.0 <= budget_beta < 1.0):
            raise ValueError(
                f"physmuon_budget_beta must be in [0, 1), got {budget_beta}."
            )
        spike_guard = float(group.get("physmuon_spike_guard", 0.0))
        if not math.isfinite(spike_guard) or spike_guard < 0.0:
            raise ValueError(
                f"physmuon_spike_guard must be finite and >= 0, got {spike_guard}."
            )
        if int(group.get("physmuon_spike_window", 1000)) < 1:
            raise ValueError(
                "physmuon_spike_window must be >= 1, "
                f"got {group['physmuon_spike_window']}."
            )

    @property
    def needs_pre_clip_grad_norm(self) -> bool:
        """Return whether any group enables the PhysMuon spike guard."""
        return any(
            group.get("physmuon", False)
            and float(group.get("physmuon_spike_guard", 0.0)) > 0.0
            for group in self.param_groups
        )

    @property
    def needs_grad_fluctuations(self) -> bool:
        """Return whether any group enables the PhysMuon output budget."""
        return any(
            group.get("physmuon", False) and group.get("physmuon_budget", False)
            for group in self.param_groups
        )

    def should_track_grad_fluctuations(self, step: int | None = None) -> bool:
        """Return whether the next step should capture gradient fluctuations."""
        for group in self.param_groups:
            if not (
                group.get("physmuon", False) and group.get("physmuon_budget", False)
            ):
                continue
            if group.get("physmuon_shadow", True):
                return True
            t = int(group.get("pm_step", 0)) if step is None else step
            if t >= int(group["physmuon_start_step"]):
                return True
        return False

    def observe_grad_fluctuations(
        self,
        fluctuations: Mapping[torch.nn.Parameter, _BudgetObservation],
    ) -> None:
        """Stage per-parameter ``(row_var, col_var)`` fluctuations for the next ``step()``.

        An optional third scalar tensor marks whether all ranks observed the gradient.
        """
        self._pending_fluctuations = fluctuations

    @classmethod
    def register_ddp_budget_hook(
        cls,
        ddp_module: torch.nn.parallel.DistributedDataParallel,
        optimizer: Optimizer,
        *,
        full_param_groups: Sequence[dict[str, Any]] | None = None,
        base_hook: Callable | None = None,
        base_state: Any = None,
        register: bool = True,
    ) -> DDPPhysMuonBudgetHook:
        """Attach a DDP communication hook that feeds Change 2 gradient fluctuations."""
        return DDPPhysMuonBudgetHook(
            ddp_module,
            optimizer,
            full_param_groups=full_param_groups,
            base_hook=base_hook,
            base_state=base_state,
            register=register,
        )

    @staticmethod
    def compute_global_grad_norm(
        parameters: Iterable[torch.nn.Parameter],
        *,
        stable: bool = True,
    ) -> torch.Tensor:
        """Compute the model-wide L2 gradient norm without modifying gradients.

        Used by trainers when ``physmuon_spike_guard > 0`` and gradient
        clipping is disabled (``gradient_max_norm == 0``), ensuring that
        ZeRO-1 ranks observe the same model-wide pre-clip norm rather than
        their local parameter shard alone.
        """
        grads = [p.grad.detach() for p in parameters if p.grad is not None]
        if not grads:
            return torch.zeros((), dtype=torch.float64, device="cpu")
        if not stable:
            return torch.nn.utils.get_total_norm(grads, error_if_nonfinite=False)
        return HybridMuonOptimizer._compute_global_grad_norm(grads)

    @staticmethod
    def _compute_global_grad_norm(grads: Sequence[torch.Tensor]) -> torch.Tensor:
        """Scale before squaring; materialize only scalar norms for sharded grads."""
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

        def scalar_norm(g: torch.Tensor, order: float) -> torch.Tensor:
            norm = torch.linalg.vector_norm(g, ord=order)
            if hasattr(norm, "full_tensor"):
                norm = norm.full_tensor()
            return norm.to(device=first.device, dtype=torch.float64)

        scale = torch.stack([scalar_norm(g, float("inf")) for g in grads]).max()
        scale = torch.where(scale > 0, scale, scale.new_ones(()))
        scaled = [scalar_norm(g.double() / scale.to(g.device), 2.0) for g in grads]
        return scale * torch.linalg.vector_norm(torch.stack(scaled))

    def set_pre_clip_grad_norm(self, grad_norm: torch.Tensor | float | None) -> None:
        """Supply the pre-clip global gradient norm for the next ``step()``.

        Used only when ``physmuon=True`` and ``physmuon_spike_guard > 0``.
        Accepting a device tensor avoids any host-device synchronization on
        the training hot path.
        """
        self._pending_grad_norm = grad_norm

    def snapshot_physmuon_configs(self) -> list[dict[str, Any]]:
        """Snapshot requested PhysMuon config keys from each parameter group."""
        return [
            {key: group.get(key, self.defaults[key]) for key in _PHYSMUON_CONFIG_KEYS}
            for group in self.param_groups
        ]

    def finalize_physmuon_state_load(
        self,
        prior_pm_configs: list[dict[str, Any]],
        *,
        wrapper_param_groups: list[dict[str, Any]] | None = None,
        resume_step: int | None = None,
        has_saved_state: bool = True,
        current_config: Mapping[str, Any] | None = None,
    ) -> None:
        """Re-apply newly enabled PhysMuon opt-in and invalidate runtime caches.

        ``ZeroRedundancyOptimizer.load_state_dict`` populates ``self.state``
        and copies saved group dicts directly without invoking
        ``HybridMuonOptimizer.load_state_dict``. Calling this helper after
        loading a wrapped state dict preserves the requested PhysMuon opt-in
        when resuming a baseline checkpoint, preserves saved settings and
        counters when resuming an already-enabled PhysMuon checkpoint, and
        synchronizes migrated keys to ``wrapper_param_groups`` so the first
        wrapper ``step()`` does not overwrite them.
        """
        cfg_pm = current_config.get("physmuon") if current_config is not None else None
        cfg_bgt = (
            current_config.get("physmuon_budget")
            if current_config is not None
            else None
        )
        for idx, (group, prior_cfg) in enumerate(
            zip(self.param_groups, prior_pm_configs, strict=True)
        ):
            full_group = (
                group if wrapper_param_groups is None else wrapper_param_groups[idx]
            )
            saved_physmuon = (
                bool(group.get("physmuon", False)) if has_saved_state else False
            )
            saved_budget = (
                bool(group.get("physmuon_budget", False)) if has_saved_state else False
            )
            disabled = self._explicit_disables[idx]
            enabled = self._explicit_enables[idx]
            if "physmuon" in disabled:
                want_physmuon = False
            elif cfg_pm is not None:
                want_physmuon = bool(cfg_pm)
            elif "physmuon" in enabled:
                want_physmuon = True
            else:
                want_physmuon = saved_physmuon

            if not want_physmuon or "physmuon_budget" in disabled:
                want_budget = False
            elif cfg_bgt is not None:
                want_budget = bool(cfg_bgt)
            elif "physmuon_budget" in enabled:
                want_budget = True
            elif saved_physmuon:
                want_budget = saved_budget
            else:
                want_budget = False

            effective_prior = dict(prior_cfg)
            if current_config is not None:
                for bkey in (
                    "physmuon_budget_lam",
                    "physmuon_budget_clamp",
                    "physmuon_budget_beta",
                ):
                    if (
                        bkey not in self._explicit_budget_hparams[idx]
                        and current_config.get(bkey) is not None
                    ):
                        effective_prior[bkey] = float(current_config[bkey])

            if not saved_physmuon and want_physmuon:
                # Resuming a non-PhysMuon (or previously opted-out) checkpoint
                # with PhysMuon newly enabled: adopt the new configuration and
                # clear any stale pm_* runtime keys from an earlier run.
                group.update(effective_prior)
                group["physmuon"] = True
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
                        group[key] = effective_prior[key]
                group["physmuon"] = want_physmuon

            group["physmuon_budget"] = want_budget
            if saved_physmuon and want_physmuon and not saved_budget and want_budget:
                # Budget newly enabled on a checkpoint where it was off:
                # adopt requested budget hyperparameters and clear stale EMAs.
                for bkey in (
                    "physmuon_budget_lam",
                    "physmuon_budget_clamp",
                    "physmuon_budget_beta",
                ):
                    group[bkey] = effective_prior[bkey]
                for p in group["params"]:
                    st = self.state.get(p)
                    if st:
                        for rkey in _PHYSMUON_BUDGET_PARAM_KEYS:
                            st.pop(rkey, None)
            self._validate_physmuon_group(group)
            if (
                resume_step is not None
                and group.get("physmuon", False)
                and "pm_step" not in group
            ):
                group["pm_step"] = int(resume_step)
            # ZeRO broadcasts group tensors on CPU and copies outer settings back
            # into the inner optimizer before every update. Keep both in sync.
            if full_group["params"]:
                device = full_group["params"][0].device
                for key, dtype in _GROUP_TENSOR_DTYPES.items():
                    if key in group:
                        group[key] = torch.as_tensor(
                            group[key], device=device, dtype=dtype
                        ).clone()
            if wrapper_param_groups is not None:
                full_group.update(
                    {key: value for key, value in group.items() if key != "params"}
                )
        self._pending_grad_norm = None
        self._pending_fluctuations = None
        self._budget_inputs.clear()
        self._routing_built = False
        self._adam_signature = None
        self._per_parameter_adam_clock = False
        self._bias_corrections_migrated = False
        self._clear_cuda_graphs()

    def state_dict(self) -> dict[str, Any]:
        """Save each Adam owner's clock before ZeRO consolidates the shards."""
        saved = super().state_dict()
        if self._defer_physmuon_finalize:
            # DCP is requesting its load template, whose keys must match the source.
            return saved
        for group in saved["param_groups"]:
            if "beta1_pow_device" not in group or "beta2_pow_device" not in group:
                continue
            for pid in group["params"]:
                state = saved["state"].get(pid, {})
                if "exp_avg" in state and "bias_correction1" not in state:
                    saved["state"][pid] = {
                        **state,
                        "bias_correction1": (1.0 - group["beta1_pow_device"])
                        .detach()
                        .clone(),
                        "bias_correction2": (1.0 - group["beta2_pow_device"])
                        .detach()
                        .clone(),
                    }
        return saved

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """
        Load optimizer state and invalidate captured runtime state.

        Parameters
        ----------
        state_dict : dict[str, Any]
            Optimizer state returned by :meth:`state_dict`.
        """
        prior_pm_configs = self.snapshot_physmuon_configs()
        ordinary, protected = split_physmuon_state(state_dict, self.param_groups)
        super().load_state_dict(ordinary)
        restore_physmuon_state(self, protected)
        if not self._defer_physmuon_finalize:
            self.finalize_physmuon_state_load(prior_pm_configs)

    def _clear_cuda_graphs(self) -> None:
        """Discard captures whose tensor addresses or routing may be stale."""
        self._graphs.clear()
        self._graph_warmups.clear()
        self._static_grad_buffers = [None] * len(self._graph_params)
        self._graph_pool = None
        self._graph_capture_stream = None

    @staticmethod
    def _resolve_foreach(use_foreach: bool | None) -> bool:
        """Resolve the ``use_foreach`` flag for ``torch._foreach_*`` kernels.

        Foreach fuses per-parameter loops into single kernel launches,
        eliminating Python overhead. When ``use_foreach`` is ``None`` the
        default is ``True`` because plain ``torch.Tensor`` (single-GPU, DDP,
        ZeRO-1) always supports these ops; callers that hit DTensor dispatch
        errors under FSDP2 must pass ``use_foreach=False`` explicitly.
        """
        if use_foreach is not None:
            return bool(use_foreach)
        return True

    def _compute_magma_scales_merged(
        self,
        bucket_entries: list[
            tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]
        ],
        rows: int,
        cols: int,
    ) -> list[torch.Tensor]:
        """Compute Magma-lite scales for a merged bucket with variable batch_sizes.

        Like ``_compute_magma_scales_for_bucket`` but handles entries whose
        ``batch_size`` may differ (produced by the merged-bucket strategy that
        keys on ``(rows, cols)`` instead of ``(batch_size, rows, cols)``).
        """
        n = len(bucket_entries)
        if n == 0:
            return []
        if n == 1:
            entry, _, grad, momentum_buffer = bucket_entries[0]
            return [
                self._compute_magma_scale(
                    param=entry["param"],
                    grad=grad,
                    momentum_buffer=momentum_buffer,
                    batch_size=entry["batch_size"],
                    rows=rows,
                    cols=cols,
                )
            ]

        flat_dim = rows * cols
        grad_views: list[torch.Tensor] = []
        momentum_views: list[torch.Tensor] = []
        entry_batch_sizes: list[int] = []
        for entry, _, grad, momentum_buffer in bucket_entries:
            bs = entry["batch_size"]
            grad_views.append(grad.reshape(bs, flat_dim).to(dtype=torch.float32))
            momentum_views.append(
                momentum_buffer.reshape(bs, flat_dim).to(dtype=torch.float32)
            )
            entry_batch_sizes.append(bs)

        grad_cat = torch.cat(grad_views, dim=0)
        momentum_cat = torch.cat(momentum_views, dim=0)

        dot = (momentum_cat * grad_cat).sum(dim=1)
        denom = (momentum_cat.norm(dim=1) * grad_cat.norm(dim=1)).clamp(min=MAGMA_EPS)
        cosine = (dot / denom).clamp(-1.0, 1.0)
        raw_sigmoid = torch.sigmoid(cosine / MAGMA_TAU)
        raw_scores = (
            (raw_sigmoid - MAGMA_SIGMOID_MIN) / (MAGMA_SIGMOID_MAX - MAGMA_SIGMOID_MIN)
        ).clamp(0.0, 1.0)

        scales: list[torch.Tensor] = []
        offset = 0
        for idx, (entry, _, _, _) in enumerate(bucket_entries):
            bs = entry_batch_sizes[idx]
            param = entry["param"]
            state = self.state[param]
            magma_score = state.get("magma_score")
            if (
                magma_score is None
                or magma_score.ndim != 1
                or magma_score.numel() != bs
                or magma_score.device != param.device
            ):
                magma_score = param.new_full((bs,), 0.5, dtype=torch.float32)
                state["magma_score"] = magma_score
            elif magma_score.dtype != torch.float32:
                magma_score = magma_score.to(dtype=torch.float32, device=param.device)
                state["magma_score"] = magma_score
            magma_score.mul_(MAGMA_EMA_DECAY).add_(
                raw_scores[offset : offset + bs], alpha=(1.0 - MAGMA_EMA_DECAY)
            )
            scales.append(MAGMA_MIN_SCALE + (1.0 - MAGMA_MIN_SCALE) * magma_score)
            offset += bs

        return scales

    def _compute_magma_scale(
        self,
        param: torch.Tensor,
        grad: torch.Tensor,
        momentum_buffer: torch.Tensor,
        batch_size: int,
        rows: int,
        cols: int,
    ) -> torch.Tensor:
        """
        Compute Magma-lite Muon damping scales from momentum-gradient alignment.

        Implements a stabilized version of Magma (Momentum-Aligned Gradient Masking)
        adapted for MLIP force-field training. Computes block-wise alignment scores
        between Muon momentum and current gradients, applies EMA smoothing, and
        rescales Muon updates to improve stability under heavy-tailed gradient noise.

        Notes
        -----
        For each Muon block b:

        1. Compute cosine similarity between momentum and gradient:

           cos(b) = <μ_t^(b), g_t^(b)> / (||μ_t^(b)|| * ||g_t^(b)||)

        2. Apply sigmoid with range stretching to [0, 1]:

           s_raw^(b) = (sigmoid(cos(b) / τ) - s_min) / (s_max - s_min)

           where τ=2.0, s_min=sigmoid(-1/τ), s_max=sigmoid(1/τ).
           This stretches the narrow sigmoid range [0.38, 0.62] to [0, 1].

        3. Apply EMA smoothing:

           s̃_t^(b) = a * s̃_{t-1}^(b) + (1-a) * s_raw^(b)

           where a=0.9 (MAGMA_EMA_DECAY).

        4. Map to damping scale in [s_min_scale, 1.0]:

           scale^(b) = s_min_scale + (1 - s_min_scale) * s̃_t^(b)

           where s_min_scale=0.1 (MAGMA_MIN_SCALE).

        5. Apply damping to Muon update:

           Δ̃^(b) = scale^(b) * Δ^(b)  (soft scaling, no Bernoulli masking)

        Key differences from the original Magma paper:

        - Sigmoid range stretching: Paper uses raw sigmoid with narrow range [0.38, 0.62].
          We stretch to [0, 1] for better discrimination between aligned/misaligned blocks.
        - Soft scaling: Paper uses Bernoulli masking (50% skip probability).
          We use continuous soft scaling [0.1, 1.0] for stability in MLIP training.
        - Minimum scale: Paper allows scale=0 (complete skip).
          We enforce scale >= 0.1 to guarantee minimum learning rate.

        Parameters
        ----------
        param : torch.Tensor
            Parameter updated by Muon.
        grad : torch.Tensor
            Current gradient tensor with shape compatible with ``(batch_size, rows, cols)``.
        momentum_buffer : torch.Tensor
            Muon momentum buffer (updated m_t) with same shape as ``grad``.
        batch_size : int
            Number of Muon blocks (1 for 2d/flat mode, >1 for slice mode).
        rows : int
            Matrix row count per block.
        cols : int
            Matrix column count per block.

        Returns
        -------
        torch.Tensor
            Damping scales with shape (batch_size,) in [MAGMA_MIN_SCALE, 1.0].
        """
        # === Step 1. Restore or initialize EMA score state ===
        # The EMA advances in place on the persistent state tensor: a fresh
        # tensor rebound into the state dict is a host-side assignment that a
        # captured CUDA graph executes only at capture time, which would
        # freeze the EMA recursion at that step's value on every replay.
        state = self.state[param]
        magma_score = state.get("magma_score")
        if (
            magma_score is None
            or magma_score.ndim != 1
            or magma_score.numel() != batch_size
            or magma_score.device != param.device
        ):
            magma_score = param.new_full((batch_size,), 0.5, dtype=torch.float32)
            state["magma_score"] = magma_score
        elif magma_score.dtype != torch.float32:
            magma_score = magma_score.to(dtype=torch.float32, device=param.device)
            state["magma_score"] = magma_score

        # === Step 2. Build matrix-view for block-wise cosine ===
        grad_view = grad.reshape(batch_size, rows, cols).reshape(batch_size, -1)
        momentum_view = momentum_buffer.reshape(batch_size, rows, cols).reshape(
            batch_size, -1
        )
        grad_view = grad_view.to(dtype=torch.float32)
        momentum_view = momentum_view.to(dtype=torch.float32)

        # === Step 3. Compute cosine alignment with numerical protection ===
        dot = (momentum_view * grad_view).sum(dim=1)
        denom = (momentum_view.norm(dim=1) * grad_view.norm(dim=1)).clamp(min=MAGMA_EPS)
        cosine = (dot / denom).clamp(min=-1.0, max=1.0)

        # === Step 4. Sigmoid mapping + range stretching to [0, 1] ===
        raw_sigmoid = torch.sigmoid(cosine / MAGMA_TAU)
        raw_score = (raw_sigmoid - MAGMA_SIGMOID_MIN) / (
            MAGMA_SIGMOID_MAX - MAGMA_SIGMOID_MIN
        )
        raw_score = raw_score.clamp(min=0.0, max=1.0)

        # === Step 5. Update EMA score and convert to damping scale ===
        magma_score.mul_(MAGMA_EMA_DECAY).add_(raw_score, alpha=1.0 - MAGMA_EMA_DECAY)
        return MAGMA_MIN_SCALE + (1.0 - MAGMA_MIN_SCALE) * magma_score

    def _compute_magma_scales_for_bucket(
        self,
        bucket_entries: list[
            tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]
        ],
        batch_size: int,
        rows: int,
        cols: int,
    ) -> list[torch.Tensor]:
        """
        Compute Magma-lite damping scales for one Muon bucket in a batched way.

        Parameters
        ----------
        bucket_entries : list[tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]]
            Bucket entries as ``(entry, update_tensor, grad, momentum_buffer)``.
        batch_size : int
            Number of Muon blocks per parameter in this bucket.
        rows : int
            Matrix row count for this bucket.
        cols : int
            Matrix column count for this bucket.

        Returns
        -------
        list[torch.Tensor]
            Magma scales for each bucket entry. Each tensor has shape (batch_size,).
        """
        # === Step 0. Fast path for single-entry bucket ===
        if len(bucket_entries) == 1:
            entry, _update_tensor, grad, momentum_buffer = bucket_entries[0]
            return [
                self._compute_magma_scale(
                    param=entry["param"],
                    grad=grad,
                    momentum_buffer=momentum_buffer,
                    batch_size=batch_size,
                    rows=rows,
                    cols=cols,
                )
            ]

        # === Step 1. Build batched matrix views ===
        grad_views: list[torch.Tensor] = []
        momentum_views: list[torch.Tensor] = []
        for _, _, grad, momentum_buffer in bucket_entries:
            grad_view = grad.reshape(batch_size, rows, cols).reshape(batch_size, -1)
            momentum_view = momentum_buffer.reshape(batch_size, rows, cols).reshape(
                batch_size, -1
            )
            grad_views.append(grad_view.to(dtype=torch.float32))
            momentum_views.append(momentum_view.to(dtype=torch.float32))

        grad_batch = torch.stack(grad_views, dim=0)
        momentum_batch = torch.stack(momentum_views, dim=0)

        # === Step 2. Compute cosine alignment for all entries ===
        dot = (momentum_batch * grad_batch).sum(dim=2)
        denom = (momentum_batch.norm(dim=2) * grad_batch.norm(dim=2)).clamp(
            min=MAGMA_EPS
        )
        cosine = (dot / denom).clamp(min=-1.0, max=1.0)
        raw_sigmoid = torch.sigmoid(cosine / MAGMA_TAU)
        raw_scores = (raw_sigmoid - MAGMA_SIGMOID_MIN) / (
            MAGMA_SIGMOID_MAX - MAGMA_SIGMOID_MIN
        )
        raw_scores = raw_scores.clamp(min=0.0, max=1.0)

        # === Step 3. Update per-parameter EMA score state ===
        scales: list[torch.Tensor] = []
        for idx, (entry, _, _, _) in enumerate(bucket_entries):
            param = entry["param"]
            state = self.state[param]
            magma_score = state.get("magma_score")
            if (
                magma_score is None
                or magma_score.ndim != 1
                or magma_score.numel() != batch_size
                or magma_score.device != param.device
            ):
                magma_score = param.new_full((batch_size,), 0.5, dtype=torch.float32)
                state["magma_score"] = magma_score
            elif magma_score.dtype != torch.float32:
                magma_score = magma_score.to(dtype=torch.float32, device=param.device)
                state["magma_score"] = magma_score

            magma_score.mul_(MAGMA_EMA_DECAY).add_(
                raw_scores[idx], alpha=(1.0 - MAGMA_EMA_DECAY)
            )
            scales.append(MAGMA_MIN_SCALE + (1.0 - MAGMA_MIN_SCALE) * magma_score)

        return scales

    def _get_ns_buffers(
        self,
        M: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get or lazily allocate pre-allocated buffers for flash Newton-Schulz.

        Parameters
        ----------
        M : int
            Square buffer dimension (= min(rows, cols) of the update matrix).
        device : torch.device
            Target CUDA device.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            (buf1, buf2), each with shape (M, M) in bfloat16.
        """
        key = (M, device)
        if key not in self._ns_buffers:
            self._ns_buffers[key] = (
                torch.empty(M, M, dtype=torch.bfloat16, device=device),
                torch.empty(M, M, dtype=torch.bfloat16, device=device),
            )
        return self._ns_buffers[key]

    def _get_gram_orthogonalizer(self) -> _GramNewtonSchulzOrthogonalizer:
        """
        Lazily initialize the compiled Gram orthogonalizer.

        Returns
        -------
        _GramNewtonSchulzOrthogonalizer
            Shared Gram orthogonalizer instance for the optimizer.
        """
        if self._gram_orthogonalizer is None:
            self._gram_orthogonalizer = _GramNewtonSchulzOrthogonalizer()
        return self._gram_orthogonalizer

    def _process_merged_gram_buckets(
        self,
        gram_buckets: dict[
            tuple[int, int, torch.device, torch.dtype],
            list[tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]],
        ],
        lr_adjust: float,
        lr_adjust_coeff: float,
        magma_scales_map: dict[int, torch.Tensor],
        out_params: list[torch.Tensor],
        out_deltas: list[torch.Tensor],
        budget_scales_map: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
        | None = None,
    ) -> None:
        """Column-pad merge across rectangular buckets sharing the same min_dim.

        Rectangular Muon matrices with the same ``min(rows, cols)`` can be
        fused into a single Gram Newton-Schulz call by zero-padding the
        **column** (large) dimension to the group maximum.  This reduces the
        number of compiled Gram NS dispatches and improves GPU occupancy.

        Mathematical equivalence proof for column-padding:
        Both Standard NS and Gram NS operate on the wide orientation
        ``X  (m x n)``, ``m <= n``.  The Gram matrix is
        ``R = X @ X^T  (m x m)``.

        Let ``X_pad = [X | 0]  (m x (n+p))`` where the last p columns are
        zero.  Then:

        1. Frobenius norm is unchanged:
           ``||X_pad||_F = ||X||_F``
           because the zero columns contribute nothing.

        2. Gram matrix is unchanged:
           ``R_pad = X_pad @ X_pad^T = X @ X^T + 0 @ 0^T = R``

        3. Since all NS iterations (both standard quintic and Gram/Polar-
           Express) depend *only* on R (which is m x m regardless of n),
           every intermediate ``Q_k`` is identical.

        4. The restart step ``X_new = Q @ X_pad = [Q @ X | 0]`` also
           preserves the invariant ``R_new = Q @ R @ Q^T``, so subsequent
           iterations remain identical.

        5. The final output is ``Q_last @ X_pad = [Q_last @ X | 0]``.
           Truncating to the first n columns exactly recovers the
           unpadded result.

        **Constraint**: Only the *column* (large) dimension may be padded.
        Padding rows would change the size of R and break equivalence.

        Per-entry ``scale`` and Magma damping are applied *after* unpadding,
        since different original shapes have different ``max(rows, cols)``.
        The finished deltas are appended to ``out_params`` / ``out_deltas``;
        the caller applies every route's update as one multi-tensor kernel.
        """
        # --- Group rectangular buckets by (min_dim, device, dtype) ---
        super_buckets: dict[
            tuple[int, torch.device, torch.dtype],
            list[
                tuple[
                    int,
                    int,
                    bool,
                    list[
                        tuple[
                            dict[str, Any],
                            torch.Tensor,
                            torch.Tensor,
                            torch.Tensor,
                        ]
                    ],
                ]
            ],
        ] = {}

        for (rows, cols, dev, dt), bucket_entries in gram_buckets.items():
            min_dim = min(rows, cols)
            transposed = rows > cols
            sb_key = (min_dim, dev, dt)
            if sb_key not in super_buckets:
                super_buckets[sb_key] = []
            super_buckets[sb_key].append((rows, cols, transposed, bucket_entries))

        gram_orth = self._get_gram_orthogonalizer()

        for (_min_dim, _dev, _dt), sub_list in super_buckets.items():
            # Find the maximum large-dimension across all sub-buckets.
            padded_max_dim = max(max(r, c) for r, c, _, _ in sub_list)

            # Collect all matrices in wide orientation (min_dim, padded_max_dim).
            all_wide: list[torch.Tensor] = []
            # Track per-matrix metadata for the split-back phase.
            # Each entry: (param_entry, batch_size, orig_max_dim, was_transposed)
            all_meta: list[tuple[dict[str, Any], int, int, bool]] = []

            for rows, cols, was_transposed, bucket_entries in sub_list:
                orig_max_dim = max(rows, cols)
                for entry, update_tensor, _, _ in bucket_entries:
                    bs = entry["batch_size"]
                    mat = _reshape_update_to_matrix_batch(update_tensor, bs, rows, cols)
                    # Orient to wide: (bs, min_dim, orig_max_dim)
                    if was_transposed:
                        mat = mat.transpose(-2, -1)
                    # Pad columns if needed: (bs, min_dim, padded_max_dim)
                    pad_width = padded_max_dim - orig_max_dim
                    if pad_width > 0:
                        mat = torch.nn.functional.pad(mat, (0, pad_width))
                    all_wide.append(mat)
                    all_meta.append((entry, bs, orig_max_dim, was_transposed))

            # Single Gram NS call on the entire super-bucket.
            # Shape: (total_batch, min_dim, padded_max_dim)
            stacked = torch.cat(all_wide, dim=0)
            orthogonalized = gram_orth(stacked)

            # Split back, unpad, un-transpose, apply scale + Magma + update.
            offset = 0
            for entry, bs, orig_max_dim, was_transposed in all_meta:
                orth_slice = orthogonalized[offset : offset + bs]
                offset += bs

                # Unpad: keep only the first orig_max_dim columns.
                if orig_max_dim < padded_max_dim:
                    orth_slice = orth_slice[:, :, :orig_max_dim]

                # Un-transpose back to original (rows, cols) orientation.
                if was_transposed:
                    orth_slice = orth_slice.transpose(-2, -1)

                # Optional PhysMuon Change 2 post-NS output-budget weighting.
                if budget_scales_map:
                    budget_entry = budget_scales_map.get(id(entry["param"]))
                    if budget_entry is not None:
                        bi, ai, budget_active = budget_entry
                        orth_slice = _apply_budget_post_scale(
                            orth_slice, bi, ai, budget_active
                        )

                # Per-entry scale (depends on original max(rows, cols)).
                orig_rows, orig_cols = entry["rows"], entry["cols"]
                if lr_adjust <= 0:
                    scale = lr_adjust_coeff * math.sqrt(
                        float(max(orig_rows, orig_cols))
                    )
                else:
                    scale = max(1.0, orig_rows / orig_cols) ** 0.5
                orth_slice = orth_slice * scale

                # Per-entry Magma damping.
                magma_scale = magma_scales_map.get(id(entry["param"]))
                if magma_scale is not None:
                    orth_slice = orth_slice * magma_scale.view(bs, 1, 1).to(
                        dtype=orth_slice.dtype, device=orth_slice.device
                    )

                out_params.append(entry["param"])
                out_deltas.append(orth_slice.reshape(entry["param"].shape))

    def _build_param_routing(self) -> None:
        """
        Classify parameters into Muon, Adam, and AdamW routes (static routing).

        Routing logic:
        - name-based ``b``, ``bias``, or ``adam_`` route → Adam (no decay)
        - name-based ``adamw_`` prefix → AdamW (decoupled weight decay)
        - effective shape rank <2 → Adam (no decay)
        - non-matrix effective shape for current muon_mode → AdamW (decoupled)
        - remaining eligible matrix params → Muon path
        """
        if self._routing_built:
            return

        self._clear_cuda_graphs()
        self._routing = []
        for group in self.param_groups:
            muon_params: list[dict[str, Any]] = []
            adam_no_decay: list[dict[str, Any]] = []
            adam_decay: list[dict[str, Any]] = []

            muon_mode = group["muon_mode"]

            for p in group["params"]:
                param_name = self._param_name_map.get(id(p))

                # === Step 1. Name-based explicit route ===
                route = get_adam_route(param_name)
                if route == "adam":
                    adam_no_decay.append({"param": p, "name": param_name})
                    continue
                if route == "adamw":
                    adam_decay.append({"param": p, "name": param_name})
                    continue

                # === Step 2. Effective <2D parameters → Adam ===
                effective_shape = get_effective_shape(p.shape)
                if len(effective_shape) < 2:
                    adam_no_decay.append({"param": p, "name": param_name})
                    continue

                # === Step 3. Pattern-routed or non-matrix effective shape → AdamW-style ===
                # A parameter whose full name contains one of ``adam_patterns``
                # takes the Adam path with decoupled decay instead of Muon: the
                # orthogonalized Muon step moves every row of a matrix at the
                # same rate, including rows that only a small part of the data
                # constrains, whereas Adam moves a row in proportion to its own
                # gradient history.
                matrix_shape = get_matrix_view_shape(effective_shape, muon_mode)
                if matrix_shape is None or self._matches_adam_pattern(param_name):
                    adam_decay.append({"param": p, "name": param_name})
                    continue

                # === Step 4. Eligible matrix params → Muon ===
                batch_size, rows, cols = matrix_shape
                muon_params.append(
                    {
                        "param": p,
                        "name": param_name,
                        "batch_size": batch_size,
                        "rows": rows,
                        "cols": cols,
                    }
                )

            self._routing.append(
                {
                    "muon_params": muon_params,
                    "adam_no_decay": adam_no_decay,
                    "adam_decay": adam_decay,
                }
            )

        self._graph_params = tuple(
            p for group in self.param_groups for p in group["params"]
        )
        adam_param_ids = {
            id(entry["param"])
            for route in self._routing
            for key in ("adam_no_decay", "adam_decay")
            for entry in route[key]
        }
        self._adam_param_indices = frozenset(
            index
            for index, param in enumerate(self._graph_params)
            if id(param) in adam_param_ids
        )
        self._static_grad_buffers = [None] * len(self._graph_params)
        self._routing_built = True

    # ------------------------------------------------------------------
    # Foreach-aware helpers for Adam moment updates
    # ------------------------------------------------------------------

    def _adam_update_moments(
        self,
        exp_avgs: list[torch.Tensor],
        exp_avg_sqs: list[torch.Tensor],
        grads_fp32: list[torch.Tensor],
        beta1: float,
        beta2: float,
    ) -> None:
        """Update Adam first/second moment estimates, foreach-accelerated when safe.

        exp_avg  = beta1 * exp_avg  + (1 - beta1) * grad
        exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
        """
        if self._use_foreach and len(exp_avgs) > 1:
            torch._foreach_lerp_(exp_avgs, grads_fp32, 1.0 - beta1)
            grad_sq = torch._foreach_mul(grads_fp32, grads_fp32)
            torch._foreach_lerp_(exp_avg_sqs, grad_sq, 1.0 - beta2)
        else:
            for ea, g in zip(exp_avgs, grads_fp32, strict=True):
                ea.lerp_(g, 1.0 - beta1)
            grad_sq = [g * g for g in grads_fp32]
            for eas, gsq in zip(exp_avg_sqs, grad_sq, strict=True):
                eas.lerp_(gsq, 1.0 - beta2)

    def _weight_decay_inplace(
        self,
        params: list[torch.Tensor],
        factor: torch.Tensor,
    ) -> None:
        """Apply multiplicative weight decay, foreach-accelerated when safe.

        ``factor`` is a 0-dim device tensor (``1 - lr * weight_decay``), so
        the decay follows the learning-rate schedule inside a captured graph.
        """
        if self._use_foreach and len(params) > 1:
            torch._foreach_mul_(params, factor)
        else:
            for p in params:
                p.mul_(factor)

    def _ensure_group_tensors(
        self, group: dict[str, Any], device: torch.device
    ) -> None:
        """Materialize device scalars used by eager and captured updates."""
        if "lr_device" not in group:
            group["lr_device"] = torch.zeros((), dtype=torch.float32, device=device)
        elif (
            group["lr_device"].device != device
            or group["lr_device"].dtype != torch.float32
        ):
            group["lr_device"] = group["lr_device"].to(
                device=device, dtype=torch.float32
            )

        if not self._per_parameter_adam_clock:
            for key in ("beta1_pow_device", "beta2_pow_device"):
                if key not in group:
                    group[key] = torch.ones((), dtype=torch.float32, device=device)
                elif group[key].device != device or group[key].dtype != torch.float32:
                    group[key] = group[key].to(device=device, dtype=torch.float32)

        if not group.get("physmuon", False):
            return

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

        if float(group.get("physmuon_spike_guard", 0.0)) <= 0.0:
            return

        window = int(group.get("physmuon_spike_window", 1000))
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

    @staticmethod
    def _update_spike_guard(group: dict[str, Any]) -> torch.Tensor:
        """Evaluate and update the GPU-resident running-median spike guard.

        Returns a 0-dim float32 tensor equal to ``1.0`` when the current step
        is flagged as a spike (non-finite norm or exceeding ``K`` times the
        running median of the last ``window`` finite steps) and ``0.0``
        otherwise. Pure tensor operations keep the guard CUDA-graph safe.
        """
        spike_k = float(group["physmuon_spike_guard"])
        window = int(group["physmuon_spike_window"])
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

    def _stage_budget_fluctuations(
        self,
        group: dict[str, Any],
        route: dict[str, Any],
        pending_by_id: dict[int, _BudgetObservation] | None,
    ) -> None:
        """Ensure persistent budget state & staging buffers and copy pending observations."""
        for entry in route["muon_params"]:
            p = entry["param"]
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
        """Update fluctuation EMAs in-place and pre-scale NS inputs ``B^{-1/2} U A^{-1/2}``.

        All operations are pure device tensor ops with zero host syncs so the
        entire step remains CUDA-graph capture/replay safe. Flagged spike steps
        and non-finite observations are skipped automatically.
        """
        lam = float(group.get("physmuon_budget_lam", 0.5))
        clamp = float(group.get("physmuon_budget_clamp", 2.0))
        beta = float(group.get("physmuon_budget_beta", 0.95))
        pm_active = group["pm_active_device"] > 0.5

        scaled_updates: list[torch.Tensor] = []
        budget_scales_map: dict[
            int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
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
            if not group.get("physmuon_shadow", True):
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
            budget_scales_map[id(p)] = (bi, ai, budget_active)

            u = muon_updates[idx]
            u_scaled = (
                (u.float().reshape(bs, rows, cols) * bi[:, :, None] * ai[:, None, :])
                .to(dtype=u.dtype)
                .reshape(u.shape)
            )
            scaled_updates.append(torch.where(budget_active, u_scaled, u))

        return scaled_updates, budget_scales_map

    def _compute_physmuon_nesterov_updates(
        self,
        group: dict[str, Any],
        active_entries: list[tuple[dict[str, Any], torch.Tensor]],
        muon_grads: list[torch.Tensor],
        muon_momentum_buffers: list[torch.Tensor],
        is_spike: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        """Update PhysMuon two-mode memory and return Nesterov Muon updates.

        Implements the two-timescale relaxation memory from [8] together with
        the oscillation-gated readout, step-0 tracking, and optional slow-mode
        spike freezing from the Hyyu-Lab/PhysMuon reference implementation. Writes the effective memory back into
        ``momentum_buffer`` so Magma-lite measures alignment against the memory
        actually used on this step.

        When ``self._use_foreach`` is enabled, tensors sharing
        ``(device, dtype, numel)`` are processed in stacked buckets so gate
        reductions, mode EMAs, and readout blending run in O(#buckets) fused
        kernels instead of O(#tensors) per-parameter kernels.
        """
        momentum = float(group["momentum"])
        beta_fast = float(group["physmuon_beta_fast"])
        beta_slow = float(group["physmuon_beta_slow"])
        use_gate = bool(group.get("physmuon_gate", True))
        w_max = float(group.get("physmuon_w_max", 0.3))
        w_fixed = float(group.get("physmuon_w_fast", 0.3))
        gate_beta = float(group.get("physmuon_gate_beta", 0.9))
        shadow = bool(group.get("physmuon_shadow", True))
        rho_f = (1.0 - beta_fast) / (1.0 + beta_fast)

        if not shadow:
            t = int(group["pm_step"])
            start_step = int(group["physmuon_start_step"])
            if t < start_step:
                return _compute_muon_nesterov_updates(
                    gradients=muon_grads,
                    momentum_buffers=muon_momentum_buffers,
                    momentum=momentum,
                    use_foreach=self._use_foreach,
                )

        active_mask = group["pm_active_device"] > 0.5
        n_entries = len(active_entries)
        muon_updates: list[torch.Tensor | None] = [None] * n_entries

        # Prepare per-parameter state and group into (device, dtype, numel) buckets
        # when multi-tensor vectorization is available.
        buckets: dict[tuple[torch.device, torch.dtype, int], list[int]] = {}
        scalar_indices: list[int] = []
        for idx, ((entry, _), grad, buf) in enumerate(
            zip(active_entries, muon_grads, muon_momentum_buffers, strict=True)
        ):
            state = self.state[entry["param"]]
            if not shadow and "pm_m_fast" not in state:
                # Without step-0 tracking: seed both modes from the live single-
                # EMA momentum at start_step; this step matches baseline Muon.
                # On a flagged spike step, seed pm_m_slow from the pre-update
                # buffer so flagged / non-finite gradients cannot contaminate
                # the slow memory.
                prev_buf = buf.clone() if is_spike is not None else None
                buf.lerp_(grad, 1.0 - momentum)
                muon_updates[idx] = torch.lerp(grad, buf, momentum)
                state["pm_m_fast"] = buf.clone()
                if prev_buf is not None:
                    state["pm_m_slow"] = torch.where(is_spike > 0.5, prev_buf, buf)
                else:
                    state["pm_m_slow"] = buf.clone()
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

            gs = [muon_grads[i] for i in idxs]
            bufs = [muon_momentum_buffers[i] for i in idxs]
            states = [self.state[active_entries[i][0]["param"]] for i in idxs]
            mfs = [st["pm_m_fast"] for st in states]
            mss = [st["pm_m_slow"] for st in states]

            g_b = torch.stack([g.reshape(-1) for g in gs], dim=0)
            mf_b = torch.stack([m.reshape(-1) for m in mfs], dim=0)
            ms_b = torch.stack([m.reshape(-1) for m in mss], dim=0)

            w_b: torch.Tensor | None = None
            if use_gate:
                # Measure oscillation and drift before the modes absorb grad.
                gf = g_b.float()
                mff = mf_b.float()
                msf = ms_b.float()
                g_norm = gf.norm(dim=1).clamp_min(PHYSMUON_EPS)
                mf_norm = mff.norm(dim=1).clamp_min(PHYSMUON_EPS)
                osc = (-(gf * mff).sum(dim=1) / (g_norm * mf_norm)).clamp_min(0.0)
                drift = msf.norm(dim=1) / g_norm

                all_have_gate = all("pm_osc" in st for st in states)
                if all_have_gate:
                    osc_states: list[torch.Tensor] = []
                    drift_states: list[torch.Tensor] = []
                    for st, buf in zip(states, bufs, strict=True):
                        if (
                            st["pm_osc"].device != buf.device
                            or st["pm_osc"].dtype != torch.float32
                        ):
                            st["pm_osc"] = st["pm_osc"].to(
                                device=buf.device, dtype=torch.float32
                            )
                            st["pm_drift"] = st["pm_drift"].to(
                                device=buf.device, dtype=torch.float32
                            )
                        osc_states.append(st["pm_osc"])
                        drift_states.append(st["pm_drift"])
                    torch._foreach_lerp_(
                        osc_states, list(osc.unbind(0)), 1.0 - gate_beta
                    )
                    torch._foreach_lerp_(
                        drift_states, list(drift.unbind(0)), 1.0 - gate_beta
                    )
                    osc_cur = torch.stack(osc_states)
                    drift_cur = torch.stack(drift_states)
                else:
                    osc_vals = osc.unbind(0)
                    drift_vals = drift.unbind(0)
                    osc_states = []
                    drift_states = []
                    for st, buf, o_val, d_val in zip(
                        states, bufs, osc_vals, drift_vals, strict=True
                    ):
                        if "pm_osc" not in st:
                            st["pm_osc"] = o_val.detach().clone()
                            st["pm_drift"] = d_val.detach().clone()
                        else:
                            if (
                                st["pm_osc"].device != buf.device
                                or st["pm_osc"].dtype != torch.float32
                            ):
                                st["pm_osc"] = st["pm_osc"].to(
                                    device=buf.device, dtype=torch.float32
                                )
                                st["pm_drift"] = st["pm_drift"].to(
                                    device=buf.device, dtype=torch.float32
                                )
                            st["pm_osc"].lerp_(o_val, 1.0 - gate_beta)
                            st["pm_drift"].lerp_(d_val, 1.0 - gate_beta)
                        osc_states.append(st["pm_osc"])
                        drift_states.append(st["pm_drift"])
                    osc_cur = torch.stack(osc_states)
                    drift_cur = torch.stack(drift_states)

                w_b = w_max * (
                    1.0 - rho_f * osc_cur / drift_cur.clamp_min(PHYSMUON_EPS)
                ).clamp(0.0, 1.0)

            mf_next = torch.lerp(mf_b, g_b, 1.0 - beta_fast)
            ms_cand = torch.lerp(ms_b, g_b, 1.0 - beta_slow)
            if is_spike is None:
                ms_next = ms_cand
            else:
                ms_next = torch.where(is_spike > 0.5, ms_b, ms_cand)

            torch._foreach_copy_(
                mfs,
                [
                    src.view_as(dst)
                    for src, dst in zip(mf_next.unbind(0), mfs, strict=True)
                ],
            )
            torch._foreach_copy_(
                mss,
                [
                    src.view_as(dst)
                    for src, dst in zip(ms_next.unbind(0), mss, strict=True)
                ],
            )

            if use_gate:
                assert w_b is not None
                w_col = w_b.unsqueeze(1)
                m_two_b = (w_col * mf_next + (1.0 - w_col) * ms_next).to(dtype=dtype)
            else:
                m_two_b = (w_fixed * mf_next + (1.0 - w_fixed) * ms_next).to(
                    dtype=dtype
                )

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

        for idx in scalar_indices:
            entry, _ = active_entries[idx]
            grad = muon_grads[idx]
            buf = muon_momentum_buffers[idx]
            state = self.state[entry["param"]]
            m_fast = state["pm_m_fast"]
            m_slow = state["pm_m_slow"]

            if use_gate:
                # Measure oscillation and drift before the modes absorb grad.
                gf = grad.float()
                g_norm = gf.norm().clamp_min(PHYSMUON_EPS)
                mf = m_fast.float()
                osc = (
                    -(gf * mf).sum() / (g_norm * mf.norm().clamp_min(PHYSMUON_EPS))
                ).clamp_min(0.0)
                drift = m_slow.float().norm() / g_norm
                if "pm_osc" not in state:
                    state["pm_osc"] = osc.detach().clone()
                    state["pm_drift"] = drift.detach().clone()
                else:
                    if (
                        state["pm_osc"].device != buf.device
                        or state["pm_osc"].dtype != torch.float32
                    ):
                        state["pm_osc"] = state["pm_osc"].to(
                            device=buf.device, dtype=torch.float32
                        )
                        state["pm_drift"] = state["pm_drift"].to(
                            device=buf.device, dtype=torch.float32
                        )
                    state["pm_osc"].lerp_(osc, 1.0 - gate_beta)
                    state["pm_drift"].lerp_(drift, 1.0 - gate_beta)

            m_fast.lerp_(grad, 1.0 - beta_fast)
            if is_spike is None:
                m_slow.lerp_(grad, 1.0 - beta_slow)
            else:
                m_slow_next = torch.lerp(m_slow, grad, 1.0 - beta_slow)
                m_slow.copy_(torch.where(is_spike > 0.5, m_slow, m_slow_next))

            if use_gate:
                w = w_max * (
                    1.0
                    - rho_f
                    * state["pm_osc"]
                    / state["pm_drift"].clamp_min(PHYSMUON_EPS)
                ).clamp(0.0, 1.0)
                m_two = (w * m_fast.float() + (1.0 - w) * m_slow.float()).to(
                    dtype=buf.dtype
                )
            else:
                m_two = (w_fixed * m_fast + (1.0 - w_fixed) * m_slow).to(
                    dtype=buf.dtype
                )

            if shadow:
                m_single = torch.lerp(buf, grad, 1.0 - momentum)
                m_eff = torch.where(active_mask, m_two, m_single)
                buf.copy_(m_eff)
            else:
                buf.copy_(m_two)
            muon_updates[idx] = torch.lerp(grad, buf, momentum)

        return [u for u in muon_updates if u is not None]

    def _adam_one(self, device: torch.device) -> torch.Tensor:
        """Return the cached scalar target for Adam correction recurrences."""
        one = self._adam_ones.get(device)
        if one is None:
            one = torch.ones((), dtype=torch.float32, device=device)
            self._adam_ones[device] = one
        return one

    def _update_adam_bias_corrections(
        self,
        bias_correction1: list[torch.Tensor],
        bias_correction2: list[torch.Tensor],
        beta1: float,
        beta2: float,
    ) -> None:
        """Advance per-parameter Adam corrections with fused EMA kernels."""
        one = self._adam_one(bias_correction1[0].device)
        targets = [one] * len(bias_correction1)
        if self._use_foreach and len(bias_correction1) > 1:
            torch._foreach_lerp_(bias_correction1, targets, 1.0 - beta1)
            torch._foreach_lerp_(bias_correction2, targets, 1.0 - beta2)
            return
        for correction1, correction2 in zip(
            bias_correction1, bias_correction2, strict=True
        ):
            correction1.lerp_(one, 1.0 - beta1)
            correction2.lerp_(one, 1.0 - beta2)

    def _adam_apply_updates(
        self,
        params: list[torch.Tensor],
        exp_avgs: list[torch.Tensor],
        exp_avg_sqs: list[torch.Tensor],
        bias_correction1: list[torch.Tensor],
        bias_correction2: list[torch.Tensor],
        group: dict[str, Any],
        lr_factor: float,
    ) -> None:
        """Apply the bias-corrected Adam update as multi-tensor kernels.

        A fixed owner set broadcasts one correction per parameter group. Once
        the owner set changes, each active parameter supplies its own device
        correction so inactive task heads do not advance their Adam clock.
        """
        if self._use_foreach and len(params) > 1:
            if self._per_parameter_adam_clock:
                step_sizes = torch._foreach_reciprocal(bias_correction1)
                torch._foreach_mul_(step_sizes, group["lr_device"] * lr_factor)
                denom = torch._foreach_div(exp_avg_sqs, bias_correction2)
            else:
                correction1 = 1.0 - group["beta1_pow_device"]
                correction2 = 1.0 - group["beta2_pow_device"]
                step_size = group["lr_device"] * (lr_factor / correction1)
                denom = torch._foreach_div(exp_avg_sqs, correction2)
            torch._foreach_sqrt_(denom)
            torch._foreach_add_(denom, ADAM_EPS)
            deltas = torch._foreach_div(exp_avgs, denom)
            if self._per_parameter_adam_clock:
                torch._foreach_mul_(deltas, step_sizes)
            else:
                torch._foreach_mul_(deltas, step_size)

            groups: dict[torch.dtype, list[int]] = {}
            for i, p in enumerate(params):
                groups.setdefault(p.dtype, []).append(i)
            for dtype, idxs in groups.items():
                dtype_deltas = [deltas[i] for i in idxs]
                if dtype is not torch.float32:
                    dtype_deltas = [d.to(dtype) for d in dtype_deltas]
                torch._foreach_add_([params[i] for i in idxs], dtype_deltas, alpha=-1)
        else:
            if self._per_parameter_adam_clock:
                for p, exp_avg, exp_avg_sq, correction1, correction2 in zip(
                    params,
                    exp_avgs,
                    exp_avg_sqs,
                    bias_correction1,
                    bias_correction2,
                    strict=True,
                ):
                    step_size = group["lr_device"] * (lr_factor / correction1)
                    denom = (exp_avg_sq / correction2).sqrt().add_(ADAM_EPS)
                    delta = (exp_avg / denom).mul_(step_size)
                    p.add_(delta.to(p.dtype), alpha=-1)
            else:
                correction1 = 1.0 - group["beta1_pow_device"]
                correction2 = 1.0 - group["beta2_pow_device"]
                for p, exp_avg, exp_avg_sq in zip(
                    params, exp_avgs, exp_avg_sqs, strict=True
                ):
                    step_size = group["lr_device"] * (lr_factor / correction1)
                    denom = (exp_avg_sq / correction2).sqrt().add_(ADAM_EPS)
                    delta = (exp_avg / denom).mul_(step_size)
                    p.add_(delta.to(p.dtype), alpha=-1)

    def _apply_param_deltas(
        self,
        params: list[torch.Tensor],
        deltas: list[torch.Tensor],
        lr_device: torch.Tensor,
    ) -> None:
        """Apply ``p -= lr * delta`` over a route as multi-tensor kernels."""
        if not params:
            return
        if self._use_foreach and len(params) > 1:
            groups: dict[torch.dtype, list[int]] = {}
            for i, p in enumerate(params):
                groups.setdefault(p.dtype, []).append(i)
            for dtype, idxs in groups.items():
                scaled = torch._foreach_mul([deltas[i] for i in idxs], lr_device)
                if dtype is not torch.float32:
                    scaled = [d.to(dtype) for d in scaled]
                torch._foreach_add_([params[i] for i in idxs], scaled, alpha=-1)
        else:
            for p, delta in zip(params, deltas, strict=True):
                p.add_((delta * lr_device).to(p.dtype), alpha=-1)

    # ------------------------------------------------------------------
    # step()
    # ------------------------------------------------------------------

    @torch.no_grad()
    def step(
        self,
        closure: Callable[[], torch.Tensor] | None = None,
        grad_norm: torch.Tensor | float | None = None,
    ) -> torch.Tensor | None:
        """
        Perform a single optimization step.

        On CUDA each gradient-owner signature is captured after two eager
        warmup steps and replayed thereafter. This preserves whole-step graph
        acceleration when multi-task training alternates parameter subsets.
        The signatures share static gradient buffers and one graph memory
        pool. Parameters that are not plain CUDA tensors run the identical
        update eagerly.

        Parameters
        ----------
        closure : callable, optional
            A closure that reevaluates the model and returns the loss.
        grad_norm : torch.Tensor | float, optional
            Optional pre-clip global gradient norm for the PhysMuon spike
            guard (used only when ``physmuon=True`` and
            ``physmuon_spike_guard > 0``). If omitted, uses any norm passed
            via :meth:`set_pre_clip_grad_norm` or computes the global L2 norm
            of the live gradients.

        Returns
        -------
        torch.Tensor | None
            The loss value if closure is provided, otherwise None.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        ext_grad_norm = grad_norm if grad_norm is not None else self._pending_grad_norm
        self._pending_grad_norm = None
        pending_fluct = self._pending_fluctuations
        self._pending_fluctuations = None
        pending_fluct_by_id = (
            {id(k): v for k, v in pending_fluct.items()}
            if pending_fluct is not None
            else None
        )

        # Build static parameter routing on first call.
        self._build_param_routing()
        self._migrate_bias_corrections()

        signature, grads = self._collect_gradients()
        if not signature and not any(g.get("physmuon") for g in self.param_groups):
            return loss
        if signature:
            self._prepare_adam_clock(signature)

        # An entire ZeRO shard (or just one group) may have no live parameters.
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
            if not group.get("physmuon", False):
                continue
            if signature and group.get("physmuon_budget", False):
                self._stage_budget_fluctuations(group, route, pending_fluct_by_id)
            t = int(group["pm_step"])
            start_step = int(group["physmuon_start_step"])
            group["pm_active_device"].fill_(1.0 if t >= start_step else 0.0)
            if not group.get("physmuon_shadow", True) and t in (
                start_step,
                start_step + 1,
            ):
                force_eager = True
            if float(group.get("physmuon_spike_guard", 0.0)) > 0.0:
                if norm is None and grads:
                    norm = self._compute_global_grad_norm(grads)
                if norm is not None:
                    if isinstance(norm, torch.Tensor):
                        if hasattr(norm, "full_tensor"):
                            norm = norm.full_tensor()
                        group["pm_spike_norm_in"].copy_(norm.detach().reshape(()))
                    else:
                        group["pm_spike_norm_in"].fill_(norm)
                    if not signature:
                        self._update_spike_guard(group)

        if force_eager:
            self._clear_cuda_graphs()
        if signature:
            if force_eager or not self._graph_supported(device):
                self._step_impl(None)
            else:
                self._run_graph_step(signature, grads, device)
        for group in self.param_groups:
            if group.get("physmuon", False):
                group["pm_step"] += 1
        return loss

    def _run_graph_step(
        self,
        signature: _GradientSignature,
        grads: tuple[torch.Tensor, ...],
        device: torch.device,
    ) -> None:
        graph_step = self._graphs.get(signature)
        if graph_step is not None:
            torch._foreach_copy_(graph_step.static_grads, grads)
            graph_step.graph.replay()
            return

        warmups = self._graph_warmups.get(signature, 0)
        if warmups < CUDA_GRAPH_WARMUP_STEPS:
            self._graph_warmups[signature] = warmups + 1
            self._step_impl(None)
            return

        graph_step = self._capture_cuda_graph(signature, grads, device)
        self._graphs[signature] = graph_step
        self._graph_warmups.pop(signature)
        graph_step.graph.replay()

    def _graph_supported(self, device: torch.device) -> bool:
        """Whether the whole-step CUDA graph serves this configuration."""
        if not self._graph_enabled or device.type != "cuda":
            return False
        for group in self.param_groups:
            for p in group["params"]:
                if (
                    type(p) not in (torch.Tensor, torch.nn.Parameter)
                    or p.device != device
                ):
                    return False
        return True

    def _migrate_bias_corrections(self) -> None:
        """Restore either uniform or per-parameter Adam clock state.

        Per-parameter powers from eager checkpoints and corrections from
        dynamic-signature checkpoints select the dynamic clock. A checkpoint
        containing only group powers retains the uniform fast path.
        """
        if self._bias_corrections_migrated:
            return

        has_per_parameter_clock = False
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state.get(p)
                if not state or "exp_avg" not in state:
                    continue
                if any(
                    key in state
                    for key in (
                        "bias_correction1",
                        "bias_correction2",
                        "beta1_pow",
                        "beta2_pow",
                    )
                ):
                    has_per_parameter_clock = True

        if has_per_parameter_clock:
            self._per_parameter_adam_clock = True
            for group in self.param_groups:
                group_beta1_pow = group.pop("beta1_pow_device", None)
                group_beta2_pow = group.pop("beta2_pow_device", None)
                if (group_beta1_pow is None) != (group_beta2_pow is None):
                    raise RuntimeError(
                        "HybridMuon checkpoint contains an incomplete group Adam clock"
                    )
                for p in group["params"]:
                    state = self.state.get(p)
                    if not state or "exp_avg" not in state:
                        continue
                    correction1 = state.get("bias_correction1")
                    correction2 = state.get("bias_correction2")
                    if (correction1 is None) != (correction2 is None):
                        raise RuntimeError(
                            "HybridMuon checkpoint contains an incomplete "
                            "per-parameter Adam correction"
                        )
                    beta1_pow = state.pop("beta1_pow", None)
                    beta2_pow = state.pop("beta2_pow", None)
                    if (beta1_pow is None) != (beta2_pow is None):
                        raise RuntimeError(
                            "HybridMuon checkpoint contains an incomplete "
                            "per-parameter Adam power"
                        )
                    if correction1 is None:
                        beta1_pow = group_beta1_pow if beta1_pow is None else beta1_pow
                        beta2_pow = group_beta2_pow if beta2_pow is None else beta2_pow
                        if beta1_pow is None or beta2_pow is None:
                            raise RuntimeError(
                                "HybridMuon Adam state is missing its clock"
                            )
                        correction1 = 1.0 - torch.as_tensor(
                            beta1_pow, dtype=torch.float32, device=p.device
                        )
                        correction2 = 1.0 - torch.as_tensor(
                            beta2_pow, dtype=torch.float32, device=p.device
                        )
                    state["bias_correction1"] = torch.as_tensor(
                        correction1, dtype=torch.float32, device=p.device
                    ).reshape(())
                    state["bias_correction2"] = torch.as_tensor(
                        correction2, dtype=torch.float32, device=p.device
                    ).reshape(())
            self._adam_signature = None
        else:
            self._per_parameter_adam_clock = False
            for group in self.param_groups:
                beta1_pow = group.get("beta1_pow_device")
                beta2_pow = group.get("beta2_pow_device")
                if (beta1_pow is None) != (beta2_pow is None):
                    raise RuntimeError(
                        "HybridMuon checkpoint contains an incomplete group Adam clock"
                    )
                has_adam_state = any(
                    "exp_avg" in self.state.get(p, {}) for p in group["params"]
                )
                if has_adam_state and beta1_pow is None:
                    raise RuntimeError("HybridMuon Adam state is missing its clock")
                if beta1_pow is not None and group["params"]:
                    device = group["params"][0].device
                    group["beta1_pow_device"] = torch.as_tensor(
                        beta1_pow, dtype=torch.float32, device=device
                    ).reshape(())
                    group["beta2_pow_device"] = torch.as_tensor(
                        beta2_pow, dtype=torch.float32, device=device
                    ).reshape(())
            self._adam_signature = (
                tuple(
                    index
                    for index, param in enumerate(self._graph_params)
                    if index in self._adam_param_indices
                    and "exp_avg" in self.state.get(param, {})
                )
                or None
            )

        self._bias_corrections_migrated = True

    def _prepare_adam_clock(self, signature: _GradientSignature) -> None:
        """Select the exact Adam clock representation for this owner set."""
        if self._per_parameter_adam_clock:
            return
        adam_signature = tuple(
            index for index in signature if index in self._adam_param_indices
        )
        if self._adam_signature is None:
            self._adam_signature = adam_signature
            return
        if adam_signature == self._adam_signature:
            return

        self._materialize_per_parameter_adam_clock()
        self._clear_cuda_graphs()

    def _materialize_per_parameter_adam_clock(self) -> None:
        """Split uniform group clocks without changing any Adam step count."""
        for group in self.param_groups:
            beta1_pow = group.pop("beta1_pow_device", None)
            beta2_pow = group.pop("beta2_pow_device", None)
            if beta1_pow is None or beta2_pow is None:
                raise RuntimeError("HybridMuon group Adam clock is not initialized")
            correction1 = 1.0 - beta1_pow
            correction2 = 1.0 - beta2_pow
            for p in group["params"]:
                state = self.state.get(p)
                if not state or "exp_avg" not in state:
                    continue
                state["bias_correction1"] = torch.as_tensor(
                    correction1.detach().clone(),
                    dtype=torch.float32,
                    device=p.device,
                ).reshape(())
                state["bias_correction2"] = torch.as_tensor(
                    correction2.detach().clone(),
                    dtype=torch.float32,
                    device=p.device,
                ).reshape(())
        self._per_parameter_adam_clock = True
        self._adam_signature = None

    def _collect_gradients(
        self,
    ) -> tuple[_GradientSignature, tuple[torch.Tensor, ...]]:
        """Collect live gradients and their stable parameter indices."""
        signature: list[int] = []
        grads: list[torch.Tensor] = []
        for index, param in enumerate(self._graph_params):
            if param.grad is None:
                continue
            signature.append(index)
            grads.append(param.grad)
        return tuple(signature), tuple(grads)

    def _capture_cuda_graph(
        self,
        signature: _GradientSignature,
        grads: tuple[torch.Tensor, ...],
        device: torch.device,
    ) -> _CudaGraphStep:
        """Capture one warmed gradient-owner signature."""
        static_grads: list[torch.Tensor] = []
        grad_map: dict[int, torch.Tensor] = {}
        for index, grad in zip(signature, grads, strict=True):
            static_grad = self._static_grad_buffers[index]
            if static_grad is None:
                static_grad = torch.zeros_like(grad)
                self._static_grad_buffers[index] = static_grad
            static_grads.append(static_grad)
            grad_map[id(self._graph_params[index])] = static_grad

        static_grads_tuple = tuple(static_grads)
        torch._foreach_copy_(static_grads_tuple, grads)

        with torch.cuda.device(device):
            if self._graph_pool is None:
                self._graph_pool = torch.cuda.graph_pool_handle()
                self._graph_capture_stream = torch.cuda.Stream(device=device)
            if self._graph_capture_stream is None:
                raise RuntimeError(
                    "HybridMuon CUDA graph capture stream is not initialized"
                )
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph,
                pool=self._graph_pool,
                stream=self._graph_capture_stream,
            ):
                self._step_impl(grad_map)

        return _CudaGraphStep(graph=graph, static_grads=static_grads_tuple)

    def _step_impl(self, grad_map: dict[int, torch.Tensor] | None) -> None:
        """Run one optimization update over every parameter group.

        ``grad_map`` routes parameter ids to the static gradient buffers when
        the update runs under graph capture; ``None`` reads the live
        ``p.grad`` directly (warmup and the eager fallback).
        """
        for group_idx, group in enumerate(self.param_groups):
            route = self._routing[group_idx]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            adam_betas = group["adam_betas"]
            lr_adjust = group["lr_adjust"]
            lr_adjust_coeff = group["lr_adjust_coeff"]
            enable_gram = bool(group.get("enable_gram", True))
            magma_muon = bool(group.get("magma_muon", True))
            lr_device = group["lr_device"]
            adam_lr_factor = 1.0 if lr_adjust <= 0 else 1.0 / lr_adjust

            def read_grad(p: torch.Tensor) -> torch.Tensor | None:
                if grad_map is not None:
                    return grad_map.get(id(p))
                return p.grad

            # === Step 1. Collect Adam and AdamW routes ===
            adam_params: list[torch.Tensor] = []
            adam_decay_params: list[torch.Tensor] = []
            adam_grads_fp32: list[torch.Tensor] = []
            adam_exp_avgs: list[torch.Tensor] = []
            adam_exp_avg_sqs: list[torch.Tensor] = []
            adam_bias_correction1: list[torch.Tensor] = []
            adam_bias_correction2: list[torch.Tensor] = []

            for entries, decay in (
                (route["adam_no_decay"], False),
                (route["adam_decay"], True),
            ):
                for entry in entries:
                    p = entry["param"]
                    grad = read_grad(p)
                    if grad is None:
                        continue

                    state = self.state[p]
                    if "exp_avg" not in state:
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                        if self._per_parameter_adam_clock:
                            state["bias_correction1"] = torch.zeros(
                                (), dtype=torch.float32, device=p.device
                            )
                            state["bias_correction2"] = torch.zeros(
                                (), dtype=torch.float32, device=p.device
                            )

                    adam_params.append(p)
                    adam_grads_fp32.append(grad.float())
                    adam_exp_avgs.append(state["exp_avg"])
                    adam_exp_avg_sqs.append(state["exp_avg_sq"])
                    if decay:
                        adam_decay_params.append(p)
                    if self._per_parameter_adam_clock:
                        if (
                            "bias_correction1" not in state
                            or "bias_correction2" not in state
                        ):
                            raise RuntimeError(
                                "HybridMuon Adam state is missing its dynamic clock"
                            )
                        adam_bias_correction1.append(state["bias_correction1"])
                        adam_bias_correction2.append(state["bias_correction2"])

            # === Step 2. Apply the fused Adam update ===
            if adam_params:
                if weight_decay > 0 and adam_decay_params:
                    self._weight_decay_inplace(
                        adam_decay_params,
                        1.0 - lr_device * (adam_lr_factor * weight_decay),
                    )

                if self._per_parameter_adam_clock:
                    self._update_adam_bias_corrections(
                        adam_bias_correction1,
                        adam_bias_correction2,
                        adam_betas[0],
                        adam_betas[1],
                    )
                else:
                    group["beta1_pow_device"].mul_(adam_betas[0])
                    group["beta2_pow_device"].mul_(adam_betas[1])

                self._adam_update_moments(
                    adam_exp_avgs,
                    adam_exp_avg_sqs,
                    adam_grads_fp32,
                    adam_betas[0],
                    adam_betas[1],
                )
                self._adam_apply_updates(
                    adam_params,
                    adam_exp_avgs,
                    adam_exp_avg_sqs,
                    adam_bias_correction1,
                    adam_bias_correction2,
                    group,
                    adam_lr_factor,
                )

            # === Step 3. Muon update for matrix parameters ===
            # === Step 3.1. Collect gradients and initialize momentum ===
            muon_params_for_decay: list[torch.Tensor] = []
            muon_grads: list[torch.Tensor] = []
            muon_momentum_buffers: list[torch.Tensor] = []
            active_entries: list[tuple[dict[str, Any], torch.Tensor]] = []

            for entry in route["muon_params"]:
                p = entry["param"]
                grad = read_grad(p)
                if grad is None:
                    continue

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)

                buf = state["momentum_buffer"]
                if grad.dtype != buf.dtype:
                    grad = grad.to(dtype=buf.dtype)

                muon_params_for_decay.append(p)
                muon_grads.append(grad)
                muon_momentum_buffers.append(buf)
                active_entries.append((entry, grad))

            # === Step 3.2. Apply weight decay on Muon path ===
            if weight_decay > 0 and muon_params_for_decay:
                self._weight_decay_inplace(
                    muon_params_for_decay, 1.0 - lr_device * weight_decay
                )

            is_spike = (
                self._update_spike_guard(group)
                if group.get("physmuon", False)
                and float(group.get("physmuon_spike_guard", 0.0)) > 0.0
                else None
            )

            if not active_entries:
                continue

            # === Step 3.3. Momentum update (Nesterov / PhysMuon) ===
            budget_scales_map: dict[
                int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            ] = {}
            if group.get("physmuon", False):
                muon_updates = self._compute_physmuon_nesterov_updates(
                    group=group,
                    active_entries=active_entries,
                    muon_grads=muon_grads,
                    muon_momentum_buffers=muon_momentum_buffers,
                    is_spike=is_spike,
                )
                if group.get("physmuon_budget", False):
                    muon_updates, budget_scales_map = (
                        self._update_and_apply_budget_pre_scale(
                            group=group,
                            active_entries=active_entries,
                            muon_updates=muon_updates,
                            is_spike=is_spike,
                        )
                    )
            else:
                muon_updates = _compute_muon_nesterov_updates(
                    gradients=muon_grads,
                    momentum_buffers=muon_momentum_buffers,
                    momentum=momentum,
                    use_foreach=self._use_foreach,
                )

            # === Step 3.4. Bucket by (rows, cols, device, dtype) ===
            # Merging across batch_sizes: entries with the same matrix
            # shape are concatenated along the batch dimension, producing
            # fewer but larger NS orth calls → better GPU occupancy.
            buckets: dict[
                tuple[int, int, torch.device, torch.dtype],
                list[tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]],
            ] = {}

            for idx, entry_info in enumerate(active_entries):
                entry, _ = entry_info
                update_tensor = muon_updates[idx]
                bucket_key = (
                    entry["rows"],
                    entry["cols"],
                    update_tensor.device,
                    update_tensor.dtype,
                )
                if bucket_key not in buckets:
                    buckets[bucket_key] = []
                buckets[bucket_key].append(
                    (
                        entry,
                        muon_updates[idx],
                        muon_grads[idx],
                        muon_momentum_buffers[idx],
                    )
                )

            for bucket_entries in buckets.values():
                bucket_entries.sort(key=lambda item: item[0]["param"].data_ptr())

            # === Step 3.5. Pre-compute all Magma scales before NS loop ===
            # All Magma GPU kernels are launched first as a contiguous batch,
            # then all NS orth kernels follow.  This avoids interleaving
            # Magma and NS dispatches, giving the GPU a denser pipeline.
            magma_scales_map: dict[int, torch.Tensor] = {}
            if magma_muon:
                for (rows, cols, _, _), bucket_entries in buckets.items():
                    per_bucket = self._compute_magma_scales_merged(
                        bucket_entries=bucket_entries,
                        rows=rows,
                        cols=cols,
                    )
                    for (entry, _, _, _), sc in zip(
                        bucket_entries, per_bucket, strict=True
                    ):
                        magma_scales_map[id(entry["param"])] = sc

            # === Step 3.6. Newton-Schulz orthogonalization and update ===
            # Split buckets into square (standard NS) and rectangular (Gram NS).
            # Rectangular buckets are column-pad merged by min_dim in a single
            # Gram NS call per group; square buckets use the standard bmm path.
            square_buckets: dict[
                tuple[int, int, torch.device, torch.dtype],
                list[tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]],
            ] = {}
            gram_buckets: dict[
                tuple[int, int, torch.device, torch.dtype],
                list[tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]],
            ] = {}
            for key, bucket_entries in buckets.items():
                rows, cols = key[0], key[1]
                if enable_gram and rows != cols:
                    gram_buckets[key] = bucket_entries
                else:
                    square_buckets[key] = bucket_entries

            # The per-entry deltas of both NS paths are collected and applied
            # as one multi-tensor update after the buckets finish.
            muon_apply_params: list[torch.Tensor] = []
            muon_apply_deltas: list[torch.Tensor] = []

            # --- 3.6a  Rectangular buckets → column-pad merged Gram NS ---
            if gram_buckets:
                self._process_merged_gram_buckets(
                    gram_buckets=gram_buckets,
                    lr_adjust=lr_adjust,
                    lr_adjust_coeff=lr_adjust_coeff,
                    magma_scales_map=magma_scales_map,
                    out_params=muon_apply_params,
                    out_deltas=muon_apply_deltas,
                    budget_scales_map=budget_scales_map or None,
                )

            # --- 3.6b  Square buckets → standard / flash NS path ---
            for (rows, cols, _device, _dtype), bucket_entries in square_buckets.items():
                # scale = coeff * sqrt(max(m, n))  [match-RMS mode]
                # scale = sqrt(max(1, m/n))        [rectangular mode]
                if lr_adjust <= 0:
                    scale = lr_adjust_coeff * math.sqrt(float(max(rows, cols)))
                else:
                    scale = max(1.0, rows / cols) ** 0.5

                flat_updates: list[torch.Tensor] = []
                entry_slices: list[tuple[int, int]] = []
                offset = 0
                for entry, update_tensor, _, _ in bucket_entries:
                    bs = entry["batch_size"]
                    mat = _reshape_update_to_matrix_batch(update_tensor, bs, rows, cols)
                    flat_updates.append(mat)
                    entry_slices.append((offset, bs))
                    offset += bs
                all_updates = torch.cat(flat_updates, dim=0)

                # Flash path: triton-accelerated symmetric matmul for single
                # large matrices (min_dim >= FLASH_MIN_DIM).
                total_batch = all_updates.size(0)
                M = min(rows, cols)
                use_flash = (
                    not enable_gram
                    and total_batch == 1
                    and self._use_flash
                    and _device.type == "cuda"
                    and M >= FLASH_MIN_DIM
                )
                if use_flash:
                    buf1, buf2 = self._get_ns_buffers(M, _device)
                    orthogonalized = _flash_newton_schulz_orth(
                        all_updates.squeeze(0), buf1, buf2
                    ).unsqueeze(0)
                else:
                    orthogonalized = _batched_newton_schulz_orth(all_updates)

                orthogonalized.mul_(scale)

                for idx, (entry, _, _, _) in enumerate(bucket_entries):
                    off, bs = entry_slices[idx]
                    orth_slice = orthogonalized[off : off + bs]
                    if budget_scales_map:
                        budget_entry = budget_scales_map.get(id(entry["param"]))
                        if budget_entry is not None:
                            bi, ai, budget_active = budget_entry
                            orth_slice = _apply_budget_post_scale(
                                orth_slice, bi, ai, budget_active
                            )
                    magma_scale = magma_scales_map.get(id(entry["param"]))
                    if magma_scale is not None:
                        orth_slice = orth_slice * magma_scale.view(bs, 1, 1).to(
                            dtype=orth_slice.dtype,
                            device=orth_slice.device,
                        )
                    muon_apply_params.append(entry["param"])
                    muon_apply_deltas.append(orth_slice.reshape(entry["param"].shape))

            self._apply_param_deltas(muon_apply_params, muon_apply_deltas, lr_device)
