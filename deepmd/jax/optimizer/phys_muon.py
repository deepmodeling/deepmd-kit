# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pure JAX PhysMuon sharing HybridMuon's routing, Newton-Schulz, and Magma components."""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import optax

from deepmd.jax.env import (
    jax,
    jnp,
)

from .hybrid_muon import (
    AdamState,
    _adam_step,
    _apply_active_mask,
    _finish_muon_buckets,
    _lerp,
    _magma_score,
    _parameter_name,
    _Route,
    _route_parameter,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

    from jax.sharding import (
        NamedSharding,
    )

PHYSMUON_EPS: float = 1e-20
PHYSMUON_DRIFT_MAX: float = 1e30
PHYSMUON_BUDGET_EPS: float = 1e-30
PHYSMUON_BUDGET_NORM_EPS: float = 1e-12
PHYSMUON_SPIKE_WARMUP: int = 100


class PhysMuonParamState(NamedTuple):
    """Per-parameter two-mode momentum, gate statistics, budget EMAs, and Magma averages."""

    momentum: jax.Array
    magma_score: jax.Array
    m_fast: jax.Array
    m_slow: jax.Array
    osc: jax.Array
    drift: jax.Array
    modes_initialized: jax.Array
    gate_initialized: jax.Array
    budget_row: jax.Array
    budget_col: jax.Array
    budget_init: jax.Array


class SpikeGuardState(NamedTuple):
    """Running-median spike-guard ring buffer and counters."""

    ring: jax.Array
    pos: jax.Array
    count: jax.Array
    frozen_steps: jax.Array


class PhysMuonState(NamedTuple):
    """PhysMuon optimizer state in deterministic flattened parameter order."""

    parameters: tuple[PhysMuonParamState | AdamState, ...]
    step: jax.Array
    spike_guard: SpikeGuardState


def _validate_phys_muon_args(
    *,
    muon_mode: str,
    start_step: int,
    beta_fast: float,
    beta_slow: float,
    w_fast: float,
    w_max: float,
    gate_beta: float,
    budget_lam: float,
    budget_clamp: float,
    budget_beta: float,
    spike_guard: float,
    spike_window: int,
) -> None:
    if muon_mode not in ("2d", "flat", "slice"):
        raise ValueError(
            f"Invalid muon_mode {muon_mode!r}; expected '2d', 'flat', or 'slice'."
        )
    if start_step < 0:
        raise ValueError(f"start_step must be >= 0, got {start_step}.")
    for name, val in (
        ("beta_fast", beta_fast),
        ("beta_slow", beta_slow),
        ("gate_beta", gate_beta),
        ("budget_beta", budget_beta),
    ):
        if not math.isfinite(val) or not (0.0 <= val < 1.0):
            raise ValueError(f"{name} must be in [0, 1), got {val}.")
    for name, val in (("w_fast", w_fast), ("w_max", w_max)):
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0, 1], got {val}.")
    if not math.isfinite(budget_lam) or budget_lam < 0.0:
        raise ValueError(f"budget_lam must be finite and >= 0, got {budget_lam}.")
    if not math.isfinite(budget_clamp) or budget_clamp < 1.0:
        raise ValueError(f"budget_clamp must be finite and >= 1, got {budget_clamp}.")
    if not math.isfinite(spike_guard) or spike_guard < 0.0:
        raise ValueError(f"spike_guard must be finite and >= 0, got {spike_guard}.")
    if spike_window < 1:
        raise ValueError(f"spike_window must be >= 1, got {spike_window}.")


def _compute_budget_inv_sqrt(heat: jax.Array, lam: float, clamp: float) -> jax.Array:
    """Compute diagonal output-budget metric factors ``g^{-1/2}`` or ``h^{-1/2}``."""
    mean = jnp.maximum(jnp.mean(heat, axis=-1, keepdims=True), PHYSMUON_BUDGET_EPS)
    metric = jnp.maximum(heat / mean, PHYSMUON_BUDGET_EPS) ** lam
    return jax.lax.rsqrt(jnp.clip(metric, 1.0 / clamp, clamp))


def _apply_budget_post_scale(
    orth_slice: jax.Array,
    bi: jax.Array,
    ai: jax.Array,
    active_mask: jax.Array,
) -> jax.Array:
    """Apply post-NS output-budget weighting ``B^{-1/2} P A^{-1/2}`` preserving Frobenius norm."""
    p_fp32 = orth_slice.astype(jnp.float32)
    d_fp32 = p_fp32 * bi[:, :, None] * ai[:, None, :]
    p_norm = jnp.linalg.norm(p_fp32, axis=(-2, -1), keepdims=True)
    d_norm = jnp.linalg.norm(d_fp32, axis=(-2, -1), keepdims=True)
    scaled = (d_fp32 * (p_norm / (d_norm + PHYSMUON_BUDGET_NORM_EPS))).astype(
        orth_slice.dtype
    )
    return jnp.where(active_mask, scaled, orth_slice)


def compute_muon_grad_fluctuations(
    local_grads: Any,
    mean_grads: Any,
    params: Any,
    *,
    muon_mode: str = "slice",
    adam_patterns: Sequence[str] = (),
    active: Any = None,
    axis_name: str = "data",
) -> Any:
    """Compute cross-device Muon row/column gradient variance in one fused ``pmean``.

    Intended for execution inside :func:`jax.shard_map` along ``axis_name``.
    Returns a flat tuple matching the flattened ``params`` order where Muon
    leaves hold ``(row_var, col_var, valid)`` and non-Muon leaves hold ``None``.
    """
    muon_mode = muon_mode.lower()
    patterns = tuple(sorted({pattern.lower() for pattern in adam_patterns}))
    items, tree = jax.tree_util.tree_flatten_with_path(params)
    local_leaves = tree.flatten_up_to(local_grads)
    mean_leaves = tree.flatten_up_to(mean_grads)
    active_leaves = (
        [jnp.asarray(True)] * len(items)
        if active is None
        else tree.flatten_up_to(active)
    )

    muon_indices: list[int] = []
    local_stats: list[tuple[jax.Array, jax.Array]] = []
    for index, ((path, value), local_g, mean_g) in enumerate(
        zip(items, local_leaves, mean_leaves, strict=True)
    ):
        route = _route_parameter(
            _parameter_name(path), value.shape, muon_mode, patterns
        )
        if route.kind != "muon":
            continue
        assert route.matrix_shape is not None
        diff = (local_g.astype(jnp.float32) - mean_g.astype(jnp.float32)).reshape(
            route.matrix_shape
        )
        sq = diff * diff
        muon_indices.append(index)
        local_stats.append((jnp.mean(sq, axis=-1), jnp.mean(sq, axis=-2)))

    reduced_stats = (
        jax.lax.pmean(local_stats, axis_name=axis_name) if local_stats else []
    )
    observations: list[tuple[jax.Array, jax.Array, jax.Array] | None] = [None] * len(
        items
    )
    for index, (row_var, col_var) in zip(muon_indices, reduced_stats, strict=True):
        observations[index] = (
            row_var,
            col_var,
            jnp.asarray(active_leaves[index], dtype=jnp.bool_),
        )
    return tuple(observations)


def _global_grad_norm(
    gradients: Sequence[jax.Array], active_leaves: Sequence[Any]
) -> jax.Array:
    """Compute an overflow-safe global L2 norm over active gradients."""
    masked = [
        jnp.where(enabled, g, jnp.zeros_like(g))
        for g, enabled in zip(gradients, active_leaves, strict=True)
        if g.size
    ]
    if not masked:
        return jnp.asarray(0.0, dtype=jnp.float64)
    maximum = jnp.max(
        jnp.stack([jnp.max(jnp.abs(g)).astype(jnp.float64) for g in masked])
    )
    scale = jnp.where(maximum > 0.0, maximum, jnp.ones_like(maximum))
    scaled = [
        jnp.linalg.vector_norm(g.astype(jnp.float64).reshape(-1) / scale)
        for g in masked
    ]
    return scale * jnp.linalg.vector_norm(jnp.stack(scaled))


def _update_spike_guard(
    guard: SpikeGuardState,
    grad_norm: jax.Array,
    spike_guard: float,
    spike_window: int,
) -> tuple[jax.Array, SpikeGuardState]:
    """Evaluate and advance the running-median spike guard without host syncs."""
    v = jnp.asarray(grad_norm, dtype=jnp.float64).reshape(())
    finite = jnp.isfinite(v)
    sorted_ring = jnp.sort(guard.ring)
    med_idx = jnp.minimum(guard.count // 2, spike_window - 1)
    med = sorted_ring[med_idx]
    warmup = min(PHYSMUON_SPIKE_WARMUP, spike_window)
    ready = guard.count >= warmup
    is_spike = (~finite) | (ready & (med > 0.0) & (v > spike_guard * med))

    write_val = jnp.where(finite, v, guard.ring[guard.pos])
    ring = guard.ring.at[guard.pos].set(write_val)
    inc = finite.astype(jnp.int64)
    pos = (guard.pos + inc) % spike_window
    count = jnp.minimum(guard.count + inc, spike_window)
    frozen = guard.frozen_steps + is_spike.astype(jnp.int64)
    return is_spike, SpikeGuardState(ring, pos, count, frozen)


def _two_mode_update(
    grad: jax.Array,
    previous: PhysMuonParamState,
    *,
    step: jax.Array,
    momentum: float,
    start_step: int,
    beta_fast: float,
    beta_slow: float,
    w_fast: float,
    gate: bool,
    w_max: float,
    gate_beta: float,
    shadow: bool,
    is_spike: jax.Array,
) -> tuple[jax.Array, PhysMuonParamState]:
    """Advance fast/slow relaxation modes and return ``(nesterov, next_state)``."""
    grad = grad.astype(previous.momentum.dtype)
    active_two_mode = step >= start_step
    single_buf = _lerp(previous.momentum, grad, 1.0 - momentum)

    # Gate statistics always read pre-update modes.
    osc_next = previous.osc
    drift_next = previous.drift
    gate_init_next = previous.gate_initialized
    if gate:
        gf = grad.astype(jnp.float32)
        mf = previous.m_fast.astype(jnp.float32)
        ms = previous.m_slow.astype(jnp.float32)
        g_scale = jnp.maximum(jnp.max(jnp.abs(gf)), PHYSMUON_EPS)
        mf_scale = jnp.maximum(jnp.max(jnp.abs(mf)), PHYSMUON_EPS)
        ms_scale = jnp.maximum(jnp.max(jnp.abs(ms)), PHYSMUON_EPS)
        gf_u = gf / g_scale
        mf_u = mf / mf_scale
        ms_u = ms / ms_scale
        g_u_norm = jnp.linalg.norm(gf_u)
        mf_u_norm = jnp.linalg.norm(mf_u)
        ms_u_norm = jnp.linalg.norm(ms_u)
        g_u_denom = jnp.maximum(g_u_norm, PHYSMUON_EPS / g_scale)
        mf_u_denom = jnp.maximum(mf_u_norm, PHYSMUON_EPS / mf_scale)
        denom = g_u_denom * mf_u_denom
        osc_val = jnp.maximum(-jnp.sum(gf_u * mf_u) / denom, 0.0)
        drift_val = jnp.minimum(
            (ms_scale / g_scale) * (ms_u_norm / g_u_denom),
            PHYSMUON_DRIFT_MAX,
        )
        osc_ema = jnp.where(
            previous.gate_initialized,
            _lerp(previous.osc, osc_val, 1.0 - gate_beta),
            osc_val,
        )
        drift_ema = jnp.where(
            previous.gate_initialized,
            _lerp(previous.drift, drift_val, 1.0 - gate_beta),
            drift_val,
        )
        if shadow:
            osc_next = osc_ema
            drift_next = drift_ema
            gate_init_next = jnp.asarray(True)
        else:
            run_gate = active_two_mode & previous.modes_initialized
            osc_next = jnp.where(run_gate, osc_ema, previous.osc)
            drift_next = jnp.where(run_gate, drift_ema, previous.drift)
            gate_init_next = previous.gate_initialized | run_gate

    mf_upd = _lerp(previous.m_fast, grad, 1.0 - beta_fast)
    ms_cand = _lerp(previous.m_slow, grad, 1.0 - beta_slow)
    ms_upd = jnp.where(is_spike, previous.m_slow, ms_cand)

    if gate:
        rho_f = (1.0 - beta_fast) / (1.0 + beta_fast)
        w = w_max / (
            1.0 + rho_f * osc_next / jnp.maximum(drift_next, PHYSMUON_EPS)
        )
        work_dtype = jnp.promote_types(mf_upd.dtype, jnp.float32)
        w_work = w.astype(work_dtype)
        m_two = (
            w_work * mf_upd.astype(work_dtype)
            + (1.0 - w_work) * ms_upd.astype(work_dtype)
        ).astype(previous.momentum.dtype)
    else:
        m_two = (w_fast * mf_upd + (1.0 - w_fast) * ms_upd).astype(
            previous.momentum.dtype
        )

    if shadow:
        m_fast_next = mf_upd
        m_slow_next = ms_upd
        buffer = jnp.where(active_two_mode, m_two, single_buf)
        modes_init_next = jnp.asarray(True)
    else:
        seeding = active_two_mode & (~previous.modes_initialized)
        running = active_two_mode & previous.modes_initialized
        seed_slow = jnp.where(is_spike, previous.momentum, single_buf)
        m_fast_next = jnp.where(
            running, mf_upd, jnp.where(seeding, single_buf, previous.m_fast)
        )
        m_slow_next = jnp.where(
            running, ms_upd, jnp.where(seeding, seed_slow, previous.m_slow)
        )
        buffer = jnp.where(running, m_two, single_buf)
        modes_init_next = previous.modes_initialized | seeding

    nesterov = _lerp(grad, buffer, momentum)
    return nesterov, PhysMuonParamState(
        momentum=buffer,
        magma_score=previous.magma_score,
        m_fast=m_fast_next,
        m_slow=m_slow_next,
        osc=osc_next,
        drift=drift_next,
        modes_initialized=modes_init_next,
        gate_initialized=gate_init_next,
        budget_row=previous.budget_row,
        budget_col=previous.budget_col,
        budget_init=previous.budget_init,
    )


def build_phys_muon(
    *,
    momentum: float = 0.95,
    weight_decay: float = 0.001,
    adam_betas: tuple[float, float] = (0.9, 0.95),
    lr_adjust: float = 0.0,
    lr_adjust_coeff: float = 0.18,
    muon_mode: str = "slice",
    enable_gram: bool = True,
    magma_muon: bool = True,
    adam_patterns: Sequence[str] = (),
    matrix_sharding: NamedSharding | None = None,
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
) -> optax.GradientTransformationExtraArgs:
    """Construct the pure JAX PhysMuon transformation matching PyTorch PhysMuonOptimizer.

    Reuses HybridMuon's parameter routing, Adam/AdamW updates, Gram/Standard
    Newton-Schulz orthogonalization, and Magma-lite alignment damping while
    replacing Muon single-EMA momentum with two-mode relaxation memory,
    optional oscillation-gated readout, optional fluctuation-calibrated output
    budget, and an optional running-median spike guard.

    Returns
    -------
    optax.GradientTransformationExtraArgs
        Transformation accepting ``learning_rate`` and optional ``active``,
        ``grad_norm``, and ``grad_fluctuations`` extra arguments on every
        update.
    """
    muon_mode = muon_mode.lower()
    start_step = int(start_step)
    spike_window = int(spike_window)
    spike_guard = float(spike_guard)
    budget = bool(budget)
    budget_lam = float(budget_lam)
    budget_clamp = float(budget_clamp)
    budget_beta = float(budget_beta)
    _validate_phys_muon_args(
        muon_mode=muon_mode,
        start_step=start_step,
        beta_fast=float(beta_fast),
        beta_slow=float(beta_slow),
        w_fast=float(w_fast),
        w_max=float(w_max),
        gate_beta=float(gate_beta),
        budget_lam=budget_lam,
        budget_clamp=budget_clamp,
        budget_beta=budget_beta,
        spike_guard=spike_guard,
        spike_window=spike_window,
    )
    patterns = tuple(sorted({pattern.lower() for pattern in adam_patterns}))

    def routes_for(params: Any) -> tuple[list[jax.Array], Any, list[_Route]]:
        items, tree = jax.tree_util.tree_flatten_with_path(params)
        routes = [
            _route_parameter(_parameter_name(path), value.shape, muon_mode, patterns)
            for path, value in items
        ]
        return [value for _, value in items], tree, routes

    def init_fn(params: Any) -> PhysMuonState:
        values, _, routes = routes_for(params)
        states: list[PhysMuonParamState | AdamState] = []
        for value, route in zip(values, routes, strict=True):
            if route.kind == "muon":
                assert route.matrix_shape is not None
                batch, rows, cols = route.matrix_shape
                zeros = jnp.zeros_like(value)
                states.append(
                    PhysMuonParamState(
                        momentum=zeros,
                        magma_score=jnp.full((batch,), 0.5, dtype=jnp.float32),
                        m_fast=zeros,
                        m_slow=zeros,
                        osc=jnp.zeros((), dtype=jnp.float32),
                        drift=jnp.zeros((), dtype=jnp.float32),
                        modes_initialized=jnp.asarray(shadow),
                        gate_initialized=jnp.asarray(False),
                        budget_row=jnp.ones((batch, rows), dtype=jnp.float32),
                        budget_col=jnp.ones((batch, cols), dtype=jnp.float32),
                        budget_init=jnp.asarray(False),
                    )
                )
            else:
                states.append(
                    AdamState(
                        jnp.zeros_like(value, dtype=jnp.float32),
                        jnp.zeros_like(value, dtype=jnp.float32),
                        jnp.ones((), dtype=jnp.float32),
                        jnp.ones((), dtype=jnp.float32),
                    )
                )
        ring_len = spike_window if spike_guard > 0.0 else 1
        guard_state = SpikeGuardState(
            ring=jnp.full((ring_len,), jnp.inf, dtype=jnp.float64),
            pos=jnp.zeros((), dtype=jnp.int64),
            count=jnp.zeros((), dtype=jnp.int64),
            frozen_steps=jnp.zeros((), dtype=jnp.int64),
        )
        return PhysMuonState(
            parameters=tuple(states),
            step=jnp.zeros((), dtype=jnp.int64),
            spike_guard=guard_state,
        )

    def update_fn(
        updates: Any,
        state: PhysMuonState,
        params: Any = None,
        *,
        learning_rate: float | jax.Array,
        active: Any = None,
        grad_norm: float | jax.Array | None = None,
        grad_fluctuations: Any = None,
        **extra_args: Any,
    ) -> tuple[Any, PhysMuonState]:
        del extra_args
        if params is None:
            raise ValueError(
                "PhysMuon requires current parameters for decoupled weight decay."
            )
        values, tree, routes = routes_for(params)
        gradients = tree.flatten_up_to(updates)
        active_leaves = (
            [jnp.asarray(True)] * len(values)
            if active is None
            else tree.flatten_up_to(active)
        )
        if any(getattr(enabled, "shape", ()) != () for enabled in active_leaves):
            raise ValueError(
                "PhysMuon active mask must contain one scalar per parameter."
            )

        if spike_guard > 0.0:
            norm_in = (
                _global_grad_norm(gradients, active_leaves)
                if grad_norm is None
                else jnp.asarray(grad_norm, dtype=jnp.float64)
            )
            is_spike, next_guard = _update_spike_guard(
                state.spike_guard, norm_in, spike_guard, spike_window
            )
        else:
            is_spike = jnp.asarray(False)
            next_guard = state.spike_guard

        lr = jnp.asarray(learning_rate, dtype=jnp.float32)
        active_two_mode = state.step >= start_step
        deltas: list[jax.Array | None] = [None] * len(values)
        next_states: list[PhysMuonParamState | AdamState] = list(state.parameters)
        budget_scales: dict[int, tuple[jax.Array, jax.Array, jax.Array]] = {}
        fluct_list: Sequence[Any] | None = None
        if budget and grad_fluctuations is not None:
            if isinstance(grad_fluctuations, tuple) and len(grad_fluctuations) == len(
                values
            ):
                fluct_list = grad_fluctuations
            else:
                fluct_list = tree.flatten_up_to(grad_fluctuations)
        buckets: dict[
            tuple[tuple[int, ...], Any, bool], list[tuple[int, jax.Array]]
        ] = {}

        for index, (value, grad, previous, route) in enumerate(
            zip(values, gradients, state.parameters, routes, strict=True)
        ):
            if route.kind != "muon":
                assert isinstance(previous, AdamState)
                deltas[index], next_states[index] = _adam_step(
                    value,
                    grad,
                    previous,
                    route_kind=route.kind,
                    adam_betas=adam_betas,
                    lr=lr,
                    lr_adjust=lr_adjust,
                    weight_decay=weight_decay,
                )
                continue

            assert isinstance(previous, PhysMuonParamState)
            assert route.matrix_shape is not None
            nesterov, pm_state = _two_mode_update(
                grad,
                previous,
                step=state.step,
                momentum=momentum,
                start_step=start_step,
                beta_fast=beta_fast,
                beta_slow=beta_slow,
                w_fast=w_fast,
                gate=gate,
                w_max=w_max,
                gate_beta=gate_beta,
                shadow=shadow,
                is_spike=is_spike,
            )
            score = previous.magma_score
            if magma_muon:
                score = _magma_score(
                    grad.astype(pm_state.momentum.dtype),
                    pm_state.momentum,
                    score,
                    route.matrix_shape,
                )
            batch, rows, cols = route.matrix_shape
            ns_input = nesterov.reshape(batch, rows, cols)
            if budget:
                obs = None if fluct_list is None else fluct_list[index]
                row_ema = pm_state.budget_row
                col_ema = pm_state.budget_col
                b_init = pm_state.budget_init
                if obs is not None:
                    raw_r = jnp.asarray(obs[0], dtype=jnp.float32).reshape(batch, rows)
                    raw_c = jnp.asarray(obs[1], dtype=jnp.float32).reshape(batch, cols)
                    has_obs = (
                        jnp.asarray(obs[2], dtype=jnp.bool_)
                        if len(obs) == 3
                        else jnp.asarray(True)
                    )
                    raw_finite = jnp.all(jnp.isfinite(raw_r)) & jnp.all(
                        jnp.isfinite(raw_c)
                    )
                    valid = has_obs & raw_finite & (~is_spike)
                    if not shadow:
                        valid = valid & active_two_mode
                    safe_r = jnp.where(
                        valid, jnp.maximum(raw_r, PHYSMUON_BUDGET_EPS), row_ema
                    )
                    safe_c = jnp.where(
                        valid, jnp.maximum(raw_c, PHYSMUON_BUDGET_EPS), col_ema
                    )
                    cand_r = jnp.where(
                        b_init, _lerp(row_ema, safe_r, 1.0 - budget_beta), safe_r
                    )
                    cand_c = jnp.where(
                        b_init, _lerp(col_ema, safe_c, 1.0 - budget_beta), safe_c
                    )
                    row_ema = jnp.where(valid, cand_r, row_ema)
                    col_ema = jnp.where(valid, cand_c, col_ema)
                    b_init = b_init | valid
                    pm_state = pm_state._replace(
                        budget_row=row_ema, budget_col=col_ema, budget_init=b_init
                    )
                budget_active = active_two_mode & b_init
                bi = _compute_budget_inv_sqrt(row_ema, budget_lam, budget_clamp)
                ai = _compute_budget_inv_sqrt(col_ema, budget_lam, budget_clamp)
                budget_scales[index] = (bi, ai, budget_active)
                u_scaled = (
                    ns_input.astype(jnp.float32) * bi[:, :, None] * ai[:, None, :]
                ).astype(ns_input.dtype)
                ns_input = jnp.where(budget_active, u_scaled, ns_input)
            next_states[index] = pm_state._replace(magma_score=score)
            use_gram = enable_gram and rows != cols
            orthogonal_shape = (min(rows, cols),) if use_gram else (rows, cols)
            buckets.setdefault((orthogonal_shape, value.dtype, use_gram), []).append(
                (index, ns_input)
            )

        def _postprocess(index: int, delta: jax.Array) -> jax.Array:
            if index not in budget_scales:
                return delta
            bi, ai, budget_active = budget_scales[index]
            return _apply_budget_post_scale(delta, bi, ai, budget_active)

        _finish_muon_buckets(
            buckets,
            values,
            routes,
            next_states,
            deltas,
            lr=lr,
            lr_adjust=lr_adjust,
            lr_adjust_coeff=lr_adjust_coeff,
            weight_decay=weight_decay,
            magma_muon=magma_muon,
            matrix_sharding=matrix_sharding,
            postprocess=_postprocess if budget_scales else None,
        )
        _apply_active_mask(deltas, next_states, state.parameters, values, active_leaves)
        return (
            tree.unflatten(deltas),
            PhysMuonState(
                parameters=tuple(next_states),
                step=state.step + jnp.asarray(1, dtype=jnp.int64),
                spike_guard=next_guard,
            ),
        )

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)
