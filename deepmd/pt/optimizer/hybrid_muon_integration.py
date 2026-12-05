# SPDX-License-Identifier: LGPL-3.0-or-later
"""HybridMuon integration shared by the PyTorch trainers."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
import torch.distributed as dist
from torch.nn.parallel import (
    DistributedDataParallel,
)

from deepmd.pt.optimizer.hybrid_muon import (
    DDPPhysMuonBudgetHook,
    HybridMuonOptimizer,
    restore_physmuon_state,
    split_physmuon_state,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Mapping,
        Sequence,
    )


def _explicit_optimizer_keys(config: Mapping[str, Any]) -> frozenset[str]:
    """Return user-supplied optimizer keys, preserving pre-normalization presence."""
    explicit = getattr(config, "_explicit_keys", None)
    if explicit is not None:
        return frozenset(str(k) for k in explicit)
    return frozenset(str(k) for k in config)


def hybrid_muon_kwargs(
    optimizer_params: Mapping[str, Any], num_steps: int, adam_patterns: Sequence[str]
) -> dict[str, Any]:
    """Resolve trainer options against the original training horizon."""
    get = optimizer_params.get
    explicit_keys = _explicit_optimizer_keys(optimizer_params)
    start = get("physmuon_start_step")
    if start is None:
        ratio = float(get("physmuon_start_ratio", 0.3077))
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"physmuon_start_ratio must be in [0, 1], got {ratio}.")
        start = round(num_steps * ratio)
    start = int(start)
    if start < 0:
        raise ValueError(f"physmuon_start_step must be >= 0, got {start}.")
    kwargs: dict[str, Any] = {
        "adam_betas": (float(get("adam_beta1", 0.9)), float(get("adam_beta2", 0.95))),
        "adam_patterns": tuple(adam_patterns),
        "momentum": float(get("momentum", 0.95)),
        "lr_adjust": float(get("lr_adjust", 0.0)),
        "lr_adjust_coeff": float(get("lr_adjust_coeff", 0.18)),
        "muon_mode": str(get("muon_mode", "slice")),
        "enable_gram": bool(get("enable_gram", True)),
        "flash_muon": bool(get("flash_muon", True)),
        "magma_muon": bool(get("magma_muon", True)),
        "physmuon_start_step": start,
        "physmuon_beta_fast": float(get("physmuon_beta_fast", 0.90)),
        "physmuon_beta_slow": float(get("physmuon_beta_slow", 0.995)),
        "physmuon_w_fast": float(get("physmuon_w_fast", 0.3)),
        "physmuon_gate": bool(get("physmuon_gate", True)),
        "physmuon_w_max": float(get("physmuon_w_max", 0.3)),
        "physmuon_gate_beta": float(get("physmuon_gate_beta", 0.9)),
        "physmuon_shadow": bool(get("physmuon_shadow", True)),
        "physmuon_budget_lam": float(get("physmuon_budget_lam", 0.5)),
        "physmuon_budget_clamp": float(get("physmuon_budget_clamp", 2.0)),
        "physmuon_budget_beta": float(get("physmuon_budget_beta", 0.95)),
        "physmuon_spike_guard": float(get("physmuon_spike_guard", 0.0)),
        "physmuon_spike_window": int(get("physmuon_spike_window", 1000)),
    }
    if "physmuon" in explicit_keys:
        kwargs["physmuon"] = bool(optimizer_params["physmuon"])
    if "physmuon_budget" in explicit_keys:
        kwargs["physmuon_budget"] = bool(optimizer_params["physmuon_budget"])
    return kwargs


_PARAMETER_MOMENTS = frozenset(
    ("momentum_buffer", "exp_avg", "exp_avg_sq", "pm_m_fast", "pm_m_slow")
)


def _load_fsdp_checkpoint(
    target: HybridMuonOptimizer,
    state_dict: dict[str, Any],
    load_fn: Callable[[dict[str, Any]], None],
) -> None:
    """Give DCP the names and local placements needed for a cross-topology resume."""
    groups = state_dict.get("param_groups", [])
    states = state_dict.get("state", {})
    # DCP uses a dummy optimizer update to infer a template. Its fields depend
    # on today's options: a disabled budget disappears on non-source ranks,
    # and a newly enabled guard can inherit the dummy step's spike history.
    # Broadcast only field names. DCP itself distributes all checkpoint values.
    schema = [
        [
            (tuple(g), {name: tuple(states.get(name, {})) for name in g["params"]})
            for g in groups
        ]
    ]
    dist.broadcast_object_list(schema, src=0)

    if not any(keys for _, fields in schema[0] for keys in fields.values()):
        # With no moments DCP has no tensor from which to infer a device. Let
        # the normal loader map the saved groups onto the live parameters.
        saved_groups = [groups]
        dist.broadcast_object_list(saved_groups, src=0)
        target.load_state_dict({"param_groups": saved_groups[0], "state": {}})
        return

    # DDP/ZeRO saves integer IDs. DCP distributes moments by matching FQNs.
    names = {}
    for (_, fields), live in zip(schema[0], target.param_groups, strict=True):
        for key, param in zip(fields, live["params"], strict=True):
            if isinstance(key, int):
                if id(param) not in target._param_name_map:
                    raise ValueError(
                        "Call set_param_names before migrating a DDP checkpoint to FSDP2."
                    )
                names[key] = target._param_name_map[id(param)]
            else:
                names[key] = key
    if groups:
        state_dict = {
            **state_dict,
            "param_groups": [
                {**g, "params": [names[key] for key in g["params"]]} for g in groups
            ],
            # An unused parameter can legitimately have an empty optimizer state.
            "state": {name: states.get(key, {}) for key, name in names.items()},
        }

    def checkpoint_template(
        opt: torch.optim.Optimizer, local: dict[str, Any]
    ) -> dict[str, Any]:
        local_states = {}
        local_groups = []
        for group, live, (keys, fields) in zip(
            local["param_groups"], opt.param_groups, schema[0], strict=True
        ):
            local_groups.append({key: group.get(key, 0) for key in keys})
            for pid, param, saved_name in zip(
                group["params"], live["params"], fields, strict=True
            ):
                name = target._param_name_map.get(id(param))
                state_keys = fields.get(name, fields[saved_name])
                local_state = local["state"].get(pid, {})
                if state_keys:
                    # DCP consults the tensor placement for full-sized moments.
                    # Scalar gate values are materialized by the direct loader.
                    slots = {}
                    for key in state_keys:
                        if key in local_state:
                            slots[key] = local_state[key]
                        elif key in _PARAMETER_MOMENTS:
                            # DCP writes into this shard in place.
                            dtype = (
                                torch.float32
                                if key in ("exp_avg", "exp_avg_sq")
                                else param.dtype
                            )
                            slots[key] = torch.empty_like(param, dtype=dtype)
                        else:
                            slots[key] = 0
                    local_states[pid] = slots
        return {**local, "state": local_states, "param_groups": local_groups}

    handle = target.register_state_dict_post_hook(checkpoint_template)
    try:
        load_fn(state_dict)
    finally:
        handle.remove()


def load_hybrid_muon_state(
    optimizer: torch.optim.Optimizer,
    state_dict: dict[str, Any] | None,
    *,
    load_fn: Callable[[dict[str, Any]], None],
    current_config: Mapping[str, Any],
    resume_step: int,
    restart_training: bool,
) -> None:
    """Restore through the trainer's loader, including FSDP2 state distribution."""
    if not restart_training and state_dict is None:
        return
    target = getattr(optimizer, "optim", optimizer)
    configs = target.snapshot_physmuon_configs()
    explicit_keys = _explicit_optimizer_keys(current_config)
    has_explicit_pm = "physmuon" in explicit_keys
    has_explicit_budget = "physmuon_budget" in explicit_keys
    for cfg in configs:
        for bkey in (
            "physmuon_budget_lam",
            "physmuon_budget_clamp",
            "physmuon_budget_beta",
        ):
            if bkey in explicit_keys:
                cfg[bkey] = float(current_config[bkey])

    wrapped = target is not optimizer
    if state_dict is not None:
        if wrapped:
            # ZeRO writes None into non-owned entries and bypasses the inner loader.
            ordinary, protected = split_physmuon_state(
                state_dict, optimizer.param_groups
            )
            load_fn(ordinary)
            restore_physmuon_state(target, protected)
            for group in target.param_groups:
                for p in group["params"]:
                    if p not in target.state:
                        continue
                    state = target.state[p]
                    for key, value in state.items():
                        if (
                            isinstance(value, torch.Tensor)
                            and value.ndim == 0
                            and key != "step"
                        ):
                            state[key] = value.to(p.device)
                    # Outer and inner must expose the same restored local state.
                    optimizer.state[p] = state
        else:
            # FSDP2 first translates names to parameter IDs and distributes DTensors.
            # The optimizer's loader protects the resulting rank-local values.
            target._defer_physmuon_finalize = True
            try:
                if load_fn != target.load_state_dict and any(
                    hasattr(p, "device_mesh")
                    for group in target.param_groups
                    for p in group["params"]
                ):
                    _load_fsdp_checkpoint(target, state_dict, load_fn)
                else:
                    load_fn(state_dict)
            finally:
                target._defer_physmuon_finalize = False

    has_saved_state = state_dict is not None
    resolved_policies: list[tuple[bool, bool]] = []
    for group, disabled, enabled in zip(
        target.param_groups,
        target._explicit_disables,
        target._explicit_enables,
        strict=True,
    ):
        saved_pm = bool(group.get("physmuon", False)) if has_saved_state else False
        saved_bgt = (
            bool(group.get("physmuon_budget", False)) if has_saved_state else False
        )
        if "physmuon" in disabled:
            want_pm = False
        elif has_explicit_pm:
            want_pm = bool(current_config["physmuon"])
        elif "physmuon" in enabled:
            want_pm = True
        else:
            want_pm = saved_pm

        if not want_pm or "physmuon_budget" in disabled:
            want_bgt = False
        elif has_explicit_budget:
            want_bgt = bool(current_config["physmuon_budget"])
        elif "physmuon_budget" in enabled:
            want_bgt = True
        elif saved_pm:
            want_bgt = saved_bgt
        else:
            want_bgt = False
        resolved_policies.append((want_pm, want_bgt))

    target.finalize_physmuon_state_load(
        configs,
        wrapper_param_groups=optimizer.param_groups if wrapped else None,
        resume_step=resume_step if restart_training else None,
        has_saved_state=has_saved_state,
        resolved_policies=resolved_policies,
    )


def install_ddp_hooks(
    wrapper: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    base_hook: Callable | None = None,
    base_state: Any = None,
) -> DDPPhysMuonBudgetHook | None:
    """Install the single DDP hook required by the restored configuration."""
    target = getattr(optimizer, "optim", optimizer)
    if isinstance(target, HybridMuonOptimizer) and target.needs_grad_fluctuations:
        if (
            not (dist.is_available() and dist.is_initialized())
            or not isinstance(wrapper, DistributedDataParallel)
            or dist.get_world_size(wrapper.process_group) < 2
        ):
            raise ValueError(
                "physmuon_budget=True requires DistributedDataParallel with "
                "world_size >= 2 (ZeRO stage 0 or 1)."
            )
        return HybridMuonOptimizer.register_ddp_budget_hook(
            wrapper, optimizer, base_hook=base_hook, base_state=base_state
        )
    if base_hook is not None:
        wrapper.register_comm_hook(base_state, base_hook)
    return None


class HybridMuonStepController:
    """Coordinate backward and optimizer state using the shared committed step."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        budget_hook: DDPPhysMuonBudgetHook | None = None,
        *,
        start_step: int = 0,
    ) -> None:
        self.optimizer = optimizer
        self.target = getattr(optimizer, "optim", optimizer)
        self.budget_hook = budget_hook
        self.step = self._committed_step()
        if budget_hook is not None:
            budget_hook.set_step(self.step)

    def _committed_step(self) -> int:
        return next(
            (
                int(g.get("pm_step", 0))
                for g in self.target.param_groups
                if g.get("physmuon")
            ),
            0,
        )

    def begin_update(self, training_step: int | None = None) -> None:
        """Lock the update index before backward; skipped attempts reuse the index."""
        if self.budget_hook is not None:
            self.budget_hook.set_step(self.step)
        for outer, inner in zip(
            self.optimizer.param_groups, self.target.param_groups, strict=True
        ):
            if inner.get("physmuon"):
                inner["pm_step"] = outer["pm_step"] = self.step

    def prepare_step(
        self,
        parameters: Iterable[torch.nn.Parameter],
        pre_clip_norm: torch.Tensor | float | None = None,
    ) -> None:
        """Stage the model-wide norm and observations for a globally accepted update."""
        if self.target.needs_pre_clip_grad_norm:
            if pre_clip_norm is None:
                pre_clip_norm = self.target.compute_global_grad_norm(parameters)
            self.target.set_pre_clip_grad_norm(pre_clip_norm)
        if self.budget_hook is not None:
            self.budget_hook.sync_to_optimizer()

    def finish_update(self, applied: bool = True) -> None:
        """Advance the shared update index only after the optimizer committed."""
        if applied:
            self.step = self._committed_step()
        else:
            self.target.set_pre_clip_grad_norm(None)
            self.target.observe_grad_fluctuations({})
            if self.budget_hook is not None:
                self.budget_hook.set_step(self.step)
