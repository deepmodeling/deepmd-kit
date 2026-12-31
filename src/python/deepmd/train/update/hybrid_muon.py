# SPDX-License-Identifier: LGPL-3.0-or-later
"""HybridMuon updates for PyTorch models.

Shared parameters inherit the declarations of all their owners. Unmarked
vectors and scalars use Adam, and effective matrix dimensions exclude
singleton axes. Explicit AdamW routes and Muon apply decoupled weight decay.

For gradient g and momentum coefficient beta, Muon updates the momentum
m = beta * m + (1 - beta) * g and orthogonalizes the Nesterov lookahead
beta * m + (1 - beta) * g. Each matrix receives the orthogonalized update
multiplied by its scale and the learning rate. Optional Magma damping
adjusts each slice independently.

Momentum follows the gradient dtype. Standard Newton-Schulz uses BF16.
The Gram iteration normalizes in FP32 and uses five safety-scaled Polar
Express polynomials in FP16. Adam accumulates moments in FP32.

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
.. [6] Dao-AILab, "gram-newton-schulz."
       https://github.com/Dao-AILab/gram-newton-schulz
.. [7] DeepSeek-AI, "DeepSeek-V4: Towards Highly Efficient Million-Token
       Context Intelligence," 2026. Section 2.4 introduces the two-stage
       hybrid Newton-Schulz (8 fast + 2 polish iterations) and uses
       gamma=0.18 for update-RMS rescaling with AdamW ε=1e-20.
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

import numpy as np
import torch
from torch.optim.optimizer import (
    Optimizer,
)

from deepmd.execution.kernels.train.muon import (
    ADAM_EPS,
    MuonGroup,
    MuonKernels,
    MuonMatrix,
    damping,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Sequence,
    )


_GradientSignature = tuple[int, ...]
_MatrixShape = tuple[int, int, int]
_AdamClock = tuple[torch.Tensor, torch.Tensor]
_POWER_KEYS = ("beta1_pow_device", "beta2_pow_device")
_PARAMETER_POWER_KEYS = ("beta1_pow", "beta2_pow")
_CORRECTION_KEYS = ("bias_correction1", "bias_correction2")


@dataclass(frozen=True, slots=True)
class _Routing:
    """Parameter order and physical matrix dimensions for one group."""

    adam: list[torch.Tensor]
    adamw: list[torch.Tensor]
    muon: list[tuple[torch.Tensor, _MatrixShape]]
    matrix_capacity: int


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
        torch._foreach_lerp_(momentum_buffers, gradients, 1.0 - momentum)
        return torch._foreach_lerp(gradients, momentum_buffers, momentum)
    for momentum_buffer, grad in zip(momentum_buffers, gradients, strict=True):
        momentum_buffer.lerp_(grad, 1.0 - momentum)
    return [
        torch.lerp(grad, momentum_buffer, momentum)
        for grad, momentum_buffer in zip(gradients, momentum_buffers, strict=True)
    ]


def parameter_roles(module: torch.nn.Module) -> tuple[str, ...]:
    """Resolve module declarations in the unique parameter order before sharding.

    Each owner yields pairs of live tensors and roles from ``parameter_roles()``.
    Sparse input projections use AdamW on matrices, including singleton tables.
    Explicit Adam declarations protect biases and normalization scales within
    those projections. When owners of a shared parameter explicitly declare
    both Adam and AdamW, the AdamW declaration takes precedence.

    Parameters
    ----------
    module : torch.nn.Module
        Model with all task and parameter sharing already established.

    Returns
    -------
    tuple[str, ...]
        One of ``"adam"``, ``"adamw"`` or ``"muon"`` per parameter. Muon candidates
        also require a matrix view supported by the group's ``muon_mode``.
    """
    priority = {"sparse": 1, "adam": 2, "adamw": 3}
    declared: dict[torch.Tensor, str] = {}
    for owner in module.modules():
        # A task in a ModuleDict may have the same name as the method.
        declare = getattr(type(owner), "parameter_roles", None)
        if declare is None:
            continue
        for parameter, role in declare(owner):
            if role not in priority:
                raise ValueError(
                    f"Unsupported parameter role {role!r} on {type(owner).__name__}"
                )
            current = declared.get(parameter)
            if current is None or priority[role] > priority[current]:
                declared[parameter] = role

    roles = []
    for parameter in module.parameters():
        role = declared.get(parameter)
        if role == "sparse":
            role = "adamw" if parameter.ndim >= 2 else "adam"
        if role is None:
            role = _shape_role(parameter)
        roles.append(role)
    return tuple(roles)


def _shape_role(parameter: torch.Tensor) -> str:
    """Use Adam for effective vectors and scalars."""
    return "muon" if len(get_effective_shape(parameter.shape)) >= 2 else "adam"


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


def _validate_mode(mode: str) -> None:
    if mode not in {"2d", "flat", "slice"}:
        raise ValueError(f"Invalid muon_mode '{mode}'. Use '2d', 'flat', or 'slice'.")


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
    _validate_mode(muon_mode)
    if len(effective_shape) < 2 or (muon_mode == "2d" and len(effective_shape) != 2):
        return None
    if muon_mode == "flat":
        return (1, math.prod(effective_shape[:-1]), effective_shape[-1])
    return (math.prod(effective_shape[:-2]), effective_shape[-2], effective_shape[-1])


def _check_moments(
    state: dict[str, Any], slot: int | str, matrix: tuple[int, int, int] | None
) -> None:
    """Reject a saved update that would silently initialize different moments."""
    adam = {"exp_avg", "exp_avg_sq"}
    if matrix is None:
        if not adam.issubset(state) or "momentum_buffer" in state:
            raise ValueError(f"Expected Adam moments for HybridMuon slot {slot}")
        return
    if "momentum_buffer" not in state or not adam.isdisjoint(state):
        raise ValueError(f"Expected Muon momentum for HybridMuon slot {slot}")
    score = state.get("magma_score")
    if score is not None and (
        not isinstance(score, torch.Tensor) or score.shape != (matrix[0],)
    ):
        raise ValueError(
            f"Expected {matrix[0]} Magma scores for HybridMuon slot {slot}, "
            f"got {getattr(score, 'shape', type(score))}"
        )


def _route(
    parameter: torch.Tensor, mode: str, roles: dict[torch.Tensor, str] | None
) -> tuple[str, tuple[int, int, int] | None]:
    """Resolve the update and optional matrix view for one live parameter."""
    role = _shape_role(parameter) if roles is None else roles[parameter]
    if role != "muon":
        return role, None
    matrix = get_matrix_view_shape(get_effective_shape(parameter.shape), mode)
    return ("muon", matrix) if matrix is not None else ("adamw", None)


def _validate_options(group: dict[str, Any]) -> None:
    if "muon_mode" not in group or "adam_betas" not in group:
        raise ValueError("Expected a HybridMuon optimizer parameter group")
    _validate_mode(group["muon_mode"])
    # Group powers are accumulated in FP32. A coefficient that rounds to
    # one gives a zero denominator in the first bias correction.
    betas = group["adam_betas"]
    if len(betas) != 2 or any(not 0 <= b < 1 or np.float32(b) == 1 for b in betas):
        raise ValueError(
            f"HybridMuon requires two Adam betas in [0, 1) at FP32 precision, got {betas}"
        )


def validate_muon_group(
    parameters: Iterable[torch.Tensor],
    roles: dict[torch.Tensor, str] | None,
    group: dict[str, Any],
    state: dict[int | str, dict[str, Any]],
) -> None:
    """Match saved slots to their update rules before loading or partitioning."""
    _validate_options(group)
    shared = _read_clock(group, _POWER_KEYS, "group Adam clock")
    for parameter, slot in zip(parameters, group["params"], strict=True):
        if slot not in state:
            continue
        _, matrix = _route(parameter, group["muon_mode"], roles)
        _check_moments(state[slot], slot, matrix)
        if matrix is None:
            corrections, powers = _parameter_clocks(state[slot])
            if corrections is None and powers is None and shared is None:
                raise ValueError(f"HybridMuon Adam slot {slot} is missing its clock")


def _read_clock(
    record: dict[str, Any],
    keys: tuple[str, str],
    label: str,
    device: torch.device | None = None,
) -> _AdamClock | None:
    """Read paired scalar clocks before sharding or on the owner's device."""
    first, second = (record.get(name) for name in keys)
    if (first is None) != (second is None):
        raise ValueError(f"HybridMuon checkpoint contains an incomplete {label}")
    if first is None:
        return None
    return (
        torch.as_tensor(first, dtype=torch.float32, device=device).reshape(()),
        torch.as_tensor(second, dtype=torch.float32, device=device).reshape(()),
    )


def _parameter_clocks(
    state: dict[str, Any], device: torch.device | None = None
) -> tuple[_AdamClock | None, _AdamClock | None]:
    """Read current and historical representations of a parameter's Adam clock."""
    return (
        _read_clock(state, _CORRECTION_KEYS, "per-parameter Adam correction", device),
        _read_clock(state, _PARAMETER_POWER_KEYS, "per-parameter Adam power", device),
    )


class HybridMuonOptimizer(Optimizer):
    """
    Combine Muon matrix updates with Adam and AdamW.

    Bind the owning modules' roles with :meth:`bind_parameters` before
    restoring optimizer state or taking a step. Without a binding, the
    effective shape alone selects the update.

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
        Applied to the Muon and AdamW groups, including explicitly routed
        vectors and singleton tables.
    adam_betas : tuple[float, float]
        Adam beta coefficients with default (0.9, 0.95).
    lr_adjust : float
        A nonpositive value scales each m-by-n Muon matrix by
        ``lr_adjust_coeff * sqrt(max(m, n))`` and leaves the Adam rate
        unchanged. A positive value uses ``sqrt(max(1, m / n))`` for Muon
        and divides the Adam rate by ``lr_adjust``.
    lr_adjust_coeff : float
        Coefficient for matching the update RMS of AdamW. Defaults to 0.18.
    muon_mode : str
        After singleton removal, ``"2d"`` routes matrices to Muon and higher
        ranks to AdamW. ``"flat"`` folds all leading axes into rows.
        ``"slice"`` updates each matrix on the last two axes independently.
    enable_gram : bool
        Use Gram Newton-Schulz for rectangular matrices and the standard
        iteration for square matrices. Default is True.
    flash_muon : bool
        Enable symmetric Triton products on NVIDIA devices with native BF16
        support and ``enable_gram=False``. Other cases use PyTorch products.
        Default is True.
    magma_muon : bool
        Enable Magma-lite damping on Muon updates with default True.
        This computes momentum-gradient cosine alignment per Muon block,
        applies EMA smoothing, and rescales Muon updates in [0.1, 1.0].
        Damping leaves Adam and AdamW updates unchanged.
    use_foreach : bool, optional
        Use multi-tensor operations by default. Set to False for FSDP2
        because some foreach operations lack DTensor sharding rules.
    use_cuda_graph : bool
        Capture and replay the matrix iteration on CUDA after warmup.

    Examples
    --------
    >>> optimizer = HybridMuonOptimizer(model.parameters(), lr=5e-4)
    >>> optimizer.bind_parameters(model.parameters(), parameter_roles(model))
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
        enable_gram: bool = True,
        flash_muon: bool = True,
        magma_muon: bool = True,
        use_foreach: bool | None = None,
        use_cuda_graph: bool = True,
    ) -> None:
        muon_mode = str(muon_mode).lower()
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
        }
        super().__init__(params, defaults)
        for group in self.param_groups:
            _validate_options(group)

        self._multiple_tasks = False
        self._roles: dict[torch.Tensor, str] | None = None
        self._routing: list[_Routing] = []
        self._kernels = MuonKernels(flash=flash_muon, use_cuda_graph=use_cuda_graph)
        self._use_foreach = True if use_foreach is None else bool(use_foreach)
        self._next_grad_scale: torch.Tensor | None = None
        self._skip_update: torch.Tensor | None = None
        self._parameters: tuple[torch.Tensor, ...] = ()
        self._adam_ones: dict[torch.device, torch.Tensor] = {}
        self._adam_param_indices: frozenset[int] = frozenset()
        self._adam_signature: _GradientSignature | None = None
        self._per_parameter_adam_clock = False
        self._clocks_initialized = False

    def bind_parameters(
        self,
        parameters: Iterable[torch.Tensor],
        roles: Sequence[str],
        *,
        multiple_tasks: bool = False,
    ) -> None:
        """Bind the ordered declarations to the live distributed parameters.

        FSDP replaces parameters with DTensors in module order. ZeRO assigns
        a subset of those slots to each optimizer and may reorder them. The
        parameter objects identify the owners independently of rank order.
        """
        self._roles = dict(zip(parameters, roles, strict=True))
        self._multiple_tasks = multiple_tasks
        self._invalidate_binding()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """
        Load optimizer state and invalidate captured runtime state.

        Parameters
        ----------
        state_dict : dict[str, Any]
            Optimizer state returned by :meth:`state_dict`.
        """
        for live, saved in zip(
            self.param_groups, state_dict["param_groups"], strict=True
        ):
            validate_muon_group(live["params"], self._roles, saved, state_dict["state"])
        super().load_state_dict(state_dict)
        # The base loader casts floating state to the parameter dtype.
        # Only Muon momentum follows the parameter. The other slots preserve
        # the FP32 checkpoint values even for lower-precision parameters.
        for group, saved in zip(
            self.param_groups, state_dict["param_groups"], strict=True
        ):
            group.setdefault("enable_gram", True)
            group.setdefault("magma_muon", True)
            for p, key in zip(group["params"], saved["params"], strict=True):
                for name, value in self.state.get(p, {}).items():
                    if not isinstance(value, torch.Tensor):
                        continue
                    if (
                        name in ("exp_avg", "exp_avg_sq", "momentum_buffer")
                        and value.shape != p.shape
                    ):
                        raise ValueError(
                            f"HybridMuon {name} shape {value.shape} differs from "
                            f"parameter shape {p.shape}"
                        )
                    source = state_dict["state"][key][name]
                    dtype = p.dtype if name == "momentum_buffer" else torch.float32
                    # Same-device loads can retain the caller's live state tensor.
                    if value is source or value.dtype != dtype:
                        value = source.to(device=p.device, dtype=dtype, copy=True)
                    self.state[p][name] = value.contiguous()
        self._invalidate_binding()

    def _invalidate_binding(self) -> None:
        """Rebuild routes and clocks from live parameters after binding or restore."""
        self._routing.clear()
        self._parameters = ()
        self._adam_signature = None
        self._per_parameter_adam_clock = False
        self._clocks_initialized = False
        self._next_grad_scale = None
        self._skip_update = None
        self._kernels.invalidate()

    def _build_param_routing(self) -> None:
        """Group live parameters in slot order once per binding."""
        if self._routing:
            return
        parameters = []
        adam_indices = []
        for group in self.param_groups:
            matrices = []
            adam = []
            adamw = []
            for p in group["params"]:
                if not p.numel():
                    continue
                role, matrix = _route(p, group["muon_mode"], self._roles)
                if matrix is None:
                    adam_indices.append(len(parameters))
                    target = adam if role == "adam" else adamw
                    target.append(p)
                else:
                    matrices.append((p, matrix))
                parameters.append(p)
            capacity = sum(p.numel() for p, _ in matrices)
            self._routing.append(_Routing(adam, adamw, matrices, capacity))
        self._parameters = tuple(parameters)
        self._adam_param_indices = frozenset(adam_indices)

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

        if self._per_parameter_adam_clock:
            return
        for key in _POWER_KEYS:
            if key not in group:
                group[key] = torch.ones((), dtype=torch.float32, device=device)
            elif group[key].device != device or group[key].dtype != torch.float32:
                group[key] = group[key].to(device=device, dtype=torch.float32)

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

    def _adam_apply_updates(self, active: MuonGroup) -> None:
        """Apply the Adam increment with group or per-parameter corrections."""
        params = active.adam
        exp_avgs, exp_avg_sqs = active.averages, active.squares
        bias_correction1, bias_correction2 = active.corrections
        group, lr_factor = active.group, active.adam_factor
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
            return

        pairs: Iterable[tuple[torch.Tensor, torch.Tensor]]
        if self._per_parameter_adam_clock:
            pairs = zip(bias_correction1, bias_correction2, strict=True)
        else:
            pair = (1.0 - group["beta1_pow_device"], 1.0 - group["beta2_pow_device"])
            pairs = [pair] * len(params)
        for p, exp_avg, exp_avg_sq, (correction1, correction2) in zip(
            params, exp_avgs, exp_avg_sqs, pairs, strict=True
        ):
            step_size = group["lr_device"] * (lr_factor / correction1)
            denom = (exp_avg_sq / correction2).sqrt().add_(ADAM_EPS)
            delta = (exp_avg / denom).mul_(step_size)
            p.add_(delta.to(p.dtype), alpha=-1)

    @staticmethod
    def attach_shard_clocks(
        state: dict[int | str, Any], groups: list[dict[str, Any]]
    ) -> None:
        """Attach each shard's Adam powers to its serialized moments.

        A change of active parameters can split the clock on only one rank.
        The group on that rank no longer represents the other shards. All
        slots on a shared clock reference the same two CPU tensors in transit.
        """
        for group in groups:
            for index in group["params"]:
                slot = state.get(index)
                if not slot or "exp_avg" not in slot:
                    continue
                if "bias_correction1" in slot or "beta1_pow" in slot:
                    continue
                for key in _POWER_KEYS:
                    slot[key] = group[key]

    @staticmethod
    def merge_shard_clocks(
        state: dict[int | str, Any], groups: list[dict[str, Any]]
    ) -> None:
        """Keep a shared checkpoint clock only when every initialized slot agrees."""
        split = any(
            "bias_correction1" in slot or "beta1_pow" in slot for slot in state.values()
        )
        for group in groups:
            slots = [state[i] for i in group["params"] if "exp_avg" in state.get(i, {})]
            if not slots and not split:
                continue
            for key in _POWER_KEYS:
                group.pop(key, None)
            if not split and all(
                key in slot and torch.equal(slot[key], slots[0][key])
                for slot in slots
                for key in _POWER_KEYS
            ):
                for key in _POWER_KEYS:
                    group[key] = slots[0][key]
                    for slot in slots:
                        del slot[key]
            else:
                for slot in slots:
                    if "beta1_pow_device" in slot:
                        for key, power in zip(
                            _CORRECTION_KEYS, _POWER_KEYS, strict=True
                        ):
                            slot[key] = 1.0 - slot.pop(power)

    def _restore_adam_clocks(self) -> None:
        """Normalize saved per-parameter powers and corrections at first use.

        Only a single-task checkpoint with uniform group powers can retain a
        shared clock, which belongs strictly to the Adam parameters already
        holding moments. An empty signature means group powers have already
        advanced with no active local Adam parameters and is distinct from an
        unstepped optimizer (``None``). All partitions of a multi-task model
        start with local clocks, including ranks without task-specific
        parameters.
        """
        individual = self._multiple_tasks
        has_group_clock = False
        for group in self.param_groups:
            device = (
                group["params"][0].device if group["params"] else torch.device("cpu")
            )
            shared = _read_clock(group, _POWER_KEYS, "group Adam clock", device)
            if shared is not None:
                group.update(zip(_POWER_KEYS, shared, strict=True))
                has_group_clock = True
            for p in group["params"]:
                state = self.state.get(p)
                if not state or "exp_avg" not in state:
                    continue
                corrections, powers = _parameter_clocks(state, p.device)
                if powers is not None:
                    for key in _PARAMETER_POWER_KEYS:
                        del state[key]
                    if corrections is None:
                        corrections = (1.0 - powers[0], 1.0 - powers[1])
                if corrections is not None:
                    state.update(zip(_CORRECTION_KEYS, corrections, strict=True))
                    individual = True
        if individual:
            self._split_adam_clock()
        elif has_group_clock:
            self._adam_signature = tuple(
                index
                for index, param in enumerate(self._parameters)
                if index in self._adam_param_indices
                and "exp_avg" in self.state.get(param, {})
            )
        else:
            self._adam_signature = None
        self._clocks_initialized = True

    def _split_adam_clock(self) -> None:
        """Give each initialized Adam parameter independent correction scalars."""
        for group in self.param_groups:
            if "beta1_pow_device" not in group:
                continue
            corrections = tuple(1.0 - group.pop(key) for key in _POWER_KEYS)
            for p in group["params"]:
                state = self.state.get(p)
                if not state or "exp_avg" not in state or "bias_correction1" in state:
                    continue
                for key, value in zip(_CORRECTION_KEYS, corrections, strict=True):
                    state[key] = value.to(device=p.device, copy=True)
        self._per_parameter_adam_clock = True
        self._adam_signature = None
        self._kernels.invalidate()

    def _prepare_adam_clock(self, signature: _GradientSignature) -> None:
        """Split the group clock when the active set of Adam parameters changes."""
        if not self._clocks_initialized:
            self._restore_adam_clocks()
        if self._per_parameter_adam_clock:
            return
        adam_signature = tuple(
            index for index in signature if index in self._adam_param_indices
        )
        if self._adam_signature is None:
            self._adam_signature = adam_signature
        elif adam_signature != self._adam_signature:
            self._split_adam_clock()

    def _collect_gradients(
        self,
    ) -> tuple[_GradientSignature, tuple[torch.Tensor, ...]]:
        """Collect live gradients and their stable parameter indices."""
        signature: list[int] = []
        grads: list[torch.Tensor] = []
        for index, param in enumerate(self._parameters):
            if param.grad is None:
                continue
            signature.append(index)
            grads.append(param.grad)
        return tuple(signature), tuple(grads)

    def _active_group(self, index: int) -> MuonGroup:
        """Bind the current owners and initialize only their checkpoint state."""
        group = self.param_groups[index]
        route = self._routing[index]
        decay = [p for p in route.adamw if p.grad is not None]
        adam = [p for p in route.adam if p.grad is not None]
        adam.extend(decay)
        corrections: tuple[list[torch.Tensor], list[torch.Tensor]] = ([], [])
        averages, squares = [], []
        for p in adam:
            state = self.state[p]
            if "exp_avg" not in state:
                state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                if self._per_parameter_adam_clock:
                    for name in _CORRECTION_KEYS:
                        state[name] = torch.zeros(
                            (), dtype=torch.float32, device=p.device
                        )
            for name in ("exp_avg", "exp_avg_sq"):
                state[name] = state[name].to(p.device).contiguous()
            if self._per_parameter_adam_clock:
                for clock, name in zip(corrections, _CORRECTION_KEYS, strict=True):
                    state[name] = state[name].to(p.device)
                    clock.append(state[name])
            averages.append(state["exp_avg"])
            squares.append(state["exp_avg_sq"])
        muon = [
            self._active_matrix(p, shape, group)
            for p, shape in route.muon
            if p.grad is not None
        ]
        return MuonGroup(
            group=group,
            adam=adam,
            decay=decay,
            averages=averages,
            squares=squares,
            corrections=corrections,
            muon=muon,
            matrix_capacity=route.matrix_capacity,
        )

    def _active_matrix(
        self, p: torch.Tensor, shape: _MatrixShape, group: dict[str, Any]
    ) -> MuonMatrix:
        """Bind a matrix to its momentum, slice scores and iteration rule."""
        batch_size, rows, cols = shape
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(
                p, memory_format=torch.contiguous_format
            )
        else:
            state["momentum_buffer"] = state["momentum_buffer"].to(p).contiguous()
        score = None
        if group["magma_muon"]:
            score = state.get("magma_score")
            if score is None or score.shape != (batch_size,):
                score = p.new_full((batch_size,), 0.5, dtype=torch.float32)
            score = score.to(dtype=torch.float32, device=p.device)
            state["magma_score"] = score
        scale = (
            group["lr_adjust_coeff"] * math.sqrt(max(rows, cols))
            if group["lr_adjust"] <= 0
            else math.sqrt(max(1.0, rows / cols))
        )
        return MuonMatrix(
            param=p,
            batch_size=batch_size,
            rows=rows,
            cols=cols,
            momentum=state["momentum_buffer"],
            score=score,
            scale=scale,
            gram=group["enable_gram"] and rows != cols,
        )

    def _advance_individual_clocks(
        self, active: MuonGroup, skip: torch.Tensor | None = None
    ) -> None:
        if not self._per_parameter_adam_clock:
            return
        betas = active.group["adam_betas"]
        if skip is None:
            self._update_adam_bias_corrections(*active.corrections, *betas)
            return
        one = self._adam_one(skip.device)
        for clocks, beta in zip(active.corrections, betas, strict=True):
            weight = torch.where(skip, 0.0, 1.0 - beta)
            torch._foreach_lerp_(clocks, [one] * len(clocks), [weight] * len(clocks))

    def _reference_step(self, active: MuonGroup, clip: torch.Tensor | None) -> None:
        """Apply the PyTorch update for tensors without a dense CUDA layout."""
        if not active.adam and not active.muon:
            return
        group = active.group
        lr, decay = group["lr_device"], group["weight_decay"]

        def gradient(p: torch.Tensor) -> torch.Tensor:
            return p.grad if clip is None else p.grad * clip

        if active.adam:
            if decay > 0 and active.decay:
                self._weight_decay_inplace(
                    active.decay, 1.0 - lr * (active.adam_factor * decay)
                )
            self._advance_individual_clocks(active)
            avg, sq = active.averages, active.squares
            grads = [gradient(p).float() for p in active.adam]
            self._adam_update_moments(avg, sq, grads, *group["adam_betas"])
            self._adam_apply_updates(active)
        if not active.muon:
            return
        params = [entry.param for entry in active.muon]
        if decay > 0:
            self._weight_decay_inplace(params, 1.0 - lr * decay)
        buffers = [entry.momentum for entry in active.muon]
        grads = [
            gradient(p).to(buf.dtype) for p, buf in zip(params, buffers, strict=True)
        ]
        updates = _compute_muon_nesterov_updates(
            grads, buffers, group["momentum"], self._use_foreach
        )
        buckets: dict[tuple[int, int, torch.device, torch.dtype], list[int]] = {}
        for i, entry in enumerate(active.muon):
            key = entry.rows, entry.cols, params[i].device, params[i].dtype
            buckets.setdefault(key, []).append(i)
        for (rows, cols, _, _), indices in buckets.items():
            matrices = [updates[i].reshape(-1, rows, cols) for i in indices]
            x = matrices[0] if len(matrices) == 1 else torch.cat(matrices)
            if active.muon[indices[0]].gram:
                y = self._kernels.gram(x)
            else:
                y = self._kernels.standard(x, allow_flash=not group["enable_gram"])
            pos = 0
            for i in indices:
                p, entry = params[i], active.muon[i]
                end = pos + entry.batch_size
                delta = y[pos:end] * entry.scale
                if entry.score is not None:
                    factor = damping(buffers[i], grads[i], entry.score)
                    delta = delta * factor.to(delta.dtype).view(-1, 1, 1)
                p.add_((delta.reshape_as(p) * lr).to(p.dtype), alpha=-1)
                pos = end

    def set_next_grad_scale(
        self, scale: torch.Tensor | None, skip: torch.Tensor | None = None
    ) -> None:
        """Set the gradient multiplier and optional skip predicate for one step.

        Both scalars reside on the gradient device. A true boolean ``skip``
        preserves parameters and optimizer state. An empty step consumes both.
        """
        if scale is not None and (scale.ndim != 0 or not scale.is_floating_point()):
            raise ValueError(
                "HybridMuon gradient scale must be a floating-point scalar"
            )
        if skip is not None and (skip.ndim != 0 or skip.dtype != torch.bool):
            raise ValueError("HybridMuon skip predicate must be a boolean scalar")
        self._next_grad_scale = scale
        self._skip_update = skip

    @torch.no_grad()
    def step(
        self, closure: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        """Advance the active parameters and return the optional closure loss."""
        clip, self._next_grad_scale = self._next_grad_scale, None
        skip, self._skip_update = self._skip_update, None
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._build_param_routing()
        signature, grads = self._collect_gradients()
        device = grads[0].device if grads else None
        if device is not None:
            if clip is not None and clip.device != device:
                raise ValueError(
                    f"Gradient scale is on {clip.device}, expected {device}"
                )
            if skip is not None and skip.device != device:
                raise ValueError(
                    f"Skip predicate is on {skip.device}, expected {device}"
                )
        cuda = self._kernels.cuda(self._parameters, grads)
        if cuda is not None:
            cuda.bind(self._parameters, self.param_groups, skip)
        # Only a change to persistent state requires the host overflow decision.
        # The decision stays local so every ZeRO rank still joins the broadcast.
        if skip is not None:
            ready = cuda is not None and cuda.ready(
                signature, individual_clocks=self._per_parameter_adam_clock
            )
            if not ready and bool(skip):
                return loss
        self._prepare_adam_clock(signature)
        for group in self.param_groups:
            if group["params"]:
                self._ensure_group_tensors(group, group["params"][0].device)
                rate = group["lr_device"]
                if skip is None:
                    rate.fill_(float(group["lr"]))
                else:
                    rate.copy_(torch.where(skip, rate, float(group["lr"])))
                # ZeRO stores the group clock on the writer, which may own
                # only Muon matrices while another rank owns all Adam tensors.
                if not self._per_parameter_adam_clock:
                    beta1, beta2 = group["adam_betas"]
                    if skip is not None:
                        beta1 = torch.where(skip, 1.0, beta1)
                        beta2 = torch.where(skip, 1.0, beta2)
                    group["beta1_pow_device"].mul_(beta1)
                    group["beta2_pow_device"].mul_(beta2)
        if not signature:
            return loss
        if cuda is not None:
            cuda.step(
                signature,
                self._parameters,
                grads,
                self.param_groups,
                self._active_group,
                self._advance_individual_clocks,
                clip,
                skip,
            )
        else:
            for index in range(len(self.param_groups)):
                self._reference_step(self._active_group(index), clip)
        return loss
